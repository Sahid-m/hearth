"""`hearth init` tests: temp HOME/CODEX_HOME, mocked `claude` CLI. Never touches real agent configs."""
import json
import subprocess
import tomllib
from pathlib import Path

import pytest

from hearth.common import instructions
from hearth.init import agents
from hearth.init.common import BACKUP_SUFFIX, mcp_command


class FakeClaude:
    def __init__(self):
        self.calls: list[list[str]] = []
        self.servers: dict[str, list[str]] = {}

    def __call__(self, cmd, **kw):
        assert cmd[0] == "claude"
        self.calls.append(cmd)
        if cmd[1:3] == ["mcp", "remove"]:
            name = cmd[-1]
            code = 0 if self.servers.pop(name, None) else 1
            return subprocess.CompletedProcess(cmd, code, "", "" if code == 0 else "not found")
        if cmd[1:3] == ["mcp", "add"]:
            name = cmd[cmd.index("--scope") + 2]
            if name in self.servers:
                return subprocess.CompletedProcess(cmd, 1, "", "already exists")
            self.servers[name] = cmd[cmd.index("--") + 1:]
            return subprocess.CompletedProcess(cmd, 0, "added", "")
        raise AssertionError(cmd)


@pytest.fixture
def env(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("CODEX_HOME", str(home / ".codex"))
    project = tmp_path / "proj"
    project.mkdir()
    return home, project


def snapshot(*dirs: Path) -> dict[str, str]:
    out = {}
    for d in dirs:
        for p in sorted(d.rglob("*")):
            if p.is_file():
                out[str(p)] = p.read_text()
    return out


def test_all_install_idempotent_and_uninstall(env):
    home, project = env
    (project / "CLAUDE.md").write_text("# My project\n\nExisting notes.\n")
    fake = FakeClaude()
    agents.run("all", project, runner=fake)
    first = snapshot(home, project)
    agents.run("all", project, runner=fake)
    assert snapshot(home, project) == first

    # Claude: registered at user scope with the client env and the absolute shim path
    assert fake.servers["hearth"] == [mcp_command()]
    add = [c for c in fake.calls if c[1:3] == ["mcp", "add"]][-1]
    assert add[add.index("-e") + 1] == "HEARTH_CLIENT=claude-code" and "user" in add
    claude_md = (project / "CLAUDE.md").read_text()
    assert claude_md.startswith("# My project\n\nExisting notes.\n\n")
    assert claude_md.count(instructions.BEGIN) == 1 and instructions.block() in claude_md
    assert (project / ("CLAUDE.md" + BACKUP_SUFFIX)).read_text() == "# My project\n\nExisting notes.\n"

    # Codex
    cfg = tomllib.loads((home / ".codex" / "config.toml").read_text())
    srv = cfg["mcp_servers"]["hearth"]
    assert srv["command"] == mcp_command() and srv["env"] == {"HEARTH_CLIENT": "codex"}
    assert srv["tool_timeout_sec"] >= 300
    agents_md = (project / "AGENTS.md").read_text()
    assert agents_md.count(instructions.BEGIN) == 1

    # OpenCode
    oc = json.loads((project / "opencode.json").read_text())
    assert oc["$schema"] == "https://opencode.ai/config.json"
    assert oc["mcp"]["servers"]["hearth"] == {
        "type": "local", "command": [mcp_command()], "environment": {"HEARTH_CLIENT": "opencode"},
        "disabled": False, "codemode": False,
        "timeout": {"startup": 20000, "catalog": 20000, "execution": 300000},
    }

    agents.run("all", project, uninstall=True, runner=fake)
    assert "hearth" not in fake.servers
    assert (project / "CLAUDE.md").read_text() == "# My project\n\nExisting notes.\n"
    assert not (project / "AGENTS.md").exists()
    assert not (project / "opencode.json").exists()
    assert (home / ".codex" / "config.toml").read_text() == ""
    # uninstall twice is a no-op
    agents.run("all", project, uninstall=True, runner=fake)


def test_codex_preserves_existing_config(env):
    home, project = env
    cfg_path = home / ".codex" / "config.toml"
    cfg_path.parent.mkdir()
    original = 'model = "gpt-5"\n\n[mcp_servers.other]\ncommand = "other"\n'
    cfg_path.write_text(original)
    agents.run("codex", project)
    text = cfg_path.read_text()
    assert text.startswith(original)
    parsed = tomllib.loads(text)
    assert parsed["model"] == "gpt-5" and set(parsed["mcp_servers"]) == {"other", "hearth"}
    assert (cfg_path.parent / ("config.toml" + BACKUP_SUFFIX)).read_text() == original
    agents.run("codex", project)
    assert cfg_path.read_text() == text
    agents.run("codex", project, uninstall=True)
    assert cfg_path.read_text() == original


def test_codex_refuses_unmanaged_duplicate(env):
    home, project = env
    cfg_path = home / ".codex" / "config.toml"
    cfg_path.parent.mkdir()
    cfg_path.write_text('[mcp_servers.hearth]\ncommand = "hearth-mcp"\n')
    with pytest.raises(agents.InitError, match="outside the hearth markers"):
        agents.run("codex", project)


def test_codex_block_replaced_when_path_changes(env, monkeypatch):
    home, project = env
    agents.run("codex", project)
    monkeypatch.setattr(agents, "mcp_command", lambda: "/new/bin/hearth-mcp")
    agents.run("codex", project)
    text = (home / ".codex" / "config.toml").read_text()
    assert text.count("# hearth:begin") == 1 and "/new/bin/hearth-mcp" in text


def test_opencode_merges_existing(env):
    _, project = env
    (project / "opencode.json").write_text(json.dumps({"model": "anthropic/claude-sonnet-4", "mcp": {"x": {"type": "local", "command": ["x"]}}}))
    agents.run("opencode", project)
    oc = json.loads((project / "opencode.json").read_text())
    assert oc["model"] == "anthropic/claude-sonnet-4" and set(oc["mcp"]["servers"]) == {"x", "hearth"}
    agents.run("opencode", project, uninstall=True)
    oc = json.loads((project / "opencode.json").read_text())
    assert oc == {"model": "anthropic/claude-sonnet-4", "mcp": {"servers": {"x": {"type": "local", "command": ["x"]}}}}


def test_opencode_v2_shape(env):
    _, project = env
    (project / "opencode.json").write_text(json.dumps({"mcp": {"servers": {}}}))
    agents.run("opencode", project)
    oc = json.loads((project / "opencode.json").read_text())
    assert oc["mcp"]["servers"]["hearth"]["command"] == [mcp_command()]
    assert "enabled" not in oc["mcp"]["servers"]["hearth"]
    assert oc["mcp"]["servers"]["hearth"]["disabled"] is False


def test_instruction_block_replaced_in_place(env):
    _, project = env
    md = project / "AGENTS.md"
    md.write_text(f"# A\n\n{instructions.BEGIN}\nold policy\n{instructions.END}\n\n# B\n")
    agents.run("opencode", project)
    text = md.read_text()
    assert "old policy" not in text and text.startswith("# A\n\n" + instructions.BEGIN)
    assert text.endswith(instructions.END + "\n\n# B\n")


def test_dry_run_touches_nothing(env):
    home, project = env
    fake = FakeClaude()
    report = agents.run("all", project, dry_run=True, runner=fake)
    assert fake.calls == []
    assert snapshot(home, project) == {}
    assert "would run  claude mcp add" in str(report) and "would create" in str(report)


def test_cli_gateway_env(capsys):
    from hearth.cli import main

    assert main(["gateway-env"]) == 0
    assert "export ANTHROPIC_BASE_URL=http://127.0.0.1:8787" in capsys.readouterr().out
