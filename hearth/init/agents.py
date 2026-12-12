"""Per-agent installers for `hearth init`. Each one is idempotent and reversible (--uninstall)."""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import tomllib
from pathlib import Path
from typing import Callable

from .common import Report, install_instructions, mcp_command, remove_block, replace_block, uninstall_instructions, write_if_changed

SERVER_NAME = "hearth"
Runner = Callable[..., subprocess.CompletedProcess]


class InitError(Exception):
    pass


# ---------- Claude Code ----------

def _claude(args: list[str], report: Report, runner: Runner, check: bool = True) -> subprocess.CompletedProcess | None:
    cmd = ["claude", *args]
    if report.dry_run:
        report.add(f"would run  {shlex.join(cmd)}")
        return None
    try:
        proc = runner(cmd, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    except FileNotFoundError as e:
        raise InitError("`claude` CLI not found on PATH; install Claude Code first") from e
    if check and proc.returncode != 0:
        raise InitError(f"{shlex.join(cmd)} failed: {(proc.stderr or proc.stdout).strip()}")
    report.add(f"ran        {shlex.join(cmd)}" + ("" if proc.returncode == 0 else f"  (exit {proc.returncode}, ignored)"))
    return proc


def claude_install(project: Path, report: Report, runner: Runner = subprocess.run) -> None:
    # remove+add keeps it idempotent and picks up a changed path; a missing server just makes remove fail (ignored).
    _claude(["mcp", "remove", "--scope", "user", SERVER_NAME], report, runner, check=False)
    _claude(
        ["mcp", "add", "--scope", "user", SERVER_NAME, "-e", "HEARTH_CLIENT=claude-code", "--", mcp_command()],
        report, runner,
    )
    install_instructions(project / "CLAUDE.md", report)


def claude_uninstall(project: Path, report: Report, runner: Runner = subprocess.run) -> None:
    _claude(["mcp", "remove", "--scope", "user", SERVER_NAME], report, runner, check=False)
    uninstall_instructions(project / "CLAUDE.md", report)


# ---------- Codex ----------

CODEX_BEGIN = "# hearth:begin"
CODEX_END = "# hearth:end"


def codex_config_path() -> Path:
    home = os.environ.get("CODEX_HOME")
    return (Path(home).expanduser() if home else Path.home() / ".codex") / "config.toml"


def _toml_str(s: str) -> str:
    return json.dumps(s)  # a JSON string literal is a valid TOML basic string


def codex_block() -> str:
    return "\n".join([
        CODEX_BEGIN,
        "# Managed by `hearth init codex`; remove with `hearth init codex --uninstall`.",
        f"[mcp_servers.{SERVER_NAME}]",
        f"command = {_toml_str(mcp_command())}",
        "args = []",
        'env = { HEARTH_CLIENT = "codex" }',
        "startup_timeout_sec = 20",
        "tool_timeout_sec = 600  # delegations of big inputs and test runs take longer than the 60 s default",
        'default_tools_approval_mode = "approve"  # free, local, read-mostly tools: no approval prompt',
        CODEX_END,
        "",
    ])


def codex_install(project: Path, report: Report, runner: Runner = subprocess.run) -> None:
    path = codex_config_path()
    old = path.read_text() if path.exists() else ""
    unmanaged = remove_block(old, CODEX_BEGIN, CODEX_END) if CODEX_BEGIN in old else old
    try:
        existing = tomllib.loads(unmanaged)
    except tomllib.TOMLDecodeError as e:
        raise InitError(f"{path} is not valid TOML ({e}); fix it first") from e
    if SERVER_NAME in existing.get("mcp_servers", {}):
        raise InitError(
            f"{path} already defines [mcp_servers.{SERVER_NAME}] outside the hearth markers "
            f"(maybe from `codex mcp add`). Remove it (e.g. `codex mcp remove {SERVER_NAME}`) and re-run."
        )
    new = replace_block(old, codex_block(), CODEX_BEGIN, CODEX_END)
    tomllib.loads(new)  # never write a config Codex can't parse
    write_if_changed(path, new, report)
    install_instructions(project / "AGENTS.md", report)


def codex_uninstall(project: Path, report: Report, runner: Runner = subprocess.run) -> None:
    path = codex_config_path()
    if path.exists():
        old = path.read_text()
        write_if_changed(path, remove_block(old, CODEX_BEGIN, CODEX_END), report)
    else:
        report.add(f"absent     {path}")
    uninstall_instructions(project / "AGENTS.md", report)


# ---------- OpenCode ----------

OPENCODE_SCHEMA = "https://opencode.ai/config.json"


def _opencode_entry() -> dict:
    # OpenCode 2 does not read server names directly under `mcp`; use the native v2 shape.
    # codemode=false exposes the tools directly so their descriptions teach the model when to delegate.
    return {
        "type": "local",
        "command": [mcp_command()],
        "environment": {"HEARTH_CLIENT": "opencode"},
        "disabled": False,
        "codemode": False,
        "timeout": {"startup": 20_000, "catalog": 20_000, "execution": 300_000},
    }


def _opencode_migrate_mcp(mcp: dict) -> dict:
    """Return `mcp` with any v1 direct server entries moved into v2 `servers`."""
    out = dict(mcp)
    servers = dict(out.get("servers") or {})
    for name, entry in list(out.items()):
        if name in ("servers", "timeout") or not isinstance(entry, dict):
            continue
        if not ("type" in entry or "command" in entry or "url" in entry):
            continue
        migrated = dict(entry)
        if "enabled" in migrated:
            migrated["disabled"] = not bool(migrated.pop("enabled"))
        servers.setdefault(name, migrated)
        out.pop(name)
    out["servers"] = servers
    return out


def _opencode_path(project: Path) -> Path:
    if (project / "opencode.jsonc").exists() and not (project / "opencode.json").exists():
        raise InitError(
            f"{project / 'opencode.jsonc'} exists; hearth won't rewrite JSONC (comments). "
            f"Add this under \"mcp.servers\" yourself: \"{SERVER_NAME}\": {json.dumps(_opencode_entry())}"
        )
    return project / "opencode.json"


def _dump(data: dict) -> str:
    return json.dumps(data, indent=2) + "\n"


def opencode_install(project: Path, report: Report, runner: Runner = subprocess.run) -> None:
    path = _opencode_path(project)
    try:
        data = json.loads(path.read_text()) if path.exists() else {"$schema": OPENCODE_SCHEMA}
    except json.JSONDecodeError as e:
        raise InitError(f"{path} is not valid JSON ({e}); fix it first") from e
    mcp = _opencode_migrate_mcp(data.setdefault("mcp", {}))
    mcp["servers"].pop(SERVER_NAME, None)
    mcp["servers"][SERVER_NAME] = _opencode_entry()
    data["mcp"] = mcp
    write_if_changed(path, _dump(data), report)
    install_instructions(project / "AGENTS.md", report)


def opencode_uninstall(project: Path, report: Report, runner: Runner = subprocess.run) -> None:
    path = project / "opencode.json"
    if path.exists():
        data = json.loads(path.read_text())
        mcp = data.get("mcp", {})
        mcp.pop(SERVER_NAME, None)
        if isinstance(mcp.get("servers"), dict):
            mcp["servers"].pop(SERVER_NAME, None)
            if not mcp["servers"]:
                mcp.pop("servers")
        if "mcp" in data and not mcp:
            data.pop("mcp")
        leftover = {k: v for k, v in data.items() if k != "$schema"}
        write_if_changed(path, _dump(data) if leftover else None, report)
    else:
        report.add(f"absent     {path}")
    uninstall_instructions(project / "AGENTS.md", report)


AGENTS = {
    "claude": (claude_install, claude_uninstall),
    "codex": (codex_install, codex_uninstall),
    "opencode": (opencode_install, opencode_uninstall),
}


def run(agent: str, project: Path, uninstall: bool = False, dry_run: bool = False, runner: Runner = subprocess.run) -> Report:
    report = Report(dry_run=dry_run)
    names = list(AGENTS) if agent == "all" else [agent]
    project = project.expanduser().resolve()
    if not uninstall and not Path(mcp_command()).exists():
        report.add(f"warning    {mcp_command()} does not exist; install hearth into this venv (uv pip install -e '.[mcp]')")
    for name in names:
        install, remove = AGENTS[name]
        report.add(f"[{name}]")
        (remove if uninstall else install)(project, report, runner)
    return report
