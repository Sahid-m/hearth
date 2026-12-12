"""Shim tests against a fake Hearth API (httpx.MockTransport). No network, no GPUs."""
import asyncio
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import httpx
import pytest

from hearth.mcp import client, commands, files, tools


class FakeAPI:
    def __init__(self, fail: bool = False):
        self.tasks: list[dict] = []
        self.feedback: list[dict] = []
        self.fail = fail

    def handler(self, request: httpx.Request) -> httpx.Response:
        if self.fail:
            raise httpx.ConnectError("refused", request=request)
        if request.url.path == "/v1/tasks":
            body = json.loads(request.content)
            self.tasks.append(body)
            n = len(self.tasks)
            tokens = len(body.get("content", "")) // 4
            return httpx.Response(200, json={
                "task_id": f"t{n}", "kind": body.get("kind") or "other", "answer": f"answer {n}",
                "model": "helper", "latency_ms": 5, "content_tokens": tokens,
                "est_frontier_tokens_saved": tokens, "est_usd_saved": 0.0,
            })
        if request.url.path == "/v1/feedback":
            self.feedback.append(json.loads(request.content))
            return httpx.Response(200, json={"recorded": True})
        if request.url.path == "/health":
            return httpx.Response(200, json={"ok": True, "helper": "up"})
        if request.url.path == "/v1/ledger":
            return httpx.Response(200, json={"since_ts": 0, "delegated_tasks": 3, "delegated_tokens_saved": 12000,
                                             "delegated_usd_saved": 0.036})
        return httpx.Response(404)


@pytest.fixture
def api(monkeypatch):
    fake = FakeAPI()
    monkeypatch.setattr(client, "transport", httpx.MockTransport(fake.handler))
    return fake


@pytest.fixture
def repo(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "src").mkdir()
    (root / "src" / "a.py").write_text("import os\n\ndef f():\n    return 1\n")
    (root / "src" / "b.py").write_text("x = 2\n")
    (root / "img.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00binary")
    (tmp_path / "secret.txt").write_text("outside the repo")
    monkeypatch.setenv("HEARTH_REPO_ROOT", str(root))
    monkeypatch.setenv("HEARTH_CLIENT", "claude-code")
    monkeypatch.delenv("HEARTH_RUN_TAG", raising=False)
    monkeypatch.delenv("HEARTH_FRONTIER_MODEL", raising=False)
    monkeypatch.delenv("HEARTH_CMD_ALLOWLIST", raising=False)
    return root


def run(coro):
    return asyncio.run(coro)


def test_delegate_packs_with_headers_and_line_numbers(api, repo):
    r = run(tools.delegate("explain f", ["src/a.py"]))
    assert r.answer == "answer 1" and r.task_id == "t1"
    sent = api.tasks[0]
    assert sent["client"] == "claude-code"
    assert sent["instruction"] == "explain f"
    assert "=== src/a.py (4 lines) ===" in sent["content"]
    assert "   3| def f():" in sent["content"]
    assert len(sent["repo_hash"]) == 12
    out = r.render()
    assert out.startswith("answer 1") and "task_id=t1" in out


def test_delegate_env_tags(api, repo, monkeypatch):
    monkeypatch.setenv("HEARTH_RUN_TAG", "bench-42")
    monkeypatch.setenv("HEARTH_FRONTIER_MODEL", "claude-sonnet-4-5")
    run(tools.delegate("summarize", ["src/b.py"], kind="summarize"))
    sent = api.tasks[0]
    assert sent["repo_hash"] == "bench-42"
    assert sent["frontier_model"] == "claude-sonnet-4-5"
    assert sent["kind"] == "summarize"


def test_delegate_directory_and_glob(api, repo):
    run(tools.delegate("summarize", ["src"]))
    c = api.tasks[0]["content"]
    assert "=== src/a.py" in c and "=== src/b.py" in c
    run(tools.delegate("summarize", ["**/*.py"]))
    c = api.tasks[1]["content"]
    assert "=== src/a.py" in c and "=== src/b.py" in c


def test_delegate_rejects_paths_outside_root(api, repo):
    with pytest.raises(tools.ToolFailure, match="outside the repo root"):
        run(tools.delegate("read", ["../secret.txt"]))
    with pytest.raises(tools.ToolFailure, match="outside the repo root"):
        run(tools.delegate("read", ["/etc/passwd"]))
    # mixed: good file goes, bad one is reported, secret never sent
    r = run(tools.delegate("read", ["src/b.py", "../secret.txt"]))
    assert "outside the repo root" in " ".join(r.notes)
    assert all("outside the repo" not in t["content"] for t in api.tasks)


def test_symlink_escape_rejected(api, repo):
    (repo / "link.txt").symlink_to(repo.parent / "secret.txt")
    with pytest.raises(tools.ToolFailure, match="outside"):
        run(tools.delegate("read", ["link.txt"]))




def test_delegate_accepts_absolute_system_temp_file(api, repo):
    tmp = Path(tempfile.gettempdir()) / "hearth-shim-temp-test.diff"
    tmp.write_text("diff --git a/x b/x\n+hello\n")
    try:
        run(tools.delegate("write a commit message", [str(tmp)]))
    finally:
        tmp.unlink(missing_ok=True)
    assert "diff --git a/x b/x" in api.tasks[0]["content"]


def test_delegate_diff_staged(api, repo):
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "new.py").write_text("def new():\n    return 2\n")
    subprocess.run(["git", "add", "new.py"], cwd=repo, check=True)
    run(tools.delegate("write a commit message", diff_staged=True))
    sent = api.tasks[0]
    assert sent["kind"] == "commit_msg"
    assert "diff --git a/new.py b/new.py" in sent["content"]
    with pytest.raises(tools.ToolFailure, match="cannot be combined"):
        run(tools.delegate("write a commit message", ["src/a.py"], diff_staged=True))


def test_delegate_skips_binary(api, repo):
    r = run(tools.delegate("summarize", ["img.png", "src/b.py"]))
    assert "skipped 1 binary file(s): img.png" in " ".join(r.notes)
    assert "PNG" not in api.tasks[0]["content"]


def test_delegate_map_reduces_above_legacy_cap_without_skipping(api, repo, monkeypatch):
    monkeypatch.setattr(files.config, "MAX_DELEGATE_BYTES", 100)
    monkeypatch.setattr(files.config, "MAX_DELEGATE_TOTAL_BYTES", 3000)
    monkeypatch.setattr(tools, "CHUNK_CHARS", 700)
    (repo / "big.log").write_text("".join(f"line {i:05d}\n" for i in range(200)))  # 2200 bytes
    r = run(tools.delegate("summarize", ["big.log", "src/b.py"]))
    assert r.chunks > 1 and not any("total input cap" in n for n in r.notes)
    mapped = "".join(t["content"] for t in api.tasks[:-1])
    assert "line 00199" in mapped and "x = 2" in mapped


def test_delegate_skips_files_beyond_total_cap(api, repo, monkeypatch):
    monkeypatch.setattr(files.config, "MAX_DELEGATE_TOTAL_BYTES", 1000)
    (repo / "big.log").write_text("".join(f"line {i:05d}\n" for i in range(500)))  # 5500 bytes
    r = run(tools.delegate("summarize", ["big.log", "src/b.py"]))
    notes = " ".join(r.notes)
    assert "skipped 1 file(s) beyond the 1 KB total input cap: big.log" in notes
    assert "x = 2" in api.tasks[0]["content"] and "line 00000" not in api.tasks[0]["content"]


def test_text_only_is_raw(api, repo):
    run(tools.delegate("write a commit message", text="diff --git a/x b/x\n+hello\n"))
    assert api.tasks[0]["content"] == "diff --git a/x b/x\n+hello\n"


def test_map_reduce(api, repo, monkeypatch):
    monkeypatch.setattr(tools, "CHUNK_CHARS", 2000)
    (repo / "big.py").write_text("".join(f"value_{i} = {i}\n" for i in range(400)))  # ~6 KB, one file split by lines
    r = run(tools.delegate("find the largest value", ["big.py", "src/a.py"]))
    maps, final = api.tasks[:-1], api.tasks[-1]
    assert len(maps) >= 3 and r.chunks == len(maps)
    assert all("Extract information from chunk" in t["instruction"] for t in maps)
    assert all(len(t["content"]) <= 2000 for t in maps)
    assert "=== big.py (lines 1-" in maps[0]["content"]
    assert "=== partial answer 1/" in final["content"]
    assert len({t["kind"] for t in api.tasks}) == 1  # same kind for every call
    assert r.task_id == f"t{len(api.tasks)}"
    assert r.input_tokens_saved == sum(len(t["content"]) // 4 for t in maps)
    joined = "".join(t["content"] for t in maps)
    assert "value_399 = 399" in joined and "def f():" in joined


def test_api_down_message(monkeypatch, repo):
    fake = FakeAPI(fail=True)
    monkeypatch.setattr(client, "transport", httpx.MockTransport(fake.handler))
    with pytest.raises(tools.ToolFailure, match="Do this task yourself"):
        run(tools.delegate("explain", ["src/a.py"]))
    assert "DOWN" in run(tools.status())


def test_feedback_and_status(api, repo):
    assert json.loads(run(tools.feedback("t9", False, "wrong line"))) == {"recorded": True}
    assert api.feedback == [{"task_id": "t9", "ok": False, "note": "wrong line"}]
    s = run(tools.status())
    assert "UP" in s and "3 delegated tasks" in s and "12,000" in s


# ---------- commands ----------

@pytest.mark.parametrize("cmd", [
    "pytest", "pytest -x tests/api", "python -m pytest -q", "uv run pytest", "npm test", "pnpm run lint",
    "yarn run build", "npx tsc --noEmit", "npx eslint .", "cargo test", "cargo clippy", "go test ./...",
    "go vet ./...", "make test", "ruff check .", "mypy hearth", "npm run test:unit",
])
def test_allowlist_accepts(cmd, monkeypatch):
    monkeypatch.delenv("HEARTH_CMD_ALLOWLIST", raising=False)
    argv, reason = commands.check(cmd)
    assert argv and reason is None


@pytest.mark.parametrize("cmd", [
    "rm -rf /", "curl http://x", "pytest; rm -rf /", "pytest && echo hi", "pytest | tee x", "bash -c pytest",
    "python evil.py", "npm install", "git push", "ruff format .", "echo $(whoami)", "",
])
def test_allowlist_rejects(cmd, monkeypatch):
    monkeypatch.delenv("HEARTH_CMD_ALLOWLIST", raising=False)
    argv, reason = commands.check(cmd)
    assert argv is None and reason


def test_allowlist_env_override(monkeypatch):
    monkeypatch.setenv("HEARTH_CMD_ALLOWLIST", "+^just test\\b;;^nox\\b")
    assert commands.check("just test")[0]
    assert commands.check("pytest")[0]
    monkeypatch.setenv("HEARTH_CMD_ALLOWLIST", "^just test\\b")
    assert commands.check("just test")[0]
    assert commands.check("pytest")[0] is None




def test_command_env_prepends_repo_venvs(repo):
    (repo / ".venv" / "bin").mkdir(parents=True)
    env = commands.command_env(repo)
    assert env["PATH"].split(os.pathsep)[0] == str(repo / ".venv" / "bin")


def test_resolve_python_falls_back_to_python3(repo, monkeypatch):
    monkeypatch.setattr(commands.shutil, "which", lambda name, path=None: "/usr/bin/python3" if name == "python3" else None)
    argv, err = commands.resolve(["python", "--version"], repo, {})
    assert err is None and argv == ["/usr/bin/python3", "--version"]


def test_resolve_pytest_falls_back_to_python_module(repo, monkeypatch):
    monkeypatch.setattr(commands.shutil, "which", lambda name, path=None: "/usr/bin/python3" if name == "python3" else None)
    monkeypatch.setattr(commands, "_has_pytest", lambda python, env: python == "/usr/bin/python3")
    argv, err = commands.resolve(["pytest", "-q"], repo, {})
    assert err is None and argv == ["/usr/bin/python3", "-m", "pytest", "-q"]


def test_resolve_pytest_clear_error(repo, monkeypatch):
    monkeypatch.setattr(commands.shutil, "which", lambda name, path=None: None)
    monkeypatch.setattr(commands, "_has_pytest", lambda python, env: False)
    argv, err = commands.resolve(["pytest", "-q"], repo, {})
    assert argv is None and "pytest is not installed" in err


def test_run_and_summarize(api, repo, monkeypatch):
    (repo / "test_x.py").write_text("def test_ok():\n    assert 1\n\ndef test_bad():\n    assert 1 == 2\n")
    monkeypatch.setenv("HEARTH_CMD_ALLOWLIST", f"^{sys.executable} -m pytest\\b")
    r = run(tools.run_and_summarize(f"{sys.executable} -m pytest -q -p no:cacheprovider test_x.py"))
    assert r.exit_code == 1 and r.task_id == "t1"
    sent = api.tasks[0]
    assert sent["kind"] == "summarize"
    assert "did it pass" in sent["instruction"]
    assert "exit code: 1" in sent["content"] and "test_bad" in sent["content"]
    assert r.render().startswith("exit_code: 1 (FAILED)")


def test_run_refused(api, repo):
    with pytest.raises(tools.ToolFailure, match="Refused"):
        run(tools.run_and_summarize("rm -rf /"))
    assert api.tasks == []


def test_run_fallback_when_api_down(monkeypatch, repo):
    fake = FakeAPI(fail=True)
    monkeypatch.setattr(client, "transport", httpx.MockTransport(fake.handler))
    monkeypatch.setenv("HEARTH_CMD_ALLOWLIST", f"^{sys.executable} -m pytest\\b")
    (repo / "test_y.py").write_text("def test_ok():\n    assert 1\n")
    r = run(tools.run_and_summarize(f"{sys.executable} -m pytest -q -p no:cacheprovider test_y.py"))
    assert r.exit_code == 0 and r.task_id is None
    assert "Helper unavailable" in r.summary and "passed" in r.summary


def test_tail_keeps_end():
    text = "".join(f"l{i}\n" for i in range(10000))
    out, truncated = commands._tail(text, 1000)
    assert truncated and out.endswith("l9999\n") and len(out.encode()) <= 1000


def test_repo_root_uses_git(tmp_path, monkeypatch):
    monkeypatch.delenv("HEARTH_REPO_ROOT", raising=False)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "sub").mkdir()
    assert files.repo_root(tmp_path / "sub") == tmp_path.resolve()


def test_server_lists_tools():
    from hearth.mcp.server import build_server

    server_tools = run(build_server().list_tools())
    by_name = {t.name: t for t in server_tools}
    assert set(by_name) == {"hearth_delegate", "hearth_run_and_summarize", "hearth_feedback"}
    assert "2 MB" in by_name["hearth_delegate"].description
    assert "only when the answer was wrong" in by_name["hearth_feedback"].description
