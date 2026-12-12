"""Allowlisted test/lint/build commands for hearth_run_and_summarize. Run locally, shell=False."""
from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

TIMEOUT_S = 300
MAX_OUTPUT_BYTES = 400_000

_PM = r"(npm|pnpm|yarn|bun)"
DEFAULT_ALLOWLIST: list[str] = [
    r"^(uv run |poetry run |pipenv run )?(python3? -m )?pytest\b",
    r"^(uv run |poetry run )?(python3? -m )?ruff (check|format --check)\b",
    r"^(uv run |poetry run )?(python3? -m )?mypy\b",
    r"^(uv run |poetry run )?(python3? -m )?(unittest|tox|nox)\b",
    rf"^{_PM} (test|run (test|lint|build|typecheck|type-check|check)\S*)\b",
    rf"^{_PM} (lint|build)\b",
    r"^(npx|pnpm exec|yarn|bunx) (tsc|eslint|vitest|jest|prettier --check|biome (check|lint)|mocha|playwright test)\b",
    r"^cargo (test|build|check|clippy|fmt --check|nextest run)\b",
    r"^go (test|build|vet)\b",
    r"^golangci-lint run\b",
    r"^make (test|lint|build|check)\S*\b",
    r"^(\./)?gradlew? (test|build|check)\b",
    r"^mvn (test|verify|package)\b",
    r"^dotnet (test|build)\b",
    r"^swift (test|build)\b",
    r"^(bundle exec )?(rspec|rake test|rubocop)\b",
]

# Shell operators make no sense with shell=False; refuse them so the agent isn't surprised.
_SHELL_OPS = re.compile(r"(;|&&|\|\||\||`|\$\(|>|<|\n)")
_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07]*\x07")


def allowlist() -> list[str]:
    """HEARTH_CMD_ALLOWLIST: regexes separated by newlines or ';;'. A leading '+' extends the default list."""
    raw = os.environ.get("HEARTH_CMD_ALLOWLIST", "").strip()
    if not raw:
        return list(DEFAULT_ALLOWLIST)
    extend = raw.startswith("+")
    if extend:
        raw = raw[1:]
    custom = [p.strip() for chunk in raw.split("\n") for p in chunk.split(";;") if p.strip()]
    return (list(DEFAULT_ALLOWLIST) + custom) if extend else custom


def check(command: str) -> tuple[list[str] | None, str | None]:
    """(argv, None) if allowed, else (None, reason)."""
    if _SHELL_OPS.search(command):
        return None, "shell operators (; && || | > < ` $( ) are not allowed: pass one plain command"
    try:
        argv = shlex.split(command)
    except ValueError as e:
        return None, f"could not parse command: {e}"
    if not argv:
        return None, "empty command"
    normalized = " ".join(argv)
    for pattern in allowlist():
        try:
            if re.search(pattern, normalized):
                return argv, None
        except re.error:
            continue
    return None, (
        "command not in the Hearth allowlist (tests/lint/build only, e.g. pytest, npm test, cargo test, "
        "go test, make test, ruff, mypy, npx tsc). Extend it with HEARTH_CMD_ALLOWLIST or run it yourself"
    )


@dataclass
class RunResult:
    exit_code: int | None
    output: str
    timed_out: bool = False
    truncated: bool = False
    error: str | None = None


def _tail(text: str, max_bytes: int) -> tuple[str, bool]:
    data = text.encode("utf-8", "replace")
    if len(data) <= max_bytes:
        return text, False
    cut = data[-max_bytes:].decode("utf-8", "ignore")
    nl = cut.find("\n")
    return (cut[nl + 1:] if 0 <= nl < 2000 else cut), True


def command_env(cwd: Path) -> dict[str, str]:
    env = dict(os.environ, CI="1", NO_COLOR="1", FORCE_COLOR="0", TERM="dumb", PY_COLORS="0")
    venv_bins = [str(cwd / ".venv" / "bin"), str(cwd / "venv" / "bin")]
    existing = [p for p in venv_bins if Path(p).is_dir()]
    env["PATH"] = os.pathsep.join(existing + [env.get("PATH", "")])
    return env


def _python_candidates(cwd: Path, path: str) -> list[str]:
    candidates: list[str] = []
    for venv in (cwd / ".venv" / "bin", cwd / "venv" / "bin"):
        for name in ("python", "python3"):
            p = venv / name
            if os.access(p, os.X_OK):
                candidates.append(str(p))
    for name in ("python3", "python"):
        found = shutil.which(name, path=path)
        if found:
            candidates.append(found)
    return list(dict.fromkeys(candidates))


def _has_pytest(python: str, env: dict[str, str]) -> bool:
    try:
        return subprocess.run(
            [python, "-c", "import pytest"], stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5, env=env,
        ).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _pytest_missing_error(cwd: Path) -> str:
    return (
        "pytest is not installed for any available Python interpreter "
        f"(looked in {cwd}/.venv, {cwd}/venv and PATH)"
    )


def resolve(argv: list[str], cwd: Path, env: dict[str, str]) -> tuple[list[str] | None, str | None]:
    """Resolve python/pytest against repo venvs first and degrade to a clear error."""
    if not argv:
        return None, "empty command"
    exe = argv[0]
    if os.path.basename(exe) != exe:
        return argv, None
    path = env.get("PATH", "")
    if exe in ("python", "python3"):
        found = shutil.which(exe, path=path)
        if not found and exe == "python":
            found = shutil.which("python3", path=path)
        if not found:
            return None, f"{exe} not found (looked in repo .venv/venv and PATH)"
        out = [found, *argv[1:]]
        if len(argv) >= 3 and argv[1] == "-m" and argv[2] == "pytest" and not _has_pytest(found, env):
            for python in _python_candidates(cwd, path):
                if _has_pytest(python, env):
                    return [python, "-m", "pytest", *argv[3:]], None
            return None, _pytest_missing_error(cwd)
        return out, None
    if exe == "pytest":
        found = shutil.which("pytest", path=path)
        if found:
            return [found, *argv[1:]], None
        for python in _python_candidates(cwd, path):
            if _has_pytest(python, env):
                return [python, "-m", "pytest", *argv[1:]], None
        return None, _pytest_missing_error(cwd)
    return argv, None


def run(argv: list[str], cwd: Path, timeout: int = TIMEOUT_S, max_bytes: int = MAX_OUTPUT_BYTES) -> RunResult:
    env = command_env(cwd)
    argv, resolve_error = resolve(argv, cwd, env)
    if resolve_error:
        return RunResult(None, "", error=resolve_error)
    assert argv is not None
    try:
        proc = subprocess.run(
            argv, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            timeout=timeout, env=env, shell=False,
        )
        raw, code, timed_out = proc.stdout or b"", proc.returncode, False
    except subprocess.TimeoutExpired as e:
        raw, code, timed_out = e.output or b"", None, True
    except FileNotFoundError:
        return RunResult(None, "", error=f"command not found: {argv[0]}")
    except OSError as e:
        return RunResult(None, "", error=f"could not run {argv[0]}: {e}")
    text = _ANSI.sub("", raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw)
    text, truncated = _tail(text, max_bytes)
    return RunResult(code, text, timed_out=timed_out, truncated=truncated)
