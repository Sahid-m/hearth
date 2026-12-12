"""Allowlisted test/lint/build commands for hearth_run_and_summarize. Run locally, shell=False."""
from __future__ import annotations

import os
import re
import shlex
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


def run(argv: list[str], cwd: Path, timeout: int = TIMEOUT_S, max_bytes: int = MAX_OUTPUT_BYTES) -> RunResult:
    env = dict(os.environ, CI="1", NO_COLOR="1", FORCE_COLOR="0", TERM="dumb", PY_COLORS="0")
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
