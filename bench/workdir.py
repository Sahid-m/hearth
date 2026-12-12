"""Pinned target repo: clone once into bench/workdir/<repo>, then hand every run a fresh, clean copy."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from . import tasks

WORKDIR = Path(__file__).parent / "workdir"
RUNS = WORKDIR / "runs"


def _git(args: list[str], cwd: Path | None = None) -> str:
    p = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {p.stderr.strip()}")
    return p.stdout.strip()


def base_path(root: Path = WORKDIR) -> Path:
    return root / tasks.REPO_NAME


def ensure_base(root: Path = WORKDIR, url: str = tasks.REPO_URL, ref: str = tasks.REPO_REF) -> Path:
    """Clone the target repo once (network), and make sure the pinned ref is present."""
    base = base_path(root)
    if not (base / ".git").exists():
        root.mkdir(parents=True, exist_ok=True)
        _git(["clone", "--quiet", url, str(base)])
    try:
        _git(["rev-parse", "--verify", f"{ref}^{{commit}}"], cwd=base)
    except RuntimeError:
        _git(["fetch", "--quiet", "--tags", "origin"], cwd=base)
    return base


def reset(path: Path, ref: str = tasks.REPO_REF) -> None:
    """Back to the pinned ref, no staged/unstaged changes, no untracked or ignored files."""
    _git(["checkout", "--quiet", "--detach", "--force", ref], cwd=path)
    _git(["reset", "--quiet", "--hard", ref], cwd=path)
    _git(["clean", "-fdxq"], cwd=path)


def fresh_copy(name: str, base: Path | None = None, runs: Path = RUNS, ref: str = tasks.REPO_REF) -> Path:
    """A private clone of the base repo at the pinned ref, at runs/<name>. Replaces any previous copy."""
    base = base or base_path()
    dest = runs / name
    if dest.exists():
        shutil.rmtree(dest)
    runs.mkdir(parents=True, exist_ok=True)
    _git(["clone", "--quiet", "--local", "--no-checkout", str(base), str(dest)])
    reset(dest, ref)
    # Agents sometimes commit; give them an identity that is obviously the bench.
    _git(["config", "user.name", "hearth-bench"], cwd=dest)
    _git(["config", "user.email", "bench@hearth.invalid"], cwd=dest)
    return dest


def exclude(path: Path, *patterns: str) -> None:
    """Hide bench-only files (e.g. an AGENTS.md policy block) from git status / git add -A."""
    info = path / ".git" / "info"
    info.mkdir(parents=True, exist_ok=True)
    with open(info / "exclude", "a") as f:
        for p in patterns:
            f.write(p + "\n")


def remove(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)
