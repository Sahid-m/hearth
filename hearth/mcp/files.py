"""Local file gathering for the shim: resolve paths inside the repo, skip binaries, cap size, pack with line numbers.

Everything here runs on the dev machine. The packed text is sent to the Hearth API, never to the frontier model.
"""
from __future__ import annotations

import glob as _glob
import hashlib
import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from hearth.common import config

# Directories never worth sending to a helper when expanding a directory or glob.
SKIP_DIRS = {
    ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv", ".tox", ".mypy_cache",
    ".pytest_cache", ".ruff_cache", ".next", ".nuxt", "dist", "build", "target", ".idea", ".vscode",
    ".gradle", ".terraform", "coverage", ".cache", "vendor",
}
GLOB_CHARS = set("*?[")
SNIFF_BYTES = 8192


def repo_root(cwd: str | os.PathLike | None = None) -> Path:
    """The git toplevel of cwd, else cwd. HEARTH_REPO_ROOT overrides (tests, unusual layouts)."""
    override = os.environ.get("HEARTH_REPO_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    base = Path(cwd or os.getcwd()).resolve()
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"], cwd=base, capture_output=True, text=True,
            timeout=5, stdin=subprocess.DEVNULL,
        )
        if out.returncode == 0 and out.stdout.strip():
            return Path(out.stdout.strip()).resolve()
    except (OSError, subprocess.SubprocessError):
        pass
    return base


def repo_hash(root: Path) -> str:
    tag = os.environ.get("HEARTH_RUN_TAG")
    if tag:
        return tag
    return hashlib.sha256(str(root).encode()).hexdigest()[:12]


@dataclass
class Gathered:
    files: list[tuple[str, str]] = field(default_factory=list)  # (relative path, text), in order
    notes: list[str] = field(default_factory=list)              # human notes for the caller
    rejected: list[str] = field(default_factory=list)           # paths refused (outside root / missing)

    @property
    def total_bytes(self) -> int:
        return sum(len(t.encode("utf-8", "replace")) for _, t in self.files)


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _temp_roots() -> list[Path]:
    roots = []
    for item in (tempfile.gettempdir(), "/tmp", "/private/tmp"):
        try:
            roots.append(Path(item).resolve())
        except OSError:
            pass
    return list(dict.fromkeys(roots))


def _inside_any(path: Path, roots: list[Path]) -> bool:
    return any(_inside(path, root) for root in roots)


def _display_path(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _rel_parts(path: Path, root: Path) -> Path:
    try:
        return path.relative_to(root)
    except ValueError:
        return path


def _skipped_dir(rel: Path) -> bool:
    return any(part in SKIP_DIRS for part in rel.parts[:-1])


def _git_files(directory: Path, root: Path) -> list[Path] | None:
    """Tracked + untracked-not-ignored files under directory, or None if git is unavailable."""
    try:
        out = subprocess.run(
            ["git", "ls-files", "-co", "--exclude-standard", "-z", "--", str(directory)],
            cwd=root, capture_output=True, timeout=10, stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return [root / p for p in out.stdout.decode("utf-8", "replace").split("\0") if p]


def _walk(directory: Path) -> list[Path]:
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(directory):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        found.extend(Path(dirpath) / f for f in sorted(filenames))
    return found


def _expand(entry: str, root: Path, rejected: list[str]) -> list[Path]:
    raw = Path(entry).expanduser()
    base = raw if raw.is_absolute() else root / raw
    temp_roots = _temp_roots()
    temp_input = raw.is_absolute() and not (GLOB_CHARS & set(entry)) and _inside_any(raw.resolve(), temp_roots)

    def allowed(path: Path) -> bool:
        return _inside(path, root) or (temp_input and _inside_any(path, temp_roots))

    if GLOB_CHARS & set(entry):
        matches = sorted(Path(p) for p in _glob.glob(str(base), recursive=True))
        out = []
        for m in matches:
            r = m.resolve()
            if not _inside(r, root):
                continue
            if r.is_file() and not _skipped_dir(_rel_parts(r, root)):
                out.append(r)
        if not out:
            rejected.append(f"{entry} (glob matched no files)")
        return out
    resolved = base.resolve()
    if not allowed(resolved):
        rejected.append(f"{entry} (outside the repo root {root})")
        return []
    if resolved.is_dir():
        files = _git_files(resolved, root) if _inside(resolved, root) else None
        if not files:  # not a git repo, outside the repo, or the directory is entirely gitignored (e.g. logs/)
            files = _walk(resolved)
        files = [f.resolve() for f in files]
        return [f for f in files if f.is_file() and allowed(f) and not _skipped_dir(_rel_parts(f, root))]
    if resolved.is_file():
        return [resolved]
    rejected.append(f"{entry} (not found)")
    return []


def read_text(path: Path) -> str | None:
    """File text, or None if it looks binary."""
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if b"\0" in data[:SNIFF_BYTES]:
        return None
    return data.decode("utf-8", "replace")


def gather(paths: list[str], root: Path, max_bytes: int | None = None, used_bytes: int = 0) -> Gathered:
    """Read paths (files, directories, globs) under root, honouring the total byte ceiling."""
    cap = config.MAX_DELEGATE_TOTAL_BYTES if max_bytes is None else max_bytes
    budget = cap - used_bytes
    g = Gathered()
    seen: set[Path] = set()
    ordered: list[Path] = []
    for entry in paths:
        for p in _expand(entry, root, g.rejected):
            if p not in seen:
                seen.add(p)
                ordered.append(p)
    binaries: list[str] = []
    over_cap: list[str] = []
    for p in ordered:
        rel = _display_path(p, root)
        text = read_text(p)
        if text is None:
            binaries.append(rel)
            continue
        size = len(text.encode("utf-8", "replace"))
        if size > budget:
            over_cap.append(rel)
            continue
        g.files.append((rel, text))
        budget -= size
    if binaries:
        g.notes.append(f"skipped {len(binaries)} binary file(s): {_short_list(binaries)}")
    if over_cap:
        g.notes.append(f"skipped {len(over_cap)} file(s) beyond the {_kb(cap)} total input cap: {_short_list(over_cap)}")
    if g.rejected:
        g.notes.append(f"rejected: {'; '.join(g.rejected)}")
    return g


def _kb(n: int) -> str:
    return f"{n // 1000} KB"


def _short_list(items: list[str], limit: int = 8) -> str:
    head = ", ".join(items[:limit])
    return head + (f", +{len(items) - limit} more" if len(items) > limit else "")


# ---------- packing ----------

def number_lines(text: str, start: int = 1, width: int | None = None) -> str:
    lines = text.splitlines()
    w = width or max(4, len(str(start + len(lines) - 1)))
    return "\n".join(f"{str(i).rjust(w)}| {line}" for i, line in enumerate(lines, start))


def file_segment(rel: str, text: str) -> str:
    n = len(text.splitlines())
    return f"=== {rel} ({n} lines) ===\n{number_lines(text)}\n"


def text_segment(text: str) -> str:
    return f"=== text ({len(text.splitlines())} lines) ===\n{text.rstrip()}\n"


def pack(files: list[tuple[str, str]], text: str | None = None) -> str:
    """Content sent to the helper. Text alone goes raw (diffs/logs stay in their native shape)."""
    if text and not files:
        return text
    parts = [text_segment(text)] if text else []
    parts += [file_segment(rel, t) for rel, t in files]
    return "\n".join(parts)


def segments(files: list[tuple[str, str]], text: str | None, limit: int) -> list[str]:
    """Map-reduce units: one per file (or text), big ones split by lines, each at most ~limit chars."""
    out: list[str] = []
    units: list[tuple[str | None, str]] = ([(None, text)] if text else []) + list(files)
    for rel, body in units:
        lines = body.splitlines()
        width = max(4, len(str(len(lines))))
        whole = text_segment(body) if rel is None else file_segment(rel, body)
        if len(whole) <= limit:
            out.append(whole)
            continue
        name = "text" if rel is None else rel
        n = len(lines)
        budget = max(200, limit - len(f"=== {name} (lines {n}-{n} of {n}) ===\n") - 1)
        start = 0
        while start < len(lines):
            acc, end = 0, start
            while end < len(lines) and (acc + len(lines[end]) + width + 3 <= budget or end == start):
                acc += len(lines[end]) + width + 3
                end += 1
            chunk = lines[start:end]
            header = f"=== {name} (lines {start + 1}-{end} of {len(lines)}) ===\n"
            body_txt = "\n".join(chunk) if rel is None else number_lines("\n".join(chunk), start + 1, width)
            out.append(header + body_txt[:budget] + "\n")
            start = end
    return out


def chunk(segs: list[str], limit: int) -> list[str]:
    """Greedy-pack segments into chunks of at most ~limit chars, keeping file boundaries."""
    chunks: list[str] = []
    cur: list[str] = []
    size = 0
    for s in segs:
        if cur and size + len(s) + 1 > limit:
            chunks.append("\n".join(cur))
            cur, size = [], 0
        cur.append(s)
        size += len(s) + 1
    if cur:
        chunks.append("\n".join(cur))
    return chunks
