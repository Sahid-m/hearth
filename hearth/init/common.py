"""Shared helpers for `hearth init`: idempotent file edits with backups and marker blocks."""
from __future__ import annotations

import difflib
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

from hearth.common import instructions

BACKUP_SUFFIX = ".bak-hearth"


@dataclass
class Report:
    dry_run: bool = False
    lines: list[str] = field(default_factory=list)

    def add(self, msg: str) -> None:
        self.lines.append(msg)

    def __str__(self) -> str:
        return "\n".join(self.lines)


def mcp_command() -> str:
    """Absolute path of the hearth-mcp entry point next to this interpreter (no symlink resolution: keep the venv)."""
    return str(Path(sys.executable).parent / "hearth-mcp")


def write_if_changed(path: Path, new: str | None, report: Report) -> bool:
    """Write (or delete, if new is None) path when its content differs. Backs up an existing file first."""
    old = path.read_text() if path.exists() else None
    if old == new:
        report.add(f"unchanged  {path}")
        return False
    verb = "delete" if new is None else ("update" if old is not None else "create")
    if report.dry_run:
        report.add(f"would {verb}  {path}")
        diff = difflib.unified_diff(
            (old or "").splitlines(keepends=True), (new or "").splitlines(keepends=True),
            fromfile=str(path), tofile=str(path),
        )
        report.add("".join(diff).rstrip())
        return True
    if old is not None:
        shutil.copy2(path, path.with_name(path.name + BACKUP_SUFFIX))
    if new is None:
        path.unlink()
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(new)
    report.add(f"{verb}d  {path}" if verb != "create" else f"created  {path}")
    return True


def replace_block(text: str, block: str, begin: str, end: str) -> str:
    """Insert block (which includes its markers) or replace the existing begin..end span."""
    pattern = re.compile(re.escape(begin) + r".*?" + re.escape(end) + r"\n?", re.S)
    if pattern.search(text):
        return pattern.sub(lambda _: block, text, count=1)
    if not text:
        return block
    sep = "" if text.endswith("\n\n") else ("\n" if text.endswith("\n") else "\n\n")
    return text + sep + block


def remove_block(text: str, begin: str, end: str) -> str:
    if begin not in text:
        return text
    pattern = re.compile(r"\n?" + re.escape(begin) + r".*?" + re.escape(end) + r"\n?", re.S)
    out = pattern.sub("\n", text, count=1)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip("\n") + "\n" if out.strip() else ""


def install_instructions(path: Path, report: Report) -> None:
    old = path.read_text() if path.exists() else ""
    write_if_changed(path, replace_block(old, instructions.block(), instructions.BEGIN, instructions.END), report)


def uninstall_instructions(path: Path, report: Report) -> None:
    if not path.exists():
        report.add(f"absent     {path}")
        return
    new = remove_block(path.read_text(), instructions.BEGIN, instructions.END)
    write_if_changed(path, new if new.strip() else None, report)
