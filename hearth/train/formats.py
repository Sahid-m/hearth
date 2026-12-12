"""Deterministic format checks per kind. Used to clean teacher labels and as half of the exam's pass rule."""
from __future__ import annotations

import re

from hearth.common.schema import Kind

CONVENTIONAL_TYPES = ("feat", "fix", "docs", "style", "refactor", "perf", "test", "build", "ci", "chore", "revert")
SUBJECT_RE = re.compile(r"^(?:%s)(?:\([^()\s][^()]*\))?!?: \S" % "|".join(CONVENTIONAL_TYPES))
PREAMBLE_RE = re.compile(
    r"^\s*(here(?:'s| is| are)|sure\b|certainly\b|okay\b|ok,|commit message\s*:|the commit message|i would|i'd|"
    r"below is|this commit message)",
    re.IGNORECASE,
)
MAX_SUBJECT = 72


def clean_output(text: str) -> str:
    """Strip whitespace and a single wrapping code fence; never rewrites content otherwise."""
    t = (text or "").strip()
    m = re.match(r"^```[a-zA-Z]*\n(.*?)\n```$", t, re.DOTALL)
    if m:
        t = m.group(1).strip()
    return t


def check_commit_msg(text: str) -> tuple[bool, list[str]]:
    problems: list[str] = []
    t = (text or "").strip()
    if not t:
        return False, ["empty"]
    if "```" in t:
        problems.append("code fence")
    lines = t.split("\n")
    subject = lines[0].rstrip()
    if PREAMBLE_RE.match(subject):
        problems.append("preamble")
    if len(subject) > MAX_SUBJECT:
        problems.append(f"subject {len(subject)} > {MAX_SUBJECT} chars")
    if not SUBJECT_RE.match(subject):
        problems.append("subject is not a Conventional Commits 'type(scope): summary'")
    if subject.endswith("."):
        problems.append("subject ends with a period")
    if len(lines) > 1:
        if lines[1].strip():
            problems.append("no blank line after subject")
        body = [ln for ln in lines[2:] if ln.strip()]
        if not body:
            problems.append("blank line but no body")
        if len(body) > 8:
            problems.append(f"body too long ({len(body)} lines)")
    return not problems, problems


def check_summarize(text: str) -> tuple[bool, list[str]]:
    problems: list[str] = []
    t = (text or "").strip()
    if not t:
        return False, ["empty"]
    if PREAMBLE_RE.match(t.split("\n")[0]):
        problems.append("preamble")
    if len(t) > 4000:
        problems.append("too long")
    return not problems, problems


def check_format(kind: Kind | str, text: str) -> tuple[bool, list[str]]:
    kind = Kind(kind)
    if kind == Kind.commit_msg:
        return check_commit_msg(text)
    if kind == Kind.summarize:
        return check_summarize(text)
    t = (text or "").strip()
    return (bool(t), [] if t else ["empty"])
