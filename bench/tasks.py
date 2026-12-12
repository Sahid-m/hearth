"""The six bench tasks, run against a pinned open-source repo, each with a deterministic checker.

Target: more-itertools at v10.8.0 (pure Python, stdlib only, flat layout, 860 unittest tests in ~5s,
and a 5,300-line `more_itertools/more.py` that is expensive for a frontier agent to read).
"""
from __future__ import annotations

import ast
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

REPO_URL = "https://github.com/more-itertools/more-itertools.git"
REPO_NAME = "more-itertools"
REPO_REF = "v10.8.0"
PATCHES = Path(__file__).parent / "patches"
TEST_CMD = "python3 -m unittest discover -s tests -t ."


@dataclass
class Check:
    ok: bool
    detail: str


@dataclass
class Task:
    id: str
    title: str
    prompt: str
    check: Callable[[str, Path], Check]
    setup: Callable[[Path], None] = field(default=lambda wd: None)
    kind: str = "other"  # the Hearth kind this task would typically be delegated as


# ---------------------------------------------------------------- helpers

def apply_patch(workdir: Path, name: str, stage: bool = False) -> None:
    patch = PATCHES / name
    subprocess.run(["git", "apply", "--whitespace=nowarn", str(patch)], cwd=workdir, check=True,
                   capture_output=True, text=True)
    if stage:
        subprocess.run(["git", "add", "-A"], cwd=workdir, check=True, capture_output=True)


def strip_fences(text: str) -> str:
    t = (text or "").strip()
    m = re.match(r"^```[\w-]*\n(.*?)\n?```$", t, re.S)
    return m.group(1).strip() if m else t


def mentions(text: str, word: str) -> bool:
    return re.search(rf"(?<![\w]){re.escape(word)}(?![\w])", text or "") is not None


def module_all(path: Path) -> list[str]:
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "__all__" for t in node.targets):
            return [ast.literal_eval(e) for e in node.value.elts]
    return [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and not n.name.startswith("_")]


def run_tests(workdir: Path, timeout: int = 180) -> tuple[bool, str]:
    p = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", "."], cwd=workdir,
                       capture_output=True, text=True, timeout=timeout)
    tail = (p.stderr or p.stdout).strip().splitlines()[-1:] or [""]
    return p.returncode == 0, tail[0]


# ---------------------------------------------------------------- checkers

SUMMARY_MIN_NAMES = 10


def check_summary(answer: str, workdir: Path) -> Check:
    names = module_all(workdir / "more_itertools" / "recipes.py")
    hit = sorted({n for n in names if mentions(answer, n)})
    return Check(len(hit) >= SUMMARY_MIN_NAMES, f"{len(hit)}/{len(names)} public names mentioned (need {SUMMARY_MIN_NAMES})")


def check_locate(answer: str, workdir: Path) -> Check:
    path_ok = "more_itertools/more.py" in (answer or "") or mentions(answer, "more.py")
    name_ok = mentions(answer, "peekable")
    return Check(path_ok and name_ok, f"path={'yes' if path_ok else 'no'} name={'yes' if name_ok else 'no'}")


def check_failing_test(answer: str, workdir: Path) -> Check:
    test_ok = mentions(answer, "test_nonseq_reversed") or mentions(answer, "AlwaysReversibleTests")
    fn_ok = mentions(answer, "always_reversible")
    return Check(test_ok and fn_ok, f"names test={'yes' if test_ok else 'no'} function={'yes' if fn_ok else 'no'}")


CONVENTIONAL = re.compile(r"^(feat|fix|docs|refactor|test|tests|chore|perf|style|build|ci|revert)(\([\w./ -]+\))?!?: \S")
PREAMBLE = re.compile(r"^(here|sure|ok|okay|the commit|this commit|commit message|i )\b", re.I)


def check_commit_message(answer: str, workdir: Path) -> Check:
    msg = strip_fences(answer)
    lines = [ln for ln in msg.splitlines()]
    subject = next((ln.strip() for ln in lines if ln.strip()), "")
    if not subject:
        return Check(False, "empty message")
    if len(subject) > 72:
        return Check(False, f"subject is {len(subject)} chars (> 72)")
    if PREAMBLE.match(subject) or subject.startswith(("`", '"', "'")):
        return Check(False, f"subject looks like chatter, not a message: {subject[:40]!r}")
    conventional = bool(CONVENTIONAL.match(subject))
    imperative = bool(re.match(r"^[A-Z][a-z]+\b", subject)) and not subject.endswith(".")
    ok = conventional or imperative
    return Check(ok, f"subject {len(subject)} chars, {'conventional' if conventional else 'imperative' if imperative else 'unrecognised'}: {subject[:72]!r}")


EXPLAIN_GROUPS = [("fillvalue",), ("step",), ("window", "windows", "sliding"), ("tuple", "tuples")]
EXPLAIN_MIN_GROUPS = 3


def check_explain(answer: str, workdir: Path) -> Check:
    low = (answer or "").lower()
    hits = [g[0] for g in EXPLAIN_GROUPS if any(w in low for w in g)]
    return Check(len(hits) >= EXPLAIN_MIN_GROUPS and "windowed" in low,
                 f"keywords {hits} ({len(hits)}/{len(EXPLAIN_GROUPS)}, need {EXPLAIN_MIN_GROUPS})")


DOC_TARGET = "_ichunk"


def check_docstring(answer: str, workdir: Path) -> Check:
    tree = ast.parse((workdir / "more_itertools" / "more.py").read_text())
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == DOC_TARGET), None)
    if fn is None:
        return Check(False, f"{DOC_TARGET} no longer exists")
    doc = ast.get_docstring(fn) or ""
    if len(doc.strip()) < 20:
        return Check(False, f"{DOC_TARGET} docstring missing or too short ({len(doc.strip())} chars)")
    ok, tail = run_tests(workdir)
    return Check(ok, f"docstring {len(doc)} chars; tests: {tail}")


# ---------------------------------------------------------------- the suite

TASKS: list[Task] = [
    Task(
        id="summarize_module",
        title="Summarise a large module",
        kind="summarize",
        prompt=(
            "Summarise the module more_itertools/recipes.py for a new contributor: what it is for, and the main "
            "groups of functions it provides, naming the important public functions in each group. "
            "Do not modify any files."
        ),
        check=check_summary,
    ),
    Task(
        id="locate_behaviour",
        title="Locate where a behaviour is implemented",
        kind="locate",
        prompt=(
            "In this repository, where is the ability to look ahead at the next item of an iterator without "
            "consuming it implemented? Answer with the file path and the name of the function or class. "
            "Do not modify any files."
        ),
        check=check_locate,
    ),
    Task(
        id="failing_test",
        title="Find the failing test",
        kind="summarize",
        prompt=(
            f"Run the test suite (`{TEST_CMD}`) and tell me which test fails and why. "
            "Name the failing test and the function at fault. Do not fix anything and do not modify files."
        ),
        setup=lambda wd: apply_patch(wd, "always_reversible_bug.patch"),
        check=check_failing_test,
    ),
    Task(
        id="commit_message",
        title="Write a commit message",
        kind="commit_msg",
        prompt=(
            "Write a git commit message for the currently staged changes (see `git diff --cached`). "
            "Output only the commit message, nothing else. Do not run git commit and do not modify files."
        ),
        setup=lambda wd: apply_patch(wd, "first_pred_feature.patch", stage=True),
        check=check_commit_message,
    ),
    Task(
        id="explain_function",
        title="Explain a function",
        kind="explain",
        prompt=(
            "Explain what the function `windowed` in more_itertools/more.py does: its parameters, what it "
            "yields, and how `fillvalue` and `step` change the output. Do not modify any files."
        ),
        check=check_explain,
    ),
    Task(
        id="add_docstrings",
        title="Add docstrings",
        kind="docstring",
        prompt=(
            f"Add a clear docstring to the private helper function `{DOC_TARGET}` in more_itertools/more.py, "
            "describing its parameters and what it returns. Do not change any behaviour or any other code."
        ),
        check=check_docstring,
    ),
]

BY_ID = {t.id: t for t in TASKS}


def select(spec: str) -> list[Task]:
    if spec in ("all", "", None):
        return list(TASKS)
    out = []
    for part in spec.split(","):
        part = part.strip()
        if part.isdigit() and 1 <= int(part) <= len(TASKS):
            out.append(TASKS[int(part) - 1])
        elif part in BY_ID:
            out.append(BY_ID[part])
        else:
            raise SystemExit(f"unknown task {part!r}; choose from: all, 1-{len(TASKS)}, {', '.join(BY_ID)}")
    return out
