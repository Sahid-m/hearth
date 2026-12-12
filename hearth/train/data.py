"""Build chat-format SFT datasets per kind.

    python -m hearth.train.data commit_msg --n 600
    python -m hearth.train.data summarize --n 400

Writes {DATA_DIR}/datasets/<kind>/{train,test}.jsonl + stats.json. Each record:
    {"messages": [system, user, assistant], "meta": {"repo", "sha", "source", "group", "human"?}}
The system+user messages come from hearth.common.prompts.messages_for, so training sees the exact serving prompt.
The assistant message is written by the OpenAI teacher (house style = prompts.SYSTEM[kind]).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from hearth.common import config
from hearth.common.prompts import messages_for
from hearth.common.schema import Kind
from hearth.train.formats import check_format, clean_output
from hearth.train.llm import LLM, pmap

SEED = 1337
TEST_FRACTION = 0.2

# (github slug, language). Popular, well-maintained, decent commit hygiene; Python + TS + Go.
REPOS: list[tuple[str, str]] = [
    ("pallets/flask", "python"),
    ("encode/httpx", "python"),
    ("fastapi/fastapi", "python"),
    ("psf/requests", "python"),
    ("vitejs/vite", "typescript"),
    ("spf13/cobra", "go"),
]
SUMMARIZE_REPOS = ["pallets/flask", "encode/httpx", "fastapi/fastapi", "psf/requests"]
CLONE_DEPTH = 1500

MIN_DIFF_CHARS = 300
MAX_DIFF_CHARS = 8000
MAX_FILES = 6

COMMIT_INSTRUCTION = "Write a commit message for this diff."
# A few paraphrases (~30% of rows) so the specialist doesn't overfit one exact instruction string.
COMMIT_INSTRUCTION_VARIANTS = [
    "Write a commit message for these staged changes.",
    "Write a conventional commit message for this change.",
    "Generate the git commit message for this diff.",
]
SUMMARIZE_INSTRUCTIONS = [
    "Summarize this test run: list each failing test with file:line and the root cause.",
    "Summarize the failures in this pytest output.",
    "What failed in this test run and why? Be concise.",
    "Summarize this log.",
]

_SKIP_PATH_RES = [re.compile(p) for p in (
    r"(^|/)(package-lock\.json|pnpm-lock\.yaml|yarn\.lock|poetry\.lock|uv\.lock|Pipfile\.lock|go\.sum|Cargo\.lock|"
    r"composer\.lock|Gemfile\.lock|bun\.lockb?)$",
    r"(^|/)(vendor|vendored|_vendor|third_party|node_modules|dist|build|generated|__generated__|__snapshots__)/",
    r"\.(min\.js|min\.css|map|snap|pb\.go|lock|svg|png|jpe?g|gif|ico|woff2?|ttf|pdf|zip|gz)$",
    r"_pb2(_grpc)?\.py$",
    r"^docs/(?!en/)[a-z]{2}(-[a-z]+)?/",  # fastapi-style docs translations dominate history otherwise
)]
_BOT_RE = re.compile(r"\[bot\]|dependabot|renovate|github-actions|pre-commit-ci|allcontributors|bot@", re.I)


def skip_path(path: str) -> bool:
    return any(r.search(path) for r in _SKIP_PATH_RES)


# ------------------------------------------------------------------------------------------------- git helpers

def git(repo: Path, *args: str, input_text: str | None = None, check: bool = True, timeout: int = 600) -> str:
    r = subprocess.run(["git", "-C", str(repo), *args], input=input_text, capture_output=True, text=True,
                       timeout=timeout, errors="replace")
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args[:3])} failed: {r.stderr.strip()[:400]}")
    return r.stdout


# Blobless clones need git >= ~2.36 to batch lazy fetches; brunel has 2.25, so default to full shallow clones.
BLOBLESS = os.environ.get("HEARTH_CLONE_BLOBLESS", "0") == "1"


def clone_repo(slug: str, repos_dir: Path, depth: int = CLONE_DEPTH) -> Path:
    dest = repos_dir / slug.replace("/", "__")
    if (dest / "HEAD").exists() or (dest / ".git").exists():
        return dest
    repos_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/{slug}.git"
    print(f"[data] cloning {slug} ({'blobless, ' if BLOBLESS else ''}depth {depth})", file=sys.stderr, flush=True)
    subprocess.run(["git", "clone", *(["--filter=blob:none"] if BLOBLESS else []), f"--depth={depth}", "--single-branch", "--no-tags",
                    "--bare", url, str(dest)], check=True, capture_output=True, text=True, timeout=1200)
    return dest


def prefetch_blobs(repo: Path, oids: list[str]) -> None:
    """Batch-fetch blobs a blobless clone is missing, instead of one lazy round-trip per object."""
    oids = sorted(set(o for o in oids if o and set(o) != {"0"}))
    if not oids or not BLOBLESS:
        return
    # Don't probe with `cat-file --batch-check`: in a partial clone that lazily fetches each missing object.
    # Re-requesting blobs we already have is cheap; the server just sends them again.
    need = oids
    for i in range(0, len(need), 250):
        chunk = need[i:i + 250]
        git(repo, "-c", "fetch.negotiationAlgorithm=noop", "fetch", "-q", "origin", "--no-tags",
            "--no-write-fetch-head", "--recurse-submodules=no", "--filter=blob:none", *chunk,
            check=False, timeout=900)


@dataclass
class Commit:
    sha: str
    parents: list[str]
    author: str
    email: str
    subject: str = ""
    message: str = ""
    files: list[str] = field(default_factory=list)
    blobs: list[str] = field(default_factory=list)


def list_commits(repo: Path) -> list[Commit]:
    """Non-merge commits with file lists from `git log --raw` (tree-only, so no blobs are fetched)."""
    commits: dict[str, Commit] = {}
    order: list[str] = []
    out = git(repo, "log", "--no-merges", "--format=%x1e%H%x1f%P%x1f%an%x1f%ae%x1f%B")
    for chunk in out.split("\x1e"):
        if not chunk.strip():
            continue
        parts = chunk.split("\x1f", 4)
        if len(parts) < 5:
            continue
        sha, parents, an, ae, body = parts
        body = body.strip()
        c = Commit(sha=sha.strip(), parents=parents.split(), author=an, email=ae,
                   subject=body.split("\n", 1)[0], message=body)
        commits[c.sha] = c
        order.append(c.sha)
    raw = git(repo, "log", "--no-merges", "--raw", "--no-abbrev", "--no-renames", "--format=@@%H")
    cur: Commit | None = None
    for line in raw.splitlines():
        if line.startswith("@@"):
            cur = commits.get(line[2:].strip())
        elif line.startswith(":") and cur is not None:
            meta, _, paths = line.partition("\t")
            f = meta.split()
            if len(f) >= 4:
                cur.blobs += [f[2], f[3]]
            cur.files += paths.split("\t")
    return [commits[s] for s in order]


def eligible(c: Commit) -> bool:
    if len(c.parents) != 1:  # merges, roots and the shallow boundary
        return False
    if not c.files or len(c.files) > MAX_FILES:
        return False
    if any(skip_path(p) for p in c.files):
        return False
    if _BOT_RE.search(c.author) or _BOT_RE.search(c.email):
        return False
    s = c.subject.lower()
    if s.startswith(("merge ", "revert \"", "bump version", "release ")) or not c.subject.strip():
        return False
    return True


def commit_diff(repo: Path, sha: str) -> str:
    return git(repo, "show", "--format=", "--stat", "-p", "--no-color", sha, check=False)


def diff_ok(diff: str) -> bool:
    if not (MIN_DIFF_CHARS <= len(diff) <= MAX_DIFF_CHARS):
        return False
    if "Binary files" in diff or "GIT binary patch" in diff:
        return False
    return True


def select_commits(repo: Path, slug: str, quota: int, seed: int = SEED) -> list[dict]:
    """Pick up to `quota` eligible commits (deterministic for a given repo state and seed)."""
    # Prefer recent history (modern code, better messages): sample from the newest eligible commits.
    cands = [c for c in list_commits(repo) if eligible(c)][:max(600, quota * 6)]
    rng = random.Random(f"{seed}:{slug}")
    rng.shuffle(cands)
    picked: list[dict] = []
    batch = max(quota * 2, 40)
    i = 0
    while len(picked) < quota and i < len(cands):
        window = cands[i:i + batch]
        i += batch
        prefetch_blobs(repo, [b for c in window for b in c.blobs])
        for c in window:
            d = commit_diff(repo, c.sha)
            if diff_ok(d):
                picked.append({"repo": slug, "sha": c.sha, "diff": d, "human": c.message, "files": c.files})
                if len(picked) >= quota:
                    break
    return picked


# ------------------------------------------------------------------------------------------------ logbook source

def logbook_rows(kind: Kind, db_path: Path | None = None, limit: int = 2000) -> list[dict]:
    p = Path(db_path or config.DB_PATH)
    if not p.exists():
        return []
    import sqlite3

    try:
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=10)
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT id, instruction, content, answer FROM tasks WHERE kind=? AND (feedback_ok IS NULL OR "
            "feedback_ok != 0) AND content IS NOT NULL AND length(content) > 50 AND length(content) <= ? "
            "AND (error IS NULL OR error = '') ORDER BY ts DESC LIMIT ?",
            (str(kind), 12000 if kind == Kind.commit_msg else 24000, limit),
        ).fetchall()
        conn.close()
    except Exception as e:  # noqa: BLE001 - logbook is optional
        print(f"[data] logbook unavailable: {e}", file=sys.stderr)
        return []
    seen, out = set(), []
    for r in rows:
        h = hashlib.sha256((r["instruction"] + "\0" + r["content"]).encode()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        out.append({"repo": "hearth-logbook", "sha": r["id"], "instruction": r["instruction"],
                    "content": r["content"], "helper_answer": r["answer"], "source": "logbook"})
    return out


# ------------------------------------------------------------------------------------------------------ split

def split_key(meta: dict, seed: int = SEED) -> str:
    group = meta.get("group") or f"{meta['repo']}@{meta['sha']}"
    return hashlib.sha256(f"{seed}:{group}".encode()).hexdigest()


def split_records(records: list[dict], test_fraction: float = TEST_FRACTION,
                  seed: int = SEED) -> tuple[list[dict], list[dict]]:
    """Deterministic group split: every record of a group (repo+commit, or repo+test file) lands on one side."""
    groups: dict[str, list[dict]] = {}
    for r in records:
        groups.setdefault(split_key(r["meta"], seed), []).append(r)
    keys = sorted(groups)
    n_test_groups = max(1, round(len(keys) * test_fraction)) if len(keys) > 1 else 0
    test_keys = set(keys[:n_test_groups])
    train = [r for k in keys if k not in test_keys for r in groups[k]]
    test = [r for k in keys if k in test_keys for r in groups[k]]
    return train, test


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open() as f:
        return [json.loads(ln) for ln in f if ln.strip()]


# ------------------------------------------------------------------------------------------------ labelling

def make_record(kind: Kind, instruction: str, content: str, answer: str, meta: dict) -> dict:
    msgs = messages_for(kind, instruction, content)
    return {"messages": msgs + [{"role": "assistant", "content": answer}], "meta": meta}


def label(kind: Kind, items: list[dict], teacher: LLM, max_tokens: int = 2500) -> tuple[list[dict], dict]:
    """items: {instruction, content, meta}. Returns records whose teacher answer passes the format check."""
    def one(it):
        try:
            ans = clean_output(teacher.chat(messages_for(kind, it["instruction"], it["content"]),
                                            max_tokens=max_tokens))
        except Exception as e:  # noqa: BLE001
            return None, f"teacher error: {type(e).__name__}"
        ok, problems = check_format(kind, ans)
        if not ok:
            return None, "format: " + "; ".join(problems)
        return make_record(kind, it["instruction"], it["content"], ans, it["meta"]), None

    results = pmap(one, items, label=f"teacher:{kind}")
    recs = [r for r, _ in results if r is not None]
    drops: dict[str, int] = {}
    for _, why in results:
        if why:
            key = why.split(":")[0] if why.startswith("teacher") else why[:80]
            drops[key] = drops.get(key, 0) + 1
    return recs, drops


# ------------------------------------------------------------------------------------------------ builders

def commit_items(n: int, repos_dir: Path, repos: list[tuple[str, str]] = REPOS, seed: int = SEED) -> list[dict]:
    # Over-collect ~15% to absorb teacher/format drops.
    want = int(n * 1.15) + 1
    quota = -(-want // len(repos))
    items: list[dict] = []
    rng = random.Random(seed)
    for slug, _lang in repos:
        try:
            repo = clone_repo(slug, repos_dir)
            picked = select_commits(repo, slug, quota, seed)
        except Exception as e:  # noqa: BLE001 - one dead repo shouldn't sink the dataset
            print(f"[data] skip {slug}: {e}", file=sys.stderr)
            continue
        print(f"[data] {slug}: {len(picked)} commits", file=sys.stderr, flush=True)
        for p in picked:
            instr = COMMIT_INSTRUCTION if rng.random() < 0.7 else rng.choice(COMMIT_INSTRUCTION_VARIANTS)
            items.append({"instruction": instr, "content": p["diff"],
                          "meta": {"repo": slug, "sha": p["sha"], "source": "oss", "human": p["human"],
                                   "group": f"{slug}@{p['sha']}"}})
    return items


def _test_names(src: str) -> list[str]:
    return re.findall(r"^\s*(?:async\s+)?def (test_\w+)\s*\(", src, re.M)


def summarize_items(n: int, repos_dir: Path, teacher: LLM, seed: int = SEED) -> list[dict]:
    """Synthetic failing pytest logs, generated by the teacher from real test files (nothing is executed)."""
    rng = random.Random(seed)
    files: list[tuple[str, str, str]] = []  # (slug, path, src)
    for slug in SUMMARIZE_REPOS:
        try:
            repo = clone_repo(slug, repos_dir)
            tree = git(repo, "ls-tree", "-r", "HEAD")
        except Exception as e:  # noqa: BLE001
            print(f"[data] skip {slug}: {e}", file=sys.stderr)
            continue
        entries = []
        for ln in tree.splitlines():
            meta, _, path = ln.partition("\t")
            if re.search(r"(^|/)tests?/(.*/)?test_[^/]+\.py$", path) and "docs_src" not in path:
                entries.append((meta.split()[2], path))
        rng.shuffle(entries)
        entries = entries[:60]
        prefetch_blobs(repo, [o for o, _ in entries])
        for oid, path in entries:
            src = git(repo, "cat-file", "-p", oid, check=False)
            if len(_test_names(src)) >= 3:
                files.append((slug, path, src))
    if not files:
        return []
    rng.shuffle(files)  # interleave repos so a small n still covers all of them
    want = int(n * 1.1) + 1
    specs = []
    for i in range(want):
        slug, path, src = files[i % len(files)]
        names = _test_names(src)
        k = rng.choice([1, 1, 2, 2, 3])
        failing = rng.sample(names, min(k, len(names)))
        # Keep the prompt small: imports + a window around the first failing test.
        if len(src) > 7000:
            pos = max(0, src.find(f"def {failing[0]}") - 1500)
            src_view = src[:1500] + "\n# ...\n" + src[pos:pos + 5000]
        else:
            src_view = src
        specs.append((slug, path, src_view, failing, len(names), i))

    def gen_log(spec):
        slug, path, src_view, failing, n_tests, i = spec
        prompt = (
            f"Here is a real test file `{path}` from the {slug} repository.\n\n```python\n{src_view}\n```\n\n"
            f"Write the exact terminal output of `pytest -q {path}` for a run where these tests fail with realistic "
            f"tracebacks and assertion/exception messages: {', '.join(failing)}. The other tests (about {n_tests} "
            "in total) pass. Use real-looking file paths and line numbers, the FAILURES section, the short test "
            "summary info and the final counts line. Output only the terminal output, no commentary, no code fences."
        )
        try:
            log = clean_output(teacher.chat([{"role": "user", "content": prompt}], max_tokens=6000))
        except Exception as e:  # noqa: BLE001
            print(f"[data] log gen failed: {e}", file=sys.stderr)
            return None
        if len(log) < 200 or "FAILED" not in log and "failed" not in log:
            return None
        return {"instruction": rng_for(i).choice(SUMMARIZE_INSTRUCTIONS), "content": log,
                "meta": {"repo": slug, "sha": f"{path}#{i}", "source": "synthetic", "failing": failing,
                         "group": f"{slug}:{path}"}}

    out = [x for x in pmap(gen_log, specs, label="teacher:pytest-logs") if x]
    return out


def rng_for(i: int) -> random.Random:
    return random.Random(f"{SEED}:{i}")


def build(kind: Kind, n: int, out_dir: Path | None = None, repos_dir: Path | None = None,
          teacher: LLM | None = None, db_path: Path | None = None, seed: int = SEED,
          repos: list[tuple[str, str]] | None = None) -> dict:
    t0 = time.time()
    kind = Kind(kind)
    out_dir = Path(out_dir or (config.DATA_DIR / "datasets" / str(kind)))
    repos_dir = Path(repos_dir or (config.DATA_DIR / "repos"))
    teacher = teacher or LLM(config.TEACHER_MODEL)

    items: list[dict] = []
    for r in logbook_rows(kind, db_path):
        items.append({"instruction": r["instruction"], "content": r["content"],
                      "meta": {"repo": r["repo"], "sha": r["sha"], "source": "logbook",
                               "helper_answer": r["helper_answer"], "group": f"logbook@{r['sha']}"}})
    n_logbook = len(items)
    if kind == Kind.commit_msg:
        items += commit_items(n, repos_dir, repos=repos or REPOS, seed=seed)
    elif kind == Kind.summarize:
        items += summarize_items(max(0, n - n_logbook), repos_dir, teacher, seed=seed)
    else:
        raise SystemExit(f"no dataset builder for kind {kind}")

    # Dedupe identical contents (cherry-picks, repeated logbook tasks).
    seen, uniq = set(), []
    for it in items:
        h = hashlib.sha256(it["content"].encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            uniq.append(it)
    records, drops = label(kind, uniq, teacher)
    # Keep logbook rows, then trim OSS/synthetic rows to n (deterministic order).
    records.sort(key=lambda r: (r["meta"]["source"] != "logbook", split_key(r["meta"], seed)))
    records = records[:max(n, n_logbook)]
    train, test = split_records(records, seed=seed)
    write_jsonl(out_dir / "train.jsonl", train)
    write_jsonl(out_dir / "test.jsonl", test)

    def by(rows, key):
        d: dict[str, int] = {}
        for r in rows:
            d[r["meta"][key]] = d.get(r["meta"][key], 0) + 1
        return d

    stats = {
        "kind": str(kind), "n_train": len(train), "n_test": len(test), "n_candidates": len(uniq),
        "n_logbook": n_logbook, "dropped": drops, "by_repo": by(records, "repo"), "by_source": by(records, "source"),
        "avg_content_chars": round(sum(len(r["messages"][1]["content"]) for r in records) / max(1, len(records))),
        "avg_answer_chars": round(sum(len(r["messages"][2]["content"]) for r in records) / max(1, len(records))),
        "teacher": teacher.stats(), "seed": seed, "built_s": round(time.time() - t0, 1), "ts": time.time(),
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def relabel(kind: Kind, data_dir: Path | None = None, teacher: LLM | None = None) -> dict:
    """Re-answer an existing dataset under the current SYSTEM[kind] prompt, keeping the same rows and split.
    Rows whose new label fails the format check are dropped. The previous files are kept as *.prev.jsonl."""
    from hearth.common.prompts import SYSTEM

    kind = Kind(kind)
    data_dir = Path(data_dir or (config.DATA_DIR / "datasets" / str(kind)))
    teacher = teacher or LLM(config.TEACHER_MODEL)
    system = {"role": "system", "content": SYSTEM[kind]}
    stats: dict = {"kind": str(kind), "relabelled": True, "ts": time.time()}
    for split in ("train", "test"):
        rows = read_jsonl(data_dir / f"{split}.jsonl")

        def one(r):
            msgs = [system, r["messages"][1]]
            try:
                ans = clean_output(teacher.chat(msgs, max_tokens=2500))
            except Exception as e:  # noqa: BLE001
                return None, f"teacher error: {type(e).__name__}"
            ok, problems = check_format(kind, ans)
            if not ok:
                return None, "format: " + "; ".join(problems)
            meta = dict(r["meta"])
            meta.setdefault("prev_label", r["messages"][2]["content"])
            return {"messages": msgs + [{"role": "assistant", "content": ans}], "meta": meta}, None

        results = pmap(one, rows, workers=32, label=f"relabel:{split}")
        kept = [x for x, _ in results if x]
        drops: dict[str, int] = {}
        for _, why in results:
            if why:
                drops[why[:80]] = drops.get(why[:80], 0) + 1
        (data_dir / f"{split}.jsonl").replace(data_dir / f"{split}.prev.jsonl")
        write_jsonl(data_dir / f"{split}.jsonl", kept)
        stats[f"n_{split}"] = len(kept)
        stats[f"dropped_{split}"] = drops
    stats["teacher"] = teacher.stats()
    old = json.loads((data_dir / "stats.json").read_text()) if (data_dir / "stats.json").exists() else {}
    (data_dir / "stats.json").write_text(json.dumps(old | stats, indent=2))
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=[str(Kind.commit_msg), str(Kind.summarize), str(Kind.component)])
    ap.add_argument("--n", type=int, default=None,
                    help="target examples (default 600 commit_msg, 400 summarize, 700 component)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--relabel", action="store_true",
                    help="keep the existing rows/split, re-answer them under the current system prompt")
    a = ap.parse_args(argv)
    if a.relabel:
        print(json.dumps(relabel(Kind(a.kind), a.out), indent=2))
        return 0
    n = a.n or {"commit_msg": 600, "summarize": 400, "component": 700}[a.kind]
    if a.kind == "component":
        from hearth.train import component_data

        stats = component_data.build(n, out_dir=a.out, seed=a.seed)
    else:
        stats = build(Kind(a.kind), n, out_dir=a.out, seed=a.seed)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
