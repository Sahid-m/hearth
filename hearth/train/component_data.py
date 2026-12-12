"""Dataset for the `component` specialist: Next.js + shadcn/ui component generation.

    python -m hearth.train.data component --n 700

1. Specs: the teacher writes realistic requests a coding agent would send, spread over ~25 UI categories with
   varied constraints. Near-duplicates are removed (word-set Jaccard).
2. Solutions: the teacher answers each spec with exactly the serving prompt (messages_for(Kind.component, spec, "")).
3. Static filter: one bare .tsx file (a whole-answer fence is stripped), `export default`, imports only from react,
   "@/components/ui/<allowed>", "lucide-react", "@/lib/utils", balanced braces, whole record < max tokens.
4. Split: category-balanced, seeded; test rows keep chat format + meta {id, category, spec}.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path

from hearth.common import config
from hearth.common.prompts import SHADCN_COMPONENTS, messages_for
from hearth.common.schema import Kind
from hearth.train.llm import LLM, pmap

SEED = 1337
SPECS_PER_CALL = 8
SOLUTION_MAX_TOKENS = int(os.environ.get("HEARTH_COMPONENT_MAX_TOKENS", "6000"))  # includes reasoning tokens
CONCURRENCY = int(os.environ.get("HEARTH_COMPONENT_CONCURRENCY", "24"))
MAX_RECORD_TOKENS = 4096

CATEGORIES = [
    "pricing section", "auth form (sign in / sign up / reset password)", "settings page",
    "data table with sorting and filtering", "analytics dashboard with KPI cards", "empty state",
    "onboarding stepper", "file upload", "notifications panel", "profile card", "navbar or sidebar navigation",
    "command palette-like searchable list", "kanban card / board column", "chat UI", "checkout form",
    "FAQ accordion", "modal / dialog flow", "comment thread", "calendar-ish schedule / agenda list",
    "team members list", "billing history", "feature grid", "testimonials section", "error page (404/500)",
    "search with filters",
]
CONSTRAINTS = [
    "dark-mode friendly (use semantic tokens like bg-background, text-muted-foreground)", "dense, compact layout",
    "spacious, airy layout", "mobile-first responsive", "includes a loading skeleton state",
    "shows inline validation errors", "keyboard accessible with visible focus states", "includes an empty state",
    "has a destructive action with confirmation", "uses tabs to switch views", "includes a toast-like inline alert",
    "supports selecting multiple items", "shows progress or usage meters", "has optimistic UI updates",
    "with a disabled/pending state on submit", "uses badges for statuses", "includes tooltips on icon buttons",
]
ALLOWED_UI = set(SHADCN_COMPONENTS)
_IMPORT_RE = re.compile(r"""^\s*import\s+(?:type\s+)?(?:[\s\S]*?\s+from\s+)?["']([^"']+)["']""", re.M)


# ------------------------------------------------------------------------------------------------ static checks

def strip_fence(text: str) -> str:
    t = (text or "").strip()
    m = re.match(r"^```[a-zA-Z]*\n(.*?)\n?```$", t, re.DOTALL)
    return m.group(1).strip() + "\n" if m else t + "\n"


def imports_of(code: str) -> list[str]:
    return _IMPORT_RE.findall(code)


def allowed_import(mod: str) -> bool:
    if mod in ("react", "lucide-react", "@/lib/utils"):
        return True
    if mod.startswith("@/components/ui/"):
        return mod[len("@/components/ui/"):] in ALLOWED_UI
    return False


def check_component(code: str) -> list[str]:
    """Cheap static filter. Returns problems (empty = keep)."""
    problems = []
    if "```" in code:
        problems.append("markdown fence")
    if "export default" not in code:
        problems.append("no export default")
    bad = [m for m in imports_of(code) if not allowed_import(m)]
    if bad:
        problems.append("disallowed imports: " + ", ".join(sorted(set(bad))[:4]))
    if code.count("{") != code.count("}") or code.count("(") != code.count(")"):
        problems.append("unbalanced braces (truncated?)")
    first = code.lstrip().split("\n", 1)[0]
    if not (first.startswith(("'use client'", '"use client"', "import", "//", "/*", "export", "type", "interface",
                              "const"))):
        problems.append("prose before code")
    uses_hooks = re.search(r"\buse(State|Effect|Reducer|Ref|Memo|Callback|Transition|Id)\b", code)
    if uses_hooks and not re.match(r"""\s*['"]use client['"]""", code):
        problems.append("hooks without 'use client'")
    return problems


# ------------------------------------------------------------------------------------------------ specs

def spec_prompt(category: str, constraints: list[str], k: int, variant: int) -> list[dict]:
    return [{"role": "user", "content": (
        f"You are generating training data. Write {k} distinct, realistic requests that a coding agent would send "
        f"to a UI-component helper for this category: **{category}**.\n"
        "Each request asks for ONE self-contained React component (Next.js App Router, TypeScript, Tailwind, "
        "shadcn/ui) rendered with mock data. Phrase them like real tickets: 1-3 sentences, concrete about the "
        "content, fields, states and interactions, and vary the product domain (SaaS, e-commerce, fintech, health, "
        "devtools, education, travel, ...). Mix in some of these constraints where natural, one or two per request: "
        f"{'; '.join(constraints)}. Do not mention libraries other than shadcn/ui, and no charts libraries.\n"
        f"(batch {variant}) Return strict JSON: {{\"specs\": [\"...\", ...]}}"
    )}]


def _words(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower())) - {"a", "the", "and", "with", "for", "of", "to", "in", "on"}


def dedupe_specs(items: list[dict], threshold: float = 0.6) -> list[dict]:
    kept, sets = [], []
    for it in items:
        w = _words(it["spec"])
        if len(w) < 5:
            continue
        if any(len(w & o) / max(1, len(w | o)) >= threshold for o in sets):
            continue
        kept.append(it)
        sets.append(w)
    return kept


def generate_specs(n_target: int, teacher: LLM, seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    calls_per_cat = -(-n_target // (len(CATEGORIES) * SPECS_PER_CALL))
    jobs = []
    for cat in CATEGORIES:
        for v in range(calls_per_cat):
            jobs.append((cat, rng.sample(CONSTRAINTS, 4), v))

    def one(job):
        cat, cons, v = job
        try:
            obj = json.loads(teacher.chat(spec_prompt(cat, cons, SPECS_PER_CALL, v), max_tokens=3000,
                                          json_mode=True))
            specs = [s.strip() for s in obj.get("specs", []) if isinstance(s, str) and 20 < len(s.strip()) < 800]
        except Exception as e:  # noqa: BLE001
            print(f"[component] spec gen failed for {cat}: {e}", file=sys.stderr)
            return []
        return [{"category": cat, "spec": s} for s in specs]

    out = [x for batch in pmap(one, jobs, workers=CONCURRENCY, label="teacher:specs") for x in batch]
    rng.shuffle(out)
    return dedupe_specs(out)


# ------------------------------------------------------------------------------------------------ solutions

def _token_counter():
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(config.BASE_MODEL)
        return lambda msgs: len(tok.apply_chat_template(msgs, tokenize=True))
    except Exception as e:  # noqa: BLE001 - Mac / no transformers: conservative char estimate
        print(f"[component] tokenizer unavailable ({type(e).__name__}); estimating tokens as chars/3.2",
              file=sys.stderr)
        return lambda msgs: int(sum(len(m["content"]) for m in msgs) / 3.2) + 20


def spec_id(spec: str) -> str:
    return "cmp_" + hashlib.sha256(spec.encode()).hexdigest()[:10]


CONCISE_HINT = ("\n\nKeep the whole file under about 230 lines (roughly 3000 tokens): compact mock data (3-6 items), "
                "no repeated near-identical markup, no comments.")


def solve(specs: list[dict], teacher: LLM, count_tokens, max_tokens: int = MAX_RECORD_TOKENS,
          concise: bool = False) -> tuple[list[dict], dict]:
    """concise=True adds a length hint to the TEACHER's system prompt only; the stored record keeps the exact
    serving prompt, so the student learns to answer the plain prompt compactly."""
    def one(it):
        msgs = messages_for(Kind.component, it["spec"], "")
        ask = msgs
        if concise:
            ask = [{"role": "system", "content": msgs[0]["content"] + CONCISE_HINT}, msgs[1]]
        try:
            code = strip_fence(teacher.chat(ask, max_tokens=SOLUTION_MAX_TOKENS))
        except Exception as e:  # noqa: BLE001
            return None, f"teacher error: {type(e).__name__}"
        problems = check_component(code)
        if problems:
            return None, problems[0].split(":")[0]
        rec_msgs = msgs + [{"role": "assistant", "content": code}]
        if count_tokens(rec_msgs) >= max_tokens:
            return None, f"record >= {max_tokens} tokens"
        return {"messages": rec_msgs, "meta": {"id": spec_id(it["spec"]), "category": it["category"],
                                               "spec": it["spec"], "source": "teacher-concise" if concise else "teacher",
                                               "repo": "synthetic", "sha": spec_id(it["spec"])}}, None

    results = pmap(one, specs, workers=CONCURRENCY, label="teacher:components")
    drops: dict[str, int] = {}
    for _, why in results:
        if why:
            drops[why] = drops.get(why, 0) + 1
    return [r for r, _ in results if r], drops


def balanced_split(records: list[dict], n_test: int, seed: int = SEED) -> tuple[list[dict], list[dict]]:
    """Round-robin over categories (hash-ordered within each) until n_test rows are in test."""
    by_cat: dict[str, list[dict]] = {}
    for r in records:
        by_cat.setdefault(r["meta"]["category"], []).append(r)
    for rows in by_cat.values():
        rows.sort(key=lambda r: hashlib.sha256(f"{seed}:{r['meta']['id']}".encode()).hexdigest())
    cats = sorted(by_cat, key=lambda c: hashlib.sha256(f"{seed}:{c}".encode()).hexdigest())
    test_ids: set[str] = set()
    depth = 0
    while len(test_ids) < n_test and any(len(by_cat[c]) > depth + 1 for c in cats):
        for c in cats:
            if len(test_ids) >= n_test:
                break
            if len(by_cat[c]) > depth + 1:  # always leave >= 1 row of each category in train
                test_ids.add(by_cat[c][depth]["meta"]["id"])
        depth += 1
    train = [r for r in records if r["meta"]["id"] not in test_ids]
    test = [r for r in records if r["meta"]["id"] in test_ids]
    return train, test


def build(n: int = 700, out_dir: Path | None = None, teacher: LLM | None = None, n_test: int = 60,
          seed: int = SEED, count_tokens=None) -> dict:
    from hearth.train.data import write_jsonl

    t0 = time.time()
    out_dir = Path(out_dir or (config.DATA_DIR / "datasets" / "component"))
    teacher = teacher or LLM(config.TEACHER_MODEL)
    specs = generate_specs(int(n * 1.3), teacher, seed)
    print(f"[component] {len(specs)} specs after dedupe", file=sys.stderr, flush=True)
    specs = specs[:int(n * 1.2) + 1] if len(specs) > int(n * 1.45) else specs  # extra to absorb filter drops
    count_tokens = count_tokens or _token_counter()
    records, drops = solve(specs, teacher, count_tokens)
    # Second pass for answers that were too long: same spec, teacher asked to be compact.
    done = {r["meta"]["id"] for r in records}
    retry = [it for it in specs if spec_id(it["spec"]) not in done]
    if retry:
        more, drops2 = solve(retry, teacher, count_tokens, concise=True)
        records += more
        drops = {"first_pass": drops, "concise_pass": drops2, "concise_kept": len(more)}
    # Keep n, balanced across categories (round-robin, deterministic).
    by_cat: dict[str, list[dict]] = {}
    for r in sorted(records, key=lambda r: r["meta"]["id"]):
        by_cat.setdefault(r["meta"]["category"], []).append(r)
    kept: list[dict] = []
    while len(kept) < n and any(by_cat.values()):
        for c in sorted(by_cat):
            if by_cat[c] and len(kept) < n:
                kept.append(by_cat[c].pop(0))
    train, test = balanced_split(kept, n_test, seed)
    rng = random.Random(seed)
    rng.shuffle(train)
    write_jsonl(out_dir / "train.jsonl", train)
    write_jsonl(out_dir / "test.jsonl", test)
    cat_counts: dict[str, int] = {}
    for r in kept:
        cat_counts[r["meta"]["category"]] = cat_counts.get(r["meta"]["category"], 0) + 1
    stats = {
        "kind": "component", "n_train": len(train), "n_test": len(test), "n_specs": len(specs),
        "n_solved_ok": len(records), "dropped": drops, "by_category": cat_counts,
        "test_by_category": {c: sum(1 for r in test if r["meta"]["category"] == c) for c in cat_counts},
        "avg_answer_chars": round(sum(len(r["messages"][2]["content"]) for r in kept) / max(1, len(kept))),
        "teacher": teacher.stats(), "seed": seed, "built_s": round(time.time() - t0, 1), "ts": time.time(),
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats
