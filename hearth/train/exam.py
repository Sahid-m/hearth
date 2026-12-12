"""Examine a candidate adapter on held-out data against the base helper and the teacher, judged by the OpenAI judge.

    python -m hearth.train.exam --kind commit_msg --adapter ~/hearth-rt/adapters/<id>/final [--n 120]

1. Hot-load the candidate into the running vLLM (POST /v1/load_lora_adapter, name "cand-<id>"), unload after.
2. Take the first n test rows (rows with a human-written reference first). Generate answers from the candidate and
   the base model (config.HELPER_MODEL); the teacher's answer is the row's assistant label.
3. Judge all three on the SAME rows with the SAME blind prompt: "would a reviewer accept this as-is for this
   content?". The human-written message (meta.human) is shown as one example of an acceptable answer, not as an
   answer to match. Rows without a human message are judged on the content alone.
4. pass = judge acceptable AND deterministic format check.
5. Gate: passed iff candidate >= HEARTH_EXAM_REL_THRESHOLD (0.90) x teacher pass rate AND candidate > base.
   `--threshold` overrides with an absolute bar. Fail closed: a judge error counts as a FAIL for the candidate and
   as a PASS for the teacher and the base (it can only make the gate harder).
Writes exam.json next to the adapter (in the adapter's run dir).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import httpx

from hearth.common import config
from hearth.common.schema import Kind
from hearth.train.data import read_jsonl
from hearth.train.formats import check_format, clean_output
from hearth.train.llm import LLM, pmap

REL_THRESHOLD = float(os.environ.get("HEARTH_EXAM_REL_THRESHOLD", "0.90"))
# Absolute override (compat). None = relative-to-teacher gate.
ABS_THRESHOLD: float | None = (float(os.environ["HEARTH_EXAM_THRESHOLD"])
                               if os.environ.get("HEARTH_EXAM_THRESHOLD") else None)
DEFAULT_THRESHOLD = ABS_THRESHOLD  # kept for callers that import the old name
EXAM_VLLM_URL = os.environ.get("HEARTH_EXAM_VLLM_URL", config.VLLM_URL)
GEN_CONCURRENCY = int(os.environ.get("HEARTH_EXAM_GEN_CONCURRENCY", "8"))
MAX_TOKENS = {Kind.commit_msg: 300, Kind.summarize: 900}

_VERDICT = ('Reply with strict JSON only: {"acceptable": true|false, "score": 1-5, '
            '"reason": "<one short sentence>"}.')
JUDGE_SYSTEM = {
    Kind.commit_msg: (
        "You are a strict senior engineer reviewing a git commit message for a diff. Decide whether a careful "
        "reviewer would merge this commit message as-is for this diff. The house style is a single Conventional "
        "Commits subject line (type(scope): summary), no body. Acceptable means: it accurately describes the diff "
        "(no invented or wrong claims, the main change is not missed), uses a fitting Conventional Commits type, is "
        "in imperative mood, is at most 72 characters and contains no preamble or chatter. You may also be shown "
        "the message the original author wrote for this diff: treat it only as one example of an acceptable "
        "message (useful context for intent). The message under review does not need to match it in wording, "
        "detail or format; our house style is a single Conventional Commits subject line even when the author's "
        "message is not. " + _VERDICT
    ),
    Kind.summarize: (
        "You are a strict senior engineer reviewing a summary of a log or document written for a busy coding agent. "
        "Decide whether the agent could act on this summary as-is: it must be faithful to the content (no invented "
        "failures, files or causes), cover every failing test/error with its location and root cause when the "
        "content is a test log, and be concise with no preamble. You may also be shown an example of an acceptable "
        "summary; the summary under review does not need to match it. " + _VERDICT
    ),
}
JUDGE_CONTENT_CHARS = 14000


# ------------------------------------------------------------------------------------------------ judging

def judge_messages(kind: Kind, content: str, example: str | None, answer: str) -> list[dict]:
    """Blind: the judge never learns whether `answer` came from the candidate, the base or the teacher."""
    if len(content) > JUDGE_CONTENT_CHARS:
        content = content[:JUDGE_CONTENT_CHARS] + "\n[... truncated ...]"
    if kind == Kind.commit_msg:
        label, ex_label, ans_label = "DIFF", "AUTHOR'S ORIGINAL MESSAGE (one acceptable example)", "MESSAGE UNDER REVIEW"
        ask = "Would a reviewer merge the MESSAGE UNDER REVIEW as-is for this diff? Return the JSON verdict."
    else:
        label, ex_label, ans_label = "CONTENT", "EXAMPLE OF AN ACCEPTABLE SUMMARY", "SUMMARY UNDER REVIEW"
        ask = "Could the agent act on the SUMMARY UNDER REVIEW as-is? Return the JSON verdict."
    parts = [f"=== {label} ===\n{content}"]
    if example:
        parts.append(f"=== {ex_label} ===\n{example}")
    parts.append(f"=== {ans_label} ===\n{answer}")
    user = "\n\n".join(parts) + "\n\n" + ask
    system = JUDGE_SYSTEM.get(kind) or JUDGE_SYSTEM[Kind.summarize]
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_verdict(text: str) -> dict:
    """Strict: returns {"acceptable": bool, "score": int, "reason": str} or raises ValueError."""
    t = (text or "").strip()
    if t.startswith("```"):
        t = clean_output(t)
    start, end = t.find("{"), t.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object")
    obj = json.loads(t[start:end + 1])
    acc = obj.get("acceptable")
    if not isinstance(acc, bool):
        raise ValueError("acceptable is not a bool")
    score = obj.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not 1 <= score <= 5:
        raise ValueError("score not in 1..5")
    return {"acceptable": acc, "score": int(round(score)), "reason": str(obj.get("reason", ""))[:300]}


def judge_one(judge: LLM, kind: Kind, content: str, example: str | None, answer: str | None) -> dict:
    """Never raises. Missing answer -> not acceptable; judge failure -> judge_error=True (graded by `grade`)."""
    if answer is None:
        return {"acceptable": False, "score": 0, "reason": "no answer (generation error)", "judge_error": False}
    try:
        return parse_verdict(judge.chat(judge_messages(kind, content, example, answer), max_tokens=2000,
                                        json_mode=True)) | {"judge_error": False}
    except Exception as e:  # noqa: BLE001 - graded fail-closed
        return {"acceptable": False, "score": 0, "reason": f"judge error: {type(e).__name__}: {e}"[:300],
                "judge_error": True}


def grade(kind: Kind, answer: str | None, verdict: dict, judge_error_counts_as: bool = False) -> dict:
    """pass = acceptable AND format ok. An unjudgeable row (judge error, or no answer because generation failed) is
    graded as `judge_error_counts_as`: False for the candidate, True for the comparison sides (teacher, base), so
    infrastructure flakiness can only make the gate harder to pass."""
    fmt_ok, problems = (False, ["no answer"]) if answer is None else check_format(kind, answer)
    if answer is None or verdict.get("judge_error"):
        passed = judge_error_counts_as
    else:
        passed = bool(verdict.get("acceptable")) and fmt_ok
    return {"pass": passed, "format_ok": fmt_ok, "format_problems": problems, **verdict}


def summarize_side(rows: list[dict], latencies: list[float]) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0, "pass_rate": 0.0}
    lat = [x for x in latencies if x is not None]
    return {
        "n": n,
        "pass_rate": round(sum(r["pass"] for r in rows) / n, 4),
        "acceptable_rate": round(sum(bool(r.get("acceptable")) for r in rows) / n, 4),
        "format_rate": round(sum(r["format_ok"] for r in rows) / n, 4),
        "mean_score": round(sum(r.get("score") or 0 for r in rows) / n, 3),
        "judge_errors": sum(bool(r.get("judge_error")) for r in rows),
        "gen_errors": sum(r.get("reason", "").startswith("no answer") for r in rows),
        "latency_p50_ms": round(statistics.median(lat)) if lat else None,
    }


def gate(cand_rate: float, base_rate: float | None, teacher_rate: float | None,
         rel_threshold: float = REL_THRESHOLD, abs_threshold: float | None = None) -> dict:
    """passed iff cand >= bar AND cand > base, where bar = abs_threshold if given else rel_threshold x teacher.
    Without a teacher rate (and no absolute override) the exam fails closed."""
    base_rate = base_rate or 0.0
    ratio = round(cand_rate / teacher_rate, 4) if teacher_rate else None
    if abs_threshold is not None:
        mode, bar = "absolute", abs_threshold
    elif teacher_rate is None:
        return {"passed": False, "mode": "relative", "threshold_abs": None, "ratio": ratio,
                "reason": "no teacher pass rate to calibrate against"}
    else:
        mode, bar = "relative", round(rel_threshold * teacher_rate, 4)
    if cand_rate < bar:
        why = (f"candidate {cand_rate:.1%} < {bar:.1%}" + (f" (= {rel_threshold:.0%} of teacher {teacher_rate:.1%})"
                                                           if mode == "relative" else " (absolute threshold)"))
        return {"passed": False, "mode": mode, "threshold_abs": bar, "ratio": ratio, "reason": why}
    if cand_rate <= base_rate:
        return {"passed": False, "mode": mode, "threshold_abs": bar, "ratio": ratio,
                "reason": f"candidate {cand_rate:.1%} is not above base {base_rate:.1%}"}
    return {"passed": True, "mode": mode, "threshold_abs": bar, "ratio": ratio,
            "reason": f"candidate {cand_rate:.1%} >= {bar:.1%} and > base {base_rate:.1%}"}


# ------------------------------------------------------------------------------------------------ vLLM

class VLLM:
    def __init__(self, url: str = EXAM_VLLM_URL, timeout: float = 180.0, client: httpx.Client | None = None):
        self.url = url.rstrip("/")
        self.http = client or httpx.Client(timeout=timeout)

    def load_lora(self, name: str, path: str) -> None:
        r = self.http.post(f"{self.url}/v1/load_lora_adapter", json={"lora_name": name, "lora_path": path})
        if r.status_code >= 400 and "already" not in r.text.lower():
            raise RuntimeError(f"load_lora_adapter {name} failed: {r.status_code} {r.text[:300]}")

    def unload_lora(self, name: str) -> None:
        try:
            self.http.post(f"{self.url}/v1/unload_lora_adapter", json={"lora_name": name})
        except Exception as e:  # noqa: BLE001
            print(f"[exam] unload {name} failed: {e}", file=sys.stderr)

    def chat(self, model: str, messages: list[dict], max_tokens: int) -> tuple[str, float]:
        t0 = time.time()
        r = self.http.post(f"{self.url}/v1/chat/completions",
                           json={"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.0})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"] or "", (time.time() - t0) * 1000


def generate(vllm: VLLM, model: str, rows: list[dict], max_tokens: int) -> list[tuple[str | None, float | None]]:
    def one(row):
        for attempt in range(2):
            try:
                text, ms = vllm.chat(model, row["messages"][:2], max_tokens)
                return clean_output(text), ms
            except Exception as e:  # noqa: BLE001
                err = e
                time.sleep(1 + attempt)
        print(f"[exam] {model} generation failed: {err}", file=sys.stderr)
        return None, None

    return pmap(one, rows, workers=GEN_CONCURRENCY, label=f"gen:{model}")


# ------------------------------------------------------------------------------------------------ exam

def resolve_adapter(path: Path) -> tuple[Path, Path, str]:
    """-> (adapter weights dir, run dir for exam.json, adapter id)."""
    path = Path(path).expanduser().resolve()
    if (path / "final" / "adapter_config.json").exists():
        path = path / "final"
    run_dir = path.parent if path.name == "final" else path
    return path, run_dir, run_dir.name


def select_rows(rows: list[dict], n: int) -> list[dict]:
    """First n test rows, preferring rows with a human-written reference (stable order otherwise)."""
    with_h = [r for r in rows if (r.get("meta") or {}).get("human")]
    without = [r for r in rows if not (r.get("meta") or {}).get("human")]
    return (with_h + without)[:n]


def run_exam(kind: Kind, adapter: Path, n: int = 120, threshold: float | None = ABS_THRESHOLD,
             data_dir: Path | None = None, vllm: VLLM | None = None, judge: LLM | None = None,
             base_model: str = config.HELPER_MODEL, rel_threshold: float = REL_THRESHOLD,
             write: bool = True) -> dict:
    """`threshold` = absolute override; None (default) gates at rel_threshold x teacher pass rate."""
    kind = Kind(kind)
    t0 = time.time()
    weights, run_dir, adapter_id = resolve_adapter(adapter)
    data_dir = Path(data_dir or (config.DATA_DIR / "datasets" / str(kind)))
    rows = select_rows(read_jsonl(data_dir / "test.jsonl"), n)
    if not rows:
        raise SystemExit(f"no test rows in {data_dir}")
    vllm = vllm or VLLM()
    judge = judge or LLM(config.JUDGE_MODEL)
    cand_name = f"cand-{adapter_id}"
    max_tokens = MAX_TOKENS.get(kind, 800)

    result: dict = {"kind": str(kind), "adapter_id": adapter_id, "adapter_path": str(weights), "n": len(rows),
                    "judge_model": judge.model, "base_model": base_model, "ts": time.time(),
                    "reference": "human message shown as one acceptable example (same for all three sides)",
                    "n_with_human_ref": sum(bool((r.get("meta") or {}).get("human")) for r in rows)}
    try:
        vllm.load_lora(cand_name, str(weights))
        try:
            cand_out = generate(vllm, cand_name, rows, max_tokens)
        finally:
            vllm.unload_lora(cand_name)
    except Exception as e:  # noqa: BLE001 - cannot examine -> fail closed
        cand_out = [(None, None)] * len(rows)
        result["error"] = f"candidate generation failed: {e}"[:500]
    base_out = generate(vllm, base_model, rows, max_tokens)

    contents = [r["messages"][1]["content"] for r in rows]
    teacher_ans = [r["messages"][2]["content"] for r in rows]
    examples_ref = [(r.get("meta") or {}).get("human") or None for r in rows]

    def judge_row(i):
        c = judge_one(judge, kind, contents[i], examples_ref[i], cand_out[i][0])
        b = judge_one(judge, kind, contents[i], examples_ref[i], base_out[i][0])
        t = judge_one(judge, kind, contents[i], examples_ref[i], teacher_ans[i])
        return (grade(kind, cand_out[i][0], c, judge_error_counts_as=False),
                grade(kind, base_out[i][0], b, judge_error_counts_as=True),
                grade(kind, teacher_ans[i], t, judge_error_counts_as=True))

    graded = pmap(judge_row, list(range(len(rows))), label="judge")
    cand_rows = [g[0] for g in graded]
    base_rows = [g[1] for g in graded]
    teacher_rows = [g[2] for g in graded]
    cand = summarize_side(cand_rows, [o[1] for o in cand_out])
    base = summarize_side(base_rows, [o[1] for o in base_out])
    teacher = summarize_side(teacher_rows, [])

    g = gate(cand["pass_rate"], base["pass_rate"], teacher["pass_rate"], rel_threshold, threshold)
    if result.get("error"):
        g = g | {"passed": False, "reason": result["error"]}
    examples = []
    for i in range(min(8, len(rows))):
        examples.append({
            "input_preview": contents[i][-1500:] if kind == Kind.commit_msg else contents[i][:1500],
            "human": examples_ref[i],
            "reference": teacher_ans[i], "teacher": teacher_ans[i], "teacher_pass": teacher_rows[i]["pass"],
            "teacher_reason": teacher_rows[i].get("reason"),
            "candidate": cand_out[i][0], "candidate_pass": cand_rows[i]["pass"],
            "candidate_reason": cand_rows[i].get("reason"), "candidate_ms": cand_out[i][1],
            "base": base_out[i][0], "base_pass": base_rows[i]["pass"], "base_reason": base_rows[i].get("reason"),
            "base_ms": base_out[i][1],
        })
    result.update({
        "passed": g["passed"], "reason": g["reason"], "gate_mode": g["mode"],
        "rel_threshold": rel_threshold, "threshold_abs": g["threshold_abs"], "threshold": g["threshold_abs"],
        "ratio_to_teacher": g["ratio"],
        "candidate": cand, "base": base, "teacher": teacher,
        "pass_rate": cand["pass_rate"], "base_pass_rate": base["pass_rate"], "teacher_pass_rate": teacher["pass_rate"],
        "latency_p50_ms": {"candidate": cand["latency_p50_ms"], "base": base["latency_p50_ms"]},
        "examples": examples, "judge_usage": judge.stats(), "elapsed_s": round(time.time() - t0, 1),
    })
    if write:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "exam.json").write_text(json.dumps(result, indent=2))
        with (run_dir / "exam_rows.jsonl").open("w") as f:
            for i in range(len(rows)):
                f.write(json.dumps({"i": i, "sha": (rows[i].get("meta") or {}).get("sha"), "human": examples_ref[i],
                                    "candidate": cand_out[i][0], "base": base_out[i][0], "teacher": teacher_ans[i],
                                    "cand": cand_rows[i], "base_grade": base_rows[i],
                                    "teacher_grade": teacher_rows[i]}) + "\n")
    return result


def headline(r: dict) -> str:
    def pct(x):
        return "n/a" if x is None else f"{100 * x:.1f}%"

    ratio = r.get("ratio_to_teacher")
    return (f"candidate {pct(r.get('pass_rate'))} = {pct(ratio)} of teacher {pct(r.get('teacher_pass_rate'))}; "
            f"base {pct(r.get('base_pass_rate'))}; bar {pct(r.get('threshold_abs'))} ({r.get('gate_mode')}) -> "
            f"{'PASSED' if r.get('passed') else 'FAILED'}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", required=True, choices=[k.value for k in Kind])
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--threshold", type=float, default=ABS_THRESHOLD,
                    help="absolute pass-rate bar (overrides the relative-to-teacher gate)")
    ap.add_argument("--rel-threshold", type=float, default=REL_THRESHOLD,
                    help="pass iff candidate >= this x teacher pass rate (default 0.90)")
    ap.add_argument("--vllm-url", default=EXAM_VLLM_URL)
    ap.add_argument("--base-model", default=config.HELPER_MODEL)
    a = ap.parse_args(argv)
    r = run_exam(Kind(a.kind), a.adapter, n=a.n, threshold=a.threshold, data_dir=a.data, vllm=VLLM(a.vllm_url),
                 base_model=a.base_model, rel_threshold=a.rel_threshold)
    print(json.dumps({k: r.get(k) for k in ("adapter_id", "passed", "reason", "pass_rate", "base_pass_rate",
                                            "teacher_pass_rate", "ratio_to_teacher", "threshold_abs", "gate_mode",
                                            "latency_p50_ms", "n")}, indent=2))
    print(headline(r))
    return 0 if r["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
