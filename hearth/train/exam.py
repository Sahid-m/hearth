"""Examine a candidate adapter on held-out data against the base helper, judged by the OpenAI judge.

    python -m hearth.train.exam --kind commit_msg --adapter ~/hearth-rt/adapters/<id>/final [--n 120]

1. Hot-load the candidate into the running vLLM (POST /v1/load_lora_adapter, name "cand-<id>"), unload after.
2. Generate answers for the first n test examples from the candidate and from the base model (config.HELPER_MODEL).
3. Judge each answer with config.JUDGE_MODEL against the teacher reference -> {"acceptable", "score", "reason"}.
4. pass = judge acceptable AND deterministic format check. Judge/generation errors count as fails (fail closed).
5. Gate: passed iff candidate pass_rate >= threshold (HEARTH_EXAM_THRESHOLD, 0.85) AND >= base pass_rate.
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

DEFAULT_THRESHOLD = float(os.environ.get("HEARTH_EXAM_THRESHOLD", "0.85"))
EXAM_VLLM_URL = os.environ.get("HEARTH_EXAM_VLLM_URL", config.VLLM_URL)
GEN_CONCURRENCY = int(os.environ.get("HEARTH_EXAM_GEN_CONCURRENCY", "8"))
MAX_TOKENS = {Kind.commit_msg: 300, Kind.summarize: 900}

JUDGE_SYSTEM = {
    Kind.commit_msg: (
        "You are a strict senior engineer reviewing git commit messages. You are given a diff, a reference message "
        "and a candidate message. Decide whether a careful reviewer would merge the CANDIDATE message as-is: it must "
        "accurately describe the diff (no invented or wrong claims, no missed main change), use a fitting "
        "Conventional Commits type, be in imperative mood, with a subject of at most 72 characters and no "
        "preamble or chatter. It does not need to match the reference wording; the reference is just one good "
        "answer. Reply with strict JSON only: {\"acceptable\": true|false, \"score\": 1-5, \"reason\": \"<one short "
        "sentence>\"}."
    ),
    Kind.summarize: (
        "You are a strict senior engineer reviewing a summary of a log or document written for a busy coding agent. "
        "You are given the source content, a reference summary and a candidate summary. Decide whether the CANDIDATE "
        "is acceptable to act on as-is: it must be faithful (no invented failures, files or causes), cover every "
        "failing test/error with its location and root cause when the source is a test log, and be concise with no "
        "preamble. It does not need to match the reference wording. Reply with strict JSON only: "
        "{\"acceptable\": true|false, \"score\": 1-5, \"reason\": \"<one short sentence>\"}."
    ),
}
JUDGE_CONTENT_CHARS = 14000


# ------------------------------------------------------------------------------------------------ judging

def judge_messages(kind: Kind, content: str, reference: str, candidate: str) -> list[dict]:
    if len(content) > JUDGE_CONTENT_CHARS:
        content = content[:JUDGE_CONTENT_CHARS] + "\n[... truncated ...]"
    label = "DIFF" if kind == Kind.commit_msg else "CONTENT"
    user = (f"=== {label} ===\n{content}\n\n=== REFERENCE ===\n{reference}\n\n=== CANDIDATE ===\n{candidate}\n\n"
            "Return the JSON verdict for the CANDIDATE.")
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


def judge_one(judge: LLM, kind: Kind, content: str, reference: str, candidate: str | None) -> dict:
    """Never raises. Missing candidate or judge failure -> acceptable False with judge_error set."""
    if candidate is None:
        return {"acceptable": False, "score": 0, "reason": "no answer (generation error)", "judge_error": False}
    try:
        return parse_verdict(judge.chat(judge_messages(kind, content, reference, candidate), max_tokens=2000,
                                        json_mode=True)) | {"judge_error": False}
    except Exception as e:  # noqa: BLE001 - fail closed
        return {"acceptable": False, "score": 0, "reason": f"judge error: {type(e).__name__}: {e}"[:300],
                "judge_error": True}


def grade(kind: Kind, answer: str | None, verdict: dict) -> dict:
    fmt_ok, problems = (False, ["no answer"]) if answer is None else check_format(kind, answer)
    return {"pass": bool(verdict.get("acceptable")) and fmt_ok, "format_ok": fmt_ok, "format_problems": problems,
            **verdict}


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


def gate(cand_rate: float, base_rate: float | None, threshold: float) -> tuple[bool, str]:
    if cand_rate < threshold:
        return False, f"candidate pass rate {cand_rate:.2f} < threshold {threshold:.2f}"
    if base_rate is not None and cand_rate < base_rate:
        return False, f"candidate pass rate {cand_rate:.2f} < base {base_rate:.2f}"
    return True, f"candidate {cand_rate:.2f} >= threshold {threshold:.2f} and >= base {base_rate or 0:.2f}"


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


def run_exam(kind: Kind, adapter: Path, n: int = 120, threshold: float = DEFAULT_THRESHOLD,
             data_dir: Path | None = None, vllm: VLLM | None = None, judge: LLM | None = None,
             base_model: str = config.HELPER_MODEL, teacher_sample: int = 30, write: bool = True) -> dict:
    kind = Kind(kind)
    t0 = time.time()
    weights, run_dir, adapter_id = resolve_adapter(adapter)
    data_dir = Path(data_dir or (config.DATA_DIR / "datasets" / str(kind)))
    rows = read_jsonl(data_dir / "test.jsonl")[:n]
    if not rows:
        raise SystemExit(f"no test rows in {data_dir}")
    vllm = vllm or VLLM()
    judge = judge or LLM(config.JUDGE_MODEL)
    cand_name = f"cand-{adapter_id}"
    max_tokens = MAX_TOKENS.get(kind, 800)

    result: dict = {"kind": str(kind), "adapter_id": adapter_id, "adapter_path": str(weights), "n": len(rows),
                    "threshold": threshold, "judge_model": judge.model, "base_model": base_model, "ts": time.time()}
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
    refs = [r["messages"][2]["content"] for r in rows]

    def judge_pair(i):
        c = judge_one(judge, kind, contents[i], refs[i], cand_out[i][0])
        b = judge_one(judge, kind, contents[i], refs[i], base_out[i][0])
        return grade(kind, cand_out[i][0], c), grade(kind, base_out[i][0], b)

    graded = pmap(judge_pair, list(range(len(rows))), label="judge")
    cand_rows = [g[0] for g in graded]
    base_rows = [g[1] for g in graded]
    cand = summarize_side(cand_rows, [o[1] for o in cand_out])
    base = summarize_side(base_rows, [o[1] for o in base_out])

    # Sanity: does the judge accept the teacher's own labels against the human-written message?
    t_idx = [i for i, r in enumerate(rows) if (r.get("meta") or {}).get("human")][:teacher_sample]
    teacher = None
    if t_idx:
        def judge_teacher(i):
            v = judge_one(judge, kind, contents[i], rows[i]["meta"]["human"], refs[i])
            return grade(kind, refs[i], v)

        teacher = summarize_side(pmap(judge_teacher, t_idx, label="judge:teacher"), [])

    passed, reason = gate(cand["pass_rate"], base["pass_rate"], threshold)
    if result.get("error"):
        passed, reason = False, result["error"]
    examples = []
    for i in range(min(8, len(rows))):
        examples.append({
            "input_preview": contents[i][-1500:] if kind == Kind.commit_msg else contents[i][:1500],
            "reference": refs[i],
            "candidate": cand_out[i][0], "candidate_pass": cand_rows[i]["pass"],
            "candidate_reason": cand_rows[i].get("reason"), "candidate_ms": cand_out[i][1],
            "base": base_out[i][0], "base_pass": base_rows[i]["pass"], "base_reason": base_rows[i].get("reason"),
            "base_ms": base_out[i][1],
            "human": (rows[i].get("meta") or {}).get("human"),
        })
    result.update({
        "passed": passed, "reason": reason, "candidate": cand, "base": base, "teacher": teacher,
        "pass_rate": cand["pass_rate"], "base_pass_rate": base["pass_rate"],
        "teacher_pass_rate": teacher["pass_rate"] if teacher else None,
        "latency_p50_ms": {"candidate": cand["latency_p50_ms"], "base": base["latency_p50_ms"]},
        "examples": examples, "judge_usage": judge.stats(), "elapsed_s": round(time.time() - t0, 1),
    })
    if write:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "exam.json").write_text(json.dumps(result, indent=2))
        with (run_dir / "exam_rows.jsonl").open("w") as f:
            for i in range(len(rows)):
                f.write(json.dumps({"i": i, "candidate": cand_out[i][0], "base": base_out[i][0],
                                    "cand": cand_rows[i], "base_grade": base_rows[i]}) + "\n")
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", required=True, choices=[k.value for k in Kind])
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--vllm-url", default=EXAM_VLLM_URL)
    ap.add_argument("--base-model", default=config.HELPER_MODEL)
    a = ap.parse_args(argv)
    r = run_exam(Kind(a.kind), a.adapter, n=a.n, threshold=a.threshold, data_dir=a.data, vllm=VLLM(a.vllm_url),
                 base_model=a.base_model)
    print(json.dumps({k: r[k] for k in ("adapter_id", "passed", "reason", "pass_rate", "base_pass_rate",
                                        "teacher_pass_rate", "latency_p50_ms", "n")}, indent=2))
    return 0 if r["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
