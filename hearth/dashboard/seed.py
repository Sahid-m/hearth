"""Write clearly-fake demo data into a throwaway SQLite DB, for visual testing of the dashboard.

    python -m hearth.dashboard.seed --db /tmp/hearth-demo.db

Every row is marked as demo data (ids start with `demo_`, instructions with `[demo]`). It refuses to write to the
real Hearth DB (config.DB_PATH).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

from hearth.common import config, db, pricing

AGENT_WEIGHTS = [("claude-code", 0.55), ("codex", 0.32), ("opencode", 0.13)]
KIND_WEIGHTS = [("summarize", 0.30), ("explain", 0.18), ("locate", 0.16), ("commit_msg", 0.14), ("review", 0.08),
                ("docstring", 0.06), ("test_stub", 0.05), ("convert", 0.03)]
FRONTIER = {"claude-code": "claude-opus-4-5", "codex": "gpt-5", "opencode": "claude-sonnet-4-5"}
INSTRUCTIONS = {
    "summarize": "Summarise the failing tests in this pytest log",
    "explain": "Explain what this function does and its edge cases",
    "locate": "Where is the retry backoff implemented?",
    "commit_msg": "Write a commit message for the staged diff",
    "review": "First-pass review of this diff",
    "docstring": "Add docstrings to the public functions",
    "test_stub": "Write test stubs for parse_args",
    "convert": "Convert this config to YAML",
}


def _choice(rng: random.Random, weights: list[tuple[str, float]]) -> str:
    return rng.choices([k for k, _ in weights], [w for _, w in weights])[0]


def make_task(rng: random.Random, ts: float, live_kinds: dict[str, str]) -> dict:
    agent = _choice(rng, AGENT_WEIGHTS)
    kind = _choice(rng, KIND_WEIGHTS)
    content_tokens = int(rng.lognormvariate(8.6, 0.7))  # ~5k median, long tail
    answer_tokens = rng.randint(80, 600)
    saved, usd_saved = pricing.delegated_savings(content_tokens, answer_tokens, FRONTIER[agent])
    adapter = live_kinds.get(kind)
    latency = int(rng.uniform(350, 1400) if adapter else rng.uniform(900, 5200))
    return {
        "id": db.new_id("demo_task"), "ts": ts, "client": agent, "kind": kind,
        "instruction": f"[demo] {INSTRUCTIONS[kind]}", "content": "[demo data]", "content_sha": "demo",
        "content_tokens": content_tokens, "answer": "[demo answer]",
        "model": config.adapter_lora_name(kind) if adapter else "helper", "adapter_id": adapter,
        "latency_ms": latency, "gpu_seconds": round(latency / 1000 * 0.8, 2),
        "feedback_ok": rng.choice([1, 1, 1, 1, None, 0]), "est_frontier_tokens_saved": saved,
        "est_usd_saved": round(usd_saved, 5),
    }


def make_gateway_call(rng: random.Random, ts: float, live_kinds: dict[str, str]) -> dict:
    agent = rng.choice(["claude-code", "claude-code", "opencode"])
    model = FRONTIER[agent]
    kind = rng.choice(["commit_msg", "commit_msg", "summarize", None, None, None])
    route = "passthrough"
    if kind in live_kinds:
        route = rng.choices(["local", "fallback"], [0.9, 0.1])[0]
    inp, out = int(rng.lognormvariate(8.9, 0.6)), rng.randint(60, 900)
    cr = int(inp * rng.uniform(0, 3)) if route != "local" else 0
    usd_spent = pricing.usd(model, inp, out, cr) if route != "local" else 0.0
    usd_saved = pricing.usd(model, inp, out) if route == "local" else 0.0
    return {
        "id": db.new_id("demo_gw"), "ts": ts, "client": agent, "model": model, "kind": kind, "route": route,
        "streamed": 1, "status": 200, "input_tokens": inp, "output_tokens": out, "cache_read_tokens": cr,
        "cache_write_tokens": 0, "usd": round(usd_spent, 5), "est_usd_saved": round(usd_saved, 5),
        "latency_ms": int(rng.uniform(300, 900) if route == "local" else rng.uniform(1500, 9000)),
        "adapter_id": live_kinds.get(kind or "") if route == "local" else None, "prompt_sha": "demo",
    }


def bench_rows(rng: random.Random, now: float) -> list[dict]:
    rows = []
    group = time.strftime("demo-%Y%m%d-%H%M", time.localtime(now - 3600))
    tasks = ["summarize_module", "locate_behaviour", "failing_test", "commit_message", "explain_function",
             "add_docstrings"]
    for agent, base_k, model in (("claude-code", 1.0, "claude-sonnet-4-5"), ("codex", 0.8, "gpt-5")):
        for task in tasks:
            for mode in ("baseline", "hearth"):
                scale = 1.0 if mode == "baseline" else rng.uniform(0.28, 0.5)
                inp = int(rng.uniform(9000, 42000) * base_k * scale)
                out = int(rng.uniform(400, 2200) * (1 if mode == "baseline" else 0.7))
                cr = int(rng.uniform(20000, 90000) * base_k * scale)
                cw = int(rng.uniform(3000, 12000) * scale)
                rows.append({
                    "id": db.new_id("demo_bench"), "ts": now - 3600 + len(rows) * 20, "run_group": group,
                    "agent": agent, "task": task, "mode": mode, "frontier_input_tokens": inp,
                    "frontier_output_tokens": out, "cache_read_tokens": cr, "cache_write_tokens": cw,
                    "usd": round(pricing.usd(model, inp, out, cr, cw), 5), "wall_s": round(rng.uniform(18, 95), 1),
                    "success": 0 if (mode == "baseline" and task == "failing_test" and agent == "codex") else 1,
                    "delegations": 0 if mode == "baseline" else rng.randint(1, 3),
                    "helper_gpu_seconds": 0 if mode == "baseline" else round(rng.uniform(2, 12), 1),
                    "raw_json": json.dumps({"demo": True}),
                })
    return rows


def seed(path: Path, n_tasks: int = 420, n_calls: int = 90, seed_value: int = 7) -> dict:
    if path.resolve() == Path(config.DB_PATH).resolve():
        raise SystemExit(f"refusing to seed the real Hearth DB at {config.DB_PATH}")
    if path.exists():
        path.unlink()
    for suffix in ("-wal", "-shm"):
        Path(str(path) + suffix).unlink(missing_ok=True)
    rng = random.Random(seed_value)
    conn = db.connect(path)
    now = time.time()
    start = now - 6.5 * 3600

    adapters = [
        ("commit_msg", "live", 600, 120, 0.93, 0.95, 0.61, now - 3 * 3600),
        ("summarize", "passed", 400, 80, 0.88, 0.91, 0.52, now - 40 * 60),
        ("explain", "failed", 210, 42, 0.71, 0.92, 0.55, now - 2 * 3600),
        ("commit_msg", "retired", 300, 60, 0.84, 0.95, 0.61, now - 9 * 3600),
    ]
    live_kinds: dict[str, str] = {}
    for kind, status, n_train, n_test, exam, teacher, base, ts in adapters:
        aid = db.new_id("demo_ad")
        if status == "live":
            live_kinds[kind] = aid
        db.insert(conn, "adapters", {
            "id": aid, "ts": ts, "kind": kind, "base": config.BASE_MODEL, "path": f"/demo/adapters/{kind}",
            "n_train": n_train, "n_test": n_test, "exam_pass_rate": exam, "teacher_pass_rate": teacher,
            "base_pass_rate": base, "threshold": round(0.9 * teacher, 3), "status": status,
            "exam_json": json.dumps({"demo": True}),
        })

    for i in range(n_tasks):
        ts = start + (now - start) * (i / n_tasks) ** 0.8 + rng.uniform(-30, 30)
        db.insert(conn, "tasks", make_task(rng, min(ts, now - 5), live_kinds))
    for i in range(n_calls):
        ts = start + (now - start) * rng.random()
        db.insert(conn, "gateway_calls", make_gateway_call(rng, ts, live_kinds))

    db.insert(conn, "jobs", {"id": db.new_id("demo_job"), "kind": "train:summarize", "gpu": config.TRAIN_GPU,
                             "status": "done", "started": now - 2.4 * 3600, "ended": now - 1.1 * 3600,
                             "gpu_seconds": 4680, "message": "step 400/400 · exam 88% (passed)"})
    db.insert(conn, "jobs", {"id": db.new_id("demo_job"), "kind": "train:explain", "gpu": config.TRAIN_GPU,
                             "status": "running", "started": now - 26 * 60, "gpu_seconds": 1500,
                             "args_json": json.dumps({"kind": "explain", "max_steps": 480,
                                                      "_demo_progress": [212, 480, 0.91]}),
                             "message": "step 212/480 · loss 0.91"})
    for row in bench_rows(rng, now):
        db.insert(conn, "bench_runs", row)
    counts = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
              for t in ("tasks", "gateway_calls", "adapters", "jobs", "bench_runs")}
    conn.close()
    return counts


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m hearth.dashboard.seed", description=__doc__.split("\n")[0])
    ap.add_argument("--db", required=True, help="throwaway DB path, e.g. /tmp/hearth-demo.db")
    ap.add_argument("--tasks", type=int, default=420)
    ap.add_argument("--calls", type=int, default=90)
    args = ap.parse_args(argv)
    counts = seed(Path(args.db), args.tasks, args.calls)
    print(f"seeded demo data into {args.db}: " + ", ".join(f"{k}={v}" for k, v in counts.items()), file=sys.stderr)


if __name__ == "__main__":
    main()
