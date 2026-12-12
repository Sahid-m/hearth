"""A tiny stand-in for the Hearth API + Engine, backed by a seeded demo DB. For visual QA and rehearsal only.

    python -m hearth.dashboard.seed --db /tmp/hearth-demo.db
    python -m hearth.dashboard.fake --db /tmp/hearth-demo.db --port 18789
    HEARTH_API_URL=http://127.0.0.1:18789 HEARTH_ENGINE_URL=http://127.0.0.1:18789 \
        python -m hearth.dashboard --port 18080

Serves the API contract (/health, /v1/ledger, /v1/tasks, /v1/gateway_calls, /v1/adapters, /v1/bench) and the Engine
contract (/v1/gpus, /v1/jobs) on one port. A simulator keeps adding demo tasks, wiggles GPU load and makes the
training job yield to a "foreign" process now and then, so the page moves like it will on the day.
"""
from __future__ import annotations

import argparse
import math
import random
import threading
import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI

from hearth.common import config, db, pricing

from .seed import make_gateway_call, make_task


class Sim:
    def __init__(self, path: Path, simulate: bool):
        self.conn = db.connect(path)
        self.lock = threading.Lock()
        self.rng = random.Random(11)
        self.t0 = time.time()
        self.simulate = simulate

    def q(self, sql: str, params=()) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def live_kinds(self) -> dict[str, str]:
        return {r["kind"]: r["id"] for r in self.q("SELECT id, kind FROM adapters WHERE status='live'")}

    def yielded(self) -> bool:
        return self.simulate and (time.time() - self.t0) % 45 > 33  # 12s of every 45s a foreign job grabs GPU1

    def tick(self) -> None:
        now = time.time()
        live = self.live_kinds()
        with self.lock:
            if self.rng.random() < 0.75:
                row = make_task(self.rng, now, live)
                table = "tasks"
            else:
                row = make_gateway_call(self.rng, now, live)
                table = "gateway_calls"
            db.insert(self.conn, table, row)
            job = self.conn.execute("SELECT * FROM jobs WHERE status IN ('running','yielded') LIMIT 1").fetchone()
            if job:
                status = "yielded" if self.yielded() else "running"
                msg = job["message"] or "step 0/480"
                step, total = 0, 480
                try:
                    step, total = (int(x) for x in msg.split(" ")[1].split("/"))
                except (IndexError, ValueError):
                    pass
                if status == "running":
                    step = min(total, step + 3)
                loss = 2.1 * math.exp(-step / 160) + 0.35
                note = "yielded: foreign process on GPU1, checkpoint saved" if status == "yielded" else f"loss {loss:.2f}"
                if step >= total:  # finish, then start the next kind so the demo keeps moving
                    db.update(self.conn, "jobs", "id", job["id"], {
                        "status": "done", "ended": now, "message": f"step {total}/{total} · exam queued"})
                    nxt = self.rng.choice(["review", "locate", "docstring", "test_stub"])
                    db.insert(self.conn, "jobs", {
                        "id": db.new_id("demo_job"), "kind": f"train:{nxt}", "gpu": config.TRAIN_GPU,
                        "status": "running", "started": now, "gpu_seconds": 0, "message": "step 0/360 · loss 2.45"})
                else:
                    db.update(self.conn, "jobs", "id", job["id"],
                              {"status": status, "message": f"step {step}/{total} · {note}",
                               "gpu_seconds": (job["gpu_seconds"] or 0) + (2.5 if status == "running" else 0)})

    def run(self) -> None:
        while True:
            time.sleep(self.rng.uniform(1.6, 3.4))
            try:
                self.tick()
            except Exception as e:  # keep the demo alive no matter what
                print("sim error:", e)

    def gpus(self) -> list[dict]:
        t = time.time()
        out = []
        yielded = self.yielded()
        training = bool(self.q("SELECT 1 FROM jobs WHERE status='running' LIMIT 1"))
        for i in range(8):
            wobble = math.sin(t / 3 + i) * 6
            if i == config.SERVE_GPU:
                util, mem, foreign, ours = 38 + wobble * 2 + self.rng.uniform(0, 20), 41200, 0, 1
            elif i == config.TRAIN_GPU:
                if yielded:
                    util, mem, foreign, ours = 71 + wobble, 30800, 1, 0
                elif training:
                    util, mem, foreign, ours = 92 + wobble / 2, 22600, 0, 1
                else:
                    util, mem, foreign, ours = 0, 1200, 0, 0
            else:
                busy = i in (2, 3, 5)
                util = (78 + wobble * 2) if busy else 0
                mem, foreign, ours = (39000 + i * 900) if busy else 4, (1 if busy else 0), 0
            u = int(max(0, min(100, util)))
            out.append({"idx": i, "util": u, "mem_used_mb": int(mem), "mem_total_mb": 49140, "foreign_procs": foreign,
                        "hearth_procs": ours, "idle": u < 5, "allowed": i in config.ALLOWED_GPUS})
        return out


def ledger(sim: Sim) -> dict:
    now = time.time()
    lt = time.localtime(now)
    since = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, 0, 0, 0, 0, 0, -1))
    since = min(since, now - 7 * 3600)  # demo data spans the last ~6.5h even just after midnight
    tasks = sim.q("SELECT * FROM tasks WHERE ts >= ?", (since,))
    calls = sim.q("SELECT * FROM gateway_calls WHERE ts >= ?", (since,))
    jobs = sim.q("SELECT gpu_seconds FROM jobs WHERE started >= ?", (since,))
    by_kind: dict[str, dict] = {}
    by_client: dict[str, dict] = {}

    def add(bucket: dict, key: str, usd: float, tokens: int) -> None:
        b = bucket.setdefault(key, {"n": 0, "tokens_saved": 0, "usd_saved": 0.0})
        b["n"] += 1
        b["tokens_saved"] += tokens
        b["usd_saved"] += usd

    for t in tasks:
        add(by_kind, t["kind"], t["est_usd_saved"], t["est_frontier_tokens_saved"])
        add(by_client, t["client"], t["est_usd_saved"], t["est_frontier_tokens_saved"])
    for c in calls:
        if c["route"] == "local":
            tok = c["input_tokens"] + c["output_tokens"]
            add(by_kind, c["kind"] or "other", c["est_usd_saved"], tok)
            add(by_client, c["client"], c["est_usd_saved"], tok)
    gpu_s = sum(t["gpu_seconds"] or 0 for t in tasks) + sum(j["gpu_seconds"] or 0 for j in jobs)
    d_usd = sum(t["est_usd_saved"] for t in tasks)
    g_usd = sum(c["est_usd_saved"] for c in calls)
    return {
        "since_ts": since,
        "delegated_tasks": len(tasks),
        "delegated_tokens_saved": sum(t["est_frontier_tokens_saved"] for t in tasks),
        "delegated_usd_saved": d_usd,
        "gateway_calls": len(calls),
        "gateway_local": sum(1 for c in calls if c["route"] == "local"),
        "gateway_fallback": sum(1 for c in calls if c["route"] == "fallback"),
        "gateway_usd_spent": sum(c["usd"] for c in calls),
        "gateway_usd_saved": g_usd,
        "gpu_seconds": gpu_s,
        "gpu_usd_cost": pricing.gpu_cost(gpu_s),
        "net_usd_saved": d_usd + g_usd - pricing.gpu_cost(gpu_s),
        "by_kind": by_kind,
        "by_client": by_client,
    }


def create_app(sim: Sim) -> FastAPI:
    app = FastAPI(title="Hearth fake API + engine (demo data)")

    @app.get("/health")
    def health():
        return {"ok": True, "demo": True}

    @app.get("/v1/ledger")
    def get_ledger():
        return ledger(sim)

    @app.get("/v1/tasks")
    def tasks(limit: int = 200, kind: str | None = None):
        if kind:
            return sim.q("SELECT * FROM tasks WHERE kind=? ORDER BY ts DESC LIMIT ?", (kind, limit))
        return sim.q("SELECT * FROM tasks ORDER BY ts DESC LIMIT ?", (limit,))

    @app.get("/v1/gateway_calls")
    def calls(limit: int = 200):
        return sim.q("SELECT id, ts, client, model, kind, route, streamed, status, input_tokens, output_tokens, "
                     "cache_read_tokens, cache_write_tokens, usd, est_usd_saved, latency_ms, adapter_id "
                     "FROM gateway_calls ORDER BY ts DESC LIMIT ?", (limit,))

    @app.get("/v1/adapters")
    def adapters():
        return sim.q("SELECT * FROM adapters ORDER BY ts DESC")

    @app.get("/v1/bench")
    def bench():
        return sim.q("SELECT * FROM bench_runs ORDER BY ts DESC")

    @app.get("/v1/gpus")
    def gpus():
        return sim.gpus()

    @app.get("/v1/jobs")
    def jobs():
        return sim.q("SELECT id, kind, gpu, status, started, ended, gpu_seconds, message FROM jobs ORDER BY started DESC")

    return app


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m hearth.dashboard.fake")
    ap.add_argument("--db", required=True)
    ap.add_argument("--port", type=int, default=18789)
    ap.add_argument("--no-sim", action="store_true", help="serve the DB as-is, no live activity")
    args = ap.parse_args()
    path = Path(args.db)
    if path.resolve() == Path(config.DB_PATH).resolve():
        raise SystemExit("the fake server only reads demo DBs, not the real Hearth DB")
    sim = Sim(path, simulate=not args.no_sim)
    if not args.no_sim:
        threading.Thread(target=sim.run, daemon=True).start()
    uvicorn.run(create_app(sim), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
