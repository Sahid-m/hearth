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
import json
import math
import random
import re
import threading
import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI

from hearth.common import config, db, pricing

from .seed import make_gateway_call, make_task

DEMO_PID = 4242


class Sim:
    def __init__(self, path: Path, simulate: bool):
        self.conn = db.connect(path)
        self.lock = threading.Lock()
        self.rng = random.Random(11)
        self.t0 = time.time()
        self.simulate = simulate
        self.prog: dict[str, list] = {}
        self.force_yield = False

    def q(self, sql: str, params=()) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def live_kinds(self) -> dict[str, str]:
        return {r["kind"]: r["id"] for r in self.q("SELECT id, kind FROM adapters WHERE status='live'")}

    def yielded(self) -> bool:
        if self.force_yield:
            return True
        return self.simulate and (time.time() - self.t0) % 45 > 33  # 12s of every 45s a foreign job grabs GPU1

    # Training progress lives in memory, like the trainer's status.json does for the real engine.
    def _prog(self, job) -> list:
        if job["id"] not in self.prog:
            step, total, loss = 0, 480, None
            try:
                saved = json.loads(job["args_json"] or "{}").get("_demo_progress")
            except (ValueError, AttributeError):
                saved = None
            if saved:
                self.prog[job["id"]] = list(saved)
                return self.prog[job["id"]]
            m = re.search(r"(\d+)\s*/\s*(\d+)", job["message"] or "")
            if m:
                step, total = int(m.group(1)), int(m.group(2))
            lm = re.search(r"loss\s*([0-9.]+)", job["message"] or "")
            loss = float(lm.group(1)) if lm else None
            self.prog[job["id"]] = [step, total, loss]
        return self.prog[job["id"]]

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
            if not job:
                return
            prog = self._prog(job)
            status = "yielded" if self.yielded() else "running"
            if status == "running":
                prog[0] = min(prog[1], prog[0] + 3)
                prog[2] = round(2.1 * math.exp(-prog[0] / 160) + 0.35 + self.rng.uniform(-0.006, 0.006), 4)
            if prog[0] >= prog[1]:  # finish, then start the next kind so the demo keeps moving
                db.update(self.conn, "jobs", "id", job["id"], {"status": "done", "ended": now, "message": "done"})
                nxt = self.rng.choice(["review", "locate", "docstring", "test_stub"])
                jid = db.new_id("demo_job")
                db.insert(self.conn, "jobs", {"id": jid, "kind": f"train:{nxt}", "gpu": config.TRAIN_GPU,
                                              "status": "running", "started": now, "gpu_seconds": 0,
                                              "args_json": json.dumps({"kind": nxt, "max_steps": 360}),
                                              "message": "training"})
                self.prog[jid] = [0, 360, 2.45]
                return
            msg = (f"stepped aside for pid {DEMO_PID} (demo-foreign simulation); checkpoint saved; "
                   "resumes after 30s idle") if status == "yielded" else "training"
            args = json.loads(job["args_json"] or "{}")
            args["_demo_progress"] = prog
            db.update(self.conn, "jobs", "id", job["id"], {
                "status": status, "message": msg, "args_json": json.dumps(args),
                "gpu_seconds": (job["gpu_seconds"] or 0) + (2.5 if status == "running" else 0)})

    def run(self) -> None:
        while True:
            time.sleep(self.rng.uniform(1.6, 3.4))
            try:
                self.tick()
            except Exception as e:  # keep the demo alive no matter what
                print("sim error:", e)

    def jobs(self, limit: int = 100) -> list[dict]:
        """Same shape as hearth.engine.core.Engine._job_out: JobInfo + progress extras."""
        out = []
        for row in self.q("SELECT * FROM jobs ORDER BY started DESC LIMIT ?", (limit,)):
            step, total, loss = self._prog(row)
            if row["status"] == "done":
                step = total
            remaining = max(0, total - step)
            prog = {"step": step, "total_steps": total, "loss": loss,
                    "eta_s": round(remaining * 2.6, 1) if row["status"] == "running" else None}
            d = {"id": row["id"], "kind": row["kind"], "gpu": row["gpu"], "status": row["status"],
                 "started": row["started"], "ended": row["ended"], "gpu_seconds": row["gpu_seconds"] or 0.0,
                 "message": row["message"],
                 "progress": prog, "progress_frac": min(1.0, step / total) if total else None,
                 "trainer_state": {"running": "training", "yielded": "checkpointed", "done": "done"}.get(row["status"]),
                 "pid": 50123 if row["status"] == "running" else None, "ckpt": None, "log_path": None,
                 "args": {k: v for k, v in json.loads(row["args_json"] or "{}").items() if not k.startswith("_demo")},
                 "stopping": False}
            if row["status"] in ("queued", "yielded"):
                d["gpu_idle_for_s"] = 0.0
            out.append(d)
        return out

    def gpus(self) -> list[dict]:
        """Same shape as hearth.engine.core.Engine.gpus: GpuState + foreign/hearth labels and idle extras."""
        t = time.time()
        out = []
        yielded = self.yielded()
        training = bool(self.q("SELECT 1 FROM jobs WHERE status='running' LIMIT 1"))
        for i in range(8):
            wobble = math.sin(t / 3 + i) * 6
            foreign: list[str] = []
            hearth: list[str] = []
            demo = False
            if i == config.SERVE_GPU:
                util, mem = 38 + wobble * 2 + self.rng.uniform(0, 20), 41200
                hearth = ["vllm"]
            elif i == config.TRAIN_GPU:
                if yielded:
                    util, mem, demo = 71 + wobble, 30800, True
                    foreign = [f"pid {DEMO_PID} (demo-foreign simulation)"]
                elif training:
                    util, mem = 92 + wobble / 2, 22600
                    hearth = ["trainer"]
                else:
                    util, mem = 0, 1200
            else:
                busy = i in (2, 3, 5)
                util = (78 + wobble * 2) if busy else 0
                mem = (39000 + i * 900) if busy else 4
                foreign = [f"pid {31000 + i} ({['alice', 'bob', 'chen'][i % 3]})"] if busy else []
            u = int(max(0, min(100, util)))
            reason = ("foreign: " + ", ".join(foreign)) if foreign else None
            out.append({"idx": i, "util": u, "mem_used_mb": int(mem), "mem_total_mb": 49140,
                        "foreign_procs": len(foreign), "hearth_procs": len(hearth),
                        "idle": u < 5 and not foreign, "allowed": i in config.ALLOWED_GPUS,
                        "foreign": foreign, "hearth": hearth, "demo_foreign": demo,
                        "idle_for_s": 0.0 if (foreign or hearth or u >= 5) else round(t - self.t0, 1),
                        "busy_reason": reason, "train_gpu": i == config.TRAIN_GPU, "stale": False})
        return out


def ledger(sim: Sim, since: float | None = None) -> dict:
    now = time.time()
    if since is None:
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
        return {"ok": True, "demo": True, "vllm": "up", "models": ["helper", "spec-commit_msg"]}

    @app.get("/v1/ledger")
    def get_ledger(since: float | None = None):
        return ledger(sim, since)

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
    def bench(run_group: str | None = None):
        if not run_group:
            latest = sim.q("SELECT run_group FROM bench_runs ORDER BY ts DESC LIMIT 1")
            run_group = latest[0]["run_group"] if latest else None
        return {"run_group": run_group,
                "runs": sim.q("SELECT * FROM bench_runs WHERE run_group=? ORDER BY ts ASC", (run_group,))}

    @app.get("/v1/bench/groups")
    def bench_groups():
        return sim.q("SELECT run_group, MIN(ts) AS started, MAX(ts) AS ended, COUNT(*) AS n FROM bench_runs "
                     "GROUP BY run_group ORDER BY ended DESC")

    @app.get("/v1/gpus")
    def gpus():
        return sim.gpus()

    @app.get("/v1/jobs")
    def jobs():
        return sim.jobs()

    return app


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m hearth.dashboard.fake")
    ap.add_argument("--db", required=True)
    ap.add_argument("--port", type=int, default=18789)
    ap.add_argument("--no-sim", action="store_true", help="serve the DB as-is, no live activity")
    ap.add_argument("--yield", dest="force_yield", action="store_true",
                    help="keep GPU1 occupied by the simulated foreign job (to check the yielded state)")
    args = ap.parse_args()
    path = Path(args.db)
    if path.resolve() == Path(config.DB_PATH).resolve():
        raise SystemExit("the fake server only reads demo DBs, not the real Hearth DB")
    sim = Sim(path, simulate=not args.no_sim)
    sim.force_yield = args.force_yield
    if not args.no_sim:
        threading.Thread(target=sim.run, daemon=True).start()
    uvicorn.run(create_app(sim), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
