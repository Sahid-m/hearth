"""Dashboard backend.

Proxies the Hearth API (config.API_URL) and the Engine (config.ENGINE_URL), and folds everything into one
`/api/state` snapshot that the page polls every 2s. Every upstream may be down: each source is fetched with a short
timeout and a failure only marks that source offline, it never breaks the page.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import re
import time
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from hearth.common import config

STATIC = Path(__file__).parent / "static"
BENCH_RESULTS = Path(__file__).resolve().parents[2] / "bench" / "results"
TIMEOUT = httpx.Timeout(1.8, connect=0.8)

# name -> (base url attr, path)
SOURCES: dict[str, tuple[str, str]] = {
    "health": ("api", "/health"),
    "ledger": ("api", "/v1/ledger"),
    "tasks": ("api", "/v1/tasks?limit=200"),
    "gateway_calls": ("api", "/v1/gateway_calls?limit=200"),
    "adapters": ("api", "/v1/adapters"),
    "bench": ("api", "/v1/bench"),
    "gpus": ("engine", "/v1/gpus"),
    "jobs": ("engine", "/v1/jobs"),
}

AGENTS = [("claude-code", "Claude Code"), ("codex", "Codex"), ("opencode", "OpenCode")]
AGENT_LABEL = dict(AGENTS) | {"claude": "Claude Code", "bench": "Bench", "gateway": "Gateway", "unknown": "Unknown"}
N_GPUS = 8
SHADOW_PREFIX = '{"shadow": true'  # gateway shadow evaluations: not user traffic, kept out of the feed


def _base(which: str) -> str:
    return (config.API_URL if which == "api" else config.ENGINE_URL).rstrip("/")


async def fetch_source(client: httpx.AsyncClient, name: str) -> dict:
    which, path = SOURCES[name]
    try:
        r = await client.get(_base(which) + path)
        if r.status_code >= 400:
            return {"ok": False, "error": f"HTTP {r.status_code}", "data": None}
        return {"ok": True, "data": r.json()}
    except (httpx.HTTPError, ValueError) as e:
        return {"ok": False, "error": type(e).__name__, "data": None}


async def fetch_all() -> dict[str, dict]:
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        results = await asyncio.gather(*(fetch_source(client, n) for n in SOURCES))
    return dict(zip(SOURCES, results))


# ---------------------------------------------------------------- normalisation (pure, unit-tested)

def _rows(data: Any) -> list[dict]:
    """Accept a bare list or a {items|rows|runs|data|tasks|calls|...: [...]} envelope."""
    if isinstance(data, list):
        return [r for r in data if isinstance(r, dict)]
    if isinstance(data, dict):
        for k in ("items", "rows", "runs", "data", "results", "tasks", "calls", "gateway_calls", "adapters",
                  "gpus", "jobs", "bench"):
            if isinstance(data.get(k), list):
                return [r for r in data[k] if isinstance(r, dict)]
    return []


def _num(v: Any, default: float = 0.0) -> float:
    try:
        if v is None:
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def _pick(d: dict, *keys: str, default: float | None = None) -> float | None:
    for k in keys:
        if isinstance(d, dict) and d.get(k) is not None:
            return _num(d[k])
    return default


def _start_of_today() -> float:
    now = dt.datetime.now()
    return dt.datetime(now.year, now.month, now.day).timestamp()


def agent_key(client: str | None) -> str:
    c = (client or "unknown").lower()
    if c.startswith("claude"):
        return "claude-code"
    if c.startswith("codex"):
        return "codex"
    if c.startswith("opencode"):
        return "opencode"
    return c


def gateway_tokens_saved(call: dict) -> int:
    if call.get("route") != "local":
        return 0
    return int(_num(call.get("input_tokens")) + _num(call.get("output_tokens"))
               + _num(call.get("cache_read_tokens")) + _num(call.get("cache_write_tokens")))


def build_feed(tasks: list[dict], calls: list[dict], limit: int = 30) -> list[dict]:
    feed = []
    for t in tasks:
        feed.append({
            "id": str(t.get("id") or t.get("task_id") or ""),
            "ts": _num(t.get("ts")),
            "agent": agent_key(t.get("client")),
            "kind": t.get("kind") or "other",
            "route": "delegate",
            "specialist": bool(t.get("adapter_id")) or str(t.get("model") or "").startswith("spec-"),
            "tokens_saved": int(_num(t.get("est_frontier_tokens_saved"))),
            "usd_saved": _num(t.get("est_usd_saved")),
            "latency_ms": t.get("latency_ms"),
            "error": bool(t.get("error")),
        })
    for c in calls:
        feed.append({
            "id": str(c.get("id") or ""),
            "ts": _num(c.get("ts")),
            "agent": agent_key(c.get("client")),
            "kind": c.get("kind") or "chat",
            "route": c.get("route") or "passthrough",
            "specialist": bool(c.get("adapter_id")),
            "tokens_saved": gateway_tokens_saved(c),
            "usd_saved": _num(c.get("est_usd_saved")),
            "latency_ms": c.get("latency_ms"),
            "error": False,
        })
    feed.sort(key=lambda r: r["ts"], reverse=True)
    for r in feed:
        r["agent_label"] = AGENT_LABEL.get(r["agent"], r["agent"].title())
    return feed[:limit]


def _breakdown_from_ledger(d: Any) -> dict[str, dict] | None:
    """Ledger by_client/by_kind inner shape is loose; accept it only if it has recognisable money keys."""
    if not isinstance(d, dict) or not d:
        return None
    out = {}
    for key, v in d.items():
        if not isinstance(v, dict):
            return None
        usd = _pick(v, "usd_saved", "est_usd_saved", "delegated_usd_saved", "net_usd_saved", "usd")
        if usd is None:
            return None
        out[key] = {
            "usd": usd,
            "tokens": int(_pick(v, "tokens_saved", "est_frontier_tokens_saved", "delegated_tokens_saved", "tokens",
                                default=0) or 0),
            "n": int(_pick(v, "n", "count", "tasks", "calls", default=0) or 0),
        }
    return out


def _breakdown_from_rows(tasks: list[dict], calls: list[dict], field: str, since: float) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for t in tasks:
        if _num(t.get("ts")) < since:
            continue
        key = agent_key(t.get("client")) if field == "client" else (t.get("kind") or "other")
        b = out.setdefault(key, {"usd": 0.0, "tokens": 0, "n": 0})
        b["usd"] += _num(t.get("est_usd_saved"))
        b["tokens"] += int(_num(t.get("est_frontier_tokens_saved")))
        b["n"] += 1
    for c in calls:
        if _num(c.get("ts")) < since or c.get("route") != "local":
            continue
        key = agent_key(c.get("client")) if field == "client" else (c.get("kind") or "other")
        b = out.setdefault(key, {"usd": 0.0, "tokens": 0, "n": 0})
        b["usd"] += _num(c.get("est_usd_saved"))
        b["tokens"] += gateway_tokens_saved(c)
        b["n"] += 1
    return out


def build_hero(ledger: dict | None, tasks: list[dict], calls: list[dict]) -> dict:
    since = _num((ledger or {}).get("since_ts"), _start_of_today()) if ledger else _start_of_today()
    today_calls = [c for c in calls if _num(c.get("ts")) >= since]
    local_tokens = sum(gateway_tokens_saved(c) for c in today_calls)
    if ledger:
        d_usd = _num(ledger.get("delegated_usd_saved"))
        d_tok = int(_num(ledger.get("delegated_tokens_saved")))
        d_n = int(_num(ledger.get("delegated_tasks")))
        r_usd = _num(ledger.get("gateway_usd_saved"))
        r_tok = int(_pick(ledger, "gateway_tokens_saved", default=local_tokens) or 0)
        n_calls = int(_num(ledger.get("gateway_calls")))
        n_local = int(_num(ledger.get("gateway_local")))
        n_fallback = int(_num(ledger.get("gateway_fallback")))
        gpu_usd = _num(ledger.get("gpu_usd_cost"))
        gpu_s = _num(ledger.get("gpu_seconds"))
        net = _pick(ledger, "net_usd_saved", default=d_usd + r_usd - gpu_usd)
    else:
        today_tasks = [t for t in tasks if _num(t.get("ts")) >= since]
        d_usd = sum(_num(t.get("est_usd_saved")) for t in today_tasks)
        d_tok = sum(int(_num(t.get("est_frontier_tokens_saved"))) for t in today_tasks)
        d_n = len(today_tasks)
        r_usd = sum(_num(c.get("est_usd_saved")) for c in today_calls)
        r_tok = local_tokens
        n_calls = len(today_calls)
        n_local = sum(1 for c in today_calls if c.get("route") == "local")
        n_fallback = sum(1 for c in today_calls if c.get("route") == "fallback")
        gpu_s = sum(_num(t.get("gpu_seconds")) for t in today_tasks)
        gpu_usd = 0.0
        net = d_usd + r_usd
    return {
        "since_ts": since,
        "net_usd": net or 0.0,
        "tokens_saved": d_tok + r_tok,
        "delegate": {"usd": d_usd, "tokens": d_tok, "n": d_n},
        "replace": {"usd": r_usd, "tokens": r_tok, "n_local": n_local, "n_fallback": n_fallback, "n_calls": n_calls},
        "gpu_usd": gpu_usd,
        "gpu_seconds": gpu_s,
        "from_ledger": bool(ledger),
    }


def build_agents(ledger: dict | None, tasks: list[dict], calls: list[dict], since: float) -> list[dict]:
    src = _breakdown_from_ledger((ledger or {}).get("by_client")) or _breakdown_from_rows(tasks, calls, "client", since)
    merged: dict[str, dict] = {}
    for k, v in src.items():
        key = agent_key(k)
        b = merged.setdefault(key, {"usd": 0.0, "tokens": 0, "n": 0})
        for f in b:
            b[f] += v[f]
    return [{"key": k, "label": label, **merged.get(k, {"usd": 0.0, "tokens": 0, "n": 0})} for k, label in AGENTS]


def build_kinds(ledger: dict | None, tasks: list[dict], calls: list[dict], since: float) -> list[dict]:
    src = _breakdown_from_ledger((ledger or {}).get("by_kind")) or _breakdown_from_rows(tasks, calls, "kind", since)
    kinds = [{"kind": k, **v} for k, v in src.items() if v["n"] or v["usd"]]
    kinds.sort(key=lambda r: (r["usd"], r["tokens"]), reverse=True)
    return kinds


_PROGRESS = re.compile(r"(\d+)\s*/\s*(\d+)")


def parse_progress(job: dict) -> float | None:
    for key in ("progress",):
        if job.get(key) is not None:
            p = _num(job[key])
            return max(0.0, min(1.0, p / 100 if p > 1 else p))
    m = _PROGRESS.search(str(job.get("message") or ""))
    if m and int(m.group(2)) > 0:
        return max(0.0, min(1.0, int(m.group(1)) / int(m.group(2))))
    if job.get("status") == "done":
        return 1.0
    return None


def pick_job(jobs: list[dict]) -> dict | None:
    if not jobs:
        return None
    active = [j for j in jobs if j.get("status") in ("running", "yielded", "queued")]
    pool = active or jobs
    job = max(pool, key=lambda j: _num(j.get("started"), 0) or _num(j.get("ended"), 0))
    now = time.time()
    started = _num(job.get("started"), 0) or None
    ended = _num(job.get("ended"), 0) or None
    return {
        "id": job.get("id"),
        "kind": job.get("kind") or "job",
        "target": str(job.get("kind") or "").split(":", 1)[-1],
        "gpu": job.get("gpu"),
        "status": job.get("status") or "unknown",
        "message": job.get("message") or "",
        "progress": parse_progress(job),
        "elapsed_s": ((ended or now) - started) if started else None,
        "gpu_seconds": _num(job.get("gpu_seconds")),
        "active": job in active,
    }


def build_gpus(gpus: list[dict] | None, jobs: list[dict]) -> list[dict]:
    active = {}
    for j in jobs:
        if j.get("gpu") is not None and j.get("status") in ("running", "yielded"):
            active[int(j["gpu"])] = j.get("status")
    by_idx = {int(g.get("idx", g.get("index", -1))): g for g in (gpus or [])}
    count = max(N_GPUS, (max(by_idx) + 1) if by_idx else 0)
    out = []
    for i in range(count):
        g = by_idx.get(i)
        ours = i in config.ALLOWED_GPUS if g is None else bool(g.get("allowed", i in config.ALLOWED_GPUS))
        if i == config.SERVE_GPU:
            role = "serving"
        elif i == config.TRAIN_GPU:
            role = {"running": "training", "yielded": "yielded"}.get(active.get(i, ""), "idle")
        else:
            role = "not ours"
        if g is None:
            out.append({"idx": i, "online": False, "ours": ours, "role": role, "util": None, "mem_used_mb": None,
                        "mem_total_mb": None, "foreign_procs": 0, "hearth_procs": 0})
            continue
        out.append({
            "idx": i, "online": True, "ours": ours, "role": role,
            "util": int(_num(g.get("util"))),
            "mem_used_mb": int(_num(g.get("mem_used_mb"))),
            "mem_total_mb": int(_num(g.get("mem_total_mb"))) or None,
            "foreign_procs": int(_num(g.get("foreign_procs"))),
            "hearth_procs": int(_num(g.get("hearth_procs"))),
        })
    return out


def build_adapters(adapters: list[dict]) -> list[dict]:
    order = {"live": 0, "passed": 1, "candidate": 2, "failed": 3, "retired": 4}
    out = []
    for a in adapters:
        out.append({
            "id": a.get("id"), "kind": a.get("kind") or "other", "status": a.get("status") or "candidate",
            "base": a.get("base") or "", "n_train": int(_num(a.get("n_train"))), "n_test": int(_num(a.get("n_test"))),
            "exam": _pick(a, "exam_pass_rate"), "teacher": _pick(a, "teacher_pass_rate"),
            "base_rate": _pick(a, "base_pass_rate"), "threshold": _pick(a, "threshold"), "ts": _num(a.get("ts")),
        })
    # newest per (kind, status) first, live first
    out.sort(key=lambda r: (order.get(r["status"], 9), -r["ts"]))
    return out


def _tokens(r: dict) -> int:
    return int(_num(r.get("frontier_input_tokens")) + _num(r.get("frontier_output_tokens"))
               + _num(r.get("cache_read_tokens")) + _num(r.get("cache_write_tokens")))


def build_bench(rows: list[dict]) -> dict | None:
    rows = [r for r in rows if r.get("run_group") and r.get("agent") and r.get("mode")]
    if not rows:
        return None
    latest: dict[str, float] = {}
    for r in rows:
        latest[r["run_group"]] = max(latest.get(r["run_group"], 0), _num(r.get("ts")))
    # prefer the newest group that has both modes
    groups = sorted(latest, key=lambda g: latest[g], reverse=True)
    group = next((g for g in groups if {"baseline", "hearth"} <= {r["mode"] for r in rows if r["run_group"] == g}),
                 groups[0])
    grows = [r for r in rows if r["run_group"] == group]
    agents = []
    order = [a for a, _ in AGENTS]
    for agent in sorted({agent_key(r["agent"]) for r in grows}, key=lambda a: order.index(a) if a in order else 9):
        arows = [r for r in grows if agent_key(r["agent"]) == agent]
        per: dict[str, dict] = {}
        tasks_both = {r["task"] for r in arows if r["mode"] == "baseline"} & {r["task"] for r in arows if r["mode"] == "hearth"}
        for mode in ("baseline", "hearth"):
            mrows = [r for r in arows if r["mode"] == mode]
            if not mrows:
                per[mode] = None
                continue
            # mean per task (tolerates repeats), summed over the tasks both modes ran (or all, if only one mode)
            scope = tasks_both or {r["task"] for r in mrows}
            tok = usd = wall = 0.0
            ok = n = deleg = 0
            for task in scope:
                trs = [r for r in mrows if r["task"] == task]
                if not trs:
                    continue
                tok += sum(_tokens(r) for r in trs) / len(trs)
                usd += sum(_num(r.get("usd")) for r in trs) / len(trs)
                wall += sum(_num(r.get("wall_s")) for r in trs) / len(trs)
                deleg += sum(int(_num(r.get("delegations"))) for r in trs)
                ok += sum(1 for r in trs if r.get("success") in (1, True))
                n += len(trs)
            per[mode] = {"tokens": int(tok), "usd": usd, "wall_s": wall, "success": ok, "n": n, "delegations": deleg}
        b, h = per.get("baseline"), per.get("hearth")

        def pct(key: str) -> float | None:
            if not b or not h or not b[key]:
                return None
            return 1 - h[key] / b[key]

        agents.append({"agent": agent, "label": AGENT_LABEL.get(agent, agent), "baseline": b, "hearth": h,
                       "usd_reduction": pct("usd"), "token_reduction": pct("tokens"), "tasks": len(tasks_both)})
    return {"group": group, "ts": latest[group], "agents": agents}


def local_bench_rows() -> list[dict]:
    """Fallback when the API is unreachable: the newest bench/results/*.json on this machine."""
    try:
        files = sorted(BENCH_RESULTS.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for f in files:
            data = json.loads(f.read_text())
            rows = _rows(data)
            if rows:
                return rows
    except (OSError, ValueError):
        pass
    return []


def normalize(raw: dict[str, dict], bench_fallback: list[dict] | None = None) -> dict:
    def data(name: str):
        src = raw.get(name) or {}
        return src.get("data") if src.get("ok") else None

    api_ok = any((raw.get(n) or {}).get("ok") for n in ("health", "ledger", "tasks", "gateway_calls", "adapters"))
    engine_ok = any((raw.get(n) or {}).get("ok") for n in ("gpus", "jobs"))
    ledger = data("ledger") if isinstance(data("ledger"), dict) else None
    tasks = _rows(data("tasks"))
    calls = [c for c in _rows(data("gateway_calls")) if not str(c.get("rj") or "").startswith(SHADOW_PREFIX)]
    jobs = _rows(data("jobs"))
    gpus_raw = data("gpus")
    hero = build_hero(ledger, tasks, calls)
    bench_rows = _rows(data("bench"))
    bench_source = "api"
    if not bench_rows and bench_fallback:
        bench_rows, bench_source = bench_fallback, "local"
    bench = build_bench(bench_rows)
    if bench:
        bench["source"] = bench_source
    return {
        "ts": time.time(),
        "online": {"api": api_ok, "engine": engine_ok},
        "hero": hero,
        "gpus": build_gpus(_rows(gpus_raw) if gpus_raw is not None else None, jobs),
        "agents": build_agents(ledger, tasks, calls, hero["since_ts"]),
        "kinds": build_kinds(ledger, tasks, calls, hero["since_ts"]),
        "adapters": build_adapters(_rows(data("adapters"))),
        "job": pick_job(jobs),
        "feed": build_feed(tasks, calls),
        "bench": bench,
        "config": {"serve_gpu": config.SERVE_GPU, "train_gpu": config.TRAIN_GPU},
    }


# ---------------------------------------------------------------- app

def create_app() -> FastAPI:
    app = FastAPI(title="Hearth dashboard", docs_url=None, redoc_url=None)

    @app.get("/api/state")
    async def state() -> JSONResponse:
        raw = await fetch_all()
        fallback = None if (raw["bench"].get("ok") and _rows(raw["bench"]["data"])) else local_bench_rows()
        return JSONResponse(normalize(raw, fallback), headers={"Cache-Control": "no-store"})

    @app.get("/api/raw/{name}")
    async def raw_source(name: str) -> JSONResponse:
        if name not in SOURCES:
            return JSONResponse({"ok": False, "error": "unknown source"}, status_code=404)
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            return JSONResponse(await fetch_source(client, name), headers={"Cache-Control": "no-store"})

    @app.get("/healthz")
    async def healthz() -> dict:
        return {"ok": True}

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
