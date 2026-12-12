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

from hearth.common import config, pricing

STATIC = Path(__file__).parent / "static"
BENCH_RESULTS = Path(__file__).resolve().parents[2] / "bench" / "results"
TIMEOUT = httpx.Timeout(1.8, connect=0.8)

# name -> (base url attr, path)
SOURCES: dict[str, tuple[str, str]] = {
    "health": ("api", "/health"),
    "ledger": ("api", "/v1/ledger"),
    "tasks": ("api", "/v1/tasks?limit=1000"),
    "gateway_calls": ("api", "/v1/gateway_calls?limit=1000"),
    "adapters": ("api", "/v1/adapters"),
    "bench": ("api", "/v1/bench"),
    "gpus": ("engine", "/v1/gpus"),
    "jobs": ("engine", "/v1/jobs"),
}

AGENTS = [("claude-code", "Claude Code"), ("codex", "Codex"), ("opencode", "OpenCode")]
AGENT_LABEL = dict(AGENTS) | {"claude": "Claude Code", "bench": "Bench", "gateway": "Gateway", "unknown": "Other"}
N_GPUS = 8
SHADOW_PREFIX = '{"shadow": true'  # gateway shadow evaluations: not user traffic, kept out of the feed


def _base(which: str) -> str:
    return (config.API_URL if which == "api" else config.ENGINE_URL).rstrip("/")


RANGES = ("today", "1h", "all")


def range_since(rng: str, now: float | None = None) -> float:
    now = now or time.time()
    if rng == "1h":
        return now - 3600
    if rng == "all":
        return 0.0
    return _start_of_today()


async def fetch_source(client: httpx.AsyncClient, name: str, params: dict | None = None) -> dict:
    which, path = SOURCES[name]
    try:
        r = await client.get(_base(which) + path, params=params)
        if r.status_code >= 400:
            return {"ok": False, "error": f"HTTP {r.status_code}", "data": None}
        return {"ok": True, "data": r.json()}
    except (httpx.HTTPError, ValueError) as e:
        return {"ok": False, "error": type(e).__name__, "data": None}


LIVE_SOURCES = [n for n in SOURCES if n != "bench"]  # bench is fetched per run group, only for the Bench view
DEFAULT_BENCH_GROUP = "opencode-r2-mini"


async def fetch_all(since: float | None = None, names: list[str] | None = None) -> dict[str, dict]:
    names = names or LIVE_SOURCES
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        results = await asyncio.gather(*(
            fetch_source(client, n, {"since": since} if (n == "ledger" and since is not None) else None)
            for n in names))
    return dict(zip(names, results))


def choose_bench_group(groups: list[str], requested: str | None = None) -> str | None:
    """requested (if it exists) > HEARTH_DASH_BENCH_GROUP > opencode-r2-mini > newest (None = API default)."""
    import os
    for cand in (requested, os.environ.get("HEARTH_DASH_BENCH_GROUP"), DEFAULT_BENCH_GROUP):
        if cand and cand in groups:
            return cand
    return groups[0] if groups else None


async def fetch_bench(requested: str | None = None) -> tuple[dict, list[str], str | None]:
    """(raw bench source, available groups newest first, chosen group)."""
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        try:
            r = await client.get(_base("api") + "/v1/bench/groups")
            r.raise_for_status()
            groups = [g.get("run_group") for g in _rows(r.json()) if g.get("run_group")]
        except (httpx.HTTPError, ValueError):
            groups = []
        chosen = choose_bench_group(groups, requested)
        src = await fetch_source(client, "bench", {"run_group": chosen} if chosen else None)
    return src, groups, chosen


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
            "model": t.get("model") or "helper",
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
            "model": (config.adapter_lora_name(c.get("kind") or "") if c.get("route") == "local" and c.get("kind")
                      else c.get("model") or ""),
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


def build_hero(ledger: dict | None, tasks: list[dict], calls: list[dict], since: float | None = None) -> dict:
    default = _start_of_today() if since is None else since
    since = _num((ledger or {}).get("since_ts"), default) if ledger else default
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
        usd_spent = _num(ledger.get("gateway_usd_spent"))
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
        usd_spent = sum(_num(c.get("usd")) for c in today_calls)
        gpu_s = sum(_num(t.get("gpu_seconds")) for t in today_tasks)
        gpu_usd = pricing.gpu_cost(gpu_s)
        net = d_usd + r_usd - gpu_usd
    return {
        "since_ts": since,
        "net_usd": net or 0.0,
        "tokens_saved": d_tok + r_tok,
        "delegate": {"usd": d_usd, "tokens": d_tok, "n": d_n},
        "replace": {"usd": r_usd, "tokens": r_tok, "n_local": n_local, "n_fallback": n_fallback, "n_calls": n_calls},
        "metered": {"calls": n_calls, "usd": usd_spent,
                    "tokens": int(sum(_num(c.get("input_tokens")) + _num(c.get("output_tokens"))
                                      + _num(c.get("cache_read_tokens")) + _num(c.get("cache_write_tokens"))
                                      for c in today_calls)),
                    "models": sorted({str(c.get("model")) for c in today_calls if c.get("model")})},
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


def _progress_dict(job: dict) -> dict:
    """The engine's `progress` is {step, total_steps, loss, eta_s} (or null); older/other shapes are tolerated."""
    p = job.get("progress")
    return p if isinstance(p, dict) else {}


def _opt_num(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def parse_progress(job: dict) -> float | None:
    """0..1. Prefers the engine's progress_frac, then progress.step/total_steps, then a bare number, then
    "step N/M" in the message text."""
    frac = _opt_num(job.get("progress_frac"))
    if frac is not None:
        return max(0.0, min(1.0, frac))
    prog = _progress_dict(job)
    step, total = _opt_num(prog.get("step")), _opt_num(prog.get("total_steps"))
    if step is not None and total:
        return max(0.0, min(1.0, step / total))
    bare = _opt_num(job.get("progress"))
    if bare is not None:
        return max(0.0, min(1.0, bare / 100 if bare > 1 else bare))
    m = _PROGRESS.search(str(job.get("message") or ""))
    if m and int(m.group(2)) > 0:
        return max(0.0, min(1.0, int(m.group(1)) / int(m.group(2))))
    if job.get("status") == "done":
        return 1.0
    return None


_LOSS = re.compile(r"loss\s*[:=]?\s*([0-9]*\.?[0-9]+)", re.I)
_SIM = re.compile(r"demo-foreign|simulat", re.I)


def parse_step_loss(job: dict) -> tuple[int | None, int | None, float | None]:
    prog = _progress_dict(job)
    step, total, loss = _opt_num(prog.get("step")), _opt_num(prog.get("total_steps")), _opt_num(prog.get("loss"))
    msg = str(job.get("message") or "")
    if step is None or total is None:
        m = _PROGRESS.search(msg)
        if m:
            step = int(m.group(1)) if step is None else step
            total = int(m.group(2)) if total is None else total
    if loss is None:
        m = _LOSS.search(msg)
        loss = float(m.group(1)) if m else None
    return (int(step) if step is not None else None, int(total) if total is not None else None, loss)


def pick_job(jobs: list[dict]) -> dict | None:
    if not jobs:
        return None
    active = [j for j in jobs if j.get("status") in ("running", "yielded", "queued")]
    pool = active or jobs
    job = max(pool, key=lambda j: _num(j.get("started"), 0) or _num(j.get("ended"), 0))
    now = time.time()
    started = _num(job.get("started"), 0) or None
    ended = _num(job.get("ended"), 0) or None
    step, total, loss = parse_step_loss(job)
    prog = _progress_dict(job)
    return {
        "id": job.get("id"),
        "kind": job.get("kind") or "job",
        "target": str(job.get("kind") or "").split(":", 1)[-1],
        "gpu": job.get("gpu"),
        "status": job.get("status") or "unknown",
        "message": job.get("message") or "",
        "progress": parse_progress(job),
        "step": step,
        "total_steps": total,
        "loss": loss,
        "eta_s": _opt_num(prog.get("eta_s")),
        "trainer_state": job.get("trainer_state"),
        "stopping": bool(job.get("stopping")),
        "gpu_idle_for_s": _opt_num(job.get("gpu_idle_for_s")),
        "simulated": job.get("status") == "yielded" and bool(_SIM.search(str(job.get("message") or ""))),
        "elapsed_s": ((ended or now) - started) if started else None,
        "gpu_seconds": _num(job.get("gpu_seconds")),
        "active": job in active,
    }


def _labels(v: Any) -> list[str]:
    return [str(x) for x in v] if isinstance(v, list) else []


def build_gpus(gpus: list[dict] | None, jobs: list[dict]) -> list[dict]:
    jobs_on: dict[int, dict] = {}
    for j in jobs:
        if j.get("gpu") is not None and j.get("status") in ("running", "yielded"):
            jobs_on[int(j["gpu"])] = j
    by_idx = {int(g.get("idx", g.get("index", -1))): g for g in (gpus or [])}
    train_gpu = next((i for i, g in by_idx.items() if g.get("train_gpu") is True), config.TRAIN_GPU)
    serve_gpu = config.SERVE_GPU if config.SERVE_GPU != train_gpu else None
    count = max(N_GPUS, (max(by_idx) + 1) if by_idx else 0)
    out = []
    for i in range(count):
        g = by_idx.get(i)
        ours = i in config.ALLOWED_GPUS if g is None else bool(g.get("allowed", i in config.ALLOWED_GPUS))
        job = jobs_on.get(i)
        demo_foreign = bool(g and g.get("demo_foreign"))
        simulated = False
        if i == serve_gpu:
            role = "serving"
        elif i == train_gpu:
            role = "idle"
            if job and job.get("status") == "running":
                role = "yielded" if job.get("stopping") else "training"
            if (job and job.get("status") == "yielded") or demo_foreign:
                role = "yielded"
            if role == "yielded":
                simulated = demo_foreign or bool(job and _SIM.search(str(job.get("message") or "")))
        else:
            role = "not ours"
        base = {"idx": i, "ours": ours, "role": role, "simulated": simulated, "train_gpu": i == train_gpu}
        if g is None:
            out.append(base | {"online": False, "stale": False, "util": None, "mem_used_mb": None,
                               "mem_total_mb": None, "foreign_procs": 0, "hearth_procs": 0, "foreign": [],
                               "busy_reason": None, "idle_for_s": None})
            continue
        foreign = _labels(g.get("foreign"))
        out.append(base | {
            "online": True,
            "stale": bool(g.get("stale")),
            "util": int(_num(g.get("util"))),
            "mem_used_mb": int(_num(g.get("mem_used_mb"))),
            "mem_total_mb": int(_num(g.get("mem_total_mb"))) or None,
            "foreign_procs": int(_num(g.get("foreign_procs"), len(foreign))),
            "hearth_procs": int(_num(g.get("hearth_procs"), len(_labels(g.get("hearth"))))),
            "foreign": foreign,
            "busy_reason": g.get("busy_reason"),
            "idle_for_s": _opt_num(g.get("idle_for_s")),
        })
    return out


def build_adapters(adapters: list[dict]) -> list[dict]:
    """Normalised adapters, strongest specialist-vs-base multiplier first."""
    out = []
    for a in adapters:
        exam, base = _pick(a, "exam_pass_rate"), _pick(a, "base_pass_rate")
        out.append({
            "id": a.get("id"), "kind": a.get("kind") or "other", "status": a.get("status") or "candidate",
            "base": a.get("base") or "", "n_train": int(_num(a.get("n_train"))), "n_test": int(_num(a.get("n_test"))),
            "exam": exam, "teacher": _pick(a, "teacher_pass_rate"),
            "base_rate": base, "threshold": _pick(a, "threshold"), "ts": _num(a.get("ts")),
            "multiplier": (exam / base) if (exam is not None and base) else None,
        })
    out.sort(key=lambda r: (r["multiplier"] is None, -(r["multiplier"] or 0), -r["ts"]))
    return out


def _tokens(r: dict) -> int:
    return int(_num(r.get("frontier_input_tokens")) + _num(r.get("frontier_output_tokens"))
               + _num(r.get("cache_read_tokens")) + _num(r.get("cache_write_tokens")))


def build_bench(rows: list[dict], prefer: str | None = None) -> dict | None:
    rows = [r for r in rows if r.get("run_group") and r.get("agent") and r.get("mode")]
    if not rows:
        return None
    latest: dict[str, float] = {}
    for r in rows:
        latest[r["run_group"]] = max(latest.get(r["run_group"], 0), _num(r.get("ts")))
    # the requested group if present, else the newest group that has both modes
    groups = sorted(latest, key=lambda g: latest[g], reverse=True)
    group = prefer if prefer in latest else next(
        (g for g in groups if {"baseline", "hearth"} <= {r["mode"] for r in rows if r["run_group"] == g}), groups[0])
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

        per_task = []
        for task in sorted({r["task"] for r in arows}):
            cell: dict = {"task": task}
            for mode in ("baseline", "hearth"):
                trs = [r for r in arows if r["task"] == task and r["mode"] == mode]
                cell[mode] = None if not trs else {
                    "tokens": int(sum(_tokens(r) for r in trs) / len(trs)),
                    "usd": sum(_num(r.get("usd")) for r in trs) / len(trs),
                    "wall_s": sum(_num(r.get("wall_s")) for r in trs) / len(trs),
                    "success": sum(1 for r in trs if r.get("success") in (1, True)), "n": len(trs),
                    "delegations": None if any(r.get("delegations") is None for r in trs)
                    else sum(int(_num(r.get("delegations"))) for r in trs),
                }
            bb, hh = cell["baseline"], cell["hearth"]
            cell["usd_reduction"] = (1 - hh["usd"] / bb["usd"]) if bb and hh and bb["usd"] else None
            cell["token_reduction"] = (1 - hh["tokens"] / bb["tokens"]) if bb and hh and bb["tokens"] else None
            per_task.append(cell)
        agents.append({"agent": agent, "label": AGENT_LABEL.get(agent, agent), "baseline": b, "hearth": h,
                       "usd_reduction": pct("usd"), "token_reduction": pct("tokens"), "tasks": len(tasks_both),
                       "per_task": per_task})
    # Highlights: the strongest per-task wins where Hearth stayed correct (every hearth run passed).
    wins = []
    for a in agents:
        for cell in a["per_task"]:
            h, b = cell["hearth"], cell["baseline"]
            if h and b and h["n"] and h["success"] == h["n"] and (cell["usd_reduction"] or 0) > 0:
                wins.append({"agent": a["agent"], "label": a["label"], **cell})
    wins.sort(key=lambda c: c["usd_reduction"], reverse=True)
    return {"group": group, "ts": latest[group], "agents": agents, "highlights": wins[:3]}


# ---------------------------------------------------------------- time series + KPIs

def _bucketing(since: float, now: float, tasks: list[dict], calls: list[dict], n: int) -> tuple[float, float]:
    stamps = [_num(r.get("ts")) for r in tasks + calls if _num(r.get("ts")) >= max(since, 1)]
    if since <= 0:  # "all": start at the oldest row we hold
        start = min(stamps) if stamps else now - 3600
    elif now - since > 2 * 3600 and stamps:
        # "today": start at the hour of the first activity, so a quiet morning doesn't squash the chart
        first = min(stamps)
        start = max(since, min(first - first % 3600, now - 3600))
    else:
        start = since
    start = min(start, now - 60)
    return start, (now - start) / n


def build_series(tasks: list[dict], calls: list[dict], since: float, now: float | None = None, n: int = 36) -> dict:
    """Per-bucket activity between `since` and now: savings split delegate vs replace, plus counts."""
    now = now or time.time()
    start, width = _bucketing(since, now, tasks, calls, n)
    keys = ("delegate_usd", "replace_usd", "delegate_tokens", "replace_tokens", "tasks", "local", "fallback",
            "calls", "gpu_s")
    out: dict = {k: [0.0] * n for k in keys}
    out["t"] = [start + i * width for i in range(n)]
    out["width_s"] = width

    def idx(ts: float) -> int | None:
        if ts < start or ts > now + 5:
            return None
        return min(n - 1, int((ts - start) / width))

    for t in tasks:
        i = idx(_num(t.get("ts")))
        if i is None or t.get("error"):
            continue
        out["delegate_usd"][i] += _num(t.get("est_usd_saved"))
        out["delegate_tokens"][i] += _num(t.get("est_frontier_tokens_saved"))
        out["tasks"][i] += 1
        out["gpu_s"][i] += _num(t.get("gpu_seconds"))
    for c in calls:
        i = idx(_num(c.get("ts")))
        if i is None:
            continue
        out["calls"][i] += 1
        if c.get("route") == "local":
            out["replace_usd"][i] += _num(c.get("est_usd_saved"))
            out["replace_tokens"][i] += gateway_tokens_saved(c)
            out["local"][i] += 1
            out["gpu_s"][i] += _num(c.get("latency_ms")) / 1000
        elif c.get("route") == "fallback":
            out["fallback"][i] += 1
    oldest = min([_num(r.get("ts")) for r in tasks + calls] or [now])
    out["truncated"] = bool(tasks or calls) and oldest > start + width and (len(tasks) >= 1000 or len(calls) >= 1000)
    return out


def _window(tasks: list[dict], calls: list[dict], since: float) -> dict:
    t = [r for r in tasks if _num(r.get("ts")) >= since and not r.get("error")]
    c = [r for r in calls if _num(r.get("ts")) >= since]
    local = [r for r in c if r.get("route") == "local"]
    usd = sum(_num(r.get("est_usd_saved")) for r in t) + sum(_num(r.get("est_usd_saved")) for r in local)
    gpu_s = sum(_num(r.get("gpu_seconds")) for r in t) + sum(_num(r.get("latency_ms")) / 1000 for r in local)
    return {
        "usd": usd - pricing.gpu_cost(gpu_s),
        "tokens": sum(_num(r.get("est_frontier_tokens_saved")) for r in t) + sum(gateway_tokens_saved(r) for r in local),
        "tasks": len(t),
        "local": len(local),
        "fallback": sum(1 for r in c if r.get("route") == "fallback"),
        "gpu_s": gpu_s,
    }


KPI_PRIORITY = ("net_usd", "tokens", "tasks", "local", "specialists", "gpu_s", "metered")
N_KPIS = 5


def build_kpis(hero: dict, series: dict, tasks: list[dict], calls: list[dict], rng: str,
               now: float | None = None, adapters: list[dict] | None = None) -> dict:
    """All candidate KPIs, plus `order`: the first five that have a positive value (no zero cards)."""
    now = now or time.time()
    win_s = 600 if rng == "1h" else 3600
    w = _window(tasks, calls, now - win_s)
    net = [d + r for d, r in zip(series["delegate_usd"], series["replace_usd"])]
    tok = [d + r for d, r in zip(series["delegate_tokens"], series["replace_tokens"])]
    adapters = adapters or []
    mults = [a["multiplier"] for a in adapters if a.get("multiplier")]
    stamps = sorted(a["ts"] for a in adapters if a.get("ts"))
    spec_spark = [sum(1 for ts in stamps if ts <= t + series["width_s"]) for t in series["t"]]
    kinds = {t.get("kind") for t in tasks if t.get("kind")}
    k = {
        "window_label": "last 10m" if win_s == 600 else "last 1h",
        "net_usd": {"value": hero["net_usd"], "delta": w["usd"], "spark": net},
        "tokens": {"value": hero["tokens_saved"], "delta": w["tokens"], "spark": tok},
        "tasks": {"value": hero["delegate"]["n"], "delta": w["tasks"], "spark": series["tasks"]},
        "local": {"value": hero["replace"]["n_local"], "fallback": hero["replace"]["n_fallback"],
                  "calls": hero["replace"]["n_calls"], "delta": w["local"], "delta_fallback": w["fallback"],
                  "spark": series["local"]},
        "gpu_s": {"value": hero["gpu_seconds"], "usd": hero["gpu_usd"], "delta": w["gpu_s"], "spark": series["gpu_s"]},
        "specialists": {"value": len(adapters), "best_multiplier": max(mults) if mults else None,
                        "kinds": len({a["kind"] for a in adapters}), "spark": spec_spark},
        "metered": {"value": hero["metered"]["calls"], "usd": hero["metered"]["usd"], "delta": _window_calls(calls, now - win_s),
                    "spark": series["calls"]},
        "n_kinds": len(kinds),
    }
    k["order"] = [key for key in KPI_PRIORITY if (k[key]["value"] or 0) > 0][:N_KPIS]
    return k


def _window_calls(calls: list[dict], since: float) -> int:
    return sum(1 for c in calls if _num(c.get("ts")) >= since)


def build_task_rows(tasks: list[dict], since: float, limit: int = 500) -> list[dict]:
    out = []
    for t in sorted(tasks, key=lambda r: _num(r.get("ts")), reverse=True):
        if _num(t.get("ts")) < since:
            continue
        agent = agent_key(t.get("client"))
        out.append({
            "id": t.get("id"), "ts": _num(t.get("ts")), "agent": agent,
            "agent_label": AGENT_LABEL.get(agent, agent.title()), "kind": t.get("kind") or "other",
            "model": t.get("model") or "", "specialist": bool(t.get("adapter_id")) or str(t.get("model") or "").startswith("spec-"),
            "content_tokens": int(_num(t.get("content_tokens"))),
            "tokens_saved": int(_num(t.get("est_frontier_tokens_saved"))), "usd_saved": _num(t.get("est_usd_saved")),
            "latency_ms": t.get("latency_ms"), "feedback_ok": t.get("feedback_ok"),
            "instruction": str(t.get("instruction") or "")[:160], "error": bool(t.get("error")),
        })
        if len(out) >= limit:
            break
    return out


def build_call_rows(calls: list[dict], since: float, limit: int = 500) -> list[dict]:
    out = []
    for c in sorted(calls, key=lambda r: _num(r.get("ts")), reverse=True):
        if _num(c.get("ts")) < since:
            continue
        agent = agent_key(c.get("client"))
        out.append({
            "id": c.get("id"), "ts": _num(c.get("ts")), "agent": agent,
            "agent_label": AGENT_LABEL.get(agent, agent.title()), "model": c.get("model") or "",
            "kind": c.get("kind") or "chat", "route": c.get("route") or "passthrough",
            "input_tokens": int(_num(c.get("input_tokens"))), "output_tokens": int(_num(c.get("output_tokens"))),
            "cache_read_tokens": int(_num(c.get("cache_read_tokens"))), "usd": _num(c.get("usd")),
            "usd_saved": _num(c.get("est_usd_saved")), "latency_ms": c.get("latency_ms"), "status": c.get("status"),
            "specialist": bool(c.get("adapter_id")),
        })
        if len(out) >= limit:
            break
    return out


def build_jobs(jobs: list[dict], limit: int = 30) -> list[dict]:
    out = []
    for j in sorted(jobs, key=lambda r: _num(r.get("started"), 0), reverse=True)[:limit]:
        v = pick_job([j])
        v["active"] = j.get("status") in ("running", "yielded", "queued")
        v["ended"] = _opt_num(j.get("ended"))
        v["started"] = _opt_num(j.get("started"))
        out.append(v)
    return out


def build_health(raw: dict[str, dict]) -> dict:
    h = (raw.get("health") or {})
    data = h.get("data") if h.get("ok") else None
    helper = None
    if isinstance(data, dict):
        v = data.get("vllm")
        helper = (v == "up") if isinstance(v, str) else (bool(v) if v is not None else None)
    api = any((raw.get(n) or {}).get("ok") for n in ("health", "ledger", "tasks", "gateway_calls", "adapters"))
    engine = any((raw.get(n) or {}).get("ok") for n in ("gpus", "jobs"))
    return {"api": api, "engine": engine, "helper": helper,
            "models": data.get("models") if isinstance(data, dict) else None}


def local_bench_groups() -> list[str]:
    try:
        return [p.stem for p in sorted(BENCH_RESULTS.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)]
    except OSError:
        return []


def local_bench_rows(group: str | None = None) -> list[dict]:
    """Fallback when the API is unreachable: bench/results/<group>.json, else the newest file on this machine."""
    try:
        files = sorted(BENCH_RESULTS.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if group:
            files = [f for f in files if f.stem == group] + [f for f in files if f.stem != group]
        for f in files:
            data = json.loads(f.read_text())
            rows = _rows(data)
            if rows:
                return rows
    except (OSError, ValueError):
        pass
    return []


VIEWS = ("overview", "delegations", "gateway", "specialists", "gpus", "bench")


def normalize(raw: dict[str, dict], bench_fallback: list[dict] | None = None, rng: str = "today",
              view: str = "overview", now: float | None = None, bench_groups: list[str] | None = None,
              bench_group: str | None = None) -> dict:
    def data(name: str):
        src = raw.get(name) or {}
        return src.get("data") if src.get("ok") else None

    now = now or time.time()
    rng = rng if rng in RANGES else "today"
    health = build_health(raw)
    api_ok, engine_ok = health["api"], health["engine"]
    ledger = data("ledger") if isinstance(data("ledger"), dict) else None
    tasks = _rows(data("tasks"))
    calls = [c for c in _rows(data("gateway_calls")) if not str(c.get("rj") or "").startswith(SHADOW_PREFIX)]
    jobs = _rows(data("jobs"))
    gpus_raw = data("gpus")
    since = range_since(rng, now)
    hero = build_hero(ledger, tasks, calls, since)
    series = build_series(tasks, calls, hero["since_ts"] if rng != "all" else 0.0, now)
    gpus = build_gpus(_rows(gpus_raw) if gpus_raw is not None else None, jobs)
    bench_rows = _rows(data("bench"))
    bench_source = "api"
    if not bench_rows and bench_fallback:
        bench_rows, bench_source = bench_fallback, "local"
    bench = build_bench(bench_rows, bench_group)
    if bench:
        bench["source"] = bench_source
        bench["groups"] = list(dict.fromkeys([*(bench_groups or []), bench["group"]]))
    adapters = build_adapters(_rows(data("adapters")))
    out = {
        "ts": now,
        "range": rng,
        "view": view,
        "online": {"api": api_ok, "engine": engine_ok},
        "health": health,
        "hero": hero,
        "series": series,
        "kpis": build_kpis(hero, series, tasks, calls, rng, now, adapters),
        "gpus": gpus,
        "agents": build_agents(ledger, tasks, calls, hero["since_ts"]),
        "kinds": build_kinds(ledger, tasks, calls, hero["since_ts"]),
        "adapters": adapters,
        "job": pick_job(jobs),
        "feed": build_feed(tasks, calls, limit=40),
        "bench": bench,
        "config": {"serve_gpu": config.SERVE_GPU,
                   "train_gpu": next((g["idx"] for g in gpus if g["train_gpu"]), config.TRAIN_GPU)},
    }
    if view == "delegations":
        out["tasks"] = build_task_rows(tasks, hero["since_ts"])
    if view == "gateway":
        out["calls"] = build_call_rows(calls, hero["since_ts"])
    if view in ("specialists", "gpus"):
        out["jobs"] = build_jobs(jobs)
    return out


# ---------------------------------------------------------------- app

def create_app() -> FastAPI:
    app = FastAPI(title="Hearth dashboard", docs_url=None, redoc_url=None)

    @app.get("/api/state")
    async def state(range: str = "today", view: str = "overview", bench_group: str | None = None) -> JSONResponse:  # noqa: A002
        rng = range if range in RANGES else "today"
        view = view if view in VIEWS else "overview"
        raw = await fetch_all(range_since(rng))
        groups, chosen, fallback = None, None, None
        if view == "bench":
            raw["bench"], groups, chosen = await fetch_bench(bench_group)
            if not (raw["bench"].get("ok") and _rows(raw["bench"]["data"])):
                groups = groups or local_bench_groups()
                chosen = choose_bench_group(groups, bench_group)
                fallback = local_bench_rows(chosen)
        return JSONResponse(normalize(raw, fallback, rng, view, bench_groups=groups, bench_group=chosen),
                            headers={"Cache-Control": "no-store"})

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
