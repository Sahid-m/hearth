"""Hearth API (brunel :8789): DELEGATE task router, logbook, ledger, adapter registry, bench store."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import time
from contextlib import asynccontextmanager
from typing import Any, Optional

import httpx
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from hearth.common import config, db, kinds, pricing, prompts
from hearth.common.schema import (
    AdapterStatus,
    FeedbackRequest,
    Kind,
    LedgerSummary,
    TaskRequest,
    TaskResponse,
)

from . import vllm
from .store import Store

log = logging.getLogger("hearth.api")

ANSWER_PREVIEW_CHARS = 300
# Gateway rows written in REPLACE shadow mode start with this (see hearth.gateway).
SHADOW_PREFIX = '{"shadow": true'


def truncate_content(content: str, limit_chars: int | None = None) -> str:
    """Keep head + tail of over-long content with a marker in the middle."""
    limit = limit_chars if limit_chars is not None else config.HELPER_MAX_INPUT_TOKENS * 4
    if len(content) <= limit:
        return content
    dropped = len(content) - limit
    head = limit // 2
    tail = limit - head
    return f"{content[:head]}\n\n[... truncated {dropped} chars ...]\n\n{content[-tail:]}"


def local_midnight_ts() -> float:
    today = dt.datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    return today.timestamp()


class AdapterRegister(BaseModel):
    id: Optional[str] = None
    kind: Kind
    base: str = config.BASE_MODEL
    path: str
    n_train: int = 0
    n_test: int = 0
    exam_pass_rate: Optional[float] = None
    teacher_pass_rate: Optional[float] = None
    base_pass_rate: Optional[float] = None
    threshold: Optional[float] = None
    status: AdapterStatus = AdapterStatus.candidate
    exam_json: Any = None


class StatusUpdate(BaseModel):
    status: AdapterStatus


BENCH_COLS = {
    "id", "ts", "run_group", "agent", "task", "mode", "frontier_input_tokens", "frontier_output_tokens",
    "cache_read_tokens", "cache_write_tokens", "usd", "wall_s", "success", "delegations",
    "helper_gpu_seconds", "raw_json",
}


def create_app(db_path: str | None = None, vllm_client: httpx.AsyncClient | None = None) -> FastAPI:
    store = Store(db_path)
    owns_client = vllm_client is None
    client = vllm_client or httpx.AsyncClient(
        base_url=config.VLLM_URL, timeout=httpx.Timeout(180.0, connect=5.0)
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        if owns_client:
            await client.aclose()
        store.close()

    app = FastAPI(title="Hearth API", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
    app.state.store = store
    app.state.vllm = client

    # ---------------- tasks ----------------

    @app.post("/v1/tasks", response_model=TaskResponse)
    async def create_task(req: TaskRequest) -> TaskResponse:
        kind = req.kind or kinds.classify_kind(req.instruction)
        content = truncate_content(req.content or "")
        messages = prompts.messages_for(kind, req.instruction, content)
        live = store.live_adapters().get(kind.value)
        max_tokens = max(req.max_tokens, 4096) if kind == Kind.component else req.max_tokens

        task_id = db.new_id("t")
        t0 = time.monotonic()
        model, adapter_id, result, error = config.HELPER_MODEL, None, None, None
        if live:
            model, adapter_id = config.adapter_lora_name(kind.value), live["id"]
            try:
                result = await vllm.chat(client, model, messages, max_tokens=max_tokens)
            except vllm.VLLMError as e:
                log.warning("specialist %s failed, retrying with helper: %s", model, e)
                model, adapter_id = config.HELPER_MODEL, None
        if result is None:
            try:
                result = await vllm.chat(client, model, messages, max_tokens=max_tokens)
            except vllm.VLLMError as e:
                error = str(e)
        latency_ms = int((time.monotonic() - t0) * 1000)

        answer = result["text"] if result else ""
        content_tokens = (result or {}).get("prompt_tokens") or pricing.estimate_tokens(req.content)
        completion_tokens = (result or {}).get("completion_tokens") or pricing.estimate_tokens(answer)
        if error:
            saved_tokens, saved_usd = 0, 0.0
        else:
            saved_tokens, saved_usd = pricing.delegated_savings(content_tokens, completion_tokens, req.frontier_model)
        store.insert("tasks", {
            "id": task_id,
            "ts": db.now(),
            "client": req.client.value,
            "repo_hash": req.repo_hash,
            "kind": kind.value,
            "instruction": req.instruction,
            "content": req.content,
            "content_sha": hashlib.sha256((req.content or "").encode()).hexdigest() if req.content else None,
            "content_tokens": content_tokens,
            "answer": answer,
            "model": model,
            "adapter_id": adapter_id,
            "latency_ms": latency_ms,
            # Approximation: wall-clock latency of the vLLM call (GPU is shared across concurrent requests).
            "gpu_seconds": latency_ms / 1000.0,
            "est_frontier_tokens_saved": saved_tokens,
            "est_usd_saved": saved_usd,
            "error": error,
        })
        if error:
            raise HTTPException(status_code=502, detail={"task_id": task_id, "error": error})
        return TaskResponse(
            task_id=task_id, kind=kind, answer=answer, model=model, adapter_id=adapter_id,
            latency_ms=latency_ms, content_tokens=content_tokens,
            est_frontier_tokens_saved=saved_tokens, est_usd_saved=saved_usd,
        )

    @app.get("/v1/tasks")
    def list_tasks(kind: Optional[str] = None, client: Optional[str] = None, repo_hash: Optional[str] = None, limit: int = Query(50, ge=1, le=1000)):
        where, params = [], []
        if kind:
            where.append("kind=?"); params.append(kind)
        if client:
            where.append("client=?"); params.append(client)
        if repo_hash:
            where.append("repo_hash=?"); params.append(repo_hash)
        sql = (
            "SELECT id, ts, client, repo_hash, kind, instruction, content_sha, content_tokens, "
            f"substr(answer, 1, {ANSWER_PREVIEW_CHARS}) AS answer_preview, model, adapter_id, latency_ms, "
            "gpu_seconds, feedback_ok, feedback_note, est_frontier_tokens_saved, est_usd_saved, error FROM tasks"
        )
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY ts DESC LIMIT ?"
        return store.query(sql, [*params, limit])

    @app.get("/v1/tasks/{task_id}")
    def get_task(task_id: str):
        row = store.one("SELECT * FROM tasks WHERE id=?", (task_id,))
        if not row:
            raise HTTPException(404, "task not found")
        return row

    @app.post("/v1/feedback")
    def feedback(req: FeedbackRequest):
        n = store.execute(
            "UPDATE tasks SET feedback_ok=?, feedback_note=? WHERE id=?",
            (1 if req.ok else 0, req.note, req.task_id),
        )
        if not n:
            raise HTTPException(404, "task not found")
        return {"recorded": True}

    # ---------------- ledger ----------------

    @app.get("/v1/ledger", response_model=LedgerSummary)
    def ledger(since: Optional[float] = None) -> LedgerSummary:
        since_ts = since if since is not None else local_midnight_ts()
        s = LedgerSummary(since_ts=since_ts)
        by_kind: dict[str, dict] = {}
        by_client: dict[str, dict] = {}

        def bump(d: dict, key: str | None, tokens: int, usd: float) -> None:
            e = d.setdefault(key or "unknown", {"count": 0, "tokens_saved": 0, "usd_saved": 0.0})
            e["count"] += 1
            e["tokens_saved"] += int(tokens or 0)
            e["usd_saved"] += float(usd or 0.0)

        tasks = store.query(
            "SELECT kind, client, gpu_seconds, est_frontier_tokens_saved, est_usd_saved FROM tasks "
            "WHERE ts>=? AND error IS NULL", (since_ts,)
        )
        gpu_s = 0.0
        for t in tasks:
            s.delegated_tasks += 1
            s.delegated_tokens_saved += t["est_frontier_tokens_saved"] or 0
            s.delegated_usd_saved += t["est_usd_saved"] or 0.0
            gpu_s += t["gpu_seconds"] or 0.0
            bump(by_kind, t["kind"], t["est_frontier_tokens_saved"], t["est_usd_saved"])
            bump(by_client, t["client"], t["est_frontier_tokens_saved"], t["est_usd_saved"])

        calls = store.query(
            "SELECT client, kind, route, usd, est_usd_saved, input_tokens, output_tokens, latency_ms, "
            "substr(request_json, 1, 20) AS rj FROM gateway_calls WHERE ts>=?", (since_ts,)
        )
        for c in calls:
            shadow = (c["rj"] or "").startswith(SHADOW_PREFIX)
            if c["route"] == "local":
                gpu_s += (c["latency_ms"] or 0) / 1000.0  # local specialist time is GPU time too
            if shadow:
                continue
            s.gateway_calls += 1
            s.gateway_usd_spent += c["usd"] or 0.0
            s.gateway_usd_saved += c["est_usd_saved"] or 0.0
            if c["route"] == "local":
                s.gateway_local += 1
                tokens = (c["input_tokens"] or 0) + (c["output_tokens"] or 0)
                bump(by_kind, c["kind"], tokens, c["est_usd_saved"])
                bump(by_client, c["client"], tokens, c["est_usd_saved"])
            elif c["route"] == "fallback":
                s.gateway_fallback += 1

        s.gpu_seconds = gpu_s
        s.gpu_usd_cost = pricing.gpu_cost(gpu_s)
        s.net_usd_saved = s.delegated_usd_saved + s.gateway_usd_saved - s.gpu_usd_cost
        s.by_kind = by_kind
        s.by_client = by_client
        return s

    # ---------------- gateway calls ----------------

    @app.get("/v1/gateway_calls")
    def gateway_calls(limit: int = Query(50, ge=1, le=1000)):
        rows = store.query(
            "SELECT id, ts, client, model, kind, route, streamed, status, input_tokens, output_tokens, "
            "cache_read_tokens, cache_write_tokens, usd, est_usd_saved, latency_ms, adapter_id, prompt_sha, "
            "substr(response_text, 1, ?) AS response_preview, "
            "substr(request_json, 1, 20) AS rj FROM gateway_calls ORDER BY ts DESC LIMIT ?",
            (ANSWER_PREVIEW_CHARS, limit),
        )
        for r in rows:
            r["shadow"] = (r.pop("rj") or "").startswith(SHADOW_PREFIX)
        return rows

    # ---------------- adapters ----------------

    async def _vllm_loaded_models() -> list[str]:
        try:
            return await vllm.list_models(client)
        except Exception as e:  # noqa: BLE001
            log.warning("could not list vLLM models: %s", e)
            return []

    async def _promote(adapter: dict) -> None:
        """Hot-load the adapter into vLLM as spec-<kind>, then make it the only live one for its kind."""
        name = config.adapter_lora_name(adapter["kind"])
        if name in await _vllm_loaded_models():
            r = await client.post("/v1/unload_lora_adapter", json={"lora_name": name}, timeout=60)
            if r.status_code >= 400:
                log.warning("unload %s returned %s: %s", name, r.status_code, r.text[:300])
        try:
            r = await client.post(
                "/v1/load_lora_adapter", json={"lora_name": name, "lora_path": adapter["path"]}, timeout=120
            )
        except httpx.HTTPError as e:
            raise HTTPException(502, f"vLLM load_lora_adapter failed: {e}") from e
        if r.status_code >= 400:
            raise HTTPException(502, f"vLLM load_lora_adapter HTTP {r.status_code}: {r.text[:500]}")
        store.execute(
            "UPDATE adapters SET status='retired' WHERE kind=? AND status='live' AND id<>?",
            (adapter["kind"], adapter["id"]),
        )
        store.update("adapters", "id", adapter["id"], {"status": AdapterStatus.live.value})

    async def _demote(adapter: dict, status: str) -> None:
        name = config.adapter_lora_name(adapter["kind"])
        store.update("adapters", "id", adapter["id"], {"status": status})
        still_live = store.live_adapters().get(adapter["kind"])
        if still_live is None and name in await _vllm_loaded_models():
            try:
                await client.post("/v1/unload_lora_adapter", json={"lora_name": name}, timeout=60)
            except httpx.HTTPError as e:
                log.warning("unload %s failed: %s", name, e)

    @app.get("/v1/adapters")
    def list_adapters(kind: Optional[str] = None, status: Optional[str] = None):
        where, params = [], []
        if kind:
            where.append("kind=?"); params.append(kind)
        if status:
            where.append("status=?"); params.append(status)
        sql = "SELECT * FROM adapters" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY ts DESC"
        return store.query(sql, params)

    @app.post("/v1/adapters")
    async def register_adapter(req: AdapterRegister):
        row = req.model_dump()
        row["id"] = row["id"] or db.new_id("a")
        row["kind"] = req.kind.value
        row["ts"] = db.now()
        want = req.status.value
        row["status"] = AdapterStatus.passed.value if want == "live" else want
        if row["exam_json"] is not None and not isinstance(row["exam_json"], str):
            row["exam_json"] = json.dumps(row["exam_json"])
        if store.one("SELECT id FROM adapters WHERE id=?", (row["id"],)):
            raise HTTPException(409, "adapter id already exists")
        store.insert("adapters", row)
        if want == "live":
            await _promote(row)
        return store.one("SELECT * FROM adapters WHERE id=?", (row["id"],))

    @app.post("/v1/adapters/{adapter_id}/status")
    async def set_adapter_status(adapter_id: str, req: StatusUpdate):
        adapter = store.one("SELECT * FROM adapters WHERE id=?", (adapter_id,))
        if not adapter:
            raise HTTPException(404, "adapter not found")
        if req.status == AdapterStatus.live:
            await _promote(adapter)
        elif adapter["status"] == AdapterStatus.live.value:
            await _demote(adapter, req.status.value)
        else:
            store.update("adapters", "id", adapter_id, {"status": req.status.value})
        return store.one("SELECT * FROM adapters WHERE id=?", (adapter_id,))

    # ---------------- bench ----------------

    @app.post("/v1/bench")
    def add_bench(rows: list[dict] = Body(...)):
        ids = []
        for r in rows:
            unknown = set(r) - BENCH_COLS
            if unknown:
                raise HTTPException(422, f"unknown bench_runs columns: {sorted(unknown)}")
            for req_col in ("run_group", "agent", "task", "mode"):
                if not r.get(req_col):
                    raise HTTPException(422, f"bench row missing {req_col}")
            row = dict(r)
            row.setdefault("id", db.new_id("b"))
            row.setdefault("ts", db.now())
            if row.get("raw_json") is not None and not isinstance(row["raw_json"], str):
                row["raw_json"] = json.dumps(row["raw_json"])
            if isinstance(row.get("success"), bool):
                row["success"] = int(row["success"])
            store.insert("bench_runs", row)
            ids.append(row["id"])
        return {"inserted": len(ids), "ids": ids}

    @app.get("/v1/bench")
    def get_bench(run_group: Optional[str] = None):
        if not run_group:
            latest = store.one("SELECT run_group FROM bench_runs ORDER BY ts DESC LIMIT 1")
            if not latest:
                return {"run_group": None, "runs": []}
            run_group = latest["run_group"]
        runs = store.query("SELECT * FROM bench_runs WHERE run_group=? ORDER BY ts ASC", (run_group,))
        return {"run_group": run_group, "runs": runs}

    @app.get("/v1/bench/groups")
    def bench_groups():
        return store.query(
            "SELECT run_group, MIN(ts) AS started, MAX(ts) AS ended, COUNT(*) AS n FROM bench_runs "
            "GROUP BY run_group ORDER BY ended DESC"
        )

    # ---------------- health ----------------

    @app.get("/health")
    async def health():
        try:
            models = await vllm.list_models(client)
            up = "up"
        except Exception:  # noqa: BLE001
            models, up = [], "down"
        return {"ok": True, "vllm": up, "models": models, "db": store.path}

    return app
