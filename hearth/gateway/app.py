"""Hearth gateway (brunel :8787): reverse proxy for the Anthropic Messages API and the OpenAI API.

Routing by path: /v1/messages* (or any request carrying `anthropic-version`, or outside /v1) goes to
ANTHROPIC_UPSTREAM; every other /v1/* path goes to HEARTH_OPENAI_UPSTREAM (default https://api.openai.com).
Requests are forwarded untouched (auth headers included) and streamed back chunk-by-chunk.

Metered (one gateway_calls row each, written after the stream ends): POST /v1/messages, POST /v1/chat/completions,
POST /v1/responses. Requests that match a job kind with a live LoRA specialist are answered locally (REPLACE) in the
dialect that was called, with fallback to the upstream on any error.

HEARTH_REPLACE=on|off|shadow (default on). shadow: always forward, and also run the specialist in the background
and log its answer as a separate `local` row whose request_json starts with {"shadow": true.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from hearth.api import vllm
from hearth.api.store import Store
from hearth.common import config, db, pricing, prompts
from hearth.common.schema import Client, Kind, Route

from . import openai_fmt as oai
from .detect import ANTHROPIC, FORCE_HEADER, LiveAdapterCache, candidate_kind, extract_texts, replace_allowed
from .sse import UsageMeter, message_json, new_message_id, synthesize_stream

log = logging.getLogger("hearth.gateway")

LOCAL_TIMEOUT_S = 15.0
SHADOW_TIMEOUT_S = 120.0
LOCAL_MAX_TOKENS = 4096
REQUEST_JSON_CAP = 200_000
OPENAI_UPSTREAM = os.environ.get("HEARTH_OPENAI_UPSTREAM", "https://api.openai.com")

# POST path -> dialect for metering / REPLACE.
METERED = {"/v1/messages": ANTHROPIC, "/v1/chat/completions": oai.CHAT, "/v1/responses": oai.RESPONSES}
METERS = {ANTHROPIC: UsageMeter, oai.CHAT: oai.ChatMeter, oai.RESPONSES: oai.ResponsesMeter}

HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer", "trailers",
    "transfer-encoding", "upgrade",
}
STRIP_REQUEST = HOP_BY_HOP | {"host", "content-length", "accept-encoding", FORCE_HEADER}
STRIP_RESPONSE = HOP_BY_HOP | {"content-length"}


def client_from_ua(ua: str | None) -> str:
    u = (ua or "").lower()
    if "claude-cli" in u or "claude-code" in u:
        return Client.claude_code.value
    if "codex" in u:
        return Client.codex.value
    if "opencode" in u or "ai-sdk" in u:
        return Client.opencode.value
    return Client.unknown.value


def is_anthropic(path: str, headers) -> bool:
    return path.startswith("/v1/messages") or "anthropic-version" in headers or not path.startswith("/v1/")


_unknown_price_models: set[str] = set()


def priced_usd(model: str | None, *args) -> float:
    """pricing.usd, logging once per model that falls back to the default price."""
    m = (model or "").lower()
    if m not in _unknown_price_models and not any(m.startswith(p) for p in pricing.PRICES):
        _unknown_price_models.add(m)
        log.warning("no price for model %r; using the default price %s", model, pricing.DEFAULT_PRICE)
    return pricing.usd(model, *args)


def prompt_sha(body: dict | None, raw: bytes) -> str:
    if isinstance(body, dict):
        key = json.dumps({k: body.get(k) for k in ("system", "instructions", "messages", "input")}, sort_keys=True)
        return hashlib.sha256(key.encode()).hexdigest()
    return hashlib.sha256(raw).hexdigest()


def _request_json(raw: bytes) -> str:
    return raw[:REQUEST_JSON_CAP].decode("utf-8", errors="replace")


def _all_text(body: dict) -> str:
    """All prompt text of a request in any dialect (for token estimates)."""
    parts: list[str] = []

    def walk(v) -> None:
        if isinstance(v, str):
            parts.append(v)
        elif isinstance(v, list):
            for x in v:
                walk(x)
        elif isinstance(v, dict):
            for k in ("text", "content"):
                walk(v.get(k))

    for key in ("system", "instructions", "messages", "input"):
        walk(body.get(key))
    return "\n".join(parts)


def _max_tokens(body: dict, dialect: str) -> int | None:
    if dialect == oai.RESPONSES:
        return body.get("max_output_tokens")
    if dialect == oai.CHAT:
        return body.get("max_completion_tokens") or body.get("max_tokens")
    return body.get("max_tokens")


def _filter_request_headers(request: Request) -> list[tuple[str, str]]:
    extra = {h.strip().lower() for h in request.headers.get("connection", "").split(",") if h.strip()}
    out = [(k, v) for k, v in request.headers.items() if k.lower() not in STRIP_REQUEST and k.lower() not in extra]
    out.append(("accept-encoding", "identity"))
    return out


def _filter_response_headers(resp: httpx.Response) -> list[tuple[bytes, bytes]]:
    return [(k, v) for k, v in resp.headers.raw if k.decode("latin-1").lower() not in STRIP_RESPONSE]


def _anthropic_error(status: int, message: str, etype: str = "api_error") -> JSONResponse:
    return JSONResponse({"type": "error", "error": {"type": etype, "message": message}}, status_code=status)


def _openai_error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": "api_error", "param": None, "code": None}},
                        status_code=status)


def create_app(
    db_path: str | None = None,
    upstream_client: httpx.AsyncClient | None = None,
    vllm_client: httpx.AsyncClient | None = None,
    replace_mode: str | None = None,
    upstream_url: str | None = None,
    live_ttl: float = 5.0,
    openai_upstream_url: str | None = None,
) -> FastAPI:
    store = Store(db_path)
    live_cache = LiveAdapterCache(store, ttl=live_ttl)
    mode = (replace_mode or os.environ.get("HEARTH_REPLACE", "on")).strip().lower()
    if mode not in ("on", "off", "shadow"):
        log.warning("unknown HEARTH_REPLACE=%r, using 'on'", mode)
        mode = "on"
    upstream = (upstream_url or config.ANTHROPIC_UPSTREAM).rstrip("/")
    openai_upstream = (openai_upstream_url or OPENAI_UPSTREAM).rstrip("/")
    owned: list[httpx.AsyncClient] = []
    if upstream_client is None:
        upstream_client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=30.0, read=900.0, write=120.0, pool=30.0), follow_redirects=False
        )
        owned.append(upstream_client)
    if vllm_client is None:
        vllm_client = httpx.AsyncClient(base_url=config.VLLM_URL, timeout=httpx.Timeout(SHADOW_TIMEOUT_S, connect=3.0))
        owned.append(vllm_client)
    pending: set[asyncio.Future] = set()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        for c in owned:
            await c.aclose()
        store.close()

    app = FastAPI(title="Hearth gateway", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.store = store
    app.state.live_cache = live_cache
    app.state.mode = mode

    def write_row(row: dict) -> None:
        try:
            store.insert("gateway_calls", row)
        except Exception as e:  # noqa: BLE001 - metering must never break the proxy
            log.error("gateway_calls insert failed: %s", e)

    # ---------------- local specialist ----------------

    async def run_local(body: dict, kind: Kind, timeout: float, dialect: str) -> dict:
        _, user = extract_texts(body, dialect)  # shape already validated by the detector
        messages = [{"role": "system", "content": prompts.SYSTEM[kind]}, {"role": "user", "content": user}]
        max_tokens = min(int(_max_tokens(body, dialect) or 1024), LOCAL_MAX_TOKENS)
        temperature = body.get("temperature")
        temperature = 0.2 if temperature is None else float(temperature)
        t0 = time.monotonic()
        # wait_for bounds the whole call; the httpx timeout alone only bounds each read.
        res = await asyncio.wait_for(
            vllm.chat(vllm_client, config.adapter_lora_name(kind.value), messages,
                      max_tokens=max_tokens, temperature=temperature, timeout=timeout),
            timeout,
        )
        if not res["text"]:
            raise vllm.VLLMError("empty local answer")
        res["latency_ms"] = int((time.monotonic() - t0) * 1000)
        res["est_input_tokens"] = pricing.estimate_tokens(_all_text(body))
        res["output_tokens"] = res.get("completion_tokens") or pricing.estimate_tokens(res["text"])
        return res

    def local_row(body: dict, raw: bytes, kind: Kind, adapter_id: str, res: dict, ts: float, client: str,
                  shadow: bool, streamed: bool) -> dict:
        model = body.get("model")
        if shadow:
            req_json = '{"shadow": true, "request": ' + json.dumps(_request_json(raw)) + "}"
            saved = 0.0
        else:
            req_json = _request_json(raw)
            saved = priced_usd(model, res["est_input_tokens"], res["output_tokens"])
        return {
            "id": db.new_id("g"), "ts": ts, "client": client, "model": model, "kind": kind.value,
            "route": Route.local.value, "streamed": int(streamed), "status": 200,
            "input_tokens": res["est_input_tokens"], "output_tokens": res["output_tokens"],
            "usd": 0.0, "est_usd_saved": saved, "latency_ms": res["latency_ms"], "adapter_id": adapter_id,
            "prompt_sha": prompt_sha(body, raw), "request_json": req_json, "response_text": res["text"][:50_000],
        }

    async def try_replace(body: dict, raw: bytes, kind: Kind, adapter_id: str, ts: float, client: str,
                          dialect: str) -> Response | None:
        try:
            res = await run_local(body, kind, LOCAL_TIMEOUT_S, dialect)
        except Exception as e:  # noqa: BLE001 - any local failure falls back upstream
            log.warning("local %s failed, falling back upstream: %s", kind.value, e)
            return None
        streamed = bool(body.get("stream"))
        row = local_row(body, raw, kind, adapter_id, res, ts, client, shadow=False, streamed=streamed)
        bg = BackgroundTask(run_in_threadpool, write_row, row)
        model = body.get("model") or config.adapter_lora_name(kind.value)
        truncated = res.get("finish_reason") == "length"
        text, n_in, n_out = res["text"], res["est_input_tokens"], res["output_tokens"]
        headers = {"x-hearth-route": "local", "x-hearth-kind": kind.value}
        if dialect == oai.CHAT:
            finish = "length" if truncated else "stop"
            include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
            frames = oai.chat_completion_stream(model, text, n_in, n_out, finish, include_usage) if streamed else None
            payload = None if streamed else oai.chat_completion_json(model, text, n_in, n_out, finish)
        elif dialect == oai.RESPONSES:
            frames = oai.responses_stream(model, text, n_in, n_out, body, truncated) if streamed else None
            payload = None if streamed else oai.responses_json(model, text, n_in, n_out, body, truncated)
        else:
            stop = "max_tokens" if truncated else "end_turn"
            msg_id = new_message_id()
            headers["request-id"] = "req_" + msg_id
            frames = synthesize_stream(msg_id, model, text, n_in, n_out, stop) if streamed else None
            payload = None if streamed else message_json(msg_id, model, text, n_in, n_out, stop)
        if streamed:
            async def gen():
                for f in frames:
                    yield f

            headers["cache-control"] = "no-cache"
            return StreamingResponse(gen(), media_type="text/event-stream", headers=headers, background=bg)
        return JSONResponse(payload, headers=headers, background=bg)

    async def shadow_run(body: dict, raw: bytes, kind: Kind, adapter_id: str, ts: float, dialect: str) -> None:
        try:
            res = await run_local(body, kind, SHADOW_TIMEOUT_S, dialect)
        except Exception as e:  # noqa: BLE001
            log.warning("shadow %s failed: %s", kind.value, e)
            return
        row = local_row(body, raw, kind, adapter_id, res, ts, Client.gateway.value, shadow=True,
                        streamed=bool(body.get("stream")))
        await run_in_threadpool(write_row, row)

    # ---------------- passthrough ----------------

    async def forward(request: Request, raw: bytes, *, meter_ctx: dict | None, shadow: tuple | None,
                      dialect: str | None = None, body: Any = None) -> Response:
        path = request.scope.get("raw_path", b"").decode("latin-1") or request.url.path
        anthropic = is_anthropic(request.url.path, request.headers)
        url = (upstream if anthropic else openai_upstream) + path.split("?", 1)[0]
        if request.url.query:
            url += "?" + request.url.query
        req = upstream_client.build_request(
            request.method, url, headers=_filter_request_headers(request), content=raw or None
        )
        t0 = time.monotonic()
        try:
            up = await upstream_client.send(req, stream=True)
        except httpx.HTTPError as e:
            log.error("upstream %s %s failed: %s", request.method, url, e)
            if meter_ctx is not None:
                write_row({**meter_ctx["base"], "status": 502, "latency_ms": int((time.monotonic() - t0) * 1000),
                           "usd": 0.0, "response_text": f"upstream error: {e}"[:2000]})
            msg = f"Hearth gateway could not reach upstream: {type(e).__name__}"
            return _anthropic_error(502, msg) if anthropic else _openai_error(502, msg)

        ctype = up.headers.get("content-type", "")
        streamed = ctype.startswith("text/event-stream")
        encoded = up.headers.get("content-encoding", "identity").lower() not in ("identity", "")
        meter = METERS[dialect or ANTHROPIC](streamed) if meter_ctx is not None and not encoded else None
        state = {"done": False}
        state_lock = threading.Lock()

        def finalize() -> None:
            with state_lock:  # may race between the disconnect path and the background task
                if meter_ctx is None or state["done"]:
                    return
                state["done"] = True
            try:
                row = dict(meter_ctx["base"])
                row["status"] = up.status_code
                row["streamed"] = int(streamed)
                row["latency_ms"] = int((time.monotonic() - t0) * 1000)
                if meter is not None:
                    meter.finish()
                    model = meter.model or row.get("model")
                    n_in, n_out = meter.input_tokens, meter.output_tokens
                    if not meter.saw_usage and 200 <= up.status_code < 300 and isinstance(body, dict):
                        # e.g. a Chat Completions stream without stream_options.include_usage: estimate.
                        n_in = pricing.estimate_tokens(_all_text(body))
                        n_out = pricing.estimate_tokens(meter.text)
                    row.update(
                        model=model, input_tokens=n_in, output_tokens=n_out,
                        cache_read_tokens=meter.cache_read, cache_write_tokens=meter.cache_write,
                        usd=priced_usd(model, n_in, n_out, meter.cache_read, meter.cache_write),
                        response_text=meter.text,
                    )
                write_row(row)
            except Exception as e:  # noqa: BLE001
                log.error("metering failed: %s", e)

        async def body_iter():
            completed = False
            try:
                async for chunk in up.aiter_raw():
                    if meter is not None:
                        meter.feed(chunk)
                    yield chunk
                completed = True
            finally:
                if not completed and meter_ctx is not None:
                    # Client went away mid-stream: the background task won't run, so meter off-loop now.
                    fut = asyncio.get_running_loop().run_in_executor(None, finalize)
                    pending.add(fut)
                    fut.add_done_callback(pending.discard)
                await up.aclose()

        async def after() -> None:
            await run_in_threadpool(finalize)
            if shadow is not None:
                await shadow_run(*shadow)

        resp = StreamingResponse(body_iter(), status_code=up.status_code, background=BackgroundTask(after))
        resp.raw_headers = _filter_response_headers(up)
        return resp

    # ---------------- routes ----------------

    @app.get("/_hearth/health")
    async def health():
        return {"ok": True, "replace": mode, "upstream": upstream, "openai_upstream": openai_upstream,
                "live": sorted(live_cache.get())}

    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"])
    async def proxy(request: Request, path: str) -> Response:
        ts = db.now()
        raw = await request.body()
        dialect = METERED.get(request.url.path.rstrip("/")) if request.method == "POST" else None
        if dialect == ANTHROPIC and not is_anthropic(request.url.path, request.headers):
            dialect = None
        if dialect is None:
            return await forward(request, raw, meter_ctx=None, shadow=None)

        body: Any = None
        try:
            body = json.loads(raw) if raw else None
        except ValueError:
            body = None
        client = client_from_ua(request.headers.get("user-agent"))
        kind: Kind | None = None
        adapter: dict | None = None
        if isinstance(body, dict):
            try:
                kind = candidate_kind(body, request.headers, dialect)
                if kind is not None and mode != "off" and replace_allowed(kind, request.headers):
                    adapter = live_cache.get().get(kind.value)
            except Exception as e:  # noqa: BLE001
                log.error("detector failed: %s", e)
                kind, adapter = None, None

        route = Route.passthrough.value
        shadow = None
        if adapter is not None and mode == "on":
            local = await try_replace(body, raw, kind, adapter["id"], ts, client, dialect)
            if local is not None:
                return local
            route = Route.fallback.value
        elif adapter is not None and mode == "shadow":
            shadow = (body, raw, kind, adapter["id"], ts, dialect)

        base = {
            "id": db.new_id("g"), "ts": ts, "client": client,
            "model": body.get("model") if isinstance(body, dict) else None,
            "kind": kind.value if kind else None, "route": route, "streamed": 0,
            "input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0,
            "usd": 0.0, "est_usd_saved": 0.0,
            "adapter_id": adapter["id"] if (adapter and route == Route.fallback.value) else None,
            "prompt_sha": prompt_sha(body, raw), "request_json": _request_json(raw), "response_text": None,
        }
        return await forward(request, raw, meter_ctx={"base": base}, shadow=shadow, dialect=dialect, body=body)

    return app
