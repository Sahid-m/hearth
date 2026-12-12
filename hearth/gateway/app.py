"""Hearth gateway (brunel :8787): Anthropic Messages API reverse proxy.

Every request is forwarded to ANTHROPIC_UPSTREAM untouched (auth headers included) and streamed back
chunk-by-chunk. POST /v1/messages is metered into `gateway_calls` after the stream ends. Requests that match a
job kind with a live LoRA specialist are answered locally (REPLACE), with fallback to the upstream on any error.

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

from .detect import FORCE_HEADER, LiveAdapterCache, candidate_kind, extract_texts
from .sse import UsageMeter, message_json, new_message_id, synthesize_stream

log = logging.getLogger("hearth.gateway")

LOCAL_TIMEOUT_S = 15.0
SHADOW_TIMEOUT_S = 120.0
LOCAL_MAX_TOKENS = 4096
REQUEST_JSON_CAP = 200_000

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
    if "opencode" in u or "ai-sdk" in u:
        return Client.opencode.value
    return Client.unknown.value


def prompt_sha(body: dict | None, raw: bytes) -> str:
    if isinstance(body, dict):
        key = json.dumps({"system": body.get("system"), "messages": body.get("messages")}, sort_keys=True)
        return hashlib.sha256(key.encode()).hexdigest()
    return hashlib.sha256(raw).hexdigest()


def _request_json(raw: bytes) -> str:
    return raw[:REQUEST_JSON_CAP].decode("utf-8", errors="replace")


def _all_text(body: dict) -> str:
    parts = []
    sysf = body.get("system")
    if isinstance(sysf, str):
        parts.append(sysf)
    elif isinstance(sysf, list):
        parts += [b.get("text", "") for b in sysf if isinstance(b, dict)]
    for m in body.get("messages") or []:
        c = m.get("content") if isinstance(m, dict) else None
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, list):
            parts += [b.get("text", "") for b in c if isinstance(b, dict)]
    return "\n".join(parts)


def _filter_request_headers(request: Request) -> list[tuple[str, str]]:
    extra = {h.strip().lower() for h in request.headers.get("connection", "").split(",") if h.strip()}
    out = [(k, v) for k, v in request.headers.items() if k.lower() not in STRIP_REQUEST and k.lower() not in extra]
    out.append(("accept-encoding", "identity"))
    return out


def _filter_response_headers(resp: httpx.Response) -> list[tuple[bytes, bytes]]:
    return [(k, v) for k, v in resp.headers.raw if k.decode("latin-1").lower() not in STRIP_RESPONSE]


def _anthropic_error(status: int, message: str, etype: str = "api_error") -> JSONResponse:
    return JSONResponse({"type": "error", "error": {"type": etype, "message": message}}, status_code=status)


def create_app(
    db_path: str | None = None,
    upstream_client: httpx.AsyncClient | None = None,
    vllm_client: httpx.AsyncClient | None = None,
    replace_mode: str | None = None,
    upstream_url: str | None = None,
    live_ttl: float = 5.0,
) -> FastAPI:
    store = Store(db_path)
    live_cache = LiveAdapterCache(store, ttl=live_ttl)
    mode = (replace_mode or os.environ.get("HEARTH_REPLACE", "on")).strip().lower()
    if mode not in ("on", "off", "shadow"):
        log.warning("unknown HEARTH_REPLACE=%r, using 'on'", mode)
        mode = "on"
    upstream = (upstream_url or config.ANTHROPIC_UPSTREAM).rstrip("/")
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

    async def run_local(body: dict, kind: Kind, timeout: float) -> dict:
        _, user = extract_texts(body)  # shape already validated by the detector
        messages = [{"role": "system", "content": prompts.SYSTEM[kind]}, {"role": "user", "content": user}]
        max_tokens = min(int(body.get("max_tokens") or 1024), LOCAL_MAX_TOKENS)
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
            saved = pricing.usd(model, res["est_input_tokens"], res["output_tokens"])
        return {
            "id": db.new_id("g"), "ts": ts, "client": client, "model": model, "kind": kind.value,
            "route": Route.local.value, "streamed": int(streamed), "status": 200,
            "input_tokens": res["est_input_tokens"], "output_tokens": res["output_tokens"],
            "usd": 0.0, "est_usd_saved": saved, "latency_ms": res["latency_ms"], "adapter_id": adapter_id,
            "prompt_sha": prompt_sha(body, raw), "request_json": req_json, "response_text": res["text"][:50_000],
        }

    async def try_replace(body: dict, raw: bytes, kind: Kind, adapter_id: str, ts: float, client: str) -> Response | None:
        try:
            res = await run_local(body, kind, LOCAL_TIMEOUT_S)
        except Exception as e:  # noqa: BLE001 - any local failure falls back upstream
            log.warning("local %s failed, falling back upstream: %s", kind.value, e)
            return None
        streamed = bool(body.get("stream"))
        row = local_row(body, raw, kind, adapter_id, res, ts, client, shadow=False, streamed=streamed)
        bg = BackgroundTask(run_in_threadpool, write_row, row)
        model = body.get("model") or config.adapter_lora_name(kind.value)
        stop = "max_tokens" if res.get("finish_reason") == "length" else "end_turn"
        msg_id = new_message_id()
        headers = {"x-hearth-route": "local", "x-hearth-kind": kind.value, "request-id": "req_" + msg_id}
        if streamed:
            frames = synthesize_stream(msg_id, model, res["text"], res["est_input_tokens"], res["output_tokens"], stop)

            async def gen():
                for f in frames:
                    yield f

            headers["cache-control"] = "no-cache"
            return StreamingResponse(gen(), media_type="text/event-stream", headers=headers, background=bg)
        msg = message_json(msg_id, model, res["text"], res["est_input_tokens"], res["output_tokens"], stop)
        return JSONResponse(msg, headers=headers, background=bg)

    async def shadow_run(body: dict, raw: bytes, kind: Kind, adapter_id: str, ts: float) -> None:
        try:
            res = await run_local(body, kind, SHADOW_TIMEOUT_S)
        except Exception as e:  # noqa: BLE001
            log.warning("shadow %s failed: %s", kind.value, e)
            return
        row = local_row(body, raw, kind, adapter_id, res, ts, Client.gateway.value, shadow=True,
                        streamed=bool(body.get("stream")))
        await run_in_threadpool(write_row, row)

    # ---------------- passthrough ----------------

    async def forward(request: Request, raw: bytes, *, meter_ctx: dict | None, shadow: tuple | None) -> Response:
        path = request.scope.get("raw_path", b"").decode("latin-1") or request.url.path
        url = upstream + path.split("?", 1)[0]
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
            return _anthropic_error(502, f"Hearth gateway could not reach upstream: {type(e).__name__}")

        ctype = up.headers.get("content-type", "")
        streamed = ctype.startswith("text/event-stream")
        encoded = up.headers.get("content-encoding", "identity").lower() not in ("identity", "")
        meter = UsageMeter(streamed) if meter_ctx is not None and not encoded else None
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
                    row.update(
                        model=model, input_tokens=meter.input_tokens, output_tokens=meter.output_tokens,
                        cache_read_tokens=meter.cache_read, cache_write_tokens=meter.cache_write,
                        usd=pricing.usd(model, meter.input_tokens, meter.output_tokens, meter.cache_read,
                                        meter.cache_write),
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
        return {"ok": True, "replace": mode, "upstream": upstream, "live": sorted(live_cache.get())}

    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"])
    async def proxy(request: Request, path: str) -> Response:
        ts = db.now()
        raw = await request.body()
        if not (request.method == "POST" and request.url.path == "/v1/messages"):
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
                kind = candidate_kind(body, request.headers)
                if kind is not None and mode != "off":
                    adapter = live_cache.get().get(kind.value)
            except Exception as e:  # noqa: BLE001
                log.error("detector failed: %s", e)
                kind, adapter = None, None

        route = Route.passthrough.value
        shadow = None
        if adapter is not None and mode == "on":
            local = await try_replace(body, raw, kind, adapter["id"], ts, client)
            if local is not None:
                return local
            route = Route.fallback.value
        elif adapter is not None and mode == "shadow":
            shadow = (body, raw, kind, adapter["id"], ts)

        base = {
            "id": db.new_id("g"), "ts": ts, "client": client,
            "model": body.get("model") if isinstance(body, dict) else None,
            "kind": kind.value if kind else None, "route": route, "streamed": 0,
            "input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0,
            "usd": 0.0, "est_usd_saved": 0.0,
            "adapter_id": adapter["id"] if (adapter and route == Route.fallback.value) else None,
            "prompt_sha": prompt_sha(body, raw), "request_json": _request_json(raw), "response_text": None,
        }
        return await forward(request, raw, meter_ctx={"base": base}, shadow=shadow)

    return app
