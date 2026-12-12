import json

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from hearth.gateway.app import create_app
from tests.api.fakes import FakeVLLM

SSE_EVENTS = [
    ("message_start", {"type": "message_start", "message": {
        "id": "msg_up", "type": "message", "role": "assistant", "model": "claude-sonnet-4-5-20250929",
        "content": [], "stop_reason": None, "stop_sequence": None,
        "usage": {"input_tokens": 1000, "cache_creation_input_tokens": 200, "cache_read_input_tokens": 3000,
                  "output_tokens": 1}}}),
    ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
    ("ping", {"type": "ping"}),
    ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello"}}),
    ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": " world"}}),
    ("content_block_stop", {"type": "content_block_stop", "index": 0}),
    ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                       "usage": {"output_tokens": 42}}),
    ("message_stop", {"type": "message_stop"}),
]
SSE_BYTES = b"".join(f"event: {e}\ndata: {json.dumps(d)}\n\n".encode() for e, d in SSE_EVENTS)

JSON_MESSAGE = {
    "id": "msg_up", "type": "message", "role": "assistant", "model": "claude-haiku-4-5-20251001",
    "content": [{"type": "text", "text": "upstream says hi"}], "stop_reason": "end_turn", "stop_sequence": None,
    "usage": {"input_tokens": 50, "output_tokens": 7, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0},
}


CHAT_JSON = {
    "id": "chatcmpl-up", "object": "chat.completion", "created": 1, "model": "gpt-5.4-mini-2026-03-17",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "openai says hi"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 120, "completion_tokens": 9, "total_tokens": 129,
              "prompt_tokens_details": {"cached_tokens": 100}},
}


def _chat_chunk(delta: dict | None, finish=None, usage=None, choices=True) -> dict:
    d = {"id": "chatcmpl-up", "object": "chat.completion.chunk", "created": 1, "model": "gpt-5.4-mini-2026-03-17",
         "choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}] if choices else []}
    if usage is not None:
        d["usage"] = usage
    return d


def chat_sse(include_usage: bool) -> bytes:
    chunks = [_chat_chunk({"role": "assistant", "content": ""}), _chat_chunk({"content": "Hel"}),
              _chat_chunk({"content": "lo"}), _chat_chunk({}, finish="stop")]
    if include_usage:
        chunks.append(_chat_chunk(None, usage={"prompt_tokens": 300, "completion_tokens": 20, "total_tokens": 320,
                                               "prompt_tokens_details": {"cached_tokens": 256}}, choices=False))
    return b"".join(f"data: {json.dumps(c)}\n\n".encode() for c in chunks) + b"data: [DONE]\n\n"


RESP_USAGE = {"input_tokens": 500, "input_tokens_details": {"cached_tokens": 128}, "output_tokens": 33,
              "output_tokens_details": {"reasoning_tokens": 16}, "total_tokens": 533}
RESP_JSON = {
    "id": "resp_up", "object": "response", "status": "completed", "model": "gpt-5.4-mini-2026-03-17",
    "output": [{"type": "reasoning", "id": "rs_1", "summary": []},
               {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
                "content": [{"type": "output_text", "text": "responses says hi", "annotations": []}]}],
    "usage": RESP_USAGE,
}
_RESP_EVENTS = [
    {"type": "response.created", "response": {**RESP_JSON, "status": "in_progress", "output": [], "usage": None}},
    {"type": "response.output_item.added", "output_index": 0, "item": {"type": "message", "id": "msg_1"}},
    {"type": "response.output_text.delta", "item_id": "msg_1", "output_index": 0, "content_index": 0, "delta": "Hi "},
    {"type": "response.output_text.delta", "item_id": "msg_1", "output_index": 0, "content_index": 0, "delta": "there"},
    {"type": "response.completed", "response": RESP_JSON},
]
RESP_SSE = b"".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode() for e in _RESP_EVENTS)


class FakeOpenAI:
    def __init__(self):
        self.requests: list[dict] = []
        self.app = self._build()

    def _build(self):
        app = FastAPI()

        @app.api_route("/{path:path}", methods=["GET", "POST"])
        async def any_route(request: Request, path: str):
            raw = await request.body()
            self.requests.append({"method": request.method, "path": request.url.path, "query": request.url.query,
                                  "headers": dict(request.headers), "body": raw})
            hdrs = {"x-request-id": "req_oai_1", "openai-processing-ms": "12"}
            body = json.loads(raw) if raw else {}

            def stream(data: bytes):
                async def gen():
                    for i in range(0, len(data), 29):
                        yield data[i:i + 29]
                return StreamingResponse(gen(), media_type="text/event-stream", headers=hdrs)

            if request.url.path == "/v1/chat/completions":
                if body.get("stream"):
                    return stream(chat_sse(bool((body.get("stream_options") or {}).get("include_usage"))))
                return Response(json.dumps(CHAT_JSON).encode(), media_type="application/json", headers=hdrs)
            if request.url.path == "/v1/responses":
                if body.get("stream"):
                    return stream(RESP_SSE)
                return Response(json.dumps(RESP_JSON).encode(), media_type="application/json", headers=hdrs)
            return JSONResponse({"object": "list", "data": [{"id": "gpt-5.4-mini"}], "path": request.url.path},
                                headers=hdrs)

        return app


class HostRouter(httpx.AsyncBaseTransport):
    """Send each request to the ASGI app registered for its host."""

    def __init__(self, apps: dict):
        self.transports = {h: httpx.ASGITransport(app=a) for h, a in apps.items()}

    async def handle_async_request(self, request):
        return await self.transports[request.url.host].handle_async_request(request)


class FakeUpstream:
    def __init__(self):
        self.requests: list[dict] = []
        self.app = self._build()

    def _build(self):
        app = FastAPI()

        @app.api_route("/{path:path}", methods=["GET", "POST"])
        async def any_route(request: Request, path: str):
            raw = await request.body()
            self.requests.append({"method": request.method, "path": request.url.path, "query": request.url.query,
                                  "headers": dict(request.headers), "body": raw})
            hdrs = {"request-id": "req_up_1", "anthropic-ratelimit-requests-remaining": "99"}
            if request.url.path == "/v1/messages":
                body = json.loads(raw)
                if body.get("stream"):
                    async def gen():
                        for i in range(0, len(SSE_BYTES), 37):  # awkward chunk boundaries
                            yield SSE_BYTES[i:i + 37]
                    return StreamingResponse(gen(), media_type="text/event-stream", headers=hdrs)
                return Response(json.dumps(JSON_MESSAGE).encode(), media_type="application/json", headers=hdrs)
            if request.url.path == "/v1/err":
                return JSONResponse({"type": "error"}, status_code=429, headers={"retry-after": "7"})
            return JSONResponse({"path": request.url.path, "query": request.url.query}, headers=hdrs)

        return app


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def upstream():
    return FakeUpstream()


@pytest.fixture
def openai_up():
    return FakeOpenAI()


@pytest.fixture
def fake_vllm():
    v = FakeVLLM()
    v.answer = "feat(api): add task router\n\n- route to live specialists"
    v.completion_tokens = 15
    return v


@pytest.fixture
def make_gateway(tmp_path, upstream, openai_up, fake_vllm):
    clients = []

    def _make(mode="on"):
        up = httpx.AsyncClient(transport=HostRouter({"upstream": upstream.app, "openai": openai_up.app}))
        vc = httpx.AsyncClient(transport=httpx.ASGITransport(app=fake_vllm.app), base_url="http://vllm")
        app = create_app(db_path=str(tmp_path / "gw.db"), upstream_client=up, vllm_client=vc, replace_mode=mode,
                         upstream_url="http://upstream", live_ttl=0,
                         openai_upstream_url="http://openai")
        c = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw")
        c.app = app
        clients.extend([up, vc, c])
        return c

    yield _make


def add_live_adapter(app, kind="commit_msg", adapter_id="a_live"):
    app.state.store.insert("adapters", {"id": adapter_id, "ts": 1.0, "kind": kind, "base": "b", "path": "/p",
                                        "status": "live"})


def rows(app):
    return app.state.store.query("SELECT * FROM gateway_calls ORDER BY ts, rowid")
