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
def fake_vllm():
    v = FakeVLLM()
    v.answer = "feat(api): add task router\n\n- route to live specialists"
    v.completion_tokens = 15
    return v


@pytest.fixture
def make_gateway(tmp_path, upstream, fake_vllm):
    clients = []

    def _make(mode="on"):
        up = httpx.AsyncClient(transport=httpx.ASGITransport(app=upstream.app))
        vc = httpx.AsyncClient(transport=httpx.ASGITransport(app=fake_vllm.app), base_url="http://vllm")
        app = create_app(db_path=str(tmp_path / "gw.db"), upstream_client=up, vllm_client=vc, replace_mode=mode,
                         upstream_url="http://upstream", live_ttl=0)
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
