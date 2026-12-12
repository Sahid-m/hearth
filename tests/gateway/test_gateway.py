import json

import pytest

from hearth.common import pricing, prompts
from hearth.common.schema import Kind
from hearth.gateway.detect import candidate_kind, detect_replaceable
from hearth.gateway.sse import UsageMeter, synthesize_stream

from .conftest import JSON_MESSAGE, SSE_BYTES, add_live_adapter, rows

pytestmark = pytest.mark.anyio

CC_HEADERS = {
    "authorization": "Bearer sk-ant-oat01-secret",
    "anthropic-version": "2023-06-01",
    "anthropic-beta": "oauth-2025-04-20,claude-code-20250219",
    "user-agent": "claude-cli/2.0.14 (external, cli)",
}
TOOL_REQ = {"model": "claude-sonnet-4-5", "max_tokens": 1000, "tools": [{"name": "Read", "input_schema": {}}],
            "messages": [{"role": "user", "content": "Write a commit message for my change"}]}
COMMIT_REQ = {"model": "claude-haiku-4-5", "max_tokens": 500, "system": "You are a helpful assistant.",
              "messages": [{"role": "user", "content": "Write a commit message for this diff:\n+print(1)"}]}


def parse_sse(data: bytes) -> list[tuple[str, dict]]:
    out = []
    assert data.endswith(b"\n\n")
    for frame in data.decode().split("\n\n"):
        if not frame:
            continue
        lines = frame.split("\n")
        assert lines[0].startswith("event: ") and lines[1].startswith("data: ") and len(lines) == 2
        ev, d = lines[0][7:], json.loads(lines[1][6:])
        assert d["type"] == ev
        out.append((ev, d))
    return out


# ---------------- passthrough ----------------

async def test_nonstream_passthrough_byte_identical_and_metered(make_gateway, upstream):
    gw = make_gateway("on")
    raw = json.dumps(TOOL_REQ).encode()
    r = await gw.post("/v1/messages?beta=true", content=raw, headers={**CC_HEADERS, "content-type": "application/json"})
    assert r.status_code == 200
    assert r.content == json.dumps(JSON_MESSAGE).encode()
    assert r.headers["request-id"] == "req_up_1"
    assert r.headers["anthropic-ratelimit-requests-remaining"] == "99"
    sent = upstream.requests[-1]
    assert sent["path"] == "/v1/messages" and sent["query"] == "beta=true" and sent["body"] == raw
    for k, v in CC_HEADERS.items():
        assert sent["headers"][k] == v
    assert sent["headers"]["accept-encoding"] == "identity"
    assert sent["headers"]["host"] == "upstream"
    [row] = rows(gw.app)
    assert row["route"] == "passthrough" and row["client"] == "claude-code" and row["streamed"] == 0
    assert row["model"] == "claude-haiku-4-5-20251001"
    assert (row["input_tokens"], row["output_tokens"]) == (50, 7)
    assert row["usd"] == pytest.approx(pricing.usd("claude-haiku-4-5", 50, 7))
    assert row["response_text"] == "upstream says hi"
    assert json.loads(row["request_json"]) == TOOL_REQ and row["prompt_sha"]
    assert row["kind"] is None  # has tools -> not a replaceable shape


async def test_stream_passthrough_byte_identical_and_metered(make_gateway, upstream):
    gw = make_gateway("on")
    req = {**TOOL_REQ, "stream": True}
    r = await gw.post("/v1/messages", json=req, headers={"x-api-key": "sk-ant-api-key", "user-agent": "opencode/0.5 ai-sdk"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.content == SSE_BYTES
    assert upstream.requests[-1]["headers"]["x-api-key"] == "sk-ant-api-key"
    [row] = rows(gw.app)
    assert row["streamed"] == 1 and row["client"] == "opencode"
    assert row["model"] == "claude-sonnet-4-5-20250929"
    assert (row["input_tokens"], row["output_tokens"], row["cache_write_tokens"], row["cache_read_tokens"]) == (1000, 42, 200, 3000)
    assert row["usd"] == pytest.approx(pricing.usd("claude-sonnet-4-5", 1000, 42, 3000, 200))
    assert row["response_text"] == "Hello world"


async def test_other_paths_forwarded_not_metered(make_gateway, upstream, openai_up):
    gw = make_gateway()
    # Anthropic SDKs always send anthropic-version -> Anthropic upstream, even for shared paths like /v1/models
    r = await gw.get("/v1/models?limit=5", headers={"x-api-key": "k", "anthropic-version": "2023-06-01"})
    assert r.json() == {"path": "/v1/models", "query": "limit=5"}
    r = await gw.post("/v1/messages/count_tokens", json={"model": "m", "messages": []})
    assert upstream.requests[-1]["path"] == "/v1/messages/count_tokens"
    r = await gw.get("/v1/err", headers={"anthropic-version": "2023-06-01"})
    assert r.status_code == 429 and r.headers["retry-after"] == "7"
    assert rows(gw.app) == []


async def test_upstream_unreachable_returns_502(make_gateway, tmp_path):
    import httpx

    from hearth.gateway.app import create_app

    def boom(request):
        raise httpx.ConnectError("down")

    app = create_app(db_path=str(tmp_path / "x.db"), upstream_client=httpx.AsyncClient(transport=httpx.MockTransport(boom)),
                     replace_mode="off", upstream_url="http://upstream")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as c:
        r = await c.post("/v1/messages", json=COMMIT_REQ)
    assert r.status_code == 502 and r.json()["type"] == "error"
    assert rows(app)[0]["status"] == 502


# ---------------- replace ----------------

async def test_replace_on_nonstream(make_gateway, upstream, fake_vllm):
    gw = make_gateway("on")
    add_live_adapter(gw.app)
    r = await gw.post("/v1/messages", json=COMMIT_REQ, headers=CC_HEADERS)
    assert r.status_code == 200 and upstream.requests == []
    msg = r.json()
    assert msg["type"] == "message" and msg["role"] == "assistant" and msg["model"] == "claude-haiku-4-5"
    assert msg["content"] == [{"type": "text", "text": fake_vllm.answer}]
    assert msg["stop_reason"] == "end_turn" and msg["usage"]["output_tokens"] == 15
    assert r.headers["x-hearth-route"] == "local"
    call = fake_vllm.calls[-1]
    assert call["model"] == "spec-commit_msg"
    assert call["messages"] == [{"role": "system", "content": prompts.SYSTEM[Kind.commit_msg]},
                                {"role": "user", "content": COMMIT_REQ["messages"][0]["content"]}]
    [row] = rows(gw.app)
    assert row["route"] == "local" and row["adapter_id"] == "a_live" and row["usd"] == 0
    assert row["kind"] == "commit_msg" and row["client"] == "claude-code"
    assert row["est_usd_saved"] == pytest.approx(pricing.usd("claude-haiku-4-5", row["input_tokens"], 15))
    assert row["est_usd_saved"] > 0


async def test_replace_on_stream_synthesizes_valid_sse(make_gateway, upstream, fake_vllm):
    gw = make_gateway("on")
    add_live_adapter(gw.app)
    r = await gw.post("/v1/messages", json={**COMMIT_REQ, "stream": True})
    assert r.status_code == 200 and upstream.requests == []
    assert r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.content)
    names = [e for e, _ in events]
    assert names[0] == "message_start" and names[1] == "content_block_start"
    assert names[-3:] == ["content_block_stop", "message_delta", "message_stop"]
    assert events[0][1]["message"]["model"] == "claude-haiku-4-5"
    text = "".join(d["delta"]["text"] for e, d in events if e == "content_block_delta")
    assert text == fake_vllm.answer
    delta = dict(events)["message_delta"]
    assert delta["delta"]["stop_reason"] == "end_turn" and delta["usage"]["output_tokens"] == 15
    # our own meter (same parser used for upstream streams) reads it back correctly
    m = UsageMeter(streamed=True)
    m.feed(r.content); m.finish()
    assert m.text == fake_vllm.answer and m.output_tokens == 15 and m.model == "claude-haiku-4-5"
    [row] = rows(gw.app)
    assert row["route"] == "local" and row["streamed"] == 1


async def test_replace_falls_back_on_local_error(make_gateway, upstream, fake_vllm):
    gw = make_gateway("on")
    add_live_adapter(gw.app)
    fake_vllm.fail_models.add("spec-commit_msg")
    r = await gw.post("/v1/messages", json={**COMMIT_REQ, "stream": True}, headers=CC_HEADERS)
    assert r.content == SSE_BYTES and len(upstream.requests) == 1
    assert upstream.requests[0]["headers"]["authorization"] == CC_HEADERS["authorization"]
    [row] = rows(gw.app)
    assert row["route"] == "fallback" and row["kind"] == "commit_msg" and row["adapter_id"] == "a_live"
    assert row["usd"] > 0 and row["output_tokens"] == 42


async def test_replace_falls_back_on_timeout(make_gateway, upstream, fake_vllm, monkeypatch):
    import hearth.gateway.app as gapp

    monkeypatch.setattr(gapp, "LOCAL_TIMEOUT_S", 0.05)
    fake_vllm.delay_s = 0.5
    gw = make_gateway("on")
    add_live_adapter(gw.app)
    r = await gw.post("/v1/messages", json=COMMIT_REQ)
    assert r.json() == JSON_MESSAGE
    assert rows(gw.app)[0]["route"] == "fallback"


async def test_replace_off_always_forwards(make_gateway, upstream, fake_vllm):
    gw = make_gateway("off")
    add_live_adapter(gw.app)
    r = await gw.post("/v1/messages", json=COMMIT_REQ)
    assert r.json() == JSON_MESSAGE and fake_vllm.calls == []
    [row] = rows(gw.app)
    assert row["route"] == "passthrough" and row["kind"] == "commit_msg"


async def test_no_live_adapter_forwards(make_gateway, upstream, fake_vllm):
    gw = make_gateway("on")
    add_live_adapter(gw.app, kind="summarize")
    await gw.post("/v1/messages", json=COMMIT_REQ)
    assert fake_vllm.calls == [] and rows(gw.app)[0]["route"] == "passthrough"


async def test_shadow_forwards_and_logs_local_row(make_gateway, upstream, fake_vllm):
    gw = make_gateway("shadow")
    add_live_adapter(gw.app)
    r = await gw.post("/v1/messages", json={**COMMIT_REQ, "stream": True}, headers=CC_HEADERS)
    assert r.content == SSE_BYTES and len(upstream.requests) == 1
    assert fake_vllm.calls[-1]["model"] == "spec-commit_msg"
    rs = rows(gw.app)
    assert sorted(x["route"] for x in rs) == ["local", "passthrough"]
    shadow = next(x for x in rs if x["route"] == "local")
    assert shadow["client"] == "gateway" and shadow["est_usd_saved"] == 0 and shadow["kind"] == "commit_msg"
    rj = json.loads(shadow["request_json"])
    assert rj["shadow"] is True and json.loads(rj["request"])["model"] == "claude-haiku-4-5"
    assert shadow["response_text"] == fake_vllm.answer
    assert shadow["request_json"].startswith('{"shadow": true')


async def test_forced_kind_header(make_gateway, upstream, fake_vllm):
    gw = make_gateway("on")
    add_live_adapter(gw.app, kind="summarize")
    req = {**COMMIT_REQ, "messages": [{"role": "user", "content": "hello there"}]}
    r = await gw.post("/v1/messages", json=req, headers={"x-hearth-kind": "summarize"})
    assert r.headers.get("x-hearth-route") == "local"
    assert fake_vllm.calls[-1]["model"] == "spec-summarize"
    # forced header is never forwarded upstream
    await gw.post("/v1/messages", json=TOOL_REQ, headers={"x-hearth-kind": "summarize"})
    assert "x-hearth-kind" not in upstream.requests[-1]["headers"]


# ---------------- detector / sse units ----------------

def test_detector_is_conservative():
    live = {"commit_msg": {}, "summarize": {}}
    assert detect_replaceable(COMMIT_REQ, {}, live) == Kind.commit_msg
    assert detect_replaceable(TOOL_REQ, {}, live) is None
    assert detect_replaceable({**COMMIT_REQ, "tools": []}, {}, live) == Kind.commit_msg
    img = {**COMMIT_REQ, "messages": [{"role": "user", "content": [
        {"type": "image", "source": {}}, {"type": "text", "text": "commit message"}]}]}
    assert detect_replaceable(img, {}, live) is None
    many = {**COMMIT_REQ, "messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
                                       {"role": "user", "content": "commit message"}]}
    assert detect_replaceable(many, {}, live) is None
    prefill = {**COMMIT_REQ, "messages": [{"role": "user", "content": "commit message"},
                                          {"role": "assistant", "content": "feat"}]}
    assert detect_replaceable(prefill, {}, live) is None
    blocks = {**COMMIT_REQ, "system": [{"type": "text", "text": "sys"}],
              "messages": [{"role": "user", "content": [{"type": "text", "text": "commit message please"}]}]}
    assert detect_replaceable(blocks, {}, live) == Kind.commit_msg
    assert detect_replaceable(COMMIT_REQ, {}, {"summarize": {}}) is None
    assert detect_replaceable(COMMIT_REQ, {"x-hearth-kind": "summarize"}, live) == Kind.summarize
    assert detect_replaceable(COMMIT_REQ, {"x-hearth-kind": "bogus"}, live) is None
    assert candidate_kind(COMMIT_REQ) == Kind.commit_msg


def test_meter_handles_crlf_and_garbage():
    m = UsageMeter(streamed=True)
    crlf = SSE_BYTES.replace(b"\n", b"\r\n")
    m.feed(b"data: \xff\xfe garbage\n\n")
    for i in range(0, len(crlf), 7):
        m.feed(crlf[i:i + 7])
    m.finish()
    assert m.input_tokens == 1000 and m.output_tokens == 42 and m.text == "Hello world"


def test_synthesize_stream_framing():
    frames = synthesize_stream("msg_x", "claude-opus-4-1", "x" * 100, 10, 5, chunk_chars=48)
    events = parse_sse(b"".join(frames))
    assert sum(1 for e, _ in events if e == "content_block_delta") == 3
    assert events[0][1]["message"]["content"] == [] and events[0][1]["message"]["stop_reason"] is None
