import json

import httpx
import pytest

from hearth.common import pricing, prompts
from hearth.common.schema import Kind
from hearth.gateway import openai_fmt as oai
from hearth.gateway.detect import candidate_kind, detect_replaceable

from .conftest import CHAT_JSON, RESP_JSON, RESP_SSE, add_live_adapter, chat_sse, rows

pytestmark = pytest.mark.anyio

OC_HEADERS = {"authorization": "Bearer sk-proj-secret", "user-agent": "opencode/2.4.5 ai-sdk/openai/3.0.0",
              "openai-organization": "org-1"}
TOOLS = [{"type": "function", "name": "read", "parameters": {}}]
CHAT_COMMIT = {"model": "gpt-5.4-mini", "messages": [
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": "Write a commit message for this diff:\n+print(1)"}]}
RESP_COMMIT = {"model": "gpt-5.4-mini", "instructions": "You are helpful.",
               "input": [{"role": "user", "content": [{"type": "input_text",
                                                        "text": "Write a commit message for this diff:\n+x"}]}]}


def sse_frames(data: bytes) -> list[tuple[str | None, str]]:
    out = []
    assert data.endswith(b"\n\n")
    for frame in data.decode().split("\n\n"):
        if not frame:
            continue
        ev, payload = None, None
        for line in frame.split("\n"):
            if line.startswith("event: "):
                ev = line[7:]
            elif line.startswith("data: "):
                payload = line[6:]
            else:
                raise AssertionError(f"bad SSE line {line!r}")
        out.append((ev, payload))
    return out


# ---------------- passthrough + metering ----------------

async def test_chat_nonstream_passthrough_metered(make_gateway, openai_up, upstream):
    gw = make_gateway()
    raw = json.dumps({**CHAT_COMMIT, "tools": TOOLS}).encode()
    r = await gw.post("/v1/chat/completions", content=raw, headers={**OC_HEADERS, "content-type": "application/json"})
    assert r.content == json.dumps(CHAT_JSON).encode()
    assert r.headers["x-request-id"] == "req_oai_1"
    assert upstream.requests == []
    sent = openai_up.requests[-1]
    assert sent["path"] == "/v1/chat/completions" and sent["body"] == raw
    for k, v in OC_HEADERS.items():
        assert sent["headers"][k] == v
    [row] = rows(gw.app)
    assert row["client"] == "opencode" and row["route"] == "passthrough" and row["streamed"] == 0
    assert row["model"] == "gpt-5.4-mini-2026-03-17"
    assert (row["input_tokens"], row["cache_read_tokens"], row["output_tokens"]) == (20, 100, 9)
    assert row["usd"] == pytest.approx(pricing.usd("gpt-5.4-mini", 20, 9, 100))
    assert row["response_text"] == "openai says hi"


async def test_chat_stream_with_include_usage(make_gateway, openai_up):
    gw = make_gateway()
    req = {**CHAT_COMMIT, "tools": TOOLS, "stream": True, "stream_options": {"include_usage": True}}
    r = await gw.post("/v1/chat/completions", json=req, headers=OC_HEADERS)
    assert r.content == chat_sse(True)
    [row] = rows(gw.app)
    assert row["streamed"] == 1
    assert (row["input_tokens"], row["cache_read_tokens"], row["output_tokens"]) == (44, 256, 20)
    assert row["usd"] == pytest.approx(pricing.usd("gpt-5.4-mini", 44, 20, 256)) and row["usd"] > 0
    assert row["response_text"] == "Hello"


async def test_chat_stream_without_usage_is_estimated(make_gateway, openai_up):
    gw = make_gateway()
    req = {**CHAT_COMMIT, "tools": TOOLS, "stream": True}
    r = await gw.post("/v1/chat/completions", json=req, headers=OC_HEADERS)
    assert r.content == chat_sse(False)
    [row] = rows(gw.app)
    assert row["input_tokens"] > 0 and row["output_tokens"] == pricing.estimate_tokens("Hello") and row["usd"] > 0


async def test_responses_nonstream_and_stream_metered(make_gateway, openai_up):
    gw = make_gateway()
    req = {**RESP_COMMIT, "tools": TOOLS}
    r = await gw.post("/v1/responses", json=req, headers={**OC_HEADERS, "user-agent": "codex_cli_rs/0.50"})
    assert r.json() == RESP_JSON
    r = await gw.post("/v1/responses", json={**req, "stream": True}, headers=OC_HEADERS)
    assert r.content == RESP_SSE
    ns, st = rows(gw.app)
    assert ns["client"] == "codex" and st["client"] == "opencode"
    for row in (ns, st):
        assert (row["input_tokens"], row["cache_read_tokens"], row["output_tokens"]) == (372, 128, 33)
        assert row["usd"] == pytest.approx(pricing.usd("gpt-5.4-mini", 372, 33, 128))
    assert ns["response_text"] == "responses says hi" and st["response_text"] == "Hi there"
    assert st["streamed"] == 1 and ns["streamed"] == 0


async def test_other_openai_paths_forwarded(make_gateway, openai_up, upstream):
    gw = make_gateway()
    r = await gw.get("/v1/models", headers={"authorization": "Bearer sk"})
    assert r.json()["data"][0]["id"] == "gpt-5.4-mini" and upstream.requests == []
    await gw.post("/v1/embeddings", json={"model": "text-embedding-3-small", "input": "x"})
    assert openai_up.requests[-1]["path"] == "/v1/embeddings"
    assert rows(gw.app) == []


async def test_openai_upstream_unreachable(tmp_path):
    from hearth.gateway.app import create_app

    def boom(request):
        raise httpx.ConnectError("down")

    app = create_app(db_path=str(tmp_path / "x.db"), upstream_client=httpx.AsyncClient(transport=httpx.MockTransport(boom)),
                     replace_mode="off", openai_upstream_url="http://openai")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as c:
        r = await c.post("/v1/chat/completions", json=CHAT_COMMIT)
    assert r.status_code == 502 and "message" in r.json()["error"]


# ---------------- replace ----------------

async def test_chat_replace_nonstream(make_gateway, openai_up, fake_vllm):
    gw = make_gateway("on")
    add_live_adapter(gw.app)
    r = await gw.post("/v1/chat/completions", json=CHAT_COMMIT, headers=OC_HEADERS)
    assert openai_up.requests == [] and r.headers["x-hearth-route"] == "local"
    d = r.json()
    assert d["object"] == "chat.completion" and d["model"] == "gpt-5.4-mini"
    assert d["choices"][0]["message"] == {"role": "assistant", "content": fake_vllm.answer, "refusal": None}
    assert d["choices"][0]["finish_reason"] == "stop" and d["usage"]["completion_tokens"] == 15
    call = fake_vllm.calls[-1]
    assert call["model"] == "spec-commit_msg"
    assert call["messages"] == [{"role": "system", "content": prompts.SYSTEM[Kind.commit_msg]},
                                {"role": "user", "content": CHAT_COMMIT["messages"][1]["content"]}]
    [row] = rows(gw.app)
    assert row["route"] == "local" and row["usd"] == 0 and row["client"] == "opencode"
    assert row["est_usd_saved"] == pytest.approx(pricing.usd("gpt-5.4-mini", row["input_tokens"], 15))


@pytest.mark.parametrize("include_usage", [True, False])
async def test_chat_replace_stream(make_gateway, openai_up, fake_vllm, include_usage):
    gw = make_gateway("on")
    add_live_adapter(gw.app)
    req = {**CHAT_COMMIT, "stream": True}
    if include_usage:
        req["stream_options"] = {"include_usage": True}
    r = await gw.post("/v1/chat/completions", json=req)
    assert openai_up.requests == []
    frames = sse_frames(r.content)
    assert all(ev is None for ev, _ in frames) and frames[-1][1] == "[DONE]"
    chunks = [json.loads(p) for _, p in frames[:-1]]
    assert all(c["object"] == "chat.completion.chunk" and c["model"] == "gpt-5.4-mini" for c in chunks)
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
    assert text == fake_vllm.answer
    # same meter we use on real upstream streams reads it back
    m = oai.ChatMeter(streamed=True)
    m.feed(r.content); m.finish()
    assert m.text == fake_vllm.answer and m.stop_reason == "stop"
    if include_usage:
        assert chunks[-1]["choices"] == [] and chunks[-1]["usage"]["completion_tokens"] == 15
        assert m.output_tokens == 15
    else:
        assert all("usage" not in c for c in chunks)


async def test_responses_replace_nonstream(make_gateway, openai_up, fake_vllm):
    gw = make_gateway("on")
    add_live_adapter(gw.app)
    r = await gw.post("/v1/responses", json={**RESP_COMMIT, "max_output_tokens": 200})
    assert openai_up.requests == []
    d = r.json()
    assert d["object"] == "response" and d["status"] == "completed" and d["model"] == "gpt-5.4-mini"
    assert d["output"][0]["content"][0] == {"type": "output_text", "annotations": [], "logprobs": [],
                                            "text": fake_vllm.answer}
    assert d["usage"]["output_tokens"] == 15
    assert fake_vllm.calls[-1]["max_tokens"] == 200
    m = oai.ResponsesMeter(streamed=False)
    m.feed(r.content); m.finish()
    assert m.text == fake_vllm.answer and m.output_tokens == 15


async def test_responses_replace_stream(make_gateway, openai_up, fake_vllm):
    gw = make_gateway("on")
    add_live_adapter(gw.app)
    r = await gw.post("/v1/responses", json={**RESP_COMMIT, "stream": True}, headers=OC_HEADERS)
    assert openai_up.requests == [] and r.headers["content-type"].startswith("text/event-stream")
    frames = sse_frames(r.content)
    events = [(ev, json.loads(p)) for ev, p in frames]
    names = [ev for ev, _ in events]
    assert all(ev == d["type"] for ev, d in events)
    assert [d["sequence_number"] for _, d in events] == list(range(len(events)))
    assert names[:4] == ["response.created", "response.in_progress", "response.output_item.added",
                         "response.content_part.added"]
    assert names[-4:] == ["response.output_text.done", "response.content_part.done", "response.output_item.done",
                          "response.completed"]
    text = "".join(d["delta"] for ev, d in events if ev == "response.output_text.delta")
    assert text == fake_vllm.answer
    done = events[-1][1]["response"]
    assert done["status"] == "completed" and done["usage"]["output_tokens"] == 15 and done["model"] == "gpt-5.4-mini"
    m = oai.ResponsesMeter(streamed=True)
    m.feed(r.content); m.finish()
    assert m.text == fake_vllm.answer and m.output_tokens == 15
    [row] = rows(gw.app)
    assert row["route"] == "local" and row["streamed"] == 1 and row["client"] == "opencode"


@pytest.mark.parametrize("path,req", [("/v1/chat/completions", CHAT_COMMIT), ("/v1/responses", RESP_COMMIT)])
async def test_openai_replace_falls_back_on_local_error(make_gateway, openai_up, fake_vllm, path, req):
    gw = make_gateway("on")
    add_live_adapter(gw.app)
    fake_vllm.fail_models.add("spec-commit_msg")
    r = await gw.post(path, json={**req, "stream": True}, headers=OC_HEADERS)
    assert len(openai_up.requests) == 1 and r.status_code == 200
    assert openai_up.requests[0]["headers"]["authorization"] == OC_HEADERS["authorization"]
    [row] = rows(gw.app)
    assert row["route"] == "fallback" and row["adapter_id"] == "a_live" and row["kind"] == "commit_msg"
    assert row["usd"] > 0


async def test_openai_shadow(make_gateway, openai_up, fake_vllm):
    gw = make_gateway("shadow")
    add_live_adapter(gw.app)
    r = await gw.post("/v1/responses", json={**RESP_COMMIT, "stream": True})
    assert r.content == RESP_SSE and len(openai_up.requests) == 1
    rs = rows(gw.app)
    assert sorted(x["route"] for x in rs) == ["local", "passthrough"]
    shadow = next(x for x in rs if x["route"] == "local")
    assert shadow["request_json"].startswith('{"shadow": true') and shadow["est_usd_saved"] == 0


async def test_auto_kinds_rule_applies(make_gateway, openai_up, fake_vllm):
    """summarize is live but not in AUTO_KINDS: classifier alone must not replace; the header may."""
    gw = make_gateway("on")
    add_live_adapter(gw.app, kind="summarize", adapter_id="a_sum")
    req = {"model": "gpt-5.4-mini", "messages": [{"role": "user", "content": "Summarize this log: ..."}]}
    r = await gw.post("/v1/chat/completions", json=req)
    assert r.json() == CHAT_JSON and fake_vllm.calls == []
    r = await gw.post("/v1/chat/completions", json=req, headers={"x-hearth-kind": "summarize"})
    assert r.headers["x-hearth-route"] == "local"


# ---------------- detector units ----------------

def test_openai_detector_shapes():
    live = {"commit_msg": {}}
    C, R = oai.CHAT, oai.RESPONSES
    assert detect_replaceable(CHAT_COMMIT, {}, live, C) == Kind.commit_msg
    assert detect_replaceable({**CHAT_COMMIT, "tools": TOOLS}, {}, live, C) is None
    assert detect_replaceable({**CHAT_COMMIT, "response_format": {"type": "json_schema"}}, {}, live, C) is None
    img = {**CHAT_COMMIT, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "commit message"}, {"type": "image_url", "image_url": {"url": "x"}}]}]}
    assert detect_replaceable(img, {}, live, C) is None
    long = {**CHAT_COMMIT, "messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
                                        {"role": "user", "content": "commit message"}]}
    assert detect_replaceable(long, {}, live, C) is None
    tool_msg = {**CHAT_COMMIT, "messages": [{"role": "tool", "content": "x"}, {"role": "user", "content": "commit message"}]}
    assert detect_replaceable(tool_msg, {}, live, C) is None
    dev = {"model": "m", "messages": [{"role": "developer", "content": [{"type": "text", "text": "sys"}]},
                                      {"role": "user", "content": [{"type": "text", "text": "commit message pls"}]}]}
    assert detect_replaceable(dev, {}, live, C) == Kind.commit_msg

    assert detect_replaceable(RESP_COMMIT, {}, live, R) == Kind.commit_msg
    assert detect_replaceable({"model": "m", "input": "write a commit message"}, {}, live, R) == Kind.commit_msg
    assert detect_replaceable({**RESP_COMMIT, "tools": TOOLS}, {}, live, R) is None
    assert detect_replaceable({**RESP_COMMIT, "previous_response_id": "resp_1"}, {}, live, R) is None
    fc = {**RESP_COMMIT, "input": RESP_COMMIT["input"] + [{"type": "function_call_output", "call_id": "c", "output": "x"}]}
    assert detect_replaceable(fc, {}, live, R) is None
    rimg = {"model": "m", "input": [{"role": "user", "content": [{"type": "input_text", "text": "commit message"},
                                                                  {"type": "input_image", "image_url": "x"}]}]}
    assert detect_replaceable(rimg, {}, live, R) is None
    assert detect_replaceable({**RESP_COMMIT, "text": {"format": {"type": "json_schema"}}}, {}, live, R) is None
    assert candidate_kind(RESP_COMMIT, {"x-hearth-kind": "review"}, R) == Kind.review


def test_side_calls_and_system_prompt_do_not_classify():
    """OpenCode's title prompt mentions 'commit message'; agent system prompts mention job words too."""
    title = {"model": "gpt-6-luna", "input": [
        {"role": "developer", "content": "You name conversations so the user can find them later in a list of past "
                                         "sessions. ... Write it in your own words rather than copying a heading, "
                                         "commit message, command, or long path from the message."},
        {"role": "user", "content": [{"type": "input_text", "text": "Here is the first message of the conversation:"
                                      "\n\n<message>\nWrite a commit message for my diff\n</message>"}]}]}
    assert candidate_kind(title, {}, oai.RESPONSES) is None
    assert detect_replaceable(title, {}, {"commit_msg": {}}, oai.RESPONSES) is None
    agent = {"model": "m", "instructions": "Only write a commit message when asked. Review carefully.",
             "input": "explain how the retry loop works"}
    assert candidate_kind(agent, {}, oai.RESPONSES) == Kind.explain
