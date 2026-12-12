"""OpenAI dialects (Chat Completions and Responses): replaceable-shape detection, usage meters, local-answer synthesis.

Token convention in gateway_calls (same as Anthropic): input_tokens = uncached input, cache_read_tokens = cached input.
OpenAI reports prompt/input tokens *including* cached ones, so the meters subtract.
"""
from __future__ import annotations

import json
import time
import uuid

from .sse import UsageMeter

CHAT = "chat"
RESPONSES = "responses"
MAX_TURNS = 2  # non-system messages allowed in a replaceable request

_SYSTEM_ROLES = ("system", "developer")


# ---------------- detection ----------------

def _parts_text(content, allowed: tuple[str, ...]) -> str | None:
    """Text of a message content (string or list of parts); None if any part is not text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return None
    out = []
    for p in content:
        if isinstance(p, str):
            out.append(p)
            continue
        if not isinstance(p, dict) or p.get("type") not in allowed:
            return None  # image_url, input_image, input_file, input_audio, refusal, ...
        out.append(p.get("text") or "")
    return "\n".join(out)


def _text_format_ok(fmt) -> bool:
    return fmt is None or (isinstance(fmt, dict) and fmt.get("type") in (None, "text"))


def _split_turns(items: list[tuple[str, str]]) -> tuple[str, str] | None:
    system = [t for r, t in items if r in _SYSTEM_ROLES]
    turns = [(r, t) for r, t in items if r not in _SYSTEM_ROLES]
    if not turns or len(turns) > MAX_TURNS or turns[-1][0] != "user" or not turns[-1][1].strip():
        return None
    return "\n".join(system), turns[-1][1]


def extract_texts_chat(body: dict) -> tuple[str, str] | None:
    """(system_text, last_user_text) for a replaceable Chat Completions request, else None."""
    if not isinstance(body, dict) or body.get("tools") or body.get("functions"):
        return None
    if (body.get("n") or 1) != 1 or not _text_format_ok(body.get("response_format")):
        return None
    if body.get("audio") or (body.get("modalities") and body.get("modalities") != ["text"]):
        return None
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return None
    items = []
    for m in msgs:
        if not isinstance(m, dict) or m.get("tool_calls") or m.get("function_call"):
            return None
        role = m.get("role")
        if role not in ("system", "developer", "user", "assistant"):
            return None  # tool / function results
        t = _parts_text(m.get("content"), ("text",))
        if t is None:
            return None
        items.append((role, t))
    return _split_turns(items)


def extract_texts_responses(body: dict) -> tuple[str, str] | None:
    """(system_text, last_user_text) for a replaceable Responses API request, else None."""
    if not isinstance(body, dict) or body.get("tools") or body.get("previous_response_id") or body.get("prompt"):
        return None
    if not _text_format_ok((body.get("text") or {}).get("format") if isinstance(body.get("text"), dict) else None):
        return None
    inp = body.get("input")
    items: list[tuple[str, str]] = []
    instructions = body.get("instructions")
    if instructions is not None:
        if not isinstance(instructions, str):
            return None
        items.append(("system", instructions))
    if isinstance(inp, str):
        items.append(("user", inp))
    elif isinstance(inp, list) and inp:
        for it in inp:
            if not isinstance(it, dict) or it.get("type", "message") != "message":
                return None  # function_call, function_call_output, reasoning, item_reference, ...
            role = it.get("role")
            if role not in ("system", "developer", "user", "assistant"):
                return None
            t = _parts_text(it.get("content"), ("input_text", "output_text", "text"))
            if t is None:
                return None
            items.append((role, t))
    else:
        return None
    return _split_turns(items)


# ---------------- meters ----------------

def _openai_usage(meter: UsageMeter, u: dict | None, in_key: str, out_key: str, details_key: str) -> None:
    if not isinstance(u, dict):
        return
    meter.saw_usage = True
    total_in = int(u.get(in_key) or 0)
    cached = int(((u.get(details_key) or {}).get("cached_tokens")) or 0)
    meter.cache_read = cached
    meter.input_tokens = max(0, total_in - cached)
    meter.output_tokens = int(u.get(out_key) or 0)


class ChatMeter(UsageMeter):
    """Chat Completions: JSON body, or chunk stream whose last chunk carries usage (only with include_usage)."""

    def _on_event(self, ev: dict) -> None:
        self.model = ev.get("model") or self.model
        for ch in ev.get("choices") or []:
            d = ch.get("delta") or {}
            if isinstance(d.get("content"), str):
                self._add_text(d["content"])
            if ch.get("finish_reason"):
                self.stop_reason = ch["finish_reason"]
        if ev.get("usage"):
            _openai_usage(self, ev["usage"], "prompt_tokens", "completion_tokens", "prompt_tokens_details")

    def _on_json(self, msg: dict) -> None:
        self.model = msg.get("model") or self.model
        for ch in msg.get("choices") or []:
            m = ch.get("message") or {}
            if isinstance(m.get("content"), str):
                self._add_text(m["content"])
            self.stop_reason = ch.get("finish_reason") or self.stop_reason
        _openai_usage(self, msg.get("usage"), "prompt_tokens", "completion_tokens", "prompt_tokens_details")


class ResponsesMeter(UsageMeter):
    """Responses API: JSON body, or SSE whose response.completed (or .incomplete/.failed) carries usage."""

    def _response(self, r: dict | None) -> None:
        if not isinstance(r, dict):
            return
        self.model = r.get("model") or self.model
        self.stop_reason = r.get("status") or self.stop_reason
        if r.get("usage"):
            _openai_usage(self, r["usage"], "input_tokens", "output_tokens", "input_tokens_details")

    def _on_event(self, ev: dict) -> None:
        t = ev.get("type", "")
        if t == "response.output_text.delta":
            self._add_text(ev.get("delta") or "")
        elif t in ("response.created", "response.in_progress", "response.completed", "response.incomplete",
                   "response.failed"):
            self._response(ev.get("response"))

    def _on_json(self, msg: dict) -> None:
        self._response(msg)
        for item in msg.get("output") or []:
            if isinstance(item, dict) and item.get("type") == "message":
                for part in item.get("content") or []:
                    if isinstance(part, dict) and part.get("type") == "output_text":
                        self._add_text(part.get("text") or "")


# ---------------- local-answer synthesis ----------------

def _sse(data: dict, event: str | None = None) -> bytes:
    head = f"event: {event}\n" if event else ""
    return f"{head}data: {json.dumps(data, separators=(',', ':'))}\n\n".encode()


def _chunks(text: str, n: int = 48) -> list[str]:
    return [text[i:i + n] for i in range(0, len(text), n)] or [""]


def chat_usage(input_tokens: int, output_tokens: int) -> dict:
    return {
        "prompt_tokens": input_tokens, "completion_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "prompt_tokens_details": {"cached_tokens": 0}, "completion_tokens_details": {"reasoning_tokens": 0},
    }


def chat_completion_json(model: str, text: str, input_tokens: int, output_tokens: int, finish: str = "stop") -> dict:
    return {
        "id": "chatcmpl-hearth" + uuid.uuid4().hex[:20], "object": "chat.completion", "created": int(time.time()),
        "model": model, "system_fingerprint": None,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text, "refusal": None},
                     "logprobs": None, "finish_reason": finish}],
        "usage": chat_usage(input_tokens, output_tokens),
    }


def chat_completion_stream(model: str, text: str, input_tokens: int, output_tokens: int, finish: str = "stop",
                           include_usage: bool = False) -> list[bytes]:
    cid, created = "chatcmpl-hearth" + uuid.uuid4().hex[:20], int(time.time())

    def chunk(choices: list, **extra) -> bytes:
        d = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
             "system_fingerprint": None, "choices": choices, **extra}
        if include_usage and "usage" not in d:
            d["usage"] = None
        return _sse(d)

    frames = [chunk([{"index": 0, "delta": {"role": "assistant", "content": ""}, "logprobs": None,
                      "finish_reason": None}])]
    for piece in _chunks(text):
        if piece:
            frames.append(chunk([{"index": 0, "delta": {"content": piece}, "logprobs": None, "finish_reason": None}]))
    frames.append(chunk([{"index": 0, "delta": {}, "logprobs": None, "finish_reason": finish}]))
    if include_usage:
        frames.append(chunk([], usage=chat_usage(input_tokens, output_tokens)))
    frames.append(b"data: [DONE]\n\n")
    return frames


def responses_usage(input_tokens: int, output_tokens: int) -> dict:
    return {
        "input_tokens": input_tokens, "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": output_tokens, "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": input_tokens + output_tokens,
    }


def _response_obj(rid: str, created: int, model: str, body: dict, status: str, output: list, usage: dict | None,
                  incomplete: bool = False) -> dict:
    return {
        "id": rid, "object": "response", "created_at": created, "status": status, "background": False,
        "error": None, "incomplete_details": {"reason": "max_output_tokens"} if incomplete else None,
        "instructions": body.get("instructions"), "max_output_tokens": body.get("max_output_tokens"),
        "model": model, "output": output, "parallel_tool_calls": True, "previous_response_id": None,
        "reasoning": {"effort": None, "summary": None}, "service_tier": "default", "store": False,
        "temperature": body.get("temperature", 1.0), "text": {"format": {"type": "text"}}, "tool_choice": "auto",
        "tools": [], "top_p": body.get("top_p", 1.0), "truncation": "disabled", "usage": usage, "user": None,
        "metadata": body.get("metadata") or {},
    }


def _message_item(item_id: str, text: str, status: str) -> dict:
    content = [{"type": "output_text", "annotations": [], "logprobs": [], "text": text}] if status == "completed" else []
    return {"id": item_id, "type": "message", "status": status, "content": content, "role": "assistant"}


def responses_json(model: str, text: str, input_tokens: int, output_tokens: int, body: dict,
                   incomplete: bool = False) -> dict:
    rid, item_id = "resp_hearth" + uuid.uuid4().hex[:24], "msg_hearth" + uuid.uuid4().hex[:24]
    status = "incomplete" if incomplete else "completed"
    return _response_obj(rid, int(time.time()), model, body, status, [_message_item(item_id, text, "completed")],
                         responses_usage(input_tokens, output_tokens), incomplete)


def responses_stream(model: str, text: str, input_tokens: int, output_tokens: int, body: dict,
                     incomplete: bool = False) -> list[bytes]:
    rid, item_id = "resp_hearth" + uuid.uuid4().hex[:24], "msg_hearth" + uuid.uuid4().hex[:24]
    created = int(time.time())
    seq = iter(range(1_000_000))
    frames: list[bytes] = []

    def emit(etype: str, **data) -> None:
        frames.append(_sse({"type": etype, "sequence_number": next(seq), **data}, event=etype))

    pending = _response_obj(rid, created, model, body, "in_progress", [], None)
    emit("response.created", response=pending)
    emit("response.in_progress", response=pending)
    emit("response.output_item.added", output_index=0, item=_message_item(item_id, "", "in_progress"))
    part0 = {"type": "output_text", "annotations": [], "logprobs": [], "text": ""}
    emit("response.content_part.added", item_id=item_id, output_index=0, content_index=0, part=part0)
    for piece in _chunks(text):
        if piece:
            emit("response.output_text.delta", item_id=item_id, output_index=0, content_index=0, delta=piece,
                 logprobs=[])
    emit("response.output_text.done", item_id=item_id, output_index=0, content_index=0, text=text, logprobs=[])
    emit("response.content_part.done", item_id=item_id, output_index=0, content_index=0, part={**part0, "text": text})
    done_item = _message_item(item_id, text, "completed")
    emit("response.output_item.done", output_index=0, item=done_item)
    status = "incomplete" if incomplete else "completed"
    final = _response_obj(rid, created, model, body, status, [done_item],
                          responses_usage(input_tokens, output_tokens), incomplete)
    emit("response.incomplete" if incomplete else "response.completed", response=final)
    return frames
