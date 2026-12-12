"""Anthropic SSE: incremental usage/text meter for proxied streams, and event synthesis for local answers.

UsageMeter is also the base class of the OpenAI meters in openai_fmt.py (override _on_event / _on_json)."""
from __future__ import annotations

import json
import uuid

TEXT_CAP = 50_000


class UsageMeter:
    """Feed raw response bytes (SSE or JSON); read usage + text afterwards. Never raises from feed()."""

    def __init__(self, streamed: bool, json_cap: int = 8_000_000):
        self.streamed = streamed
        self.model: str | None = None
        self.input_tokens = 0
        self.output_tokens = 0
        self.cache_read = 0
        self.cache_write = 0
        self.stop_reason: str | None = None
        self.saw_usage = False
        self._text: list[str] = []
        self._text_len = 0
        self._buf = b""
        self._json_cap = json_cap
        self._json_overflow = False

    @property
    def text(self) -> str:
        return "".join(self._text)[:TEXT_CAP]

    def _add_text(self, t: str) -> None:
        if t and self._text_len < TEXT_CAP:
            self._text.append(t)
            self._text_len += len(t)

    def _usage(self, u: dict | None) -> None:
        if not u:
            return
        self.saw_usage = True
        if u.get("input_tokens") is not None:
            self.input_tokens = int(u["input_tokens"])
        if u.get("output_tokens") is not None:
            self.output_tokens = int(u["output_tokens"])
        if u.get("cache_read_input_tokens") is not None:
            self.cache_read = int(u["cache_read_input_tokens"])
        if u.get("cache_creation_input_tokens") is not None:
            self.cache_write = int(u["cache_creation_input_tokens"])

    def feed(self, chunk: bytes) -> None:
        try:
            if not self.streamed:
                if len(self._buf) + len(chunk) <= self._json_cap:
                    self._buf += chunk
                else:
                    self._json_overflow = True
                return
            self._buf += chunk
            self._buf = self._buf.replace(b"\r\n", b"\n")
            while b"\n\n" in self._buf:
                raw, self._buf = self._buf.split(b"\n\n", 1)
                self._event(raw)
        except Exception:  # noqa: BLE001 - metering must never break the proxy
            pass

    def _event(self, raw: bytes) -> None:
        data_lines = [ln[5:].lstrip() for ln in raw.split(b"\n") if ln.startswith(b"data:")]
        if not data_lines:
            return
        data = b"\n".join(data_lines)
        if data.strip() == b"[DONE]":
            return
        try:
            ev = json.loads(data)
        except ValueError:
            return
        if isinstance(ev, dict):
            self._on_event(ev)

    def _on_event(self, ev: dict) -> None:
        """One parsed SSE data payload (Anthropic Messages events)."""
        t = ev.get("type")
        if t == "message_start":
            msg = ev.get("message") or {}
            self.model = msg.get("model") or self.model
            self._usage(msg.get("usage"))
        elif t == "message_delta":
            self._usage(ev.get("usage"))
            self.stop_reason = (ev.get("delta") or {}).get("stop_reason") or self.stop_reason
        elif t == "content_block_delta":
            d = ev.get("delta") or {}
            if d.get("type") == "text_delta":
                self._add_text(d.get("text", ""))
        elif t == "content_block_start":
            b = ev.get("content_block") or {}
            if b.get("type") == "text":
                self._add_text(b.get("text", ""))

    def _on_json(self, msg: dict) -> None:
        """Whole non-stream response body (Anthropic Message)."""
        self.model = msg.get("model") or self.model
        self._usage(msg.get("usage"))
        self.stop_reason = msg.get("stop_reason")
        for block in msg.get("content") or []:
            if block.get("type") == "text":
                self._add_text(block.get("text", ""))

    def finish(self) -> None:
        try:
            if self.streamed:
                if self._buf.strip():
                    self._event(self._buf)
                self._buf = b""
                return
            if self._json_overflow or not self._buf:
                return
            msg = json.loads(self._buf)
            if isinstance(msg, dict):
                self._on_json(msg)
        except Exception:  # noqa: BLE001
            pass
        finally:
            self._buf = b""


def new_message_id() -> str:
    return "msg_hearth_" + uuid.uuid4().hex[:24]


def message_json(msg_id: str, model: str, text: str, input_tokens: int, output_tokens: int,
                 stop_reason: str = "end_turn") -> dict:
    return {
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": text}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        },
    }


def _frame(event: str, data: dict) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n".encode()


def synthesize_stream(msg_id: str, model: str, text: str, input_tokens: int, output_tokens: int,
                      stop_reason: str = "end_turn", chunk_chars: int = 48) -> list[bytes]:
    """SSE frames equivalent to a streamed Anthropic Messages response containing one text block."""
    start = message_json(msg_id, model, "", input_tokens, 1, stop_reason)
    start["content"] = []
    start["stop_reason"] = None
    frames = [
        _frame("message_start", {"type": "message_start", "message": start}),
        _frame("content_block_start",
               {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        _frame("ping", {"type": "ping"}),
    ]
    for i in range(0, len(text), chunk_chars):
        frames.append(_frame("content_block_delta", {
            "type": "content_block_delta", "index": 0,
            "delta": {"type": "text_delta", "text": text[i:i + chunk_chars]},
        }))
    frames.append(_frame("content_block_stop", {"type": "content_block_stop", "index": 0}))
    frames.append(_frame("message_delta", {
        "type": "message_delta",
        "delta": {"stop_reason": stop_reason, "stop_sequence": None},
        "usage": {"output_tokens": output_tokens},
    }))
    frames.append(_frame("message_stop", {"type": "message_stop"}))
    return frames
