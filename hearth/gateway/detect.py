"""Decide whether a model request (Anthropic Messages, OpenAI Chat Completions or Responses) can be answered by a
live local specialist (REPLACE)."""
from __future__ import annotations

import os
import re
import threading
import time
from typing import Mapping

from hearth.common import kinds
from hearth.common.schema import Kind

from .openai_fmt import CHAT, RESPONSES, extract_texts_chat, extract_texts_responses

ANTHROPIC = "anthropic"
# Agent maintenance calls (session titles, conversation summaries) that must never be classified into a job kind:
# OpenCode's title prompt mentions "commit message", and the user text it embeds is the user's first message.
SIDE_CALL = re.compile(
    r"name conversations|reply with a title|generate a (short |concise |brief )?title|title for (this|the) "
    r"conversation|session title|summari[sz]e (this|the) conversation|summary of (this|the) conversation",
    re.I,
)

FORCE_HEADER = "x-hearth-kind"
MAX_MESSAGES = 2
# Kinds the keyword classifier may route locally on its own; anything else needs the x-hearth-kind header.
AUTO_KINDS = {k.strip() for k in os.environ.get("HEARTH_AUTO_REPLACE_KINDS", "commit_msg").split(",") if k.strip()}


def _blocks_text(content) -> str | None:
    """Text of a message content / system field; None if it contains anything but text blocks."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return None
    parts = []
    for b in content:
        if not isinstance(b, dict) or b.get("type") != "text":
            return None  # image, document, tool_use, tool_result, thinking, ...
        parts.append(b.get("text") or "")
    return "\n".join(parts)


def extract_texts(body: dict, dialect: str = ANTHROPIC) -> tuple[str, str] | None:
    """(system_text, last_user_text) if the request has the replaceable shape, else None.

    Shape: no tools, only text content, at most MAX_MESSAGES messages, last one from the user.
    """
    if dialect == CHAT:
        return extract_texts_chat(body)
    if dialect == RESPONSES:
        return extract_texts_responses(body)
    if not isinstance(body, dict) or body.get("tools"):
        return None
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs or len(msgs) > MAX_MESSAGES:
        return None
    if not isinstance(msgs[-1], dict) or msgs[-1].get("role") != "user":
        return None
    texts = []
    for m in msgs:
        if not isinstance(m, dict):
            return None
        t = _blocks_text(m.get("content"))
        if t is None:
            return None
        texts.append(t)
    system = _blocks_text(body.get("system"))
    if system is None:
        return None
    if not texts[-1].strip():
        return None
    return system, texts[-1]


def candidate_kind(body: dict, headers: Mapping[str, str] | None = None, dialect: str = ANTHROPIC) -> Kind | None:
    """Kind of a replaceable-shaped request (forced by header or classified), regardless of adapters."""
    texts = extract_texts(body, dialect)
    if texts is None:
        return None
    forced = (headers or {}).get(FORCE_HEADER)
    if forced:
        try:
            return Kind(forced.strip())
        except ValueError:
            return None
    system, user = texts
    if SIDE_CALL.search(system):
        return None
    # Classify the user's request only: agent system prompts mention many job words (commit, review, logs, ...).
    return kinds.classify_kind(user)


class LiveAdapterCache:
    """kind -> live adapter row, re-read from the DB at most every `ttl` seconds."""

    def __init__(self, store, ttl: float = 5.0):
        self.store = store
        self.ttl = ttl
        self._at = 0.0
        self._val: dict[str, dict] = {}
        self._lock = threading.Lock()

    def get(self) -> dict[str, dict]:
        with self._lock:
            if time.monotonic() - self._at > self.ttl:
                try:
                    self._val = self.store.live_adapters()
                except Exception:  # noqa: BLE001 - a DB hiccup means "nothing live", never an error
                    self._val = {}
                self._at = time.monotonic()
            return self._val

    def invalidate(self) -> None:
        with self._lock:
            self._at = 0.0


_default_cache: LiveAdapterCache | None = None


def _default_live() -> dict[str, dict]:
    global _default_cache
    if _default_cache is None:
        from hearth.api.store import Store

        _default_cache = LiveAdapterCache(Store())
    return _default_cache.get()


def replace_allowed(kind: Kind, headers: Mapping[str, str] | None) -> bool:
    """Classifier-only kinds must be in AUTO_KINDS; any kind may be forced with the x-hearth-kind header."""
    return bool((headers or {}).get(FORCE_HEADER)) or kind.value in AUTO_KINDS


def detect_replaceable(body: dict, headers: Mapping[str, str] | None,
                       live_kinds: Mapping[str, object] | None = None, dialect: str = ANTHROPIC) -> Kind | None:
    """Kind to answer locally, or None. Requires a live adapter for the kind (default: the shared DB, cached 5s)."""
    if live_kinds is None:
        live_kinds = _default_live()
    k = candidate_kind(body, headers, dialect)
    if k is None or k.value not in live_kinds:
        return None
    if not replace_allowed(k, headers):
        return None
    return k
