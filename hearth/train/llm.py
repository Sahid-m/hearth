"""Small OpenAI wrapper for the teacher and the judge: disk cache, retries with backoff, bounded concurrency.

Every response is cached under {DATA_DIR}/cache/openai keyed by a hash of (model, messages, params), so reruns of
the data or exam stages cost nothing.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Iterable, TypeVar

from hearth.common import config

T = TypeVar("T")
R = TypeVar("R")

DEFAULT_CONCURRENCY = int(os.environ.get("HEARTH_OPENAI_CONCURRENCY", "16"))
DEFAULT_EFFORT = os.environ.get("HEARTH_OPENAI_REASONING_EFFORT", "low")  # gpt-5 family: minimal|low|medium|high


class LLMError(RuntimeError):
    pass


class LLM:
    """Thread-safe cached chat client. `chat()` returns the assistant text or raises LLMError."""

    def __init__(self, model: str, cache_dir: Path | None = None, reasoning_effort: str | None = DEFAULT_EFFORT,
                 max_attempts: int = 6, client=None):
        self.model = model
        self.cache_dir = Path(cache_dir or (config.DATA_DIR / "cache" / "openai"))
        self.reasoning_effort = reasoning_effort or None
        self.max_attempts = max_attempts
        self._client = client
        self._lock = threading.Lock()
        self.calls = 0       # network calls made (cache misses)
        self.cache_hits = 0
        self.input_tokens = 0
        self.output_tokens = 0

    # -- client --------------------------------------------------------------------------------------------
    def client(self):
        if self._client is None:
            from openai import OpenAI  # lazy: tests never need it

            self._client = OpenAI(max_retries=0, timeout=180)
        return self._client

    # -- cache ---------------------------------------------------------------------------------------------
    def _key(self, messages: list[dict], max_tokens: int, json_mode: bool) -> str:
        blob = json.dumps({"model": self.model, "messages": messages, "max_tokens": max_tokens,
                           "json": json_mode, "effort": self.reasoning_effort}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / key[:2] / f"{key}.json"

    def cached(self, messages: list[dict], max_tokens: int = 2000, json_mode: bool = False) -> str | None:
        p = self._cache_path(self._key(messages, max_tokens, json_mode))
        if p.exists():
            try:
                return json.loads(p.read_text())["text"]
            except Exception:
                return None
        return None

    # -- call ----------------------------------------------------------------------------------------------
    def chat(self, messages: list[dict], max_tokens: int = 2000, json_mode: bool = False) -> str:
        key = self._key(messages, max_tokens, json_mode)
        path = self._cache_path(key)
        if path.exists():
            try:
                text = json.loads(path.read_text())["text"]
                with self._lock:
                    self.cache_hits += 1
                return text
            except Exception:
                pass
        text, usage = self._call(messages, max_tokens, json_mode)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps({"model": self.model, "text": text, "usage": usage, "ts": time.time()}))
        os.replace(tmp, path)
        return text

    def _call(self, messages: list[dict], max_tokens: int, json_mode: bool) -> tuple[str, dict]:
        effort = self.reasoning_effort
        last: Exception | None = None
        for attempt in range(self.max_attempts):
            kwargs: dict = {"model": self.model, "messages": messages, "max_completion_tokens": max_tokens}
            if effort:
                kwargs["reasoning_effort"] = effort
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            try:
                resp = self.client().chat.completions.create(**kwargs)
                text = (resp.choices[0].message.content or "").strip()
                usage = {}
                if getattr(resp, "usage", None) is not None:
                    usage = {"in": resp.usage.prompt_tokens, "out": resp.usage.completion_tokens}
                with self._lock:
                    self.calls += 1
                    self.input_tokens += usage.get("in", 0) or 0
                    self.output_tokens += usage.get("out", 0) or 0
                if not text:
                    # Usually the reasoning budget ate the output; give it more room once and retry.
                    max_tokens = min(max_tokens * 2, 16000)
                    raise LLMError(f"empty completion (finish_reason={resp.choices[0].finish_reason})")
                return text, usage
            except Exception as e:  # noqa: BLE001 - classify below
                last = e
                name = type(e).__name__
                msg = str(e)
                if name == "BadRequestError":
                    if effort and "reasoning" in msg.lower():
                        effort = None  # model without reasoning support: drop the param and retry
                        continue
                    if json_mode and "response_format" in msg:
                        json_mode = False
                        continue
                    raise LLMError(msg) from e
                if name in ("AuthenticationError", "PermissionDeniedError", "NotFoundError"):
                    raise LLMError(msg) from e
                sleep = min(60.0, (2 ** attempt) + random.random())
                print(f"[llm] {self.model} attempt {attempt + 1} failed: {name}: {msg[:160]}; sleeping {sleep:.1f}s",
                      file=sys.stderr)
                time.sleep(sleep)
        raise LLMError(f"gave up after {self.max_attempts} attempts: {last}")

    def stats(self) -> dict:
        return {"model": self.model, "calls": self.calls, "cache_hits": self.cache_hits,
                "input_tokens": self.input_tokens, "output_tokens": self.output_tokens}


def pmap(fn: Callable[[T], R], items: Iterable[T], workers: int = DEFAULT_CONCURRENCY,
         label: str = "") -> list[R]:
    """Ordered parallel map with a progress line every ~10%. `fn` must catch its own errors: one bad item must
    never kill the batch."""
    items = list(items)
    if not items:
        return []
    out: list = [None] * len(items)
    done = 0
    step = max(1, len(items) // 10)
    lock = threading.Lock()

    def run(i_item):
        nonlocal done
        i, item = i_item
        out[i] = fn(item)
        with lock:
            done += 1
            if label and (done % step == 0 or done == len(items)):
                print(f"[{label}] {done}/{len(items)}", file=sys.stderr, flush=True)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        list(ex.map(run, enumerate(items)))
    return out
