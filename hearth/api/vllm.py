"""Minimal async client helpers for the local vLLM OpenAI-compatible server."""
from __future__ import annotations

import re

import httpx


class VLLMError(Exception):
    pass


_THINK = re.compile(r"<think>.*?</think>\s*", re.S)


async def chat(
    client: httpx.AsyncClient,
    model: str,
    messages: list[dict],
    max_tokens: int = 1024,
    temperature: float = 0.2,
    timeout: float | None = None,
) -> dict:
    """POST /v1/chat/completions. Returns {text, prompt_tokens, completion_tokens, finish_reason}."""
    payload = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
    kwargs = {"timeout": timeout} if timeout is not None else {}
    try:
        r = await client.post("/v1/chat/completions", json=payload, **kwargs)
    except httpx.HTTPError as e:
        raise VLLMError(f"vLLM request failed: {type(e).__name__}: {e}") from e
    if r.status_code != 200:
        raise VLLMError(f"vLLM HTTP {r.status_code}: {r.text[:500]}")
    try:
        data = r.json()
        choice = data["choices"][0]
        text = choice["message"]["content"] or ""
    except (ValueError, KeyError, IndexError, TypeError) as e:
        raise VLLMError(f"bad vLLM response: {r.text[:500]}") from e
    usage = data.get("usage") or {}
    return {
        "text": _THINK.sub("", text).strip(),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "finish_reason": choice.get("finish_reason"),
    }


async def list_models(client: httpx.AsyncClient, timeout: float = 3.0) -> list[str]:
    r = await client.get("/v1/models", timeout=timeout)
    r.raise_for_status()
    return [m.get("id") for m in r.json().get("data", [])]
