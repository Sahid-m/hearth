"""Thin async client for the Hearth API (brunel :8789 through the SSH tunnel)."""
from __future__ import annotations

import os

import httpx

from hearth.common import config
from hearth.common.schema import Client, FeedbackRequest, Kind, TaskRequest, TaskResponse

TIMEOUT_S = float(os.environ.get("HEARTH_TASK_TIMEOUT_S", "120"))

# Tests swap this for an httpx.MockTransport.
transport: httpx.AsyncBaseTransport | None = None


class HearthUnavailable(Exception):
    """The Hearth API could not answer. The message tells the agent to do the work itself."""


def api_url() -> str:
    return os.environ.get("HEARTH_API_URL", config.API_URL).rstrip("/")


def client_name() -> Client:
    try:
        return Client(os.environ.get("HEARTH_CLIENT", "unknown"))
    except ValueError:
        return Client.unknown


def _http(timeout: float = TIMEOUT_S) -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url=api_url(), timeout=timeout, transport=transport, trust_env=False)


def _explain(e: Exception) -> str:
    if isinstance(e, httpx.TimeoutException):
        return f"timed out after {TIMEOUT_S:.0f}s"
    if isinstance(e, httpx.ConnectError):
        return f"cannot reach {api_url()} (is the SSH tunnel up?)"
    if isinstance(e, httpx.HTTPStatusError):
        body = e.response.text[:300].replace("\n", " ")
        return f"HTTP {e.response.status_code}: {body}"
    return f"{type(e).__name__}: {e}"


async def post_task(
    instruction: str, content: str, kind: Kind | None, repo_hash: str | None, max_tokens: int = 1024,
) -> TaskResponse:
    req = TaskRequest(
        instruction=instruction, content=content, kind=kind, client=client_name(), repo_hash=repo_hash,
        max_tokens=max_tokens, frontier_model=os.environ.get("HEARTH_FRONTIER_MODEL") or None,
    )
    try:
        async with _http() as http:
            r = await http.post("/v1/tasks", json=req.model_dump(mode="json", exclude_none=True))
            r.raise_for_status()
            return TaskResponse.model_validate(r.json())
    except Exception as e:  # noqa: BLE001 - every failure becomes a clear "do it yourself" message
        raise HearthUnavailable(_explain(e)) from e


async def post_feedback(task_id: str, ok: bool, note: str | None) -> dict:
    req = FeedbackRequest(task_id=task_id, ok=ok, note=note)
    try:
        async with _http(15) as http:
            r = await http.post("/v1/feedback", json=req.model_dump(mode="json", exclude_none=True))
            r.raise_for_status()
            return r.json() if r.content else {}
    except Exception as e:  # noqa: BLE001
        raise HearthUnavailable(_explain(e)) from e


async def get_json(path: str, params: dict | None = None, timeout: float = 5) -> dict:
    try:
        async with _http(timeout) as http:
            r = await http.get(path, params=params)
            r.raise_for_status()
            return r.json()
    except Exception as e:  # noqa: BLE001
        raise HearthUnavailable(_explain(e)) from e
