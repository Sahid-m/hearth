import json
import time

import pytest

from hearth.api.app import truncate_content
from hearth.common import config, pricing, prompts
from hearth.common.schema import Kind

pytestmark = pytest.mark.anyio


async def _register(api, kind="commit_msg", status="passed", path="/adapters/a1", id=None):
    body = {"kind": kind, "path": path, "status": status, "exam_pass_rate": 0.95, "exam_json": {"n": 20}}
    if id:
        body["id"] = id
    r = await api.post("/v1/adapters", json=body)
    assert r.status_code == 200, r.text
    return r.json()


async def test_task_uses_helper_without_live_adapter(api, fake_vllm):
    r = await api.post("/v1/tasks", json={
        "instruction": "Write a commit message for this diff", "content": "diff --git a b",
        "client": "claude-code", "frontier_model": "claude-sonnet-4-5", "max_tokens": 300,
    })
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["kind"] == "commit_msg"
    assert d["model"] == config.HELPER_MODEL and d["adapter_id"] is None
    assert d["answer"] == "fake answer"
    assert d["content_tokens"] == 1234
    saved, usd = pricing.delegated_savings(1234, 56, "claude-sonnet-4-5")
    assert d["est_frontier_tokens_saved"] == saved and d["est_usd_saved"] == pytest.approx(usd)
    call = fake_vllm.calls[-1]
    assert call["model"] == "helper" and call["temperature"] == 0.2 and call["max_tokens"] == 300
    assert call["messages"] == prompts.messages_for(Kind.commit_msg, "Write a commit message for this diff",
                                                    "diff --git a b")
    full = (await api.get(f"/v1/tasks/{d['task_id']}")).json()
    assert full["content"] == "diff --git a b" and full["client"] == "claude-code"
    assert full["gpu_seconds"] == pytest.approx(full["latency_ms"] / 1000)


async def test_task_routes_to_live_specialist(api, fake_vllm):
    a = await _register(api)
    r = await api.post(f"/v1/adapters/{a['id']}/status", json={"status": "live"})
    assert r.status_code == 200 and r.json()["status"] == "live"
    d = (await api.post("/v1/tasks", json={"instruction": "x", "kind": "commit_msg", "content": "c"})).json()
    assert d["model"] == "spec-commit_msg" and d["adapter_id"] == a["id"]
    assert fake_vllm.calls[-1]["model"] == "spec-commit_msg"
    # other kinds still go to the helper
    d2 = (await api.post("/v1/tasks", json={"instruction": "summarize this log", "content": "c"})).json()
    assert d2["kind"] == "summarize" and d2["model"] == "helper"


async def test_specialist_error_falls_back_to_helper(api, fake_vllm):
    a = await _register(api, status="live")
    fake_vllm.fail_models.add("spec-commit_msg")
    d = (await api.post("/v1/tasks", json={"instruction": "x", "kind": "commit_msg"})).json()
    assert d["model"] == "helper" and d["adapter_id"] is None
    assert [c["model"] for c in fake_vllm.calls] == ["spec-commit_msg", "helper"]
    assert a["status"] == "live"


async def test_helper_error_returns_502_and_logs(api, fake_vllm):
    fake_vllm.fail_models.add("helper")
    r = await api.post("/v1/tasks", json={"instruction": "explain", "content": "abc"})
    assert r.status_code == 502
    tid = r.json()["detail"]["task_id"]
    row = (await api.get(f"/v1/tasks/{tid}")).json()
    assert row["error"] and row["est_usd_saved"] == 0


async def test_content_tokens_estimated_when_no_usage(api, fake_vllm):
    fake_vllm.prompt_tokens = None
    content = "x" * 4000
    d = (await api.post("/v1/tasks", json={"instruction": "summarize", "content": content})).json()
    assert d["content_tokens"] == pricing.estimate_tokens(content)


def test_truncate_content():
    s = "H" * 600 + "T" * 600
    out = truncate_content(s, 400)
    assert out.startswith("H" * 200) and out.endswith("T" * 200)
    assert "[... truncated 800 chars ...]" in out
    assert truncate_content("short", 400) == "short"


async def test_long_content_truncated_before_vllm(api, fake_vllm, monkeypatch):
    monkeypatch.setattr(config, "HELPER_MAX_INPUT_TOKENS", 100)
    content = "a" * 1000
    await api.post("/v1/tasks", json={"instruction": "summarize", "content": content})
    user = fake_vllm.calls[-1]["messages"][1]["content"]
    assert "[... truncated 600 chars ...]" in user


async def test_feedback(api):
    d = (await api.post("/v1/tasks", json={"instruction": "explain"})).json()
    r = await api.post("/v1/feedback", json={"task_id": d["task_id"], "ok": False, "note": "wrong file"})
    assert r.json() == {"recorded": True}
    row = (await api.get(f"/v1/tasks/{d['task_id']}")).json()
    assert row["feedback_ok"] == 0 and row["feedback_note"] == "wrong file"
    assert (await api.post("/v1/feedback", json={"task_id": "nope", "ok": True})).status_code == 404


async def test_list_tasks_filters_and_preview(api, fake_vllm):
    fake_vllm.answer = "A" * 1000
    await api.post("/v1/tasks", json={"instruction": "explain", "client": "codex", "content": "secret"})
    await api.post("/v1/tasks", json={"instruction": "summarize", "client": "opencode"})
    rows = (await api.get("/v1/tasks")).json()
    assert len(rows) == 2 and rows[0]["kind"] == "summarize"  # newest first
    assert "content" not in rows[0] and "answer" not in rows[0]
    assert len(rows[0]["answer_preview"]) == 300
    assert [r["client"] for r in (await api.get("/v1/tasks?client=codex")).json()] == ["codex"]
    assert [r["kind"] for r in (await api.get("/v1/tasks?kind=explain")).json()] == ["explain"]
    assert len((await api.get("/v1/tasks?limit=1")).json()) == 1


async def test_ledger_math(api, fake_vllm):
    store = api.app.state.store
    t = time.time()
    store.insert("tasks", {"id": "t1", "ts": t, "client": "claude-code", "kind": "summarize", "instruction": "i",
                           "gpu_seconds": 2.0, "est_frontier_tokens_saved": 1000, "est_usd_saved": 0.003})
    store.insert("tasks", {"id": "t2", "ts": t, "client": "codex", "kind": "summarize", "instruction": "i",
                           "gpu_seconds": 1.0, "est_frontier_tokens_saved": 500, "est_usd_saved": 0.0015})
    store.insert("tasks", {"id": "t_old", "ts": t - 10 * 86400, "client": "codex", "kind": "explain",
                           "instruction": "i", "gpu_seconds": 99.0, "est_frontier_tokens_saved": 9, "est_usd_saved": 9})
    store.insert("tasks", {"id": "t_err", "ts": t, "client": "codex", "kind": "explain", "instruction": "i",
                           "error": "boom"})
    gw = dict(ts=t, model="claude-sonnet-4-5", streamed=0, status=200)
    store.insert("gateway_calls", {**gw, "id": "g1", "client": "claude-code", "route": "passthrough", "usd": 0.05})
    store.insert("gateway_calls", {**gw, "id": "g2", "client": "claude-code", "kind": "commit_msg", "route": "local",
                                   "usd": 0, "est_usd_saved": 0.01, "latency_ms": 1000, "input_tokens": 300,
                                   "output_tokens": 20})
    store.insert("gateway_calls", {**gw, "id": "g3", "client": "opencode", "route": "fallback", "usd": 0.02})
    store.insert("gateway_calls", {**gw, "id": "g4", "client": "gateway", "kind": "commit_msg", "route": "local",
                                   "usd": 0, "est_usd_saved": 0, "latency_ms": 500,
                                   "request_json": json.dumps({"shadow": True, "request": "{}"})})
    s = (await api.get(f"/v1/ledger?since={t - 3600}")).json()
    assert s["delegated_tasks"] == 2
    assert s["delegated_tokens_saved"] == 1500
    assert s["delegated_usd_saved"] == pytest.approx(0.0045)
    assert s["gateway_calls"] == 3 and s["gateway_local"] == 1 and s["gateway_fallback"] == 1
    assert s["gateway_usd_spent"] == pytest.approx(0.07)
    assert s["gateway_usd_saved"] == pytest.approx(0.01)
    assert s["gpu_seconds"] == pytest.approx(4.5)  # 2 + 1 tasks, 1 local, 0.5 shadow
    assert s["gpu_usd_cost"] == pytest.approx(pricing.gpu_cost(4.5))
    assert s["net_usd_saved"] == pytest.approx(0.0045 + 0.01 - pricing.gpu_cost(4.5))
    assert s["by_kind"]["summarize"] == {"count": 2, "tokens_saved": 1500, "usd_saved": pytest.approx(0.0045)}
    assert s["by_kind"]["commit_msg"]["count"] == 1 and s["by_kind"]["commit_msg"]["tokens_saved"] == 320
    assert s["by_client"]["claude-code"]["count"] == 2
    assert s["by_client"]["codex"]["count"] == 1
    # default since = local midnight excludes the 10-day-old task
    s2 = (await api.get("/v1/ledger")).json()
    assert s2["delegated_tasks"] == 2 and s2["since_ts"] <= t


async def test_gateway_calls_listing(api):
    store = api.app.state.store
    store.insert("gateway_calls", {"id": "g1", "ts": 1.0, "client": "unknown", "route": "passthrough",
                                   "request_json": '{"big": 1}', "response_text": "hi"})
    rows = (await api.get("/v1/gateway_calls")).json()
    assert rows[0]["id"] == "g1" and "request_json" not in rows[0] and rows[0]["shadow"] is False


async def test_adapter_promotion_loads_lora_and_retires_previous(api, fake_vllm):
    a1 = await _register(api, path="/ad/one")
    a2 = await _register(api, path="/ad/two")
    r = await api.post(f"/v1/adapters/{a1['id']}/status", json={"status": "live"})
    assert r.json()["status"] == "live"
    assert fake_vllm.lora_calls == [("load", {"lora_name": "spec-commit_msg", "lora_path": "/ad/one"})]
    r = await api.post(f"/v1/adapters/{a2['id']}/status", json={"status": "live"})
    assert r.json()["status"] == "live"
    # already loaded under that name -> unload first, then load the new path
    assert fake_vllm.lora_calls[1:] == [
        ("unload", {"lora_name": "spec-commit_msg"}),
        ("load", {"lora_name": "spec-commit_msg", "lora_path": "/ad/two"}),
    ]
    by_id = {a["id"]: a for a in (await api.get("/v1/adapters")).json()}
    assert by_id[a1["id"]]["status"] == "retired" and by_id[a2["id"]]["status"] == "live"
    assert json.loads(by_id[a1["id"]]["exam_json"]) == {"n": 20}
    # retiring the live one unloads it
    await api.post(f"/v1/adapters/{a2['id']}/status", json={"status": "retired"})
    assert fake_vllm.lora_calls[-1] == ("unload", {"lora_name": "spec-commit_msg"})
    assert "spec-commit_msg" not in fake_vllm.loaded


async def test_promotion_failure_keeps_status(api, fake_vllm):
    a = await _register(api)
    api.app.state.vllm.base_url = "http://vllm/nope"  # every vLLM route 404s -> load fails
    r = await api.post(f"/v1/adapters/{a['id']}/status", json={"status": "live"})
    assert r.status_code == 502
    assert (await api.get("/v1/adapters")).json()[0]["status"] == "passed"


async def test_bench_insert_and_get(api):
    rows = [
        {"run_group": "g1", "agent": "claude-code", "task": "t1", "mode": "baseline", "usd": 1.0, "ts": 10.0},
        {"run_group": "g1", "agent": "claude-code", "task": "t1", "mode": "hearth", "usd": 0.4, "ts": 11.0,
         "success": True, "raw_json": {"x": 1}},
        {"run_group": "g2", "agent": "codex", "task": "t1", "mode": "baseline", "ts": 20.0},
    ]
    r = await api.post("/v1/bench", json=rows)
    assert r.json()["inserted"] == 3
    latest = (await api.get("/v1/bench")).json()
    assert latest["run_group"] == "g2" and len(latest["runs"]) == 1
    g1 = (await api.get("/v1/bench?run_group=g1")).json()
    assert [x["mode"] for x in g1["runs"]] == ["baseline", "hearth"]
    assert g1["runs"][1]["success"] == 1 and json.loads(g1["runs"][1]["raw_json"]) == {"x": 1}
    assert (await api.post("/v1/bench", json=[{"run_group": "g", "agent": "a", "task": "t", "mode": "m",
                                               "bogus": 1}])).status_code == 422


async def test_health(api, fake_vllm):
    fake_vllm.loaded.add("spec-summarize")
    h = (await api.get("/health")).json()
    assert h["ok"] and h["vllm"] == "up" and "spec-summarize" in h["models"] and h["db"].endswith("h.db")
    api.app.state.vllm.base_url = "http://vllm/nope"
    h = (await api.get("/health")).json()
    assert h["vllm"] == "down" and h["models"] == []
