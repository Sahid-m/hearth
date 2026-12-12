import sqlite3
import time

import pytest
from fastapi.testclient import TestClient

from hearth.common import config
from hearth.dashboard import app as dash
from hearth.dashboard import seed as seed_mod

DOWN = {"ok": False, "error": "ConnectError", "data": None}


def ok(data):
    return {"ok": True, "data": data}


def all_down():
    return {name: DOWN for name in dash.SOURCES}


def test_normalize_everything_down_is_quiet_and_complete():
    s = dash.normalize(all_down())
    assert s["online"] == {"api": False, "engine": False}
    assert len(s["gpus"]) == 8 and all(not g["online"] for g in s["gpus"])
    assert s["gpus"][config.SERVE_GPU]["role"] == "serving"
    assert s["gpus"][5]["role"] == "not ours"
    assert [a["key"] for a in s["agents"]] == ["claude-code", "codex", "opencode"]
    assert s["feed"] == [] and s["kinds"] == [] and s["adapters"] == []
    assert s["job"] is None and s["bench"] is None
    assert s["hero"]["net_usd"] == 0


def test_normalize_uses_local_bench_fallback_when_api_down():
    rows = [
        {"run_group": "g1", "ts": 1, "agent": "claude-code", "task": "t1", "mode": "baseline", "usd": 1.0,
         "frontier_input_tokens": 1000, "success": 1},
        {"run_group": "g1", "ts": 2, "agent": "claude-code", "task": "t1", "mode": "hearth", "usd": 0.25,
         "frontier_input_tokens": 300, "success": 1},
    ]
    s = dash.normalize(all_down(), rows)
    assert s["bench"]["source"] == "local"
    a = s["bench"]["agents"][0]
    assert a["usd_reduction"] == pytest.approx(0.75)
    assert a["token_reduction"] == pytest.approx(0.7)


def test_hero_from_ledger_and_breakdowns():
    now = time.time()
    ledger = {
        "since_ts": now - 3600, "delegated_tasks": 2, "delegated_tokens_saved": 9000, "delegated_usd_saved": 0.03,
        "gateway_calls": 2, "gateway_local": 1, "gateway_fallback": 0, "gateway_usd_saved": 0.02,
        "gpu_usd_cost": 0.005, "net_usd_saved": 0.045,
        "by_client": {"claude-code": {"n": 2, "tokens_saved": 9000, "usd_saved": 0.03}},
        "by_kind": {"summarize": {"n": 2, "tokens_saved": 9000, "usd_saved": 0.03}},
    }
    calls = [{"id": "g1", "ts": now, "client": "claude-code", "route": "local", "kind": "commit_msg",
              "input_tokens": 500, "output_tokens": 50, "est_usd_saved": 0.02, "latency_ms": 400},
             {"id": "g2", "ts": now - 5, "client": "claude-code", "route": "passthrough", "input_tokens": 900}]
    tasks = [{"id": "t1", "ts": now - 10, "client": "codex", "kind": "summarize", "est_frontier_tokens_saved": 4000,
              "est_usd_saved": 0.01, "latency_ms": 1200, "model": "spec-summarize"}]
    raw = all_down() | {"ledger": ok(ledger), "tasks": ok(tasks), "gateway_calls": ok({"items": calls})}
    s = dash.normalize(raw)
    assert s["online"]["api"] is True
    assert s["hero"]["net_usd"] == pytest.approx(0.045)
    assert s["hero"]["tokens_saved"] == 9000 + 550
    assert s["agents"][0]["usd"] == pytest.approx(0.03)
    assert s["kinds"][0]["kind"] == "summarize"
    feed = s["feed"]
    assert [r["id"] for r in feed] == ["g1", "g2", "t1"]
    assert feed[0]["route"] == "local" and feed[0]["tokens_saved"] == 550
    assert feed[1]["tokens_saved"] == 0
    assert feed[2]["route"] == "delegate" and feed[2]["specialist"] and feed[2]["agent_label"] == "Codex"


def test_breakdown_falls_back_to_rows_when_ledger_shape_unknown():
    now = time.time()
    ledger = {"since_ts": now - 100, "by_client": {"claude-code": {"weird": 1}}, "by_kind": {}}
    tasks = [{"ts": now, "client": "claude-code", "kind": "locate", "est_usd_saved": 0.5,
              "est_frontier_tokens_saved": 100}]
    s = dash.normalize(all_down() | {"ledger": ok(ledger), "tasks": ok(tasks)})
    assert s["agents"][0]["usd"] == pytest.approx(0.5)
    assert s["kinds"] == [{"kind": "locate", "usd": 0.5, "tokens": 100, "n": 1}]


def test_gpus_roles_and_yield():
    gpus = [{"idx": i, "util": 50, "mem_used_mb": 1000, "mem_total_mb": 49140, "foreign_procs": int(i > 1),
             "hearth_procs": int(i < 2), "idle": False, "allowed": i < 2} for i in range(8)]
    jobs = [{"id": "j", "kind": "train:commit_msg", "gpu": config.TRAIN_GPU, "status": "yielded",
             "started": time.time() - 60, "message": "step 30/120"}]
    out = dash.build_gpus(gpus, jobs)
    assert out[config.TRAIN_GPU]["role"] == "yielded"
    assert out[config.SERVE_GPU]["role"] == "serving"
    assert out[4]["role"] == "not ours" and out[4]["ours"] is False
    jobs[0]["status"] = "running"
    assert dash.build_gpus(gpus, jobs)[config.TRAIN_GPU]["role"] == "training"
    assert dash.build_gpus(gpus, [])[config.TRAIN_GPU]["role"] == "idle"


def test_pick_job_progress():
    jobs = [{"id": "old", "kind": "train:summarize", "status": "done", "started": 1, "ended": 2},
            {"id": "new", "kind": "train:explain", "gpu": 1, "status": "running", "started": time.time() - 30,
             "message": "step 120/480 · loss 0.8"}]
    j = dash.pick_job(jobs)
    assert j["id"] == "new" and j["target"] == "explain" and j["active"]
    assert j["progress"] == pytest.approx(0.25)
    assert dash.parse_progress({"progress": 40}) == pytest.approx(0.4)
    assert dash.parse_progress({"status": "running"}) is None


def test_bench_prefers_group_with_both_modes_and_means_repeats():
    rows = [
        {"run_group": "a", "ts": 10, "agent": "codex", "task": "t1", "mode": "baseline", "usd": 2.0, "success": 1},
        {"run_group": "a", "ts": 11, "agent": "codex", "task": "t1", "mode": "hearth", "usd": 1.0, "success": 1},
        {"run_group": "a", "ts": 12, "agent": "codex", "task": "t1", "mode": "hearth", "usd": 0.5, "success": 0},
        {"run_group": "b", "ts": 99, "agent": "codex", "task": "t1", "mode": "baseline", "usd": 9.0, "success": 1},
    ]
    b = dash.build_bench(rows)
    assert b["group"] == "a"
    a = b["agents"][0]
    assert a["hearth"]["usd"] == pytest.approx(0.75)
    assert a["hearth"]["success"] == 1 and a["hearth"]["n"] == 2
    assert a["usd_reduction"] == pytest.approx(0.625)


def test_seed_writes_demo_rows_and_refuses_real_db(tmp_path, monkeypatch):
    path = tmp_path / "demo.db"
    counts = seed_mod.seed(path, n_tasks=30, n_calls=10)
    assert counts["tasks"] == 30 and counts["gateway_calls"] == 10 and counts["bench_runs"] > 0
    conn = sqlite3.connect(path)
    ids = [r[0] for r in conn.execute("SELECT id FROM tasks")]
    assert all(i.startswith("demo_") for i in ids)
    assert all(r[0].startswith("[demo]") for r in conn.execute("SELECT instruction FROM tasks"))
    monkeypatch.setattr(seed_mod.config, "DB_PATH", path)
    with pytest.raises(SystemExit):
        seed_mod.seed(path)


def test_app_serves_page_and_state_with_upstreams_down(monkeypatch):
    monkeypatch.setattr(config, "API_URL", "http://127.0.0.1:9")
    monkeypatch.setattr(config, "ENGINE_URL", "http://127.0.0.1:9")
    monkeypatch.setattr(dash, "local_bench_rows", lambda: [])
    client = TestClient(dash.create_app())
    r = client.get("/")
    assert r.status_code == 200 and "Hearth" in r.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/app.css").status_code == 200
    s = client.get("/api/state").json()
    assert s["online"] == {"api": False, "engine": False}
    assert len(s["gpus"]) == 8
    assert client.get("/api/raw/ledger").json()["ok"] is False
    assert client.get("/api/raw/nope").status_code == 404
