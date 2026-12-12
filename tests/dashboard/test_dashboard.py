import sqlite3
import time

import httpx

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


# ---------------------------------------------------------------- real engine shapes (hearth/engine/core.py)

def engine_job(**kw):
    j = {"id": "job_1", "kind": "train:commit_msg", "gpu": config.TRAIN_GPU, "status": "running",
         "started": time.time() - 120, "ended": None, "gpu_seconds": 100.0, "message": "training",
         "progress": {"step": 120, "total_steps": 400, "loss": 0.734, "eta_s": 300.0}, "progress_frac": 0.3,
         "trainer_state": "training", "pid": 123, "ckpt": None, "log_path": None, "args": {}, "stopping": False}
    j.update(kw)
    return j


def engine_gpu(idx, **kw):
    g = {"idx": idx, "util": 10, "mem_used_mb": 1000, "mem_total_mb": 49140, "foreign_procs": 0, "hearth_procs": 0,
         "idle": True, "allowed": idx in config.ALLOWED_GPUS, "foreign": [], "hearth": [], "demo_foreign": False,
         "idle_for_s": 30.0, "busy_reason": None, "train_gpu": idx == config.TRAIN_GPU, "stale": False}
    g.update(kw)
    return g


def test_parse_progress_prefers_engine_fields_then_falls_back():
    assert dash.parse_progress(engine_job()) == pytest.approx(0.3)
    assert dash.parse_progress(engine_job(progress_frac=None)) == pytest.approx(0.3)  # 120/400
    assert dash.parse_progress(engine_job(progress_frac=None, progress=None, message="step 50/200")) == pytest.approx(0.25)
    assert dash.parse_progress(engine_job(progress_frac=None, progress=None, message="training")) is None
    assert dash.parse_progress(engine_job(progress_frac=None, progress=None, status="done", message="done")) == 1.0
    assert dash.parse_progress(engine_job(progress_frac=None, progress={"step": None, "total_steps": None,
                                                                         "loss": 1.0, "eta_s": None})) is None


def test_pick_job_exposes_step_loss_eta_and_simulation():
    j = dash.pick_job([engine_job()])
    assert (j["step"], j["total_steps"], j["loss"], j["eta_s"]) == (120, 400, pytest.approx(0.734), 300.0)
    assert j["progress"] == pytest.approx(0.3) and not j["simulated"] and j["trainer_state"] == "training"
    y = dash.pick_job([engine_job(status="yielded", gpu_idle_for_s=4.0, progress_frac=0.3,
                                  message="stepped aside for pid 9 (demo-foreign simulation); checkpoint saved")])
    assert y["simulated"] and y["gpu_idle_for_s"] == 4.0
    real = dash.pick_job([engine_job(status="yielded", message="stepped aside for pid 77 (alice); checkpoint saved")])
    assert not real["simulated"]
    legacy = dash.pick_job([engine_job(progress=None, progress_frac=None, message="step 10/40 · loss 1.5")])
    assert (legacy["step"], legacy["total_steps"], legacy["loss"]) == (10, 40, 1.5)


def test_gpus_use_engine_extras_and_demo_foreign():
    t = config.TRAIN_GPU
    gpus = [engine_gpu(i) for i in range(8)]
    gpus[t] = engine_gpu(t, demo_foreign=True, foreign=["pid 9 (demo-foreign simulation)"], foreign_procs=1,
                         busy_reason="foreign: pid 9 (demo-foreign simulation)", util=70)
    gpus[3] = engine_gpu(3, foreign=["pid 5 (bob)"], foreign_procs=1, stale=True)
    out = dash.build_gpus(gpus, [])  # no job at all: demo_foreign alone shows the yielded state
    assert out[t]["role"] == "yielded" and out[t]["simulated"] is True
    assert out[t]["foreign"] == ["pid 9 (demo-foreign simulation)"] and out[t]["busy_reason"].startswith("foreign")
    assert out[3]["role"] == "not ours" and out[3]["stale"] is True and out[3]["foreign_procs"] == 1
    # a real foreign process: yielded job, not a simulation
    gpus[t] = engine_gpu(t, foreign=["pid 77 (alice)"], foreign_procs=1)
    out = dash.build_gpus(gpus, [engine_job(status="yielded", message="stepped aside for pid 77 (alice)")])
    assert out[t]["role"] == "yielded" and out[t]["simulated"] is False
    # trainer asked to stop counts as stepping aside; plain running is training
    assert dash.build_gpus([engine_gpu(i) for i in range(8)], [engine_job(stopping=True)])[t]["role"] == "yielded"
    assert dash.build_gpus([engine_gpu(i) for i in range(8)], [engine_job()])[t]["role"] == "training"


def test_train_gpu_follows_engine_flag(monkeypatch):
    gpus = [engine_gpu(i, train_gpu=(i == 0)) for i in range(8)]
    out = dash.build_gpus(gpus, [engine_job(gpu=0)])
    assert out[0]["role"] == "training" and out[0]["train_gpu"]
    s = dash.normalize(all_down() | {"gpus": ok(gpus), "jobs": ok([engine_job(gpu=0)])})
    assert s["config"]["train_gpu"] == 0


def test_fake_server_matches_engine_shapes(tmp_path):
    from hearth.common.schema import GpuState, JobInfo
    from hearth.dashboard import fake
    path = tmp_path / "demo.db"
    seed_mod.seed(path, n_tasks=10, n_calls=5)
    sim = fake.Sim(path, simulate=True)
    client = TestClient(fake.create_app(sim))
    gpus = client.get("/v1/gpus").json()
    extras = {"foreign", "hearth", "demo_foreign", "idle_for_s", "busy_reason", "train_gpu", "stale"}
    for g in gpus:
        GpuState(**g)
        assert extras <= set(g)
    jobs = client.get("/v1/jobs").json()
    for j in jobs:
        JobInfo(**j)
        assert {"progress", "progress_frac", "trainer_state", "args", "stopping"} <= set(j)
        assert set(j["progress"]) == {"step", "total_steps", "loss", "eta_s"}
    sim.force_yield = True
    sim.tick()
    gpus = client.get("/v1/gpus").json()
    train = next(g for g in gpus if g["train_gpu"])
    assert train["demo_foreign"] and "demo-foreign simulation" in train["foreign"][0]
    running = [j for j in client.get("/v1/jobs").json() if j["status"] == "yielded"]
    assert running and running[0]["message"].startswith("stepped aside for pid") and "gpu_idle_for_s" in running[0]
    s = dash.normalize(all_down() | {"gpus": ok(gpus), "jobs": ok(client.get("/v1/jobs").json())})
    assert s["gpus"][config.TRAIN_GPU]["role"] == "yielded" and s["gpus"][config.TRAIN_GPU]["simulated"]
    assert s["job"]["simulated"] and s["job"]["step"] is not None


# ---------------------------------------------------------------- dashboard shape: ranges, series, KPIs, views

def test_range_since():
    now = 1_000_000.0
    assert dash.range_since("1h", now) == now - 3600
    assert dash.range_since("all", now) == 0.0
    assert dash.range_since("today", now) == dash._start_of_today()


def test_series_buckets_split_delegate_and_replace():
    now = time.time()
    tasks = [{"id": "t1", "ts": now - 50, "est_usd_saved": 0.5, "est_frontier_tokens_saved": 100, "gpu_seconds": 2},
             {"id": "t2", "ts": now - 3000, "est_usd_saved": 0.25, "est_frontier_tokens_saved": 50},
             {"id": "t3", "ts": now - 10, "est_usd_saved": 9, "error": "boom"},
             {"id": "old", "ts": now - 7200, "est_usd_saved": 9}]
    calls = [{"id": "c1", "ts": now - 40, "route": "local", "est_usd_saved": 0.2, "input_tokens": 70,
              "output_tokens": 30, "latency_ms": 500},
             {"id": "c2", "ts": now - 30, "route": "fallback"}, {"id": "c3", "ts": now - 20, "route": "passthrough"}]
    s = dash.build_series(tasks, calls, now - 3600, now, n=12)
    assert len(s["t"]) == 12 and s["width_s"] == pytest.approx(300)
    assert sum(s["delegate_usd"]) == pytest.approx(0.75)      # errored + out-of-range tasks excluded
    assert sum(s["replace_usd"]) == pytest.approx(0.2)
    assert sum(s["replace_tokens"]) == 100 and sum(s["delegate_tokens"]) == 150
    assert sum(s["local"]) == 1 and sum(s["fallback"]) == 1 and sum(s["calls"]) == 3 and sum(s["tasks"]) == 2
    assert s["delegate_usd"][-1] == pytest.approx(0.5) and sum(s["gpu_s"]) == pytest.approx(2.5)


def test_series_all_range_starts_at_oldest_row():
    now = time.time()
    s = dash.build_series([{"ts": now - 86400, "est_usd_saved": 1}], [], 0.0, now, n=10)
    assert s["t"][0] == pytest.approx(now - 86400)
    assert sum(s["delegate_usd"]) == pytest.approx(1)


def test_kpis_have_values_deltas_and_sparks():
    now = time.time()
    tasks = [{"ts": now - 100, "est_usd_saved": 1.0, "est_frontier_tokens_saved": 1000},
             {"ts": now - 5000, "est_usd_saved": 2.0, "est_frontier_tokens_saved": 2000}]
    calls = [{"ts": now - 60, "route": "local", "est_usd_saved": 0.5, "input_tokens": 10, "output_tokens": 0},
             {"ts": now - 61, "route": "fallback"}]
    hero = dash.build_hero(None, tasks, calls, now - 7200)
    series = dash.build_series(tasks, calls, now - 7200, now)
    k = dash.build_kpis(hero, series, tasks, calls, "today", now)
    assert k["window_label"] == "last 1h"
    assert k["net_usd"]["delta"] == pytest.approx(1.5, abs=0.01) and len(k["net_usd"]["spark"]) == 36
    assert k["tasks"]["value"] == 2 and k["tasks"]["delta"] == 1
    assert k["local"]["value"] == 1 and k["local"]["fallback"] == 1 and k["local"]["delta_fallback"] == 1
    assert dash.build_kpis(hero, series, tasks, calls, "1h", now)["window_label"] == "last 10m"


def test_normalize_views_add_page_data():
    now = time.time()
    tasks = [{"id": "t1", "ts": now - 5, "client": "codex", "kind": "explain", "est_usd_saved": 0.1,
              "instruction": "x" * 400, "model": "spec-explain", "adapter_id": "a1"}]
    calls = [{"id": "c1", "ts": now - 4, "client": "claude-code", "route": "local", "kind": "commit_msg"}]
    jobs = [engine_job()]
    raw = all_down() | {"tasks": ok(tasks), "gateway_calls": ok(calls), "jobs": ok(jobs),
                        "health": ok({"ok": True, "vllm": "down"})}
    base = dash.normalize(raw, rng="1h")
    assert base["range"] == "1h" and "tasks" not in base and "calls" not in base and "jobs" not in base
    assert base["health"] == {"api": True, "engine": True, "helper": False, "models": None}
    assert base["feed"][0]["model"] == "spec-commit_msg"  # local gateway call is answered by the specialist
    d = dash.normalize(raw, view="delegations")
    assert d["tasks"][0]["agent_label"] == "Codex" and len(d["tasks"][0]["instruction"]) == 160
    assert d["tasks"][0]["specialist"] is True
    g = dash.normalize(raw, view="gateway")
    assert g["calls"][0]["route"] == "local"
    j = dash.normalize(raw, view="gpus")
    assert j["jobs"][0]["progress"] == pytest.approx(0.3) and j["jobs"][0]["active"]


def test_bench_per_task_rows():
    rows = [
        {"run_group": "g", "ts": 1, "agent": "codex", "task": "t1", "mode": "baseline", "usd": 1.0, "success": 1,
         "frontier_input_tokens": 100, "delegations": 0},
        {"run_group": "g", "ts": 2, "agent": "codex", "task": "t1", "mode": "hearth", "usd": 0.25, "success": 1,
         "frontier_input_tokens": 40, "delegations": 2},
    ]
    pt = dash.build_bench(rows)["agents"][0]["per_task"]
    assert pt[0]["task"] == "t1" and pt[0]["usd_reduction"] == pytest.approx(0.75)
    assert pt[0]["hearth"]["delegations"] == 2 and pt[0]["token_reduction"] == pytest.approx(0.6)


def test_state_endpoint_accepts_range_and_view(monkeypatch):
    monkeypatch.setattr(config, "API_URL", "http://127.0.0.1:9")
    monkeypatch.setattr(config, "ENGINE_URL", "http://127.0.0.1:9")
    monkeypatch.setattr(dash, "local_bench_rows", lambda: [])
    client = TestClient(dash.create_app())
    s = client.get("/api/state", params={"range": "all", "view": "delegations"}).json()
    assert s["range"] == "all" and s["view"] == "delegations" and s["tasks"] == []
    s = client.get("/api/state", params={"range": "bogus", "view": "bogus"}).json()
    assert s["range"] == "today" and s["view"] == "overview"
    assert s["kpis"]["net_usd"]["value"] == 0


# ---------------------------------------------------------------- demo polish: no zero KPIs, multipliers, bench highlights

def _adapter(aid, kind, status, base, exam, ts=1.0):
    return {"id": aid, "kind": kind, "status": status, "base": "Qwen/Qwen3-4B", "path": "/x", "base_pass_rate": base,
            "exam_pass_rate": exam, "teacher_pass_rate": 0.8, "threshold": 0.72, "ts": ts}


def test_adapters_get_multiplier_and_sort_strongest_first():
    out = dash.build_adapters([_adapter("a", "commit_msg", "failed", 0.2333, 0.6833),
                               _adapter("b", "component", "failed", 0.0667, 0.2667),
                               _adapter("c", "explain", "candidate", None, None),
                               _adapter("d", "summarize", "live", 0.5, 0.9)])
    assert [a["id"] for a in out] == ["b", "a", "d", "c"]
    assert out[0]["multiplier"] == pytest.approx(4.0, abs=0.01) and out[-1]["multiplier"] is None
    assert out[0]["teacher"] == 0.8  # still in the data


def test_kpi_order_skips_zero_metrics_and_adds_specialists():
    now = time.time()
    tasks = [{"ts": now - 100, "kind": "summarize", "est_usd_saved": 1.0, "est_frontier_tokens_saved": 1000,
              "gpu_seconds": 3}]
    calls = [{"ts": now - 50, "route": "passthrough", "usd": 0.02, "model": "gpt-5.4-mini", "input_tokens": 100}]
    hero = dash.build_hero(None, tasks, calls, now - 7200)
    series = dash.build_series(tasks, calls, now - 7200, now)
    ads = dash.build_adapters([_adapter("a", "commit_msg", "failed", 0.25, 0.75, ts=now - 60)])
    k = dash.build_kpis(hero, series, tasks, calls, "today", now, ads)
    assert k["order"] == ["net_usd", "tokens", "tasks", "specialists", "gpu_s"]  # "local" is 0 -> skipped
    assert k["specialists"]["value"] == 1 and k["specialists"]["best_multiplier"] == pytest.approx(3.0)
    assert k["specialists"]["spark"][-1] == 1
    assert k["metered"]["value"] == 1 and k["metered"]["usd"] == pytest.approx(0.02)
    assert hero["metered"]["models"] == ["gpt-5.4-mini"] and hero["metered"]["tokens"] == 100
    assert all(k[key]["value"] > 0 for key in k["order"])
    # with nothing to show the order is short, never padded with zeros
    empty = dash.build_hero(None, [], [], now - 7200)
    k0 = dash.build_kpis(empty, dash.build_series([], [], now - 7200, now), [], [], "today", now, [])
    assert k0["order"] == []


def _bench_row(task, mode, usd, tok, ok=1, group="g", agent="opencode"):
    return {"run_group": group, "ts": 1, "agent": agent, "task": task, "mode": mode, "usd": usd,
            "frontier_input_tokens": tok, "success": ok, "delegations": 1 if mode == "hearth" else 0}


def test_bench_highlights_only_correct_wins_strongest_first():
    rows = [_bench_row("ci_log_triage", "baseline", 0.027, 20000), _bench_row("ci_log_triage", "hearth", 0.0045, 2000),
            _bench_row("explain_function", "baseline", 0.0145, 5000), _bench_row("explain_function", "hearth", 0.0099, 3000),
            _bench_row("commit_message", "baseline", 0.0045, 4000), _bench_row("commit_message", "hearth", 0.0074, 5000),
            _bench_row("wrong_but_cheap", "baseline", 0.05, 9000), _bench_row("wrong_but_cheap", "hearth", 0.001, 100, ok=0),
            _bench_row("x", "baseline", 9, 9, group="other"), _bench_row("x", "hearth", 1, 1, group="other")]
    b = dash.build_bench(rows, prefer="g")
    assert b["group"] == "g"
    assert [h["task"] for h in b["highlights"]] == ["ci_log_triage", "explain_function"]
    assert b["highlights"][0]["usd_reduction"] == pytest.approx(1 - 0.0045 / 0.027)
    assert dash.build_bench(rows, prefer="other")["group"] == "other"


def test_choose_bench_group(monkeypatch):
    groups = ["opencode-r3-mini", "opencode-r2-55", "opencode-r2-mini"]
    monkeypatch.delenv("HEARTH_DASH_BENCH_GROUP", raising=False)
    assert dash.choose_bench_group(groups) == "opencode-r2-mini"
    assert dash.choose_bench_group(groups, "opencode-r2-55") == "opencode-r2-55"
    assert dash.choose_bench_group(groups, "nope") == "opencode-r2-mini"
    monkeypatch.setenv("HEARTH_DASH_BENCH_GROUP", "opencode-r3-mini")
    assert dash.choose_bench_group(groups) == "opencode-r3-mini"
    monkeypatch.delenv("HEARTH_DASH_BENCH_GROUP")
    assert dash.choose_bench_group(["a", "b"]) == "a" and dash.choose_bench_group([]) is None


def test_bench_view_against_fake_server(tmp_path, monkeypatch):
    """The Bench view picks a run group via /v1/bench/groups and lists the groups for the picker."""
    from hearth.dashboard import fake
    path = tmp_path / "demo.db"
    seed_mod.seed(path, n_tasks=5, n_calls=2)
    fake_app = fake.create_app(fake.Sim(path, simulate=False))
    transport = httpx.ASGITransport(app=fake_app)
    real_client = httpx.AsyncClient
    monkeypatch.setattr(dash.httpx, "AsyncClient", lambda **kw: real_client(transport=transport, base_url="http://fake", **kw))
    monkeypatch.setattr(config, "API_URL", "http://fake")
    monkeypatch.setattr(config, "ENGINE_URL", "http://fake")
    client = TestClient(dash.create_app())
    s = client.get("/api/state", params={"view": "bench"}).json()
    assert s["bench"]["group"].startswith("demo-") and s["bench"]["groups"] == [s["bench"]["group"]]
    assert s["bench"]["source"] == "api" and s["bench"]["highlights"]
    s2 = client.get("/api/state", params={"view": "overview"}).json()
    assert s2["bench"] is None and s2["kpis"]["order"]
