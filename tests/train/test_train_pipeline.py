import json

import httpx
import pytest

from hearth.common import config, db
from hearth.train import exam as exam_mod
from hearth.train import pipeline as P
from hearth.train import registry as registry_mod


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "ADAPTER_DIR", tmp_path / "adapters")
    ds = tmp_path / "data" / "datasets" / "commit_msg"
    ds.mkdir(parents=True)
    (ds / "train.jsonl").write_text('{"messages": [], "meta": {}}\n')
    (ds / "test.jsonl").write_text('{"messages": [], "meta": {}}\n')
    (ds / "stats.json").write_text(json.dumps({"n_train": 480, "n_test": 120}))
    dbp = tmp_path / "h.db"

    def down(req):
        raise httpx.ConnectError("api down")

    real = registry_mod.Registry
    monkeypatch.setattr(registry_mod, "Registry",
                        lambda: real(api_url="http://api", vllm_url="http://vllm", db_path=dbp,
                                     http=httpx.Client(transport=httpx.MockTransport(
                                         lambda r: down(r) if r.url.host == "api" else httpx.Response(200)))))
    return tmp_path, dbp


def fake_lora_ok(kind, data, run_dir, extra):
    (run_dir / "final").mkdir(parents=True)
    (run_dir / "final" / "adapter_config.json").write_text("{}")
    (run_dir / "train_meta.json").write_text(json.dumps({"n_train": 470, "base": "Qwen/Qwen3-4B-Instruct-2507"}))
    return 0


def fake_exam(passed):
    def run(kind, final, n, threshold, data_dir, rel_threshold=0.9):
        r = {"passed": passed, "reason": "x", "n": 120, "pass_rate": 0.9 if passed else 0.5, "base_pass_rate": 0.4,
             "teacher_pass_rate": 0.95, "threshold_abs": 0.855, "ratio_to_teacher": 0.947 if passed else 0.526,
             "gate_mode": "relative", "latency_p50_ms": {"candidate": 300, "base": 320}}
        (final.parent / "exam.json").write_text(json.dumps(r))
        return r
    return run


def test_pipeline_happy_path_promotes_via_db_fallback(env, monkeypatch):
    tmp, dbp = env
    monkeypatch.setattr(P, "run_lora", fake_lora_ok)
    monkeypatch.setattr(exam_mod, "run_exam", fake_exam(True))
    assert P.main(["--kind", "commit_msg", "--skip-data", "--promote"]) == 0
    row = db.connect(dbp).execute("SELECT * FROM adapters").fetchone()
    assert row["status"] == "live" and row["n_train"] == 470 and row["exam_pass_rate"] == 0.9
    assert row["threshold"] == 0.855
    assert row["path"].endswith("/final") and row["id"].startswith("ad_")

    # rerun: every stage is skipped (no training, no exam) and the row is upserted
    monkeypatch.setattr(P, "run_lora", lambda *a: pytest.fail("should not retrain"))
    monkeypatch.setattr(exam_mod, "run_exam", lambda *a, **k: pytest.fail("should not re-exam"))
    assert P.main(["--kind", "commit_msg", "--skip-data", "--adapter-id", row["id"]]) == 0


def test_pipeline_failed_exam_registers_failed_not_promoted(env, monkeypatch):
    tmp, dbp = env
    monkeypatch.setattr(P, "run_lora", fake_lora_ok)
    monkeypatch.setattr(exam_mod, "run_exam", fake_exam(False))
    # a failed exam is a completed job: exit 0 so the engine doesn't mark it as crashed
    assert P.main(["--kind", "commit_msg", "--skip-data", "--promote"]) == 0
    assert db.connect(dbp).execute("SELECT status FROM adapters").fetchone()[0] == "failed"


def test_pipeline_exam_infra_error_is_nonzero_and_not_registered(env, monkeypatch):
    tmp, dbp = env
    monkeypatch.setattr(P, "run_lora", fake_lora_ok)

    def broken(kind, final, n, threshold, data_dir, rel_threshold):
        r = {"passed": False, "error": "candidate generation failed: vllm down", "reason": "x", "n": 120}
        (final.parent / "exam.json").write_text(json.dumps(r))
        return r

    monkeypatch.setattr(exam_mod, "run_exam", broken)
    assert P.main(["--kind", "commit_msg", "--skip-data"]) == 1
    assert db.connect(dbp).execute("SELECT count(*) FROM adapters").fetchone()[0] == 0
    run = next((tmp / "adapters").glob("ad_*"))
    assert not (run / "exam.json").exists() and (run / "exam.error.json").exists()  # rerun retries the exam


def test_pipeline_passes_threshold_flags(env, monkeypatch):
    seen = {}
    monkeypatch.setattr(P, "run_lora", fake_lora_ok)

    def spy(kind, final, n, threshold, data_dir, rel_threshold):
        seen.update(threshold=threshold, rel=rel_threshold)
        return fake_exam(True)(kind, final, n, threshold, data_dir, rel_threshold)

    monkeypatch.setattr(exam_mod, "run_exam", spy)
    assert P.main(["--kind", "commit_msg", "--skip-data", "--new"]) == 0
    assert seen == {"threshold": None, "rel": exam_mod.REL_THRESHOLD}
    assert P.main(["--kind", "commit_msg", "--skip-data", "--new", "--threshold", "0.8", "--rel-threshold", "0.95"]) == 0
    assert seen == {"threshold": 0.8, "rel": 0.95}


def test_pipeline_yield_exits_75_and_resumes_same_adapter(env, monkeypatch):
    tmp, dbp = env
    seen = []

    def yielding(kind, data, run_dir, extra):
        seen.append(run_dir.name)
        return 75

    monkeypatch.setattr(P, "run_lora", yielding)
    assert P.main(["--kind", "commit_msg", "--skip-data"]) == 75
    assert P.main(["--kind", "commit_msg", "--skip-data"]) == 75
    assert seen[0] == seen[1]  # resumed the unfinished run, not a new adapter id
    assert P.main(["--kind", "commit_msg", "--skip-data", "--new"]) == 75
    assert seen[2] != seen[0]


def test_skip_data_requires_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "empty")
    assert P.main(["--kind", "commit_msg", "--skip-data"]) == 2


def test_pipeline_no_exam_registers_candidate(env, monkeypatch, tmp_path):
    tmp, dbp = env
    ds = tmp / "data" / "datasets" / "component"
    ds.mkdir(parents=True)
    for f in ("train.jsonl", "test.jsonl"):
        (ds / f).write_text('{"messages": [], "meta": {}}\n')
    (ds / "stats.json").write_text(json.dumps({"n_train": 640, "n_test": 60}))
    monkeypatch.setattr(P, "run_lora", fake_lora_ok)
    monkeypatch.setattr(exam_mod, "run_exam", lambda *a, **k: pytest.fail("--no-exam must not examine"))
    assert P.main(["--kind", "component", "--skip-data", "--new", "--no-exam"]) == 0
    row = db.connect(dbp).execute("SELECT * FROM adapters").fetchone()
    assert row["kind"] == "component" and row["status"] == "candidate" and row["n_test"] == 60
    assert row["path"].endswith("/final")
