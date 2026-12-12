import json
import os
import signal
import subprocess
import sys
import time

import pytest

from hearth.common.schema import GpuState, JobInfo
from hearth.engine.core import EngineError
from hearth.engine.gpu import parse_query_apps, parse_query_gpu
from hearth.engine.procs import Classifier, PsProcTable

from .fakes import ENGINE_PID, ME, OTHER, make_engine, run


def job_row(eng, jid):
    return eng.conn.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone()


def trainer(eng, i=-1):
    return eng.fake.spawner.procs[i]


# ------------------------------------------------------------------------------------------------ idle detection

def test_idle_needs_full_quiet_window(tmp_path):
    eng = make_engine(tmp_path)
    run(eng, 1)  # first sample
    run(eng, 28)
    assert not eng.is_idle(1, eng.fake.clock.t)
    run(eng, 2)
    assert eng.is_idle(1, eng.fake.clock.t)


def test_idle_hysteresis_resets_on_foreign_blip(tmp_path):
    eng = make_engine(tmp_path)
    eng.fake.table.add(400, 1, OTHER, "python", "train.py")
    run(eng, 40)
    assert eng.is_idle(1, eng.fake.clock.t)
    eng.fake.reader.set(1, procs=[400])
    run(eng, 2)
    assert not eng.is_idle(1, eng.fake.clock.t)
    eng.fake.reader.set(1, procs=[])
    run(eng, 20)
    assert not eng.is_idle(1, eng.fake.clock.t)  # only ~20s quiet
    assert eng.is_idle(1, eng.fake.clock.t, window=20)
    run(eng, 10)
    assert eng.is_idle(1, eng.fake.clock.t)


def test_util_counts_only_when_none_of_ours(tmp_path):
    eng = make_engine(tmp_path)
    eng.fake.table.add(300, 1, ME, "python", "-m", "vllm.entrypoints.openai.api_server")
    eng.fake.reader.set(0, util=95, procs=[300])   # our vLLM busy: still idle (no foreign)
    eng.fake.reader.set(2, util=80, procs=[])      # load with no visible process: hidden tenant
    eng.fake.reader.set(3, util=0, procs=[], mem=20000)  # memory held with no visible process
    run(eng, 32)
    now = eng.fake.clock.t
    assert eng.is_idle(0, now)
    assert not eng.is_idle(2, now)
    assert not eng.is_idle(3, now)
    assert eng.is_idle(1, now)


def test_stale_reads_are_never_idle(tmp_path):
    eng = make_engine(tmp_path)
    run(eng, 40)
    eng.fake.reader.fail = True
    run(eng, 12)
    assert not eng.is_idle(1, eng.fake.clock.t)
    assert eng.health()["read_error"]


# ---------------------------------------------------------------------------------------------- foreign detection

def test_classifier_owners(tmp_path):
    eng = make_engine(tmp_path)
    t = eng.fake.table
    t.add(200, ENGINE_PID, ME, "python", "-m", "hearth.train.pipeline")
    t.add(201, 200, ME, "python", "-m", "hearth.train.lora")
    t.add(300, 50, ME, "python", "-m", "vllm.entrypoints.openai.api_server", "--port", "8000")
    t.add(301, 300, ME, "VLLM::EngineCore")
    t.add(50, 1, ME, "tmux", "new-session", "-d", "-s", "hearth-vllm")
    t.add(600, 50, ME, "python", "my_own_experiment.py")       # same user, under the tmux server: not ours
    t.add(601, 1, OTHER, "python", "-m", "vllm.entrypoints.openai.api_server")  # someone else's vLLM
    t.add(400, 1, OTHER, "python", "train.py")
    t.add(700, ENGINE_PID, ME, "python", "-c", "demo")
    c = eng.classifier
    trainers, demo = {200: "job_a"}, {700}
    assert c.classify(201, trainers, demo).ours
    assert c.classify(201, trainers, demo).label == "trainer job_a"
    assert c.classify(301, trainers, demo).label == "vllm"
    assert not c.classify(600, trainers, demo).ours
    assert not c.classify(601, trainers, demo).ours
    o = c.classify(400, trainers, demo)
    assert not o.ours and o.label.startswith("pid 400")
    assert not c.classify(999, trainers, demo).ours  # invisible pid (other user, hidepid)
    d = c.classify(700, trainers, demo)
    assert not d.ours and d.demo and "demo-foreign" in d.label


def test_gpu_state_counts(tmp_path):
    eng = make_engine(tmp_path)
    eng.fake.table.add(300, 1, ME, "vllm", "serve", "Qwen/Qwen3-4B")
    eng.fake.table.add(400, 1, OTHER, "python", "train.py")
    eng.fake.reader.set(0, procs=[300])
    eng.fake.reader.set(5, procs=[400], util=99)
    run(eng, 2)
    g = {x["idx"]: x for x in eng.gpus()}
    assert (g[0]["hearth_procs"], g[0]["foreign_procs"]) == (1, 0)
    assert (g[5]["hearth_procs"], g[5]["foreign_procs"]) == (0, 1)
    assert g[5]["allowed"] is False and g[1]["allowed"] is True
    rows = eng.conn.execute("SELECT COUNT(*) FROM gpu_samples").fetchone()[0]
    assert rows == 8


def test_samples_pruned_after_24h(tmp_path):
    eng = make_engine(tmp_path, prune_every_s=10)
    eng.conn.execute("INSERT INTO gpu_samples (ts, idx, util) VALUES (?, 0, 0)", (eng.fake.clock.t - 90000,))
    run(eng, 12)
    assert eng.conn.execute("SELECT COUNT(*) FROM gpu_samples WHERE ts < ?", (eng.fake.clock.t - 86400,)
                            ).fetchone()[0] == 0


# ------------------------------------------------------------------------------------------------ scheduling

def test_job_waits_for_idle_then_starts_on_train_gpu_only(tmp_path):
    eng = make_engine(tmp_path)
    j = eng.submit("train:commit_msg", {"promote": True})
    assert j["status"] == "queued" and j["gpu"] == 1
    assert j["args"]["adapter_id"].startswith("ad_")  # pinned for deterministic resume + progress
    run(eng, 28)
    assert not eng.fake.spawner.procs
    run(eng, 3)
    p = trainer(eng)
    assert p.env["CUDA_VISIBLE_DEVICES"] == "1"
    assert p.argv[:5] == ["/usr/bin/python3", "-m", "hearth.train.pipeline", "--kind", "commit_msg"]
    assert p.argv[p.argv.index("--adapter-id") + 1] == j["args"]["adapter_id"]
    assert "--promote" in p.argv and "--resume" not in p.argv
    assert p.log_path.name == f"job-{j['id']}.log"
    assert job_row(eng, j["id"])["status"] == "running"
    # a foreign proc on another GPU doesn't matter
    eng.fake.table.add(400, 1, OTHER, "python", "x.py")
    eng.fake.reader.set(4, procs=[400])
    run(eng, 4)
    assert job_row(eng, j["id"])["status"] == "running" and not p.signals
    assert job_row(eng, j["id"])["gpu_seconds"] > 0


def test_yield_then_resume_cycle(tmp_path):
    eng = make_engine(tmp_path)
    j = eng.submit("train:commit_msg", {"adapter_id": "ad_x", "new": True})
    run(eng, 31)
    p = trainer(eng)
    p.exit_on_term = None
    eng.fake.reader.set(1, procs=[p.pid])
    run(eng, 4)
    assert eng.is_idle(1, eng.fake.clock.t)  # our own trainer doesn't make the GPU busy
    # someone else arrives
    eng.fake.table.add(4242, 1, OTHER, "python", "their_job.py")
    eng.fake.reader.set(1, procs=[p.pid, 4242])
    run(eng, 2)
    assert p.signals == [(signal.SIGTERM, False)]  # leader only by default (pipeline forwards it)
    r = job_row(eng, j["id"])
    assert r["status"] == "yielded" and "stepped aside for pid 4242" in r["message"]
    # trainer checkpoints and exits 75
    p.rc = 75
    eng.fake.reader.set(1, procs=[4242])
    run(eng, 2)
    r = job_row(eng, j["id"])
    assert r["status"] == "yielded" and "checkpoint saved" in r["message"] and r["pid"] is None
    assert (signal.SIGKILL, True) in p.signals  # straggler sweep of our own group
    # stays down while the other user works
    run(eng, 60)
    assert len(eng.fake.spawner.procs) == 1
    eng.fake.reader.set(1, procs=[])
    run(eng, 18)
    assert len(eng.fake.spawner.procs) == 1
    run(eng, 4)
    assert len(eng.fake.spawner.procs) == 2
    p2 = trainer(eng)
    assert "--resume" in p2.argv and "--new" not in p2.argv
    assert p2.argv[p2.argv.index("--adapter-id") + 1] == "ad_x"
    r = job_row(eng, j["id"])
    assert r["status"] == "running" and "resumed" in r["message"]
    p2.rc = 0
    run(eng, 1)
    r = job_row(eng, j["id"])
    assert r["status"] == "done" and r["ended"]


def test_no_resume_flag_when_trainer_lacks_it(tmp_path):
    eng = make_engine(tmp_path, trainer_flags=frozenset({"--kind", "--adapter-id"}))
    eng.submit("train:summarize")
    run(eng, 31)
    p = trainer(eng)
    eng.fake.table.add(4242, 1, OTHER, "python", "x.py")
    eng.fake.reader.set(1, procs=[4242])
    p.exit_on_term = 75
    run(eng, 2)
    eng.fake.reader.set(1, procs=[])
    run(eng, 22)
    assert "--resume" not in trainer(eng).argv
    assert trainer(eng).argv == p.argv  # same command = resume for hearth.train.pipeline


def test_hard_kill_after_timeout(tmp_path):
    eng = make_engine(tmp_path)
    j = eng.submit("train:commit_msg")
    run(eng, 31)
    p = trainer(eng)  # ignores SIGTERM
    eng.fake.table.add(4242, 1, OTHER, "python", "x.py")
    eng.fake.reader.set(1, procs=[p.pid, 4242])
    run(eng, 2)
    assert p.signals == [(signal.SIGTERM, False)]
    run(eng, 57)
    assert p.rc is None and (signal.SIGKILL, True) not in p.signals
    run(eng, 3)
    assert (signal.SIGKILL, True) in p.signals
    run(eng, 1)
    r = job_row(eng, j["id"])
    assert r["status"] == "yielded" and "hard-killed" in r["message"]


def test_term_group_mode(tmp_path):
    eng = make_engine(tmp_path, term_group=True)
    eng.submit("train:commit_msg")
    run(eng, 31)
    eng.fake.table.add(4242, 1, OTHER, "python", "x.py")
    eng.fake.reader.set(1, procs=[4242])
    run(eng, 2)
    assert trainer(eng).signals[0] == (signal.SIGTERM, True)


def test_failed_and_cancel(tmp_path):
    eng = make_engine(tmp_path)
    a = eng.submit("train:commit_msg")
    b = eng.submit("train:summarize")
    run(eng, 31)
    trainer(eng).rc = 1
    run(eng, 1)
    assert job_row(eng, a["id"])["status"] == "failed"
    run(eng, 1)  # GPU still idle: next job starts at once
    p = trainer(eng)
    assert "summarize" in p.argv
    p.exit_on_term = 75
    out = eng.cancel(b["id"])
    assert out["stopping"] is True
    run(eng, 1)
    assert job_row(eng, b["id"])["status"] == "cancelled"
    c = eng.submit("train:commit_msg")
    assert eng.cancel(c["id"])["status"] == "cancelled"
    with pytest.raises(EngineError) as e:
        eng.cancel(c["id"])
    assert e.value.status == 409


# ------------------------------------------------------------------------------------------- allowed GPUs

def test_allowed_gpu_enforcement(tmp_path):
    eng = make_engine(tmp_path)
    for gpu in (0, 2, 7):
        with pytest.raises(EngineError) as e:
            eng.submit("train:commit_msg", gpu=gpu)
        assert e.value.status == 400
    with pytest.raises(EngineError):
        eng.demo_occupy(0, 30)
    with pytest.raises(EngineError):
        eng.submit("shell:rm -rf", {})
    with pytest.raises(EngineError):
        eng.submit("train:commit_msg", {"resume": True})
    with pytest.raises(EngineError):
        eng.submit("train:commit_msg", {"not_a_flag": 1})
    # a tampered row pointing at another GPU is refused at start time, never spawned
    j = eng.submit("train:commit_msg")
    eng.conn.execute("UPDATE jobs SET gpu=5 WHERE id=?", (j["id"],))
    eng.conn.commit()
    eng.fake.reader.set(5, procs=[])
    run(eng, 40)
    assert not eng.fake.spawner.procs
    r = job_row(eng, j["id"])
    assert r["status"] == "failed" and "refused" in r["message"]


def test_train_gpu_outside_allowed_is_refused(tmp_path):
    eng = make_engine(tmp_path, train_gpu=3)
    with pytest.raises(EngineError):
        eng.submit("train:commit_msg")


# ----------------------------------------------------------------------------------------------- demo occupy

def test_demo_occupy_makes_trainer_step_aside(tmp_path):
    eng = make_engine(tmp_path)
    j = eng.submit("train:commit_msg")
    run(eng, 31)
    p = trainer(eng)
    p.exit_on_term = 75
    d = eng.demo_occupy(None, 30)
    assert d["simulation"] is True and d["label"] == "demo-foreign" and d["gpu"] == 1
    demo = trainer(eng)
    assert demo.argv[1] == "-c" and demo.env["CUDA_VISIBLE_DEVICES"] == "1"
    assert eng.demo_occupy(1, 30)["pid"] == demo.pid  # only one at a time
    eng.fake.reader.set(1, procs=[demo.pid])
    run(eng, 2)
    r = job_row(eng, j["id"])
    assert r["status"] == "yielded" and "demo-foreign simulation" in r["message"]
    g = [x for x in eng.gpus() if x["idx"] == 1][0]
    assert g["demo_foreign"] and g["foreign_procs"] == 1
    demo.rc = 0
    eng.fake.reader.set(1, procs=[])
    run(eng, 24)
    assert len(eng.fake.spawner.procs) == 3 and "--resume" in trainer(eng).argv
    assert not eng.demos


# --------------------------------------------------------------------------------------- startup reconciliation

def test_startup_marks_dead_running_jobs_yielded(tmp_path):
    eng = make_engine(tmp_path)
    j = eng.submit("train:commit_msg")
    eng.conn.execute("UPDATE jobs SET status='running', pid=987654 WHERE id=?", (j["id"],))
    eng.conn.commit()
    eng2 = make_engine(tmp_path)
    eng2.startup()
    r = job_row(eng2, j["id"])
    assert r["status"] == "yielded" and r["pid"] is None and "engine restarted" in r["message"]
    run(eng2, 22)
    p = trainer(eng2)
    assert "--resume" in p.argv


def test_startup_adopts_live_trainer(tmp_path):
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "hearth.train.pipeline"],
                            start_new_session=True)
    try:
        eng = make_engine(tmp_path)
        eng.classifier = Classifier(PsProcTable(), engine_pid=os.getpid(), my_uid=os.getuid())
        j = eng.submit("train:commit_msg")
        eng.conn.execute("UPDATE jobs SET status='running', pid=? WHERE id=?", (proc.pid, j["id"]))
        eng.conn.commit()
        eng.startup()
        assert eng.running and eng.running.adopted and eng.running.proc.pid == proc.pid
        assert job_row(eng, j["id"])["status"] == "running"
        # a foreign arrival makes it yield the adopted trainer too
        eng.fake.reader.set(1, procs=[4242])
        run(eng, 2)
        assert job_row(eng, j["id"])["status"] == "yielded"
        proc.wait(timeout=10)  # default SIGTERM handler -> it exits
        run(eng, 1)
        assert eng.running is None
        assert job_row(eng, j["id"])["status"] == "yielded"
    finally:
        if proc.poll() is None:
            proc.kill()


def test_startup_does_not_adopt_unrelated_pid(tmp_path):
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        eng = make_engine(tmp_path)
        eng.classifier = Classifier(PsProcTable(), engine_pid=os.getpid(), my_uid=os.getuid())
        j = eng.submit("train:commit_msg")
        eng.conn.execute("UPDATE jobs SET status='running', pid=? WHERE id=?", (proc.pid, j["id"]))
        eng.conn.commit()
        eng.startup()
        assert eng.running is None and job_row(eng, j["id"])["status"] == "yielded"
        assert proc.poll() is None  # never touched
    finally:
        proc.kill()


# ------------------------------------------------------------------------------------------------- readers

def test_parse_nvidia_smi():
    gpus = parse_query_gpu("0, GPU-aaa, 87, 40000, 49140\n1, GPU-bbb, [N/A], 3, 49140\n")
    assert [(g.idx, g.util, g.mem_used_mb) for g in gpus] == [(0, 87, 40000), (1, 0, 3)]
    apps = parse_query_apps("GPU-aaa, 1234, 39000\nGPU-bbb, 99, [N/A]\nNo running processes found\n")
    assert [(u, p.pid, p.used_mb) for u, p in apps] == [("GPU-aaa", 1234, 39000), ("GPU-bbb", 99, 0)]


# -------------------------------------------------------------------------------------------------- the API

def test_api_shapes(tmp_path):
    from fastapi.testclient import TestClient

    from hearth.engine.app import create_app

    eng = make_engine(tmp_path)
    out_dir = tmp_path / "ad_demo"
    out_dir.mkdir()
    (out_dir / "status.json").write_text(json.dumps({"state": "training", "step": 30, "total_steps": 120,
                                                     "loss": 1.25, "eta_s": 300}))
    with TestClient(create_app(eng, run_loop=False)) as c:
        h = c.get("/health").json()
        assert h["ok"] and h["train_gpu"] == 1 and h["allowed_gpus"] == [0, 1]
        run(eng, 2)
        gpus = c.get("/v1/gpus").json()
        assert len(gpus) == 8
        for g in gpus:
            GpuState(**g)
        r = c.post("/v1/jobs", json={"kind": "train:commit_msg", "args": {"out": str(out_dir)}})
        assert r.status_code == 200, r.text
        jid = r.json()["id"]
        assert c.post("/v1/jobs", json={"kind": "train:commit_msg", "gpu": 4}).status_code == 400
        assert c.post("/v1/jobs", json={"kind": "bogus"}).status_code == 400
        jobs = c.get("/v1/jobs").json()
        assert len(jobs) == 1
        JobInfo(**jobs[0])
        assert jobs[0]["progress"] == {"step": 30, "total_steps": 120, "loss": 1.25, "eta_s": 300}
        assert jobs[0]["progress_frac"] == 0.25
        assert c.get(f"/v1/jobs/{jid}").json()["id"] == jid
        assert c.get("/v1/jobs/job_nope").status_code == 404
        assert c.post("/v1/demo/occupy", json={"gpu": 0, "seconds": 30}).status_code == 400
        d = c.post("/v1/demo/occupy", json={"seconds": 30}).json()
        assert d["simulation"] is True
        assert c.get("/v1/demo").json()[0]["pid"] == d["pid"]
        assert c.post("/v1/demo/release").json()["released"] == [d["pid"]]
        assert c.post(f"/v1/jobs/{jid}/cancel").json()["status"] == "cancelled"


# ------------------------------------------------------------------------------- real processes, fake GPU reader

FAKE_TRAINER = r"""
import signal, sys, time
print("fake trainer", sys.argv[1:], flush=True)
def term(*_):
    print("SIGTERM: checkpointing", flush=True)
    sys.exit(75)
signal.signal(signal.SIGTERM, term)
time.sleep(60)
"""


def test_real_popen_yield_cycle(tmp_path):
    from hearth.engine.spawn import PopenSpawner

    class Rewrite(PopenSpawner):
        def __init__(self):
            self.procs = []

        def spawn(self, argv, env, log_path):
            p = super().spawn([sys.executable, "-c", FAKE_TRAINER, *argv[3:]], env, log_path)
            self.procs.append(p)
            return p

    eng = make_engine(tmp_path)
    eng.spawner = Rewrite()
    eng.fake.spawner = eng.spawner
    j = eng.submit("train:commit_msg")
    run(eng, 31)
    p = eng.spawner.procs[0]
    assert os.getpgid(p.pid) == p.pid  # own process group
    time.sleep(0.5)
    eng.fake.table.add(4242, 1, OTHER, "python", "x.py")
    eng.fake.reader.set(1, procs=[4242])
    run(eng, 2)
    p.popen.wait(timeout=10)
    assert p.popen.returncode == 75
    run(eng, 1)
    r = job_row(eng, j["id"])
    assert r["status"] == "yielded" and "checkpoint saved" in r["message"]
    log = open(r["log_path"]).read()
    assert "fake trainer" in log and "SIGTERM: checkpointing" in log and "hearth engine start" in log
