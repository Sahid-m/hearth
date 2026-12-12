from __future__ import annotations

import signal
from pathlib import Path

from hearth.engine.core import Engine, Settings
from hearth.engine.gpu import GpuProc, GpuReading
from hearth.engine.procs import Classifier, ProcInfo

ME, OTHER = 1000, 1001
ENGINE_PID = 100


class Clock:
    def __init__(self, t: float = 1_000_000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


class FakeReader:
    name = "fake"

    def __init__(self, n: int = 8):
        self.gpus = {i: GpuReading(idx=i, util=0, mem_used_mb=10, mem_total_mb=49140) for i in range(n)}
        self.fail = False

    def set(self, idx: int, util: int | None = None, procs: list[int] | None = None, mem: int | None = None):
        g = self.gpus[idx]
        if util is not None:
            g.util = util
        if mem is not None:
            g.mem_used_mb = mem
        if procs is not None:
            g.procs = [GpuProc(pid=p, used_mb=500) for p in procs]

    def read(self):
        if self.fail:
            raise RuntimeError("nvidia-smi went away")
        return [GpuReading(g.idx, g.util, g.mem_used_mb, g.mem_total_mb, f"GPU-{g.idx}", list(g.procs))
                for g in self.gpus.values()]


class FakeTable:
    def __init__(self):
        self.procs: dict[int, ProcInfo] = {ENGINE_PID: ProcInfo(ENGINE_PID, 1, ME, ["python", "-m", "hearth.engine"])}

    def add(self, pid, ppid, uid, *argv):
        self.procs[pid] = ProcInfo(pid, ppid, uid, list(argv))

    def info(self, pid):
        return self.procs.get(pid)


class FakeProc:
    def __init__(self, pid, argv, env, log_path):
        self.pid, self.argv, self.env, self.log_path = pid, argv, env, log_path
        self.rc = None
        self.signals: list[tuple[int, bool]] = []
        self.exit_on_term: int | None = None  # rc to exit with on SIGTERM (None = ignore it)

    def poll(self):
        return self.rc

    def send(self, sig, group):
        if self.rc is not None and not group:
            return
        self.signals.append((sig, group))
        if self.rc is None:
            if sig == signal.SIGKILL:
                self.rc = -9
            elif sig == signal.SIGTERM and self.exit_on_term is not None:
                self.rc = self.exit_on_term


class FakeSpawner:
    def __init__(self, table: FakeTable):
        self.table = table
        self.procs: list[FakeProc] = []
        self.next_pid = 5000

    def spawn(self, argv, env, log_path: Path):
        self.next_pid += 1
        p = FakeProc(self.next_pid, argv, env, log_path)
        self.procs.append(p)
        self.table.add(p.pid, ENGINE_PID, ME, *argv)
        return p


def make_engine(tmp_path, **settings):
    clock = Clock()
    reader = FakeReader()
    table = FakeTable()
    spawner = FakeSpawner(table)
    s = Settings(train_gpu=1, allowed_gpus=(0, 1), sample_interval_s=2, idle_window_s=30, resume_idle_s=20,
                 hard_kill_s=60, util_idle_pct=10, idle_mem_mb=2048, term_group=False,
                 trainer_flags=frozenset({"--kind", "--adapter-id", "--out", "--resume", "--new", "--promote"}))
    for k, v in settings.items():
        setattr(s, k, v)
    eng = Engine(reader=reader, spawner=spawner, classifier=Classifier(table, engine_pid=ENGINE_PID, my_uid=ME),
                 settings=s, db_path=tmp_path / "h.db", runtime_dir=tmp_path / "rt", clock=clock,
                 python="/usr/bin/python3")
    eng.fake = type("F", (), {"clock": clock, "reader": reader, "table": table, "spawner": spawner})
    return eng


def run(eng: Engine, seconds: float, step: float = 1.0):
    """Advance the fake clock, ticking every `step` seconds (samples happen every 2s)."""
    end = eng.fake.clock.t + seconds
    while eng.fake.clock.t < end - 1e-9:
        eng.fake.clock.t += step
        eng.tick()
