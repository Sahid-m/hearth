"""The engine: GPU monitor + idle scheduler + yield/resume state machine. Pure logic driven by `tick(now)`, so tests
run it with a fake clock, a fake GPU reader and a fake spawner.

Rules it never breaks:
- Trainers only ever run on settings.train_gpu, and only if it is in settings.allowed_gpus.
- It only signals processes it spawned (or adopted from its own previous run after an identity check).
- A foreign process on the train GPU => SIGTERM the trainer's process group at once; SIGKILL after hard_kill_s.
"""
from __future__ import annotations

import importlib.util
import json
import logging
import os
import re
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from hearth.common import config, db
from hearth.common.schema import GpuState, JobInfo, Kind

from .gpu import GpuReader, GpuReading
from .procs import Classifier, Owner
from .spawn import SIGKILL, SIGTERM, UNKNOWN_EXIT, AdoptedProc, PopenSpawner, Proc, Spawner, is_our_trainer

log = logging.getLogger("hearth.engine")

EXIT_YIELDED = 75
TRAINER_MODULE = "hearth.train.pipeline"
ARG_KEY = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
RESERVED_ARGS = {"kind", "resume"}

DEMO_SCRIPT = r"""
import sys, time
print("[hearth demo-occupy] SIMULATION: pretending to be another user's GPU job", flush=True)
import torch
secs = float(sys.argv[1])
dev = torch.device("cuda:0")
a = torch.randn(13312, 13312, device=dev)   # ~0.7 GiB each; a, b and the product ~2 GiB
b = torch.randn(13312, 13312, device=dev)
print(f"[hearth demo-occupy] allocated ~2 GiB on {torch.cuda.get_device_name(0)}; busy for {secs:.0f}s", flush=True)
end = time.time() + secs
n = 0
while time.time() < end:
    c = a @ b
    torch.cuda.synchronize()
    n += 1
print(f"[hearth demo-occupy] done after {n} matmuls; releasing the GPU", flush=True)
"""


class EngineError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


def _envf(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


@dataclass
class Settings:
    train_gpu: int = config.TRAIN_GPU
    allowed_gpus: tuple[int, ...] = tuple(config.ALLOWED_GPUS)
    sample_interval_s: float = _envf("HEARTH_ENGINE_SAMPLE_S", 2.0)
    idle_window_s: float = _envf("HEARTH_ENGINE_IDLE_S", 30.0)       # quiet time before a fresh start
    resume_idle_s: float = _envf("HEARTH_ENGINE_RESUME_IDLE_S", 20.0)  # quiet time before resuming a yielded job
    hard_kill_s: float = _envf("HEARTH_ENGINE_HARD_KILL_S", 60.0)
    util_idle_pct: float = _envf("HEARTH_ENGINE_IDLE_UTIL", 10.0)
    # Memory in use on a GPU with no visible process of ours = an invisible tenant (hidden pids on shared boxes).
    idle_mem_mb: float = _envf("HEARTH_ENGINE_IDLE_MEM_MB", 2048.0)
    stale_s: float = 10.0                 # no successful read for this long => nothing is idle
    retention_s: float = 24 * 3600.0
    prune_every_s: float = 600.0
    demo_max_s: float = 600.0
    # SIGTERM the trainer's whole process group (True) or only its leader (False). hearth.train.pipeline forwards
    # SIGTERM to its lora child, and lora treats a *second* signal as "exit now without checkpointing", so for the
    # pipeline the leader-only TERM is what preserves the checkpoint. SIGKILL always hits the whole group.
    term_group: bool = os.environ.get("HEARTH_ENGINE_TERM_GROUP", "0") == "1"
    # Flags the trainer CLI accepts. None = discover from the trainer module's argparse source.
    trainer_flags: frozenset[str] | None = None
    # Args that only make sense on the first run of a job (dropped on resume).
    first_run_only: tuple[str, ...] = ("new", "rebuild_data", "rebuild-data", "reexam")


@dataclass
class GpuTrack:
    idx: int
    first_ts: float
    last_ts: float = 0.0
    last_busy_ts: float | None = None
    reading: GpuReading | None = None
    foreign: list[Owner] = field(default_factory=list)
    hearth: list[Owner] = field(default_factory=list)
    busy_reason: str = ""


@dataclass
class Running:
    job_id: str
    proc: Proc
    attempt_started: float
    last_tick: float
    adopted: bool = False
    stop_reason: str | None = None   # None | "yield" | "cancel" | "shutdown"
    stop_since: float | None = None
    stop_for: str = ""
    killed: bool = False


@dataclass
class Demo:
    proc: Proc
    gpu: int
    started: float
    until: float
    log_path: Path


class Engine:
    def __init__(self, reader: GpuReader | None = None, spawner: Spawner | None = None,
                 classifier: Classifier | None = None, settings: Settings | None = None,
                 db_path: str | Path | None = None, runtime_dir: str | Path | None = None,
                 clock: Callable[[], float] = time.time, python: str = sys.executable):
        if reader is None:
            from .gpu import AutoReader
            reader = AutoReader()
        self.reader = reader
        self.spawner = spawner or PopenSpawner()
        self.classifier = classifier or Classifier()
        self.s = settings or Settings()
        self.clock = clock
        self.python = python
        self.runtime_dir = Path(runtime_dir or config.RUNTIME_DIR)
        self.log_dir = self.runtime_dir / "logs"
        self.conn = db.connect(db_path)
        self.lock = threading.RLock()
        self.tracks: dict[int, GpuTrack] = {}
        self.running: Running | None = None
        self.demos: dict[int, Demo] = {}
        self.started_ts = clock()
        self.last_sample_ts = 0.0
        self.last_prune_ts = 0.0
        self.read_error: str | None = None

    # ------------------------------------------------------------------------------------------- lifecycle

    def startup(self) -> None:
        """Reconcile jobs left by a previous engine: adopt our still-alive trainer, mark dead ones resumable."""
        with self.lock:
            now = self.clock()
            rows = self.conn.execute(
                "SELECT * FROM jobs WHERE status IN ('running','yielded') ORDER BY rowid").fetchall()
            for row in rows:
                pid = row["pid"]
                info = self.classifier.table.info(pid) if pid else None
                alive = pid and self.running is None and is_our_trainer(info, self.classifier.my_uid)
                if alive:
                    proc = AdoptedProc(pid, self.classifier.table, self.classifier.my_uid)
                    if proc.alive():
                        r = Running(row["id"], proc, now, now, adopted=True)
                        if row["status"] == "yielded":
                            # It was checkpointing when the engine went away: keep the hard-kill clock going.
                            r.stop_reason, r.stop_since, r.stop_for = "yield", now, "(before engine restart)"
                        self.running = r
                        log.info("reconcile: adopted live trainer pid %s for %s", pid, row["id"])
                        continue
                if row["status"] == "running":
                    self._update(row["id"], status="yielded", pid=None,
                                 message="engine restarted and the trainer was gone; will resume with --resume")
                    log.info("reconcile: %s running -> yielded (pid %s dead)", row["id"], pid)
                elif pid:
                    self._update(row["id"], pid=None)

    def shutdown(self, wait_s: float = 15.0) -> None:
        """Ask a running trainer to checkpoint (nobody would watch the GPU for foreign procs otherwise)."""
        with self.lock:
            for d in list(self.demos.values()):
                d.proc.send(SIGKILL, group=True)
            r = self.running
            if r and r.stop_reason is None:
                self._stop(r, "shutdown", "engine shutdown", self.clock())
        deadline = time.time() + wait_s
        while self.running and time.time() < deadline:
            with self.lock:
                r = self.running
                if r and r.proc.poll() is not None:
                    self._finish(r, r.proc.poll(), self.clock())
                    self.running = None
            time.sleep(0.2)

    # ----------------------------------------------------------------------------------------------- tick

    def tick(self, now: float | None = None) -> None:
        now = self.clock() if now is None else now
        readings = None
        if now - self.last_sample_ts >= self.s.sample_interval_s - 1e-6:
            readings = self._read()  # outside the lock: nvidia-smi can be slow, the API shouldn't wait on it
        with self.lock:
            if readings is not None:
                self.sample(now, readings)
            elif self.read_error and now - self.last_sample_ts >= self.s.sample_interval_s - 1e-6:
                self.last_sample_ts = now
            self._reap_demos(now)
            self.schedule(now)

    # --------------------------------------------------------------------------------------------- monitor

    def _trainer_pids(self) -> dict[int, str]:
        return {self.running.proc.pid: self.running.job_id} if self.running else {}

    def _read(self) -> list[GpuReading] | None:
        try:
            readings = self.reader.read()
            self.read_error = None
            return readings
        except Exception as e:  # noqa: BLE001
            if self.read_error != str(e):
                log.warning("GPU read failed: %s", e)
            self.read_error = str(e)
            return None

    def sample(self, now: float, readings: list[GpuReading]) -> None:
        self.last_sample_ts = now
        trainers, demo = self._trainer_pids(), set(self.demos)
        rows = []
        for g in readings:
            owners = [self.classifier.classify(p.pid, trainers, demo) for p in g.procs]
            foreign = [o for o in owners if not o.ours]
            hearth = [o for o in owners if o.ours]
            t = self.tracks.get(g.idx) or GpuTrack(g.idx, first_ts=now)
            self.tracks[g.idx] = t
            reason = ""
            if foreign:
                reason = "foreign: " + ", ".join(o.label for o in foreign)
            elif not hearth and g.util >= self.s.util_idle_pct:
                reason = f"util {g.util}% with no visible process (hidden tenant?)"
            elif not hearth and g.mem_used_mb > self.s.idle_mem_mb:
                reason = f"{g.mem_used_mb} MB in use with no visible process (hidden tenant?)"
            if g.idx in self.s.allowed_gpus and [o.label for o in foreign] != [o.label for o in t.foreign]:
                if foreign:
                    log.info("GPU%d: foreign process(es) appeared: %s", g.idx, ", ".join(o.label for o in foreign))
                else:
                    log.info("GPU%d: foreign processes gone", g.idx)
            t.reading, t.foreign, t.hearth, t.last_ts, t.busy_reason = g, foreign, hearth, now, reason
            if reason:
                t.last_busy_ts = now
            rows.append((now, g.idx, g.util, g.mem_used_mb, g.mem_total_mb, len(foreign), len(hearth)))
        self.conn.executemany("INSERT INTO gpu_samples (ts, idx, util, mem_used_mb, mem_total_mb, foreign_procs, "
                              "hearth_procs) VALUES (?,?,?,?,?,?,?)", rows)
        if now - self.last_prune_ts >= self.s.prune_every_s:
            self.conn.execute("DELETE FROM gpu_samples WHERE ts < ?", (now - self.s.retention_s,))
            self.last_prune_ts = now
        self.conn.commit()

    def idle_for(self, idx: int, now: float) -> float:
        """Seconds the GPU has been continuously quiet (no foreign procs; util/mem low unless it's our own load)."""
        t = self.tracks.get(idx)
        if not t or now - t.last_ts > self.s.stale_s:
            return 0.0
        since = t.first_ts if t.last_busy_ts is None else t.last_busy_ts
        if t.last_busy_ts is not None and t.last_busy_ts >= t.last_ts:
            return 0.0
        return max(0.0, now - since)

    def is_idle(self, idx: int, now: float, window: float | None = None) -> bool:
        return self.idle_for(idx, now) >= (self.s.idle_window_s if window is None else window)

    # ------------------------------------------------------------------------------------------- scheduler

    def schedule(self, now: float) -> None:
        r = self.running
        if r:
            rc = r.proc.poll()
            dt = max(0.0, now - r.last_tick)
            r.last_tick = now
            self.conn.execute("UPDATE jobs SET gpu_seconds = gpu_seconds + ? WHERE id=?", (dt, r.job_id))
            self.conn.commit()
            if rc is not None:
                self._finish(r, rc, now)
                self.running = None
            elif r.stop_reason is None:
                t = self.tracks.get(self.s.train_gpu)
                if t and t.foreign and now - t.last_ts <= self.s.stale_s:
                    self._stop(r, "yield", ", ".join(o.label for o in t.foreign), now)
            elif not r.killed and now - (r.stop_since or now) >= self.s.hard_kill_s:
                log.warning("job %s: trainer pid %s still alive %.0fs after SIGTERM; SIGKILL to its group",
                            r.job_id, r.proc.pid, now - r.stop_since)
                r.proc.send(SIGKILL, group=True)
                r.killed = True
        if self.running is None:
            job = self.conn.execute("SELECT * FROM jobs WHERE status IN ('queued','yielded') ORDER BY rowid LIMIT 1"
                                    ).fetchone()
            if job:
                window = self.s.resume_idle_s if job["status"] == "yielded" else self.s.idle_window_s
                if self.is_idle(self.s.train_gpu, now, window):
                    self._start(job, now)

    def _check_gpu(self, gpu: int) -> None:
        if gpu not in self.s.allowed_gpus or gpu != self.s.train_gpu:
            raise EngineError(400, f"GPU {gpu} is not ours to train on (train GPU is {self.s.train_gpu}, "
                                   f"allowed {list(self.s.allowed_gpus)})")

    def trainer_flags(self) -> frozenset[str]:
        """--flags the trainer's argparse declares (empty = unknown, accept anything)."""
        if self.s.trainer_flags is None:
            flags: set[str] = set()
            try:
                spec = importlib.util.find_spec(TRAINER_MODULE)
                if spec and spec.origin:
                    flags = set(re.findall(r"add_argument\(\s*[\"']((?:--)[A-Za-z0-9][A-Za-z0-9-]*)",
                                           Path(spec.origin).read_text()))
            except Exception as e:  # noqa: BLE001
                log.warning("could not inspect %s flags: %s", TRAINER_MODULE, e)
            self.s.trainer_flags = frozenset(flags)
            log.info("trainer %s flags: %s", TRAINER_MODULE, sorted(flags) or "unknown")
        return self.s.trainer_flags

    def build_argv(self, kind: str, args: dict, resume: bool) -> list[str]:
        """Trainer command. On resume: one-shot flags are dropped and --resume is added if the trainer declares it
        (hearth.train.pipeline doesn't: rerunning the same command with the same --adapter-id resumes it)."""
        argv = [self.python, "-m", TRAINER_MODULE, "--kind", kind.split(":", 1)[1]]
        for k, v in args.items():
            flag = "--" + k.replace("_", "-")
            if v is None or v is False or (resume and k in self.s.first_run_only):
                continue
            if v is True:
                argv.append(flag)
            elif isinstance(v, (list, tuple)):
                argv += [flag, *map(str, v)]
            else:
                argv += [flag, str(v)]
        if resume and "--resume" in self.trainer_flags():
            argv.append("--resume")
        return argv

    def _start(self, job, now: float) -> None:
        jid, gpu = job["id"], job["gpu"]
        try:
            self._check_gpu(gpu)
        except EngineError as e:
            self._update(jid, status="failed", ended=now, message=f"refused: {e.message}")
            log.error("job %s refused: %s", jid, e.message)
            return
        resume = job["status"] == "yielded"
        args = json.loads(job["args_json"] or "{}")
        argv = self.build_argv(job["kind"], args, resume)
        env = dict(os.environ)
        env.update(CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID", HEARTH_JOB_ID=jid,
                   PYTHONUNBUFFERED="1")
        log_path = Path(job["log_path"] or self.log_dir / f"job-{jid}.log")
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "a") as f:
                f.write(f"\n===== hearth engine {'resume' if resume else 'start'} {time.ctime(now)} GPU{gpu}: "
                        f"{' '.join(argv)}\n")
            proc = self.spawner.spawn(argv, env, log_path)
        except Exception as e:
            self._update(jid, status="failed", ended=now, message=f"spawn failed: {e}")
            log.exception("job %s: spawn failed", jid)
            return
        self.running = Running(jid, proc, now, now)
        self._update(jid, status="running", pid=proc.pid, started=job["started"] or now, ended=None,
                     log_path=str(log_path),
                     message=f"{'resumed (--resume)' if resume else 'running'} on GPU{gpu}, pid {proc.pid}")
        log.info("job %s: %s on GPU%d pid %s", jid, "resumed" if resume else "started", gpu, proc.pid)

    def _stop(self, r: Running, reason: str, who: str, now: float) -> None:
        r.stop_reason, r.stop_since, r.stop_for = reason, now, who
        log.info("job %s: SIGTERM to trainer group %s (%s: %s)", r.job_id, r.proc.pid, reason, who)
        r.proc.send(SIGTERM, group=self.s.term_group)
        if reason == "yield":
            self._update(r.job_id, status="yielded", message=f"stepped aside for {who}; checkpointing")
        elif reason == "shutdown":
            self._update(r.job_id, status="yielded", message="engine stopping; checkpointing")
        elif reason == "cancel":
            self._update(r.job_id, message="cancelling; waiting for the trainer to exit")

    def _finish(self, r: Running, rc: int, now: float) -> None:
        jid = r.job_id
        row = self.conn.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone()
        st = self.read_status(row) if row else {}
        ckpt = st.get("checkpoint") or (row["ckpt"] if row else None)
        if not r.adopted:
            r.proc.send(SIGKILL, group=True)  # stragglers left in our process group would look foreign later
        if rc == UNKNOWN_EXIT:  # adopted: infer from the trainer's status.json
            rc = self._infer_exit(row, st)
        how = f"exit {rc}" if rc >= 0 else f"signal {-rc}"
        fields: dict = {"pid": None, "ckpt": ckpt}
        if r.stop_reason == "cancel":
            fields.update(status="cancelled", ended=now, message=f"cancelled ({how})")
        elif rc == 0:
            fields.update(status="done", ended=now, message="done")
        elif r.stop_reason in ("yield", "shutdown"):
            detail = ("checkpoint saved" if rc == EXIT_YIELDED else
                      f"hard-killed {self.s.hard_kill_s:.0f}s after SIGTERM, resumes from the last checkpoint"
                      if r.killed else f"trainer {how}")
            prefix = f"stepped aside for {r.stop_for}" if r.stop_reason == "yield" else "engine stopped"
            fields.update(status="yielded",
                          message=f"{prefix}; {detail}; resumes after {self.s.resume_idle_s:.0f}s idle")
        elif rc in (EXIT_YIELDED, -SIGTERM, -signal.SIGINT):
            fields.update(status="yielded", message=f"trainer stopped by an outside signal ({how}); will resume")
        else:
            fields.update(status="failed", ended=now, message=f"trainer failed ({how}); see {row['log_path'] if row else 'log'}")
        self._update(jid, **fields)
        log.info("job %s: trainer pid %s finished (%s) -> %s", jid, r.proc.pid, how, fields["status"])

    def _infer_exit(self, row, st: dict) -> int:
        """Exit code of an adopted trainer we couldn't wait() on, from what it left on disk."""
        state = str(st.get("state") or "")
        if state == "failed":
            return 1
        p = self.status_path(row) if row else None
        pipe = p.parent / "pipeline.json" if p else None
        if pipe and pipe.exists():
            try:
                return 0 if json.loads(pipe.read_text()).get("registered") else EXIT_YIELDED
            except ValueError:
                return EXIT_YIELDED
        return 0 if state == "done" else EXIT_YIELDED

    # ---------------------------------------------------------------------------------------------- jobs API

    def submit(self, kind: str, args: dict | None = None, gpu: int | None = None) -> dict:
        args = dict(args or {})
        if not kind.startswith("train:") or kind.split(":", 1)[1] not in {k.value for k in Kind}:
            raise EngineError(400, f"kind must be train:<{'|'.join(k.value for k in Kind)}>")
        for k, v in args.items():
            if not ARG_KEY.match(k) or k.lower() in RESERVED_ARGS:
                raise EngineError(400, f"bad arg name {k!r}")
            if isinstance(v, dict) or (isinstance(v, (list, tuple)) and any(isinstance(x, (dict, list)) for x in v)):
                raise EngineError(400, f"arg {k!r} must be a scalar or a flat list")
        flags = self.trainer_flags()
        if flags:
            unknown = sorted(k for k in args if "--" + k.replace("_", "-") not in flags)
            if unknown:
                raise EngineError(400, f"{TRAINER_MODULE} doesn't accept {unknown}; it takes {sorted(flags)}")
            # Pin the adapter run up front: resume is deterministic and status.json (progress) is findable.
            if "--adapter-id" in flags and not any(args.get(k) for k in ("adapter_id", "out", "out_dir")):
                args["adapter_id"] = db.new_id("ad")
        gpu = self.s.train_gpu if gpu is None else gpu
        self._check_gpu(gpu)
        with self.lock:
            jid = db.new_id("job")
            db.insert(self.conn, "jobs", {
                "id": jid, "kind": kind, "gpu": gpu, "status": "queued", "args_json": json.dumps(args),
                "log_path": str(self.log_dir / f"job-{jid}.log"),
                "message": f"queued; starts when GPU{gpu} has been idle {self.s.idle_window_s:.0f}s"})
            log.info("job %s queued: %s %s", jid, kind, args)
            return self.job(jid)

    def cancel(self, jid: str) -> dict:
        with self.lock:
            row = self.conn.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone()
            if not row:
                raise EngineError(404, f"no job {jid}")
            r = self.running
            if r and r.job_id == jid:
                if r.stop_reason is None:
                    self._stop(r, "cancel", "user", self.clock())
                else:
                    r.stop_reason = "cancel"
                    self._update(jid, message="cancelling; waiting for the trainer to exit")
            elif row["status"] in ("queued", "yielded"):
                self._update(jid, status="cancelled", ended=self.clock(), message="cancelled")
            else:
                raise EngineError(409, f"job {jid} is already {row['status']}")
            return self.job(jid)

    def job(self, jid: str) -> dict:
        row = self.conn.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone()
        if not row:
            raise EngineError(404, f"no job {jid}")
        return self._job_out(row)

    def jobs(self, limit: int = 100) -> list[dict]:
        with self.lock:
            rows = self.conn.execute("SELECT * FROM jobs ORDER BY rowid DESC LIMIT ?", (limit,)).fetchall()
            return [self._job_out(r) for r in rows]

    def status_path(self, row) -> Path | None:
        try:
            args = json.loads(row["args_json"] or "{}")
        except ValueError:
            return None
        for key in ("out", "out_dir", "output", "output_dir"):
            if args.get(key):
                return Path(os.path.expanduser(str(args[key]))) / "status.json"
        if args.get("adapter_id"):
            return Path(config.ADAPTER_DIR) / str(args["adapter_id"]) / "status.json"
        return None

    def read_status(self, row) -> dict:
        p = self.status_path(row)
        if not p:
            return {}
        try:
            return json.loads(p.read_text())
        except (OSError, ValueError):
            return {}

    def _job_out(self, row) -> dict:
        now = self.clock()
        out = JobInfo(id=row["id"], kind=row["kind"], gpu=row["gpu"], status=row["status"], started=row["started"],
                      ended=row["ended"], gpu_seconds=row["gpu_seconds"] or 0.0, message=row["message"]).model_dump()
        st = self.read_status(row)
        prog = {k: st.get(k) for k in ("step", "total_steps", "loss", "eta_s")}
        out["progress"] = prog if any(v is not None for v in prog.values()) else None
        total = st.get("total_steps")
        out["progress_frac"] = (min(1.0, (st.get("step") or 0) / total) if isinstance(total, (int, float)) and total
                                else (1.0 if row["status"] == "done" else None))
        out["trainer_state"] = st.get("state")
        out["pid"] = row["pid"]
        out["ckpt"] = row["ckpt"]
        out["log_path"] = row["log_path"]
        try:
            out["args"] = json.loads(row["args_json"] or "{}")
        except ValueError:
            out["args"] = {}
        r = self.running
        out["stopping"] = bool(r and r.job_id == row["id"] and r.stop_reason)
        if row["status"] in ("queued", "yielded") and not out["stopping"]:
            out["gpu_idle_for_s"] = round(self.idle_for(row["gpu"], now), 1)
        return out

    def _update(self, jid: str, **fields) -> None:
        db.update(self.conn, "jobs", "id", jid, fields)

    # ----------------------------------------------------------------------------------------------- GPUs

    def gpus(self) -> list[dict]:
        with self.lock:
            now = self.clock()
            out = []
            for idx in sorted(self.tracks):
                t = self.tracks[idx]
                g = t.reading
                d = GpuState(idx=idx, util=g.util, mem_used_mb=g.mem_used_mb, mem_total_mb=g.mem_total_mb,
                             foreign_procs=len(t.foreign), hearth_procs=len(t.hearth),
                             idle=self.is_idle(idx, now), allowed=idx in self.s.allowed_gpus).model_dump()
                d.update(foreign=[o.label for o in t.foreign], hearth=[o.label for o in t.hearth],
                         demo_foreign=any(o.demo for o in t.foreign), idle_for_s=round(self.idle_for(idx, now), 1),
                         busy_reason=t.busy_reason or None, train_gpu=idx == self.s.train_gpu,
                         stale=now - t.last_ts > self.s.stale_s)
                out.append(d)
            return out

    # ----------------------------------------------------------------------------------------------- demo

    def demo_occupy(self, gpu: int | None, seconds: float) -> dict:
        """SIMULATION for the live demo: start a small CUDA job that the engine deliberately treats as FOREIGN."""
        gpu = self.s.train_gpu if gpu is None else gpu
        if gpu != self.s.train_gpu or gpu not in self.s.allowed_gpus:
            raise EngineError(400, f"demo occupier only runs on the train GPU ({self.s.train_gpu})")
        seconds = max(5.0, min(float(seconds), self.s.demo_max_s))
        with self.lock:
            if self.demos:
                pid, d = next(iter(self.demos.items()))
                return self._demo_out(pid, d, note="already running")
            now = self.clock()
            log_path = self.log_dir / f"demo-occupy-{int(now)}.log"
            env = dict(os.environ)
            env.update(CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID", PYTHONUNBUFFERED="1",
                       HEARTH_DEMO_FOREIGN="1")
            proc = self.spawner.spawn([self.python, "-c", DEMO_SCRIPT, str(seconds)], env, log_path)
            d = Demo(proc, gpu, now, now + seconds, log_path)
            self.demos[proc.pid] = d
            log.warning("SIMULATION: demo-occupy pid %s on GPU%d for %.0fs, treated as a FOREIGN process",
                        proc.pid, gpu, seconds)
            return self._demo_out(proc.pid, d)

    def demo_release(self) -> dict:
        with self.lock:
            pids = list(self.demos)
            for d in self.demos.values():
                d.proc.send(SIGKILL, group=True)
            log.warning("SIMULATION: demo-occupy released %s", pids)
            return {"simulation": True, "released": pids}

    def demo_list(self) -> list[dict]:
        with self.lock:
            return [self._demo_out(pid, d) for pid, d in self.demos.items()]

    def _demo_out(self, pid: int, d: Demo, note: str | None = None) -> dict:
        return {"simulation": True, "label": "demo-foreign", "pid": pid, "gpu": d.gpu, "started": d.started,
                "until": d.until, "log_path": str(d.log_path), "note": note or
                "SIMULATED other-user job: the engine treats this pid as foreign, so a running trainer steps aside"}

    def _reap_demos(self, now: float) -> None:
        for pid, d in list(self.demos.items()):
            if d.proc.poll() is not None:
                log.warning("SIMULATION: demo-occupy pid %s exited", pid)
                del self.demos[pid]
            elif now > d.until + 60:
                d.proc.send(SIGKILL, group=True)

    # ----------------------------------------------------------------------------------------------- health

    def health(self) -> dict:
        with self.lock:
            r = self.running
            return {"ok": True, "reader": getattr(self.reader, "name", type(self.reader).__name__),
                    "read_error": self.read_error, "gpus_seen": len(self.tracks), "train_gpu": self.s.train_gpu,
                    "allowed_gpus": list(self.s.allowed_gpus),
                    "running_job": r.job_id if r else None, "trainer_pid": r.proc.pid if r else None,
                    "demo_foreign_pids": list(self.demos), "uptime_s": round(self.clock() - self.started_ts, 1)}
