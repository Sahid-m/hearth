"""Who owns a GPU process? Read-only process inspection (never signals anything).

A compute pid is HEARTH if walking up its parent chain reaches, nearest first:
  - a pid the engine spawned (trainers, adopted trainers) or the engine itself, or
  - a vLLM process owned by the current user (cmdline mentions vllm; shells/tmux/ssh wrappers don't count).
It is FOREIGN if the walk first reaches a demo-foreign pid (the /v1/demo/occupy simulation), or reaches nothing of ours,
or the process can't be inspected at all (other users' processes are often hidden on shared boxes).
"""
from __future__ import annotations

import os
import pwd
import subprocess
import sys
from dataclasses import dataclass
from typing import Protocol

WRAPPERS = {"tmux", "tmux: server", "screen", "bash", "sh", "zsh", "dash", "fish", "ssh", "sshd", "sudo", "env",
            "nohup", "timeout", "script", "uv", "make"}


@dataclass
class ProcInfo:
    pid: int
    ppid: int
    uid: int | None
    argv: list[str]


class ProcTable(Protocol):
    def info(self, pid: int) -> ProcInfo | None: ...


class LinuxProcTable:
    def info(self, pid: int) -> ProcInfo | None:
        base = f"/proc/{pid}"
        try:
            with open(f"{base}/stat", "rb") as f:
                stat = f.read().decode(errors="replace")
            ppid = int(stat[stat.rindex(")") + 2:].split()[1])
        except (OSError, ValueError, IndexError):
            return None
        uid = None
        try:
            with open(f"{base}/status") as f:
                for line in f:
                    if line.startswith("Uid:"):
                        uid = int(line.split()[1])
                        break
        except OSError:
            pass
        try:
            with open(f"{base}/cmdline", "rb") as f:
                argv = [a.decode(errors="replace") for a in f.read().split(b"\0") if a]
        except OSError:
            argv = []
        return ProcInfo(pid=pid, ppid=ppid, uid=uid, argv=argv)


class PsProcTable:
    """Fallback for non-Linux dev machines."""

    def info(self, pid: int) -> ProcInfo | None:
        try:
            out = subprocess.run(["ps", "-o", "ppid=,uid=,command=", "-p", str(pid)], capture_output=True, text=True,
                                 timeout=5).stdout.strip()
        except Exception:
            return None
        if not out:
            return None
        parts = out.split(None, 2)
        try:
            return ProcInfo(pid=pid, ppid=int(parts[0]), uid=int(parts[1]), argv=parts[2].split() if len(parts) > 2 else [])
        except (ValueError, IndexError):
            return None


def default_proc_table() -> ProcTable:
    return LinuxProcTable() if sys.platform.startswith("linux") and os.path.isdir("/proc/self") else PsProcTable()


def is_vllm(info: ProcInfo, my_uid: int) -> bool:
    if info.uid != my_uid or not info.argv:
        return False
    exe = os.path.basename(info.argv[0]).lower()
    if exe in WRAPPERS or exe.startswith("tmux") or exe.endswith(".sh"):
        return False
    joined = " ".join(info.argv).lower()
    if any(a.lower().endswith(".sh") for a in info.argv[:2]):
        return False  # "bash run-vllm.sh"
    return "vllm" in joined


def user_name(uid: int | None) -> str | None:
    if uid is None:
        return None
    try:
        return pwd.getpwuid(uid).pw_name
    except KeyError:
        return f"uid {uid}"


@dataclass
class Owner:
    pid: int
    ours: bool
    label: str          # "trainer job_x", "vllm", "engine", "pid 123 (alice)", "pid 9 (demo-foreign simulation)"
    demo: bool = False


class Classifier:
    def __init__(self, table: ProcTable | None = None, engine_pid: int | None = None, my_uid: int | None = None):
        self.table = table or default_proc_table()
        self.engine_pid = os.getpid() if engine_pid is None else engine_pid
        self.my_uid = os.getuid() if my_uid is None else my_uid

    def classify(self, pid: int, trainers: dict[int, str], demo: set[int]) -> Owner:
        """trainers: pid -> job id (roots of our trainer process groups); demo: pids deliberately treated as foreign."""
        first = self.table.info(pid)
        cur, info, depth = pid, first, 0
        while cur > 1 and depth < 64:
            if cur in demo:
                return Owner(pid, False, f"pid {pid} (demo-foreign simulation)", demo=True)
            if cur in trainers:
                return Owner(pid, True, f"trainer {trainers[cur]}")
            if cur == self.engine_pid:
                return Owner(pid, True, "engine")
            if info is None:
                break
            if is_vllm(info, self.my_uid):
                return Owner(pid, True, "vllm")
            cur, depth = info.ppid, depth + 1
            info = self.table.info(cur) if cur > 1 else None
        who = user_name(first.uid) if first else None
        return Owner(pid, False, f"pid {pid} ({who})" if who else f"pid {pid}")
