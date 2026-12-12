"""Spawning and signalling our own child processes (trainers, the demo occupier). Everything here acts only on
processes the engine started, each in its own session/process group so one killpg reaches the whole tree."""
from __future__ import annotations

import logging
import os
import signal
import subprocess
from pathlib import Path
from typing import Protocol

from .procs import ProcTable

log = logging.getLogger("hearth.engine.spawn")

UNKNOWN_EXIT = 1000  # an adopted process (spawned by a previous engine) exited; we can't know its code


class Proc(Protocol):
    pid: int

    def poll(self) -> int | None: ...

    def send(self, sig: int, group: bool) -> None:
        """Signal the leader only, or its whole process group (pgid == pid; may outlive the leader)."""


class Spawner(Protocol):
    def spawn(self, argv: list[str], env: dict[str, str], log_path: Path) -> Proc: ...


class PopenProc:
    def __init__(self, popen: subprocess.Popen):
        self.popen = popen
        self.pid = popen.pid

    def poll(self) -> int | None:
        return self.popen.poll()

    def send(self, sig: int, group: bool) -> None:
        try:
            if group:
                os.killpg(self.pid, sig)  # start_new_session=True, so pgid == pid; the group is all ours
            elif self.popen.poll() is None:
                self.popen.send_signal(sig)
        except ProcessLookupError:
            pass
        except PermissionError:
            log.warning("no permission to signal %s %s", "group" if group else "pid", self.pid)


class PopenSpawner:
    def spawn(self, argv: list[str], env: dict[str, str], log_path: Path) -> Proc:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "ab", buffering=0) as f:
            p = subprocess.Popen(argv, env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 start_new_session=True, close_fds=True)
        return PopenProc(p)


def is_our_trainer(info, my_uid: int) -> bool:
    return info is not None and info.uid == my_uid and any("hearth.train" in a for a in info.argv)


class AdoptedProc:
    """A trainer still alive from a previous engine run. Not our child any more, so poll by pid + identity check."""

    def __init__(self, pid: int, table: ProcTable, my_uid: int):
        self.pid, self.table, self.my_uid = pid, table, my_uid
        self.rc: int | None = None

    def alive(self) -> bool:
        try:
            os.kill(self.pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return False  # not ours any more (pid reused by another user)
        return is_our_trainer(self.table.info(self.pid), self.my_uid)

    def poll(self) -> int | None:
        if self.rc is None and not self.alive():
            self.rc = UNKNOWN_EXIT
        return self.rc

    def send(self, sig: int, group: bool) -> None:
        if not self.alive():
            return  # can't re-verify identity of a dead leader's group, so leave it
        try:
            if group and os.getpgid(self.pid) == self.pid:
                os.killpg(self.pid, sig)
            else:
                os.kill(self.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass


SIGTERM, SIGKILL = signal.SIGTERM, signal.SIGKILL
