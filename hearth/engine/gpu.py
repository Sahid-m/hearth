"""GPU readers. NVML (nvidia-ml-py) first, `nvidia-smi` CSV as a fallback. Both return the same plain records, so the
engine (and the tests) only depend on the `GpuReader` protocol."""
from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass, field
from typing import Protocol

log = logging.getLogger("hearth.engine.gpu")


@dataclass
class GpuProc:
    pid: int
    used_mb: int = 0


@dataclass
class GpuReading:
    idx: int
    util: int
    mem_used_mb: int
    mem_total_mb: int
    uuid: str = ""
    procs: list[GpuProc] = field(default_factory=list)


class GpuReader(Protocol):
    name: str

    def read(self) -> list[GpuReading]: ...


def _int(v) -> int:
    try:
        return int(float(str(v).strip()))
    except (TypeError, ValueError):
        return 0  # "[N/A]", "[Not Supported]", ...


class NvmlReader:
    name = "nvml"

    def __init__(self):
        import pynvml  # nvidia-ml-py

        self.nv = pynvml
        pynvml.nvmlInit()

    def read(self) -> list[GpuReading]:
        nv = self.nv
        out = []
        for i in range(nv.nvmlDeviceGetCount()):
            h = nv.nvmlDeviceGetHandleByIndex(i)
            try:
                util = nv.nvmlDeviceGetUtilizationRates(h).gpu
            except nv.NVMLError:
                util = 0
            mem = nv.nvmlDeviceGetMemoryInfo(h)
            procs = []
            for p in nv.nvmlDeviceGetComputeRunningProcesses(h):
                used = getattr(p, "usedGpuMemory", None)
                procs.append(GpuProc(pid=int(p.pid), used_mb=int(used // (1024 * 1024)) if isinstance(used, int) else 0))
            uuid = nv.nvmlDeviceGetUUID(h)
            out.append(GpuReading(idx=i, util=int(util), mem_used_mb=int(mem.used // (1024 * 1024)),
                                  mem_total_mb=int(mem.total // (1024 * 1024)),
                                  uuid=uuid.decode() if isinstance(uuid, bytes) else str(uuid), procs=procs))
        return out


class SmiReader:
    name = "nvidia-smi"

    def _run(self, args: list[str]) -> str:
        return subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=10, check=True).stdout

    def read(self) -> list[GpuReading]:
        gpus = parse_query_gpu(self._run(
            ["--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"]))
        apps = parse_query_apps(self._run(
            ["--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"]))
        by_uuid = {g.uuid: g for g in gpus}
        for uuid, proc in apps:
            if uuid in by_uuid:
                by_uuid[uuid].procs.append(proc)
        return gpus


def parse_query_gpu(text: str) -> list[GpuReading]:
    out = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        out.append(GpuReading(idx=_int(parts[0]), uuid=parts[1], util=_int(parts[2]),
                              mem_used_mb=_int(parts[3]), mem_total_mb=_int(parts[4])))
    return out


def parse_query_apps(text: str) -> list[tuple[str, GpuProc]]:
    out = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2 or not parts[1].isdigit():
            continue
        out.append((parts[0], GpuProc(pid=int(parts[1]), used_mb=_int(parts[2]) if len(parts) > 2 else 0)))
    return out


class AutoReader:
    """NVML if it works, otherwise nvidia-smi. Falls back for good the first time NVML raises (driver/lib mismatch)."""

    def __init__(self):
        self.impl: GpuReader | None = None
        try:
            self.impl = NvmlReader()
        except Exception as e:  # no lib, no driver, no GPU
            log.warning("NVML unavailable (%s); using nvidia-smi", e)
            self.impl = SmiReader()

    @property
    def name(self) -> str:
        return self.impl.name

    def read(self) -> list[GpuReading]:
        try:
            return self.impl.read()
        except Exception as e:
            if isinstance(self.impl, NvmlReader):
                log.warning("NVML read failed (%s); switching to nvidia-smi", e)
                self.impl = SmiReader()
                return self.impl.read()
            raise
