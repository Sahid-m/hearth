"""Engine HTTP API (127.0.0.1:8790).

GET  /health                 engine + reader status
GET  /v1/gpus                list[GpuState] + extras (foreign/hearth labels, idle_for_s, demo_foreign, busy_reason)
GET  /v1/jobs                list[JobInfo] + extras (progress {step,total_steps,loss,eta_s}, progress_frac, ...)
GET  /v1/jobs/{id}
POST /v1/jobs                {kind: "train:<kind>", args: {...}, gpu?: int}   queue a training job (TRAIN_GPU only)
POST /v1/jobs/{id}/cancel
POST /v1/demo/occupy         {gpu?, seconds}  SIMULATION: start a CUDA job the engine treats as foreign (TRAIN_GPU only)
POST /v1/demo/release        stop the simulated foreign job early
GET  /v1/demo                running simulations
"""
from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .core import Engine, EngineError

log = logging.getLogger("hearth.engine.app")


class JobRequest(BaseModel):
    kind: str
    args: dict[str, Any] = Field(default_factory=dict)
    gpu: Optional[int] = None


class OccupyRequest(BaseModel):
    gpu: Optional[int] = None
    seconds: float = 60


def _loop(engine: Engine, stop: threading.Event, period: float) -> None:
    while not stop.is_set():
        try:
            engine.tick()
        except Exception:  # never let the watcher die
            log.exception("engine tick failed")
        stop.wait(period)


def create_app(engine: Engine | None = None, run_loop: bool = True, loop_period_s: float = 1.0) -> FastAPI:
    holder: dict[str, Engine] = {}

    def eng() -> Engine:
        return holder["engine"]

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        e = engine or Engine()
        holder["engine"] = e
        app.state.engine = e
        e.startup()
        stop = threading.Event()
        t = None
        if run_loop:
            t = threading.Thread(target=_loop, args=(e, stop, loop_period_s), name="hearth-engine", daemon=True)
            t.start()
        log.info("engine up: reader=%s train_gpu=%s allowed=%s", e.health()["reader"], e.s.train_gpu,
                 list(e.s.allowed_gpus))
        try:
            yield
        finally:
            stop.set()
            if t:
                t.join(timeout=5)
            e.shutdown()

    app = FastAPI(title="Hearth Engine", lifespan=lifespan)

    @app.exception_handler(EngineError)
    async def _engine_error(request: Request, exc: EngineError):  # noqa: ARG001
        return JSONResponse(status_code=exc.status, content={"detail": exc.message})

    @app.get("/health")
    def health():
        return eng().health()

    @app.get("/v1/gpus")
    def gpus():
        return eng().gpus()

    @app.get("/v1/jobs")
    def jobs(limit: int = 100):
        return eng().jobs(limit)

    @app.get("/v1/jobs/{jid}")
    def job(jid: str):
        with eng().lock:
            return eng().job(jid)

    @app.post("/v1/jobs")
    def submit(req: JobRequest):
        return eng().submit(req.kind, req.args, req.gpu)

    @app.post("/v1/jobs/{jid}/cancel")
    def cancel(jid: str):
        return eng().cancel(jid)

    @app.post("/v1/demo/occupy")
    def occupy(req: OccupyRequest):
        return eng().demo_occupy(req.gpu, req.seconds)

    @app.post("/v1/demo/release")
    def release():
        return eng().demo_release()

    @app.get("/v1/demo")
    def demo():
        return eng().demo_list()

    return app
