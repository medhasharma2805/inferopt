"""FastAPI inference server.

Run:  uvicorn inferopt.serving.app:app --host 127.0.0.1 --port 8000 --http httptools
      (uvloop is not available on Windows; the default asyncio loop is used)

Environment
  INFEROPT_BACKEND    fake | torch                                 (default fake)
  INFEROPT_POLICY     fixed:<batch>:<wait_ms> | adaptive:<sla_ms>[:<device>] | adaptive_exact:<sla_ms>
                      (default adaptive:100; adaptive_exact is the Phase 5 variant, NOT adopted)
  INFEROPT_MAX_QUEUE  queue bound                                  (default 2048)
  INFEROPT_LOG_LEVEL  INFO | DEBUG | ...

The planning endpoints (/predict /recommend /cost /drift /report) live in inferopt/api/routes.py.
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, Field

from inferopt import config
from inferopt.api.routes import default_paths, router
from inferopt.backends.base import InferenceBackend
from inferopt.backends.fake import FakeBackend
from inferopt.ml.drift import DriftMonitor
from inferopt.ml.features import ALL_FEATURES, AITable
from inferopt.physics.service import ServiceTimeModel
from inferopt.serving.batcher import BatchFailed, BatchRecord, DynamicBatcher, InferResult, Overloaded, ShuttingDown
from inferopt.serving.logging import configure_logging
from inferopt.serving.metrics import Metrics
from inferopt.serving.policies import AdaptiveBatchController, ControllerConfig, FixedPolicy, load_activation_mb

log = logging.getLogger("inferopt.app")


class InferRequest(BaseModel):
    seq_len: int = Field(default=config.MODEL_SEQ_LEN, ge=1, le=512, description="Tokens in this request")


class InferResponse(BaseModel):
    exec_ms: float
    queue_wait_ms: float
    total_ms: float
    batch_size: int


def make_backend(kind: str) -> InferenceBackend:
    if kind == "fake":
        return FakeBackend(base_ms=3.0, per_item_ms=1.0)
    if kind == "torch":
        from inferopt.backends.torch_backend import TorchBackend  # imported lazily: tests run without torch

        return TorchBackend(device="cpu")
    raise ValueError(f"INFEROPT_BACKEND must be fake or torch, got {kind!r}")


def make_policy(spec: str, paths: dict) -> FixedPolicy | AdaptiveBatchController:
    parts = spec.split(":")
    if parts[0] == "fixed" and len(parts) == 3:
        return FixedPolicy(int(parts[1]), float(parts[2]))
    if parts[0] in ("adaptive", "adaptive_exact") and len(parts) in (2, 3):
        device = parts[2] if len(parts) == 3 else "cpu"
        p = default_paths(device) if len(parts) == 3 else paths
        svc = ServiceTimeModel.from_csv(p["profile"])
        act = load_activation_mb(p["roofline"]) if Path(p["roofline"]).exists() else None
        own = "exact" if parts[0] == "adaptive_exact" else "knee"
        return AdaptiveBatchController(svc, ControllerConfig(sla_ms=float(parts[1]), own_batch=own), act)
    raise ValueError(f"INFEROPT_POLICY must be fixed:<b>:<wait> or adaptive:<sla>[:<device>], got {spec!r}")


def _load_optional(paths: dict) -> dict:
    """Artifacts for the planning endpoints. A missing file disables only the endpoint that needs it."""
    out = {"svc": None, "ai_table": None, "predictor": None, "capacity": None, "reference": None, "cost": None}
    if Path(paths["profile"]).exists():
        out["svc"] = ServiceTimeModel.from_csv(paths["profile"])
    if Path(paths["roofline"]).exists():
        out["ai_table"] = AITable(paths["roofline"])
    if Path(paths["predictor"]).exists():
        import joblib

        out["predictor"] = joblib.load(paths["predictor"])
    if Path(paths["capacity"]).exists():
        out["capacity"] = json.loads(Path(paths["capacity"]).read_text())
    ct, pr = paths.get("cost_tables"), paths.get("pricing")
    if ct and pr and Path(ct).exists() and Path(pr).exists():
        from inferopt.cost.planner import CostPlanner

        out["cost"] = CostPlanner.load(ct, pr)
    if Path(paths["scenarios"]).exists():
        df = pd.read_csv(paths["scenarios"])
        out["reference"] = {f: df[f].to_numpy() for f in ALL_FEATURES}
    return out


def create_app(
    backend: InferenceBackend | None = None,
    policy=None,
    max_queue: int | None = None,
    paths: dict | None = None,
) -> FastAPI:
    paths = paths or default_paths()
    metrics = Metrics()
    recent: list[float] = []  # bounded below; latency of recently served requests, for /stats and /report
    sla = {"ms": float(os.environ.get("INFEROPT_SLA_MS", config.DEFAULT_SLA_MS))}

    def on_batch(rec: BatchRecord, results: list[InferResult]) -> None:
        if not rec.ok:
            return
        metrics.batch_exec.observe(rec.exec_ms)
        metrics.batch_size.observe(rec.batch_size)
        for r in results:
            metrics.latency.observe(r.total_ms)
            metrics.queue_wait.observe(r.queue_wait_ms)
            (metrics.within_sla if r.total_ms <= sla["ms"] else metrics.late).inc()
            recent.append(r.total_ms)
        del recent[:-2000]

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging(os.environ.get("INFEROPT_LOG_LEVEL", "INFO"))
        be = backend or make_backend(os.environ.get("INFEROPT_BACKEND", "fake"))
        pol = policy or make_policy(os.environ.get("INFEROPT_POLICY", f"adaptive:{config.DEFAULT_SLA_MS:g}"), paths)
        mq = max_queue or int(os.environ.get("INFEROPT_MAX_QUEUE", config.MAX_QUEUE))
        if hasattr(pol, "state") and pol.state().get("sla_ms"):  # an adaptive controller carries its own SLA
            sla["ms"] = float(pol.state()["sla_ms"])
        metrics.sla_ms.set(sla["ms"])
        be.load()
        batcher = DynamicBatcher(be, pol, max_queue=mq, on_batch=on_batch)
        opt = _load_optional(paths)
        st = app.state
        st.batcher, st.policy, st.metrics, st.backend_name = batcher, pol, metrics, getattr(be, "name", "?")
        st.svc, st.ai_table, st.predictor, st.capacity = opt["svc"], opt["ai_table"], opt["predictor"], opt["capacity"]
        st.cost_planner = opt["cost"]
        st.drift = DriftMonitor(opt["reference"] or {f: np.zeros(1) for f in ALL_FEATURES}, window=500)
        st.policy_state = lambda: pol.state() if hasattr(pol, "state") else {"policy": repr(pol)}
        st.stats_fn = lambda: {
            **batcher.counts,
            "queue_len": batcher.queue_len,
            "recent_n": len(recent),
            "recent_p50_ms": float(np.percentile(recent, 50)) if recent else None,
            "recent_p95_ms": float(np.percentile(recent, 95)) if recent else None,
        }
        await batcher.start()
        log.info(
            "server ready",
            extra={
                "backend": st.backend_name,
                "policy": repr(pol),
                "predictor": bool(opt["predictor"]),
                "capacity_tables": bool(opt["capacity"]),
                "cost_tables": bool(opt["cost"]),
            },
        )
        try:
            yield
        finally:
            await batcher.stop()

    app = FastAPI(
        title="inferopt",
        version="0.1.0",
        description="Measured inference serving: dynamic batching with an SLA-aware adaptive controller. "
        "Planning endpoints return SIMULATED / advisory results and say so.",
        lifespan=lifespan,
    )

    @app.get("/health", tags=["serving"])
    def health(request: Request) -> dict:
        st = request.app.state
        return {"status": "ok", "backend": st.backend_name, "policy": repr(st.policy)}

    @app.post(
        "/infer",
        response_model=InferResponse,
        tags=["serving"],
        responses={503: {"description": "Overloaded or shutting down"}, 500: {"description": "Batch failed"}},
    )
    async def infer(body: InferRequest, request: Request) -> InferResponse:
        st = request.app.state
        try:
            r = await st.batcher.submit(body.seq_len)
        except Overloaded as exc:
            metrics.requests.labels(outcome="rejected").inc()
            raise HTTPException(status_code=503, detail="overloaded: request shed by admission control") from exc
        except ShuttingDown as exc:
            metrics.requests.labels(outcome="rejected").inc()
            raise HTTPException(status_code=503, detail="server shutting down") from exc
        except BatchFailed as exc:
            metrics.requests.labels(outcome="error").inc()
            raise HTTPException(status_code=500, detail="inference failed for this batch") from exc
        metrics.requests.labels(outcome="ok").inc()
        return InferResponse(
            exec_ms=r.exec_ms, queue_wait_ms=r.queue_wait_ms, total_ms=r.total_ms, batch_size=r.batch_size
        )

    @app.get("/stats", tags=["serving"])
    def stats(request: Request) -> dict:
        st = request.app.state
        hist = list(st.batcher.history)[-200:]
        ok = [h for h in hist if h.ok]
        return {
            **st.stats_fn(),
            "policy": st.policy_state(),
            "recent_batches": len(hist),
            "recent_mean_batch": float(np.mean([h.batch_size for h in ok])) if ok else None,
            "recent_mean_exec_ms": float(np.mean([h.exec_ms for h in ok])) if ok else None,
        }

    @app.get("/metrics", tags=["monitoring"])
    def prometheus(request: Request) -> Response:
        st = request.app.state
        metrics.refresh_process(st.batcher.queue_len, st.policy)
        return Response(metrics.render(), media_type="text/plain; version=0.0.4")

    app.include_router(router)
    return app


app = create_app()
