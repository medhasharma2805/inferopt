"""Feature definitions for the SLA-breach predictor: only inputs known *before* a run.

The legacy project leaked its target (it used the measured p95 to predict "p95 > SLA"). Here features come only from
the configuration plus physics computed from the offline service profile. Simulation outcomes live in columns
prefixed `out_` and are never features; `tests/test_features.py` enforces this.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from inferopt.physics.queueing import predict
from inferopt.physics.service import ServiceTimeModel

RAW_FEATURES = ["arrival_rps", "max_batch", "max_wait_ms", "sla_ms"]
PHYSICS_FEATURES = ["rho", "load_vs_capacity", "log_pred_p95_over_sla", "arithmetic_intensity"]
ALL_FEATURES = RAW_FEATURES + PHYSICS_FEATURES
OUTCOME_PREFIX = "out_"
LABEL = "breach"


class AITable:
    """Arithmetic intensity per batch size from the roofline artifact, interpolated in log2(batch)."""

    def __init__(self, roofline_json: str | Path) -> None:
        rows = json.loads(Path(roofline_json).read_text())["per_batch"]
        self._b = np.log2([r["batch_size"] for r in rows])
        self._ai = np.array([r["arithmetic_intensity"] for r in rows])

    def __call__(self, batch: float) -> float:
        return float(np.interp(math.log2(batch), self._b, self._ai))


def pre_run_features(
    arrival_rps: float,
    max_batch: int,
    max_wait_ms: float,
    sla_ms: float,
    svc: ServiceTimeModel,
    ai: AITable,
) -> dict[str, float]:
    """All model inputs for one configuration. Takes no simulation output by design."""
    pred = predict(arrival_rps, max_batch, max_wait_ms, svc)
    return {
        "arrival_rps": arrival_rps,
        "max_batch": float(max_batch),
        "max_wait_ms": max_wait_ms,
        "sla_ms": sla_ms,
        "rho": pred.rho,
        "load_vs_capacity": arrival_rps / svc.capacity_rps(max_batch),
        "log_pred_p95_over_sla": math.log(pred.p95_ms / sla_ms),
        "arithmetic_intensity": ai(max_batch),
    }
