"""Phase 5: load-generator accounting, validity gates, the opt-in controller formula and an end-to-end open-loop run."""

from __future__ import annotations

import asyncio
import math

import numpy as np
import pandas as pd
import pytest

from experiments import loadgen
from experiments.model_validation import mm1
from inferopt.physics.service import ServiceTimeModel
from inferopt.serving.policies import AdaptiveBatchController, ControllerConfig


def _svc() -> ServiceTimeModel:
    means = {1: 5.5, 2: 7.0, 4: 10.0, 8: 16.0, 16: 64.0}
    return ServiceTimeModel({b: [m * f for f in (0.9, 1.0, 1.1)] for b, m in means.items()})


def _frame(statuses: list[str], lat: list[float]) -> pd.DataFrame:
    n = len(statuses)
    recs = [
        {
            "i": i,
            "seq_len": 64,
            "sched_ms": 100.0 + i,
            "send_ms": 100.5 + i,
            "recv_ms": 100.5 + i + lat[i],
            "status": s,
            "srv_total_ms": lat[i] - 1.0,
            "srv_queue_wait_ms": 0.0,
            "srv_exec_ms": lat[i] - 1.0,
            "srv_batch_size": 1,
        }
        for i, s in enumerate(statuses)
    ]
    assert len(recs) == n
    return loadgen.to_frame(recs, 100.0)


def test_summary_counts_every_failure_in_violation_rate():
    st = ["ok"] * 6 + ["rejected", "timeout", "error", "conn_error"]
    lat = [10, 20, 30, 40, 150, 200, 1, 5000, 1, 1]
    s = loadgen.summarize(_frame(st, lat), sla_ms=100, duration_s=1.0)
    assert s["offered"] == 10
    assert s["late_frac"] == pytest.approx(0.2)  # two served requests over the SLA
    assert s["violation_rate"] == pytest.approx(0.6)  # 2 late + rejected + timeout + error + conn_error
    assert s["goodput_rps"] == pytest.approx(4.0)
    assert s["p50_ms"] == pytest.approx(np.percentile([10, 20, 30, 40, 150, 200], 50))  # served requests only
    assert s["send_lag_p50_ms"] == pytest.approx(0.5)
    assert s["http_overhead_ms_p50"] == pytest.approx(1.0)


def test_gate_flags_each_condition():
    ok, why = loadgen.gate(
        {"send_lag_p99_ms": 2.0, "conn_error_frac": 0.0}, {"min_available_mb": 4000, "paging_growth_mb": 0}
    )
    assert ok and not why
    ok, why = loadgen.gate(
        {"send_lag_p99_ms": 25.0, "conn_error_frac": 0.05}, {"min_available_mb": 900, "paging_growth_mb": 300}
    )
    assert not ok and len(why) == 4


def test_exact_own_batch_formula_and_default_unchanged():
    svc = _svc()
    knee = AdaptiveBatchController(svc).knee
    assert knee == 8
    spec = AdaptiveBatchController(svc, ControllerConfig(sla_ms=100))
    exact = AdaptiveBatchController(svc, ControllerConfig(sla_ms=100, own_batch="exact"))
    k = svc.mean_ms(8)
    assert spec.predicted_latency_ms(0) == pytest.approx(2 * k)  # Phase 4 spec formula still the default
    assert exact.predicted_latency_ms(0) == pytest.approx(k + svc.mean_ms(1))
    assert exact.predicted_latency_ms(8) == pytest.approx(2 * k + svc.mean_ms(1))
    assert exact.predicted_latency_ms(7) == pytest.approx(2 * k)  # own batch is full: same as the spec formula
    for d in range(40):
        assert exact.predicted_latency_ms(d) <= spec.predicted_latency_ms(d) + 1e-9


def test_mm1_reference():
    p50, p95 = mm1(500.0, 1000.0)
    assert p50 == pytest.approx(math.log(2) * 2.0)
    assert p95 == pytest.approx(math.log(20) * 2.0)
    assert mm1(1000.0, 1000.0) == (math.inf, math.inf)


def test_open_loop_against_real_http_server():
    """Spawns experiments.server with the fake backend, replays 60 scheduled requests, and stops the server."""
    pytest.importorskip("aiohttp")
    from experiments.server import ServerProcess

    arr = np.linspace(0, 300, 60)
    with ServerProcess("fixed:8:2", backend="fake", port=8199, startup_timeout_s=60) as srv:
        start = loadgen.fetch_batches(srv.url, 0)[1]  # skip the warm-up batches
        recs, t0 = asyncio.run(loadgen.open_loop(srv.url, arr, [64] * len(arr)))
        batches, nxt = loadgen.fetch_batches(srv.url, start)
        proc = srv.proc
    assert proc.poll() is not None  # stopped
    df = loadgen.to_frame(recs, t0)
    assert (df.status == "ok").all()
    assert (df.send_lag_ms >= -0.01).all()
    assert (df.http_overhead_ms > 0).all()
    assert nxt == start + len(batches) and batches.batch_size.sum() == len(arr) and batches.batch_size.max() <= 8
