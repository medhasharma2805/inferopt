"""Batcher, controller and API tests. Fake backend only: deterministic and torch-free."""

import asyncio
import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from inferopt import config
from inferopt.backends.fake import FakeBackend
from inferopt.physics.service import ServiceTimeModel
from inferopt.serving.app import create_app
from inferopt.serving.batcher import BatchFailed, DynamicBatcher, Overloaded, ShuttingDown
from inferopt.serving.policies import (
    AdaptiveBatchController,
    BatchObservation,
    ControllerConfig,
    FixedPolicy,
    NaiveUtilizationPolicy,
)
from inferopt.simulation.simulator import REJECTED, SimClock, poisson_arrivals, simulate_policy

PROFILE = config.MEASURED_DIR / "service_profile_cpu.csv"


def _svc() -> ServiceTimeModel:
    """Deterministic profile with a clear knee at b=8: capacity b / (4 + 1.5b) ms rises, then E[S] jumps at 16."""
    means = {1: 5.5, 2: 7.0, 4: 10.0, 8: 16.0, 16: 64.0}
    return ServiceTimeModel({b: [m * f for f in (0.9, 1.0, 1.1)] for b, m in means.items()})


def run(coro):
    return asyncio.run(coro)


# ------------------------------------------------------------------ batcher


def test_batch_fills_without_waiting_for_timeout():
    async def go():
        be = FakeBackend(base_ms=1.0, per_item_ms=0.0)
        b = DynamicBatcher(be, FixedPolicy(4, 2000.0))
        await b.start()
        t0 = time.perf_counter()
        res = await asyncio.gather(*(b.submit(64) for _ in range(4)))
        took = time.perf_counter() - t0
        await b.stop()
        return be.calls, res, took

    calls, res, took = run(go())
    assert calls == [4] and all(r.batch_size == 4 for r in res)
    assert took < 1.0  # dispatched when full, not after the 2 s max wait


def test_partial_batch_dispatches_at_max_wait():
    async def go():
        be = FakeBackend(base_ms=0.0, per_item_ms=0.0)
        b = DynamicBatcher(be, FixedPolicy(8, 30.0))
        await b.start()
        r = await b.submit(64)
        await b.stop()
        return r

    r = run(go())
    assert r.batch_size == 1
    assert 28.0 <= r.queue_wait_ms < 30.0 + 60.0  # loose upper bound: Windows timer granularity


def test_queue_bound_rejects_overflow():
    async def go():
        b = DynamicBatcher(FakeBackend(base_ms=50.0, per_item_ms=0.0), FixedPolicy(1, 0.0), max_queue=2)
        await b.start()
        out = await asyncio.gather(*(b.submit(8) for _ in range(10)), return_exceptions=True)
        await b.stop()
        return out, b.counts

    out, counts = run(go())
    rejected = [o for o in out if isinstance(o, Overloaded)]
    assert rejected and counts["rejected"] == len(rejected)
    assert counts["ok"] + counts["rejected"] == 10


class _ConcurrencyProbe(FakeBackend):
    def __init__(self):
        super().__init__(base_ms=2.0, per_item_ms=0.1)
        self.active = 0
        self.max_active = 0
        self.lock = threading.Lock()

    def infer(self, seq_lens):
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            return super().infer(seq_lens)
        finally:
            with self.lock:
                self.active -= 1


def test_concurrent_requests_all_served_on_one_worker_thread():
    async def go():
        be = _ConcurrencyProbe()
        b = DynamicBatcher(be, FixedPolicy(8, 2.0))
        await b.start()
        res = await asyncio.gather(*(b.submit(16) for _ in range(60)))
        await b.stop()
        return be, res

    be, res = run(go())
    assert len(res) == 60 and sum(be.calls) == 60
    assert max(be.calls) <= 8 and be.max_active == 1


def test_cancelled_request_is_skipped():
    async def go():
        # 200 ms batch: Windows' default ~15.6 ms timer granularity can stretch the sleeps below past a short batch,
        # which would let the "doomed" request start before it is cancelled (a test race, not a batcher bug)
        be = FakeBackend(base_ms=200.0, per_item_ms=0.0)
        b = DynamicBatcher(be, FixedPolicy(1, 0.0))
        await b.start()
        first = asyncio.create_task(b.submit(8))  # occupies the executor
        await asyncio.sleep(0.005)
        doomed = asyncio.create_task(b.submit(8))
        await asyncio.sleep(0.001)
        doomed.cancel()  # client disconnects while queued
        survivor = await b.submit(8)
        await first
        await b.stop()
        return be.calls, survivor, b.counts, doomed

    calls, survivor, counts, doomed = run(go())
    assert doomed.cancelled() and counts["cancelled"] == 1
    assert calls == [1, 1] and survivor.batch_size == 1  # the cancelled request never reached the backend


def test_backend_failure_fails_only_that_batch():
    async def go():
        be = FakeBackend(base_ms=1.0, per_item_ms=0.0, fail_on_call=0)
        b = DynamicBatcher(be, FixedPolicy(4, 5.0))
        await b.start()
        first = await asyncio.gather(*(b.submit(8) for _ in range(3)), return_exceptions=True)
        second = await b.submit(8)
        await b.stop()
        return first, second, b.counts

    first, second, counts = run(go())
    assert all(isinstance(e, BatchFailed) for e in first)
    assert second.batch_size == 1 and counts["error"] == 3 and counts["ok"] == 1


def test_graceful_shutdown_finishes_inflight_and_fails_queued():
    async def go():
        b = DynamicBatcher(FakeBackend(base_ms=40.0, per_item_ms=0.0), FixedPolicy(1, 0.0))
        await b.start()
        tasks = [asyncio.create_task(b.submit(8)) for _ in range(4)]
        await asyncio.sleep(0.01)
        await b.stop()
        out = await asyncio.gather(*tasks, return_exceptions=True)
        try:
            await b.submit(8)
            after = None
        except ShuttingDown as exc:
            after = exc
        return out, after

    out, after = run(go())
    assert not isinstance(out[0], Exception)  # the batch in flight completed
    assert any(isinstance(o, ShuttingDown) for o in out[1:])
    assert isinstance(after, ShuttingDown)


def test_history_is_bounded():
    async def go():
        b = DynamicBatcher(FakeBackend(base_ms=0.0, per_item_ms=0.0), FixedPolicy(1, 0.0), history=5)
        await b.start()
        for _ in range(12):
            await b.submit(8)
        await b.stop()
        return b.history

    assert len(run(go())) == 5


# ------------------------------------------------------------------ controller


def test_knee_comes_from_profile_and_memory_budget():
    svc = _svc()
    assert AdaptiveBatchController(svc).knee == 8  # 8/16 ms beats 16/64 ms
    budget = ControllerConfig(memory_budget_mb=10.0)
    assert AdaptiveBatchController(svc, budget, activation_mb={1: 1, 2: 2, 4: 4, 8: 20, 16: 40}).knee == 4
    with pytest.raises(ValueError):
        AdaptiveBatchController(svc, budget, activation_mb={b: 99.0 for b in (1, 2, 4, 8, 16)})


def test_admission_follows_predicted_latency():
    c = AdaptiveBatchController(_svc(), ControllerConfig(sla_ms=50.0))
    # E[S(8)] = 16 ms: d=0..7 -> (1+1)*16 = 32 ms; d=8..15 -> 48 ms; d=16 -> 64 ms > 50
    assert c.predicted_latency_ms(0) == pytest.approx(32.0)
    assert c.admit(15) and not c.admit(16)
    assert c.max_admissible_queue() == 15


def test_slowdown_adapts_and_trace_is_bounded():
    c = AdaptiveBatchController(_svc(), ControllerConfig(ewma_alpha=0.2, trace_len=10))
    for i in range(40):
        c.observe(BatchObservation(8, 32.0, 0, float(i)))  # twice the profile
    assert c.slowdown == pytest.approx(2.0, rel=0.01)
    for i in range(40):
        c.observe(BatchObservation(8, 16.0, 0, float(40 + i)))
    assert c.slowdown == pytest.approx(1.0, rel=0.01)
    assert len(c.trace) == 10
    for i in range(200):
        c.observe(BatchObservation(8, 16_000.0, 0, float(i)))
    assert c.slowdown == 20.0  # clamped


def _slow_then_fast(admit_when_empty: bool):
    svc = _svc()
    clock = SimClock()
    cfg = ControllerConfig(sla_ms=50.0, ewma_alpha=0.2, admit_when_empty=admit_when_empty)
    c = AdaptiveBatchController(svc, cfg, clock=clock)
    arr = poisson_arrivals(100.0, 2000, np.random.default_rng(0))  # ~20 s
    res = simulate_policy(arr, c, svc, clock=clock, service_scale=lambda t: 10.0 if t < 5000 else 1.0)
    late = arr > 10_000
    return c, res, late


def test_slow_host_recovers_with_empty_queue_clause():
    c, res, late = _slow_then_fast(True)
    assert (res.status[late] != REJECTED).mean() > 0.9  # serving normally after the host recovers
    assert c.slowdown < 1.5


def test_slow_host_locks_out_without_empty_queue_clause():
    """Regression evidence: without the clause, rejected work produces no observations and nothing ever recovers."""
    c, res, late = _slow_then_fast(False)
    assert (res.status[late] == REJECTED).all()
    assert c.slowdown > 2.0  # frozen far above 1 although the host recovered at t = 5 s


def test_120_percent_load_sheds_15_to_25_percent_within_sla():
    if not PROFILE.exists():
        pytest.skip("no measured profile")
    svc = ServiceTimeModel.from_csv(PROFILE)
    _, cap = svc.best_capacity()
    clock = SimClock()
    c = AdaptiveBatchController(svc, ControllerConfig(sla_ms=100.0), clock=clock)
    arr = poisson_arrivals(1.2 * cap, 15_000, np.random.default_rng(42))
    res = simulate_policy(arr, c, svc, clock=clock)
    shed = (res.status == REJECTED).mean()
    p95 = np.percentile(res.latency_ms[res.status != REJECTED], 95)
    assert 0.15 <= shed <= 0.25
    assert p95 <= 100.0


def test_naive_policy_never_sheds():
    svc = _svc()
    clock = SimClock()
    pol = NaiveUtilizationPolicy(svc, clock)
    arr = poisson_arrivals(1500.0, 5000, np.random.default_rng(1))  # far beyond capacity
    res = simulate_policy(arr, pol, svc, clock=clock, max_queue=10**9)  # isolate the policy from the queue bound
    assert (res.status == REJECTED).sum() == 0  # no admission control: overload becomes queueing delay
    assert np.percentile(res.latency_ms, 95) > 1000.0


# ------------------------------------------------------------------ API


class _RejectAll(FixedPolicy):
    def admit(self, queue_len):
        return False


def _client(**kw):
    kw.setdefault("backend", FakeBackend(base_ms=1.0, per_item_ms=0.1))
    kw.setdefault("policy", FixedPolicy(4, 2.0))
    return TestClient(create_app(**kw))


def test_api_end_to_end():
    with _client() as c:
        assert c.get("/health").json()["status"] == "ok"
        r = c.post("/infer", json={"seq_len": 32})
        assert r.status_code == 200 and r.json()["batch_size"] >= 1 and r.json()["total_ms"] >= r.json()["exec_ms"]
        assert c.post("/infer", json={}).status_code == 200  # default seq_len
        for bad in ({"seq_len": 0}, {"seq_len": 513}, {"seq_len": "x"}):
            assert c.post("/infer", json=bad).status_code == 422
        stats = c.get("/stats").json()
        assert stats["ok"] == 2 and stats["policy"]["policy"] == "fixed"
        m = c.get("/metrics").text
        assert "inferopt_request_latency_ms_bucket" in m and 'inferopt_requests_total{outcome="ok"} 2.0' in m
        assert "inferopt_queue_depth" in m and "inferopt_process_rss_bytes" in m


def test_api_overload_and_backend_error_codes():
    with _client(policy=_RejectAll(4, 2.0)) as c:
        assert c.post("/infer", json={"seq_len": 8}).status_code == 503
        assert 'outcome="rejected"' in c.get("/metrics").text
    with _client(backend=FakeBackend(base_ms=1.0, per_item_ms=0.0, fail_on_call=0)) as c:
        assert c.post("/infer", json={"seq_len": 8}).status_code == 500
        assert c.post("/infer", json={"seq_len": 8}).status_code == 200  # recovers on the next batch


def test_api_predict_matches_training_pipeline():
    if not (config.ARTIFACTS_DIR / "sla_model.joblib").exists():
        pytest.skip("predictor not trained")
    import joblib
    import pandas as pd

    from inferopt.ml.features import AITable, pre_run_features

    body = {"arrival_rps": 400.0, "max_batch": 16, "max_wait_ms": 5.0, "sla_ms": 100.0}
    with _client() as c:
        r = c.post("/predict", json=body)
        assert r.status_code == 200
        out = r.json()
        assert 0.0 <= out["breach_probability"] <= 1.0 and out["advisory"] is True
        assert "SIMULATED" in out["provenance"]
        assert c.post("/predict", json={**body, "max_batch": 65}).status_code == 422
        assert c.post("/predict", json={**body, "arrival_rps": -1}).status_code == 422
    svc = ServiceTimeModel.from_csv(PROFILE)
    ai = AITable(config.MEASURED_DIR / "roofline_cpu.json")
    bundle = joblib.load(config.ARTIFACTS_DIR / "sla_model.joblib")
    row = pd.DataFrame([pre_run_features(400.0, 16, 5.0, 100.0, svc, ai)])
    assert out["breach_probability"] == pytest.approx(float(bundle["model"].proba(row)[0]))


def test_api_recommend_cost_drift_report():
    with _client() as c:
        if (config.ARTIFACTS_DIR / "capacity_tables.json").exists():
            r = c.post("/recommend", json={"sla_ms": 100, "arrival_rps": 200})
            assert r.status_code == 200 and r.json()["fits_one_replica"] is True
            big = c.post("/recommend", json={"sla_ms": 100, "arrival_rps": 20_000}).json()
            assert big["fits_one_replica"] is False and big["replicas_needed_at_best_policy"] > 1
            assert c.post("/recommend", json={"sla_ms": 75, "arrival_rps": 200}).status_code == 422
        assert c.post("/cost", json={}).status_code == 422  # Phase 6: implemented; demand and SLA are required
        assert c.get("/drift").json()["status"] == "insufficient_data"
        rep = c.get("/report").json()
        assert rep["generator"] == "template" and "Requests:" in rep["text"]
