"""Service model, M/G/1 maths and the discrete-event simulator (no torch)."""

import numpy as np
import pytest

from inferopt import config
from inferopt.physics.queueing import UNSTABLE_MS, effective_batch, predict
from inferopt.physics.service import ServiceTimeModel
from inferopt.serving.policies import FixedPolicy
from inferopt.simulation.simulator import (
    REJECTED,
    SimClock,
    poisson_arrivals,
    simulate,
    simulate_policy,
    simulate_trace,
)


def _synthetic(cv: float = 0.3, n: int = 4000) -> ServiceTimeModel:
    """Lognormal service times; mean grows sub-linearly with batch size like a real batcher."""
    rng = np.random.default_rng(1)
    sigma = np.sqrt(np.log(1 + cv**2))
    out = {}
    for b in (1, 2, 4, 8, 16):
        mean = 4.0 + 1.5 * b
        mu = np.log(mean) - sigma**2 / 2
        out[b] = rng.lognormal(mu, sigma, n)
    return ServiceTimeModel(out)


def test_constant_service_moments_and_samples():
    svc = ServiceTimeModel({1: [5.0] * 10, 4: [8.0] * 10})
    assert svc.mean_ms(1) == pytest.approx(5.0)
    assert svc.second_moment_ms2(1) == pytest.approx(25.0)
    assert svc.sample_ms(1, 0.37) == pytest.approx(5.0)
    assert svc.mean_ms(2.5) == pytest.approx(6.5)  # halfway between b=1 and b=4
    assert svc.capacity_rps(4) == pytest.approx(500.0)


def test_moments_match_sampling():
    svc = _synthetic()
    u = np.random.default_rng(0).random(400_000)
    x = svc.sample_ms(4, u)
    assert x.mean() == pytest.approx(svc.mean_ms(4), rel=0.005)
    assert (x**2).mean() == pytest.approx(svc.second_moment_ms2(4), rel=0.01)
    assert svc.quantile_ms(4, 0.95) == pytest.approx(np.percentile(x, 95), rel=0.01)


def test_effective_batch_bounds_and_unstable():
    svc = _synthetic()
    assert effective_batch(1.0, 16, 0.0, svc) == pytest.approx(1.0, abs=1e-3)
    assert effective_batch(10_000.0, 16, 5.0, svc) == pytest.approx(16.0)
    cap16 = svc.capacity_rps(16)
    p = predict(cap16 * 1.2, 16, 5.0, svc)
    assert not p.stable and p.p95_ms == UNSTABLE_MS
    ok = predict(cap16 * 0.3, 16, 5.0, svc)
    assert ok.stable and 0 < ok.rho < 1 and ok.p95_ms > ok.service_p95_ms


@pytest.mark.parametrize("rho", [0.3, 0.5, 0.6])
def test_simulator_matches_pollaczek_khinchine(rho):
    """B=1, no wait: an exact M/G/1 queue. The mean wait must match P-K within 7 %."""
    svc = _synthetic(cv=0.3)
    es, es2 = svc.mean_ms(1), svc.second_moment_ms2(1)
    lam = rho / es * 1000.0
    sim = simulate(lam, 1, 0.0, svc, n_requests=200_000, seed=7).summary()
    pk = (lam / 1000.0) * es2 / (2 * (1 - rho))
    assert sim["mean_wait_ms"] == pytest.approx(pk, rel=0.07)


def test_simulator_matches_pk_on_measured_profile():
    path = config.MEASURED_DIR / "service_profile_cpu.csv"
    if not path.exists():
        pytest.skip("no measured profile")
    svc = ServiceTimeModel.from_csv(path)
    es, es2 = svc.mean_ms(1), svc.second_moment_ms2(1)
    lam = 0.5 / es * 1000.0
    sim = simulate(lam, 1, 0.0, svc, n_requests=200_000, seed=11).summary()
    assert sim["mean_wait_ms"] == pytest.approx(lam / 1000.0 * es2 / (2 * 0.5), rel=0.07)


def test_batches_respect_max_and_wait():
    svc = _synthetic()
    res = simulate(50.0, 8, 20.0, svc, n_requests=3000, seed=3)
    assert max(res.batch_sizes) <= 8
    assert sum(res.batch_sizes) == 3000
    # low load: nobody waits longer than max_wait + one service time
    assert np.nanmax(res.wait_ms) <= 20.0 + svc.quantiles(8)[-1] + 1e-9


def test_simulation_is_reproducible():
    svc = _synthetic()
    a = simulate(300.0, 4, 2.0, svc, n_requests=2000, seed=5)
    b = simulate(300.0, 4, 2.0, svc, n_requests=2000, seed=5)
    np.testing.assert_array_equal(a.latency_ms, b.latency_ms)


def test_policy_replay_equals_trace_for_fixed_policy():
    svc = _synthetic()
    rng = np.random.default_rng(9)
    arr = poisson_arrivals(400.0, 5000, rng)
    u = rng.random(5000)
    t = simulate_trace(arr, 8, 5.0, svc, u)
    p = simulate_policy(arr, FixedPolicy(8, 5.0), svc, SimClock(), u=u)
    np.testing.assert_allclose(p.latency_ms, t.latency_ms)
    assert p.batch_sizes == t.batch_sizes


class _ShedAbove:
    def __init__(self, limit):
        self.limit, self.observed, self.clock_seen = limit, 0, []

    def admit(self, queue_len):
        return queue_len < self.limit

    def current(self):
        return 4, 0.0

    def observe(self, obs):
        self.observed += 1


def test_policy_admission_rejects_and_observes():
    svc = _synthetic()
    arr = poisson_arrivals(5000.0, 3000, np.random.default_rng(2))  # far beyond capacity
    pol = _ShedAbove(6)
    res = simulate_policy(arr, pol, svc)
    rejected = res.status == REJECTED
    assert rejected.mean() > 0.5
    assert np.isnan(res.latency_ms[rejected]).all()
    assert pol.observed == len(res.batch_sizes)


def test_service_scale_slows_execution():
    svc = ServiceTimeModel({1: [10.0] * 5})
    arr = np.array([0.0, 1000.0])
    res = simulate_policy(arr, FixedPolicy(1, 0.0), svc, service_scale=lambda t: 2.0)
    np.testing.assert_allclose(res.latency_ms, [20.0, 20.0])
