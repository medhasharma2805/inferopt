"""Analytical latency model: an M/G/1 queue whose "customers" are batches.

Requests arrive as a Poisson process with rate λ. The batcher sends a batch when it holds `max_batch` requests or
when the oldest request has waited `max_wait_ms`. Each batch of size k is served in time S(k), drawn from the
measured `ServiceTimeModel`.

1. Effective batch size, fixed point:  k = min(B, max(1 + λτ, λ·E[S(k)]))
   - λτ requests arrive while the first one waits τ;
   - λ·E[S(k)] requests pile up while the previous batch is served.
2. Utilisation:  ρ = (λ/k)·E[S(k)]   (batch arrival rate × mean batch service time)
3. Pollaczek–Khinchine mean wait of a batch:  W_q = (λ/k)·E[S(k)²] / (2(1 − ρ))
4. p95 latency ≈ fill wait + p95 service + p95 of the queueing wait. For the wait, P(wait > 0) = ρ, and conditional
   on waiting it is treated as exponential with mean W_q/ρ, so p95_wait = (W_q/ρ)·ln(ρ/0.05) when ρ > 0.05.
   Summing three p95s is conservative; the errors against the simulator are measured, not assumed.

ρ ≥ 1 means the queue grows without bound: reported as unstable with a 10 s sentinel latency.
Units: λ in requests/s, all times in ms.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from inferopt.physics.service import ServiceTimeModel

UNSTABLE_MS = 10_000.0


@dataclass(frozen=True)
class QueuePrediction:
    stable: bool
    k: float
    rho: float
    wq_ms: float
    wq_p95_ms: float
    fill_ms: float
    service_mean_ms: float
    service_p95_ms: float
    mean_ms: float
    p95_ms: float

    def as_dict(self) -> dict:
        return asdict(self)


def effective_batch(rate_rps: float, max_batch: int, max_wait_ms: float, svc: ServiceTimeModel) -> float:
    """Damped fixed-point iteration for k = min(B, max(1 + λτ, λ·E[S(k)]))."""
    if rate_rps <= 0:
        return 1.0
    lam = rate_rps / 1000.0  # requests per ms
    k = 1.0
    for _ in range(500):
        target = min(float(max_batch), max(1.0 + lam * max_wait_ms, lam * svc.mean_ms(k)))
        k_next = 0.5 * k + 0.5 * target
        if abs(k_next - k) < 1e-9:
            return k_next
        k = k_next
    return k


def predict(rate_rps: float, max_batch: int, max_wait_ms: float, svc: ServiceTimeModel) -> QueuePrediction:
    k = effective_batch(rate_rps, max_batch, max_wait_ms, svc)
    lam = rate_rps / 1000.0
    es = svc.mean_ms(k)
    es2 = svc.second_moment_ms2(k)
    sp95 = svc.quantile_ms(k, 0.95)
    rho = (lam / k) * es if lam > 0 else 0.0
    if rho >= 1.0:
        return QueuePrediction(False, k, rho, math.inf, math.inf, math.nan, es, sp95, UNSTABLE_MS, UNSTABLE_MS)
    wq = (lam / k) * es2 / (2.0 * (1.0 - rho)) if lam > 0 else 0.0
    wq_p95 = (wq / rho) * math.log(rho / 0.05) if rho > 0.05 else 0.0
    fill = min(max_wait_ms, (k - 1.0) / lam) if (lam > 0 and k > 1.0) else 0.0
    mean = fill / 2.0 + wq + es
    p95 = fill + sp95 + wq_p95
    return QueuePrediction(True, k, rho, wq, wq_p95, fill, es, sp95, mean, p95)


def mm1_mean_wait_ms(rate_rps: float, mean_service_ms: float) -> float:
    """M/M/1 mean queueing wait (exponential service, CV = 1), kept for comparison with M/G/1."""
    lam = rate_rps / 1000.0
    rho = lam * mean_service_ms
    return math.inf if rho >= 1 else rho * mean_service_ms / (1.0 - rho)
