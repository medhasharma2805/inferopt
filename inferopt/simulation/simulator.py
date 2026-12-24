"""Discrete-event simulation of one batching server, using MEASURED service times (results are SIMULATED).

Batching rule: when the server is free and requests are waiting, send a batch as soon as `max_batch` requests are
queued or the oldest has waited `max_wait_ms`, whichever is first. A batch takes up to `max_batch` requests in FIFO
order. Its service time is drawn from `ServiceTimeModel` by inverse CDF using a pre-drawn uniform per batch, so runs
are exactly reproducible for a given seed.

  simulate_trace   fast path for a fixed (max_batch, max_wait_ms), with no admission control
  simulate_policy  general replay: calls policy.admit / current / observe with an injectable SimClock, so the same
                   controller class runs here and in the server
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from inferopt import config
from inferopt.physics.service import ServiceTimeModel
from inferopt.serving.policies import BatchObservation, BatchPolicy

SERVED, REJECTED = 0, 1


class SimClock:
    """Virtual clock in ms; the simulator moves it, policies read it."""

    def __init__(self, t_ms: float = 0.0) -> None:
        self.t_ms = t_ms

    def now_ms(self) -> float:
        return self.t_ms

    def set(self, t_ms: float) -> None:
        self.t_ms = t_ms


def poisson_arrivals(rate_rps: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """Arrival times (ms) of a Poisson process: cumulative exponential gaps with mean 1000/λ ms."""
    return np.cumsum(rng.exponential(1000.0 / rate_rps, n))


@dataclass
class SimResult:
    arrivals_ms: np.ndarray
    latency_ms: np.ndarray  # NaN for rejected requests
    wait_ms: np.ndarray  # arrival -> batch dispatch; NaN for rejected
    status: np.ndarray  # SERVED / REJECTED
    batch_sizes: list[int] = field(default_factory=list)
    batch_start_ms: list[float] = field(default_factory=list)
    busy_ms: float = 0.0
    end_ms: float = 0.0

    def summary(self, drop_frac: float = 0.1) -> dict[str, float]:
        """Metrics after dropping the first `drop_frac` of requests (warm-up). Percentiles cover served requests."""
        n = len(self.arrivals_ms)
        start = int(n * drop_frac)
        st = self.status[start:]
        lat = self.latency_ms[start:][st == SERVED]
        wait = self.wait_ms[start:][st == SERVED]
        t0 = self.arrivals_ms[start] if n else 0.0
        span_s = max(self.end_ms - t0, 1e-9) / 1000.0
        bs = np.asarray(self.batch_sizes, dtype=float)
        bstart = np.asarray(self.batch_start_ms, dtype=float)
        bs_window = bs[bstart >= t0] if len(bs) else bs
        has = len(lat) > 0
        return {
            "n": float(len(st)),
            "served": float(len(lat)),
            "rejected_frac": float(np.mean(st == REJECTED)) if len(st) else 0.0,
            "p50_ms": float(np.percentile(lat, 50)) if has else float("nan"),
            "p95_ms": float(np.percentile(lat, 95)) if has else float("nan"),
            "p99_ms": float(np.percentile(lat, 99)) if has else float("nan"),
            "mean_ms": float(lat.mean()) if has else float("nan"),
            "mean_wait_ms": float(wait.mean()) if has else float("nan"),
            "mean_batch": float(bs_window.mean()) if len(bs_window) else float("nan"),
            "throughput_rps": float(len(lat) / span_s),
            "utilization": float(min(self.busy_ms / max(self.end_ms - self.arrivals_ms[0], 1e-9), 1.0)) if n else 0.0,
        }


def simulate_trace(
    arrivals_ms: np.ndarray,
    max_batch: int,
    max_wait_ms: float,
    svc: ServiceTimeModel,
    u: np.ndarray,
) -> SimResult:
    arr = np.asarray(arrivals_ms, dtype=float)
    n = len(arr)
    lat = np.empty(n)
    wait = np.empty(n)
    res = SimResult(arr, lat, wait, np.zeros(n, dtype=np.int8))
    t_free, i, ui, busy = 0.0, 0, 0, 0.0
    while i < n:
        full_t = arr[i + max_batch - 1] if i + max_batch - 1 < n else np.inf
        dispatch = max(t_free, min(full_t, arr[i] + max_wait_ms))
        j = min(i + max_batch, int(np.searchsorted(arr, dispatch, side="right")))
        k = j - i
        s = float(svc.sample_ms(k, u[ui]))
        ui += 1
        finish = dispatch + s
        wait[i:j] = dispatch - arr[i:j]
        lat[i:j] = finish - arr[i:j]
        res.batch_sizes.append(k)
        res.batch_start_ms.append(dispatch)
        busy += s
        t_free = finish
        i = j
    res.busy_ms = busy
    res.end_ms = t_free
    return res


def simulate(
    rate_rps: float,
    max_batch: int,
    max_wait_ms: float,
    svc: ServiceTimeModel,
    n_requests: int = 20_000,
    seed: int = config.SEED,
) -> SimResult:
    """Poisson arrivals at `rate_rps` through a fixed batching rule."""
    rng = np.random.default_rng(seed)
    arrivals = poisson_arrivals(rate_rps, n_requests, rng)
    return simulate_trace(arrivals, max_batch, max_wait_ms, svc, rng.random(n_requests))


def simulate_policy(
    arrivals_ms: np.ndarray,
    policy: BatchPolicy,
    svc: ServiceTimeModel,
    clock: SimClock | None = None,
    seed: int = config.SEED,
    max_queue: int = config.MAX_QUEUE,
    service_scale: Callable[[float], float] | None = None,
    u: np.ndarray | None = None,
) -> SimResult:
    """Replay an exact arrival trace against any policy object.

    `service_scale(t_ms)` multiplies service times, e.g. to model a host slowdown mid-run.
    """
    arr = np.asarray(arrivals_ms, dtype=float)
    n = len(arr)
    u = np.random.default_rng(seed).random(n) if u is None else u
    clock = clock or SimClock()
    lat = np.full(n, np.nan)
    wait = np.full(n, np.nan)
    status = np.zeros(n, dtype=np.int8)
    res = SimResult(arr, lat, wait, status)
    queue: deque[int] = deque()
    t_free, i, ui, busy = 0.0, 0, 0, 0.0

    def arrive(idx: int) -> None:
        clock.set(arr[idx])
        if len(queue) < max_queue and policy.admit(len(queue)):
            queue.append(idx)
        else:
            status[idx] = REJECTED

    while i < n or queue:
        if not queue:
            arrive(i)
            i += 1
            continue
        max_batch, max_wait = policy.current()
        deadline = arr[queue[0]] + max_wait
        horizon = max(t_free, deadline)
        while len(queue) < max_batch and i < n and arr[i] <= horizon:
            arrive(i)
            i += 1
        full_t = arr[queue[max_batch - 1]] if len(queue) >= max_batch else np.inf
        dispatch = max(t_free, min(full_t, deadline))
        while i < n and arr[i] <= dispatch:  # arrivals while the server was still busy
            arrive(i)
            i += 1
        k = min(max_batch, len(queue))
        members = [queue.popleft() for _ in range(k)]
        clock.set(dispatch)
        s = float(svc.sample_ms(k, u[ui])) * (service_scale(dispatch) if service_scale else 1.0)
        ui += 1
        finish = dispatch + s
        for m in members:
            wait[m] = dispatch - arr[m]
            lat[m] = finish - arr[m]
        res.batch_sizes.append(k)
        res.batch_start_ms.append(dispatch)
        busy += s
        while i < n and arr[i] <= finish:  # requests that arrive during execution
            arrive(i)
            i += 1
        clock.set(finish)
        policy.observe(BatchObservation(batch_size=k, exec_ms=s, queue_len_after=len(queue), t_ms=finish))
        t_free = finish
    res.busy_ms = busy
    res.end_ms = max(t_free, float(arr[-1]) if n else 0.0)
    return res
