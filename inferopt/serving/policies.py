"""Batching policies shared by the simulator and the server: the *same* classes run in both.

The batcher calls:
  admit(queue_len)  when a request arrives; False means reject it now (load shedding)
  current()         before forming each batch; returns (max_batch, max_wait_ms)
  observe(obs)      after each batch finishes; adaptive policies learn here

Time comes from an injected clock (`SimClock` in simulation, `RealClock` in the server), so no policy reads the
wall clock directly.
"""

from __future__ import annotations

import json
import math
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from inferopt.physics.service import ServiceTimeModel


@dataclass(frozen=True)
class BatchObservation:
    batch_size: int
    exec_ms: float
    queue_len_after: int
    t_ms: float  # clock time when the batch finished


class Clock(Protocol):
    def now_ms(self) -> float: ...


class RealClock:
    def now_ms(self) -> float:
        return time.perf_counter() * 1000.0


class BatchPolicy(Protocol):
    def admit(self, queue_len: int) -> bool: ...

    def current(self) -> tuple[int, float]: ...

    def observe(self, obs: BatchObservation) -> None: ...


class FixedPolicy:
    """Static (max_batch, max_wait_ms); admits everything (the batcher's queue bound still applies)."""

    name = "fixed"

    def __init__(self, max_batch: int, max_wait_ms: float) -> None:
        if max_batch < 1 or max_wait_ms < 0:
            raise ValueError("max_batch >= 1 and max_wait_ms >= 0 required")
        self.max_batch = max_batch
        self.max_wait_ms = max_wait_ms

    def admit(self, queue_len: int) -> bool:
        return True

    def current(self) -> tuple[int, float]:
        return self.max_batch, self.max_wait_ms

    def observe(self, obs: BatchObservation) -> None:
        return None

    def state(self) -> dict:
        return {"policy": "fixed", "max_batch": self.max_batch, "max_wait_ms": self.max_wait_ms}

    def __repr__(self) -> str:
        return f"FixedPolicy(b={self.max_batch}, wait={self.max_wait_ms}ms)"


# ---------------------------------------------------------------------------------------------- adaptive controller


@dataclass(frozen=True)
class ControllerConfig:
    sla_ms: float = 100.0
    ewma_alpha: float = 0.05  # weight of each new exec-time observation in the slowdown estimate
    slowdown_bounds: tuple[float, float] = (0.5, 20.0)
    memory_budget_mb: float = 512.0  # activation-memory budget that limits the batch-size choice
    admit_when_empty: bool = True  # required; False exists only to demonstrate the lockout in tests
    trace_len: int = 1000  # bounded slowdown history
    # "knee": charge every batch ahead AND the request's own batch as a full knee batch (the Phase 4 spec formula).
    # "exact": charge the own batch as E[S(min(knee, its position + 1))]. Phase 5 candidate fix for the over-rejection
    # seen on a slowed host; off by default and judged only on unseen traces (experiments/controller_eval.py).
    own_batch: str = "knee"


def load_activation_mb(roofline_json: str | Path) -> dict[int, float]:
    """ESTIMATED activation memory per measured batch size, from the Phase 1 roofline artifact."""
    rows = json.loads(Path(roofline_json).read_text())["per_batch"]
    return {int(r["batch_size"]): float(r["activation_mb_est"]) for r in rows}


class AdaptiveBatchController:
    """Runs at the capacity knee with zero added wait; sheds load that would miss the SLA.

    knee        argmax_b b / E[S(b)] over measured batch sizes that fit the memory budget (from the profile)
    current()   (knee, 0 ms): never wait on purpose; under load the batch fills on its own (self-regulation)
    predicted_latency_ms(d) = slowdown × (⌈(d+1)/knee⌉ + 1) × E[S(knee)]
                The new request waits for the d requests ahead of it (⌈(d+1)/knee⌉ batches incl. its own) plus the
                batch currently executing (+1).
    admit(d)    d == 0 or predicted ≤ SLA. The empty-queue clause matters: if the host is much slower than its
                profile, every prediction exceeds the SLA, everything is rejected, no batch runs, no observation
                arrives and the slowdown estimate can never recover (permanent lockout).
    observe()   slowdown ← EWMA of observed / profiled exec time, clamped to `slowdown_bounds`
    """

    name = "adaptive"

    def __init__(
        self,
        svc: ServiceTimeModel,
        cfg: ControllerConfig | None = None,
        activation_mb: Mapping[int, float] | None = None,
        clock: Clock | None = None,
    ) -> None:
        self.svc = svc
        self.cfg = cfg or ControllerConfig()
        self.clock = clock or RealClock()
        sizes = [int(b) for b in svc.batch_sizes]
        if activation_mb is not None:
            sizes = [b for b in sizes if activation_mb.get(b, math.inf) <= self.cfg.memory_budget_mb]
        if not sizes:
            raise ValueError("no measured batch size fits the memory budget")
        self.knee = max(sizes, key=svc.capacity_rps)
        self.knee_mean_ms = svc.mean_ms(self.knee)
        self.slowdown = 1.0
        self.trace: deque[tuple[float, float]] = deque(maxlen=self.cfg.trace_len)
        self.admitted = 0
        self.rejected = 0

    def current(self) -> tuple[int, float]:
        return self.knee, 0.0

    def predicted_latency_ms(self, queue_len: int) -> float:
        if self.cfg.own_batch == "exact":
            full_ahead, pos = divmod(queue_len, self.knee)
            own = self.svc.mean_ms(min(self.knee, pos + 1))
            return self.slowdown * ((full_ahead + 1) * self.knee_mean_ms + own)  # in-flight + full batches + own
        return self.slowdown * (math.ceil((queue_len + 1) / self.knee) + 1) * self.knee_mean_ms

    def admit(self, queue_len: int) -> bool:
        ok = (self.cfg.admit_when_empty and queue_len == 0) or self.predicted_latency_ms(queue_len) <= self.cfg.sla_ms
        if ok:
            self.admitted += 1
        else:
            self.rejected += 1
        return ok

    def observe(self, obs: BatchObservation) -> None:
        ratio = obs.exec_ms / self.svc.mean_ms(obs.batch_size)
        a = self.cfg.ewma_alpha
        lo, hi = self.cfg.slowdown_bounds
        self.slowdown = min(hi, max(lo, (1.0 - a) * self.slowdown + a * ratio))
        self.trace.append((obs.t_ms, self.slowdown))

    def max_admissible_queue(self) -> int:
        """Largest queue length still admitted at the current slowdown (−1 if only the empty-queue clause admits)."""
        d = -1
        while self.predicted_latency_ms(d + 1) <= self.cfg.sla_ms and d < 100_000:
            d += 1
        return d

    def state(self) -> dict:
        return {
            "policy": "adaptive",
            "own_batch": self.cfg.own_batch,
            "sla_ms": self.cfg.sla_ms,
            "knee": self.knee,
            "knee_mean_ms": self.knee_mean_ms,
            "slowdown": self.slowdown,
            "max_admissible_queue": self.max_admissible_queue(),
            "admitted": self.admitted,
            "rejected": self.rejected,
            "config": asdict(self.cfg),
        }

    def __repr__(self) -> str:
        return f"AdaptiveBatchController(knee={self.knee}, sla={self.cfg.sla_ms}ms, slowdown={self.slowdown:.2f})"


# ---------------------------------------------------------------------------------------------- naive alternative


class NaiveUtilizationPolicy:
    """The rejected design, kept for the evidence: pick the smallest batch whose predicted ρ ≤ target.

    λ is estimated from arrivals over a sliding window; the batch only shrinks when the smaller size's ρ is below
    target − hysteresis. No admission control and no added wait (max_wait = 0).
    """

    name = "naive"

    def __init__(
        self,
        svc: ServiceTimeModel,
        clock: Clock | None = None,
        target_rho: float = 0.75,
        hysteresis: float = 0.15,
        window_ms: float = 1000.0,
    ) -> None:
        self.svc = svc
        self.clock = clock or RealClock()
        self.sizes = [int(b) for b in svc.batch_sizes]
        self.target = target_rho
        self.hysteresis = hysteresis
        self.window_ms = window_ms
        self.arrivals: deque[float] = deque()
        self.batch = self.sizes[0]
        self.switches = 0

    def _rho(self, b: int, rate_rps: float) -> float:
        return rate_rps / 1000.0 * self.svc.mean_ms(b) / b

    def rate_rps(self) -> float:
        return len(self.arrivals) / self.window_ms * 1000.0

    def admit(self, queue_len: int) -> bool:
        t = self.clock.now_ms()
        self.arrivals.append(t)
        while self.arrivals and self.arrivals[0] < t - self.window_ms:
            self.arrivals.popleft()
        return True

    def current(self) -> tuple[int, float]:
        lam = self.rate_rps()
        fits = [b for b in self.sizes if self._rho(b, lam) <= self.target]
        wanted = fits[0] if fits else max(self.sizes, key=self.svc.capacity_rps)
        if wanted > self.batch or (wanted < self.batch and self._rho(wanted, lam) <= self.target - self.hysteresis):
            self.batch = wanted
            self.switches += 1
        return self.batch, 0.0

    def observe(self, obs: BatchObservation) -> None:
        return None

    def state(self) -> dict:
        return {"policy": "naive", "batch": self.batch, "rate_rps": self.rate_rps(), "switches": self.switches}
