"""Seeded arrival traces (ms timestamps). Identical seeds give identical traces, so every policy sees the same load."""

from __future__ import annotations

import numpy as np


def poisson(rate_rps: float, duration_s: float, rng: np.random.Generator) -> np.ndarray:
    n = rng.poisson(rate_rps * duration_s)
    return np.sort(rng.uniform(0.0, duration_s * 1000.0, n))


def piecewise(segments: list[tuple[float, float]], rng: np.random.Generator) -> np.ndarray:
    """Concatenated Poisson segments: [(rate_rps, duration_s), ...]."""
    out, t0 = [], 0.0
    for rate, dur in segments:
        out.append(t0 + poisson(rate, dur, rng))
        t0 += dur * 1000.0
    return np.concatenate(out) if out else np.empty(0)


def mmpp2(
    mean_rps: float,
    duration_s: float,
    rng: np.random.Generator,
    burst_factor: float = 4.0,
    burst_share: float = 0.2,
    mean_burst_s: float = 0.5,
) -> np.ndarray:
    """Two-state Markov-modulated Poisson process: a quiet rate and bursts at `burst_factor` × quiet.

    The quiet rate is chosen so the long-run mean equals `mean_rps`; state durations are exponential.
    """
    quiet = mean_rps / ((1 - burst_share) + burst_share * burst_factor)
    mean_quiet_s = mean_burst_s * (1 - burst_share) / burst_share
    segs, t, burst = [], 0.0, False
    while t < duration_s:
        d = min(rng.exponential(mean_burst_s if burst else mean_quiet_s), duration_s - t)
        segs.append((quiet * burst_factor if burst else quiet, d))
        t += d
        burst = not burst
    return piecewise(segs, rng)
