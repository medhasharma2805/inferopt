"""Empirical service-time model S(b) built from the MEASURED profile.

Each measured batch size is stored as 201 quantiles (p = 0, 0.005, ..., 1). Between quantiles the quantile function is
linear, so the model *is* a distribution: sampling (inverse CDF), mean and second moment all describe the same
distribution, and the analytical queue and the simulator agree by construction.

Batch sizes between measured ones use linear interpolation of the quantile vectors (a "quantile average"). Units: ms.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

N_QUANTILES = 201
PROBS = np.linspace(0.0, 1.0, N_QUANTILES)


class ServiceTimeModel:
    def __init__(self, samples_ms: Mapping[int, Sequence[float]]) -> None:
        if not samples_ms:
            raise ValueError("no samples")
        self.batch_sizes = np.array(sorted(samples_ms), dtype=int)
        self._q = np.vstack([np.quantile(np.asarray(samples_ms[b], dtype=float), PROBS) for b in self.batch_sizes])
        self.max_batch = int(self.batch_sizes[-1])
        # cache quantile vectors for every integer batch size up to the largest measured one
        self._cache = {k: self._interp_quantiles(float(k)) for k in range(1, self.max_batch + 1)}

    # ------------------------------------------------------------------ construction

    @classmethod
    def from_csv(cls, path: str | Path, device: str | None = None) -> ServiceTimeModel:
        df = pd.read_csv(path)
        if device is not None:
            df = df[df["device"] == device]
        return cls({int(b): g["exec_ms"].to_numpy() for b, g in df.groupby("batch_size")})

    # ------------------------------------------------------------------ core

    def _interp_quantiles(self, k: float) -> np.ndarray:
        bs = self.batch_sizes
        if k <= bs[0]:
            return self._q[0]
        if k >= bs[-1]:
            return self._q[-1]
        hi = int(np.searchsorted(bs, k))
        lo = hi - 1
        w = (k - bs[lo]) / (bs[hi] - bs[lo])
        return (1.0 - w) * self._q[lo] + w * self._q[hi]

    def quantiles(self, k: float) -> np.ndarray:
        if float(k).is_integer() and int(k) in self._cache:
            return self._cache[int(k)]
        return self._interp_quantiles(float(k))

    def mean_ms(self, k: float) -> float:
        """E[S(k)]: exact mean of the piecewise-linear quantile function."""
        q = self.quantiles(k)
        return float(np.sum((q[1:] + q[:-1]) / 2.0) / (N_QUANTILES - 1))

    def second_moment_ms2(self, k: float) -> float:
        """E[S(k)^2]: exact for a quantile function that is linear between knots (∫ (a + (b-a)t)^2 dt)."""
        q = self.quantiles(k)
        a, b = q[:-1], q[1:]
        return float(np.sum(a * a + a * b + b * b) / 3.0 / (N_QUANTILES - 1))

    def cv(self, k: float) -> float:
        m = self.mean_ms(k)
        return float(np.sqrt(max(self.second_moment_ms2(k) - m * m, 0.0)) / m)

    def quantile_ms(self, k: float, p: float) -> float:
        return float(np.interp(p, PROBS, self.quantiles(k)))

    def sample_ms(self, k: float, u: float | np.ndarray) -> float | np.ndarray:
        """Inverse-CDF sample(s) for uniform(s) u in [0, 1]."""
        out = np.interp(u, PROBS, self.quantiles(k))
        return float(out) if np.ndim(out) == 0 else out

    def capacity_rps(self, b: float) -> float:
        """Back-to-back capacity at batch size b: b / E[S(b)] (requests per second)."""
        return b / self.mean_ms(b) * 1000.0

    def best_capacity(self) -> tuple[int, float]:
        """(batch size, capacity) with the highest capacity among measured batch sizes."""
        caps = [(int(b), self.capacity_rps(b)) for b in self.batch_sizes]
        return max(caps, key=lambda t: t[1])
