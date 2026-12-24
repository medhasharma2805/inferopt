"""Input-drift monitoring: Population Stability Index (PSI) + two-sample Kolmogorov–Smirnov over a rolling window.

PSI = Σ (a_i − e_i) · ln(a_i / e_i) over bins fixed on the reference data (deciles). Common reading:
< 0.1 none, 0.1–0.25 moderate, > 0.25 major. KS adds a distribution-free test (statistic + p-value).
The window is a bounded deque, so memory stays constant however long the service runs.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping, Sequence

import numpy as np
from scipy.stats import ks_2samp

MODERATE_PSI = 0.1
MAJOR_PSI = 0.25
EPS = 1e-4
DECIMALS = 9  # values are rounded first: a CSV round-trip changes the last float digit (~1e-15)


def _clean(x: Sequence[float]) -> np.ndarray:
    return np.round(np.asarray(x, dtype=float), DECIMALS)


def _edges(reference: np.ndarray, bins: int) -> np.ndarray:
    uniq = np.unique(reference)
    if len(uniq) <= bins:
        # discrete feature: one bin per value, edges at midpoints so no value sits on an edge
        return np.concatenate([[-np.inf], (uniq[:-1] + uniq[1:]) / 2.0, [np.inf]])
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def psi(reference: Sequence[float], current: Sequence[float], bins: int = 10) -> float:
    ref = _clean(reference)
    cur = _clean(current)
    edges = _edges(ref, bins)
    e = np.histogram(ref, edges)[0] / len(ref)
    a = np.histogram(cur, edges)[0] / len(cur)
    e, a = np.clip(e, EPS, None), np.clip(a, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def level(value: float) -> str:
    if value > MAJOR_PSI:
        return "major"
    if value > MODERATE_PSI:
        return "moderate"
    return "none"


class DriftMonitor:
    def __init__(self, reference: Mapping[str, Sequence[float]], window: int = 500, bins: int = 10) -> None:
        self.features = list(reference)
        self.reference = {f: _clean(reference[f]) for f in self.features}
        self.bins = bins
        self.window: deque[dict[str, float]] = deque(maxlen=window)

    def update(self, rows: Iterable[Mapping[str, float]]) -> None:
        for r in rows:
            self.window.append({f: float(r[f]) for f in self.features})

    def report(self, min_rows: int = 50) -> dict:
        n = len(self.window)
        if n < min_rows:
            return {"rows": n, "status": "insufficient_data", "features": {}}
        out = {}
        for f in self.features:
            cur = _clean([r[f] for r in self.window])
            value = psi(self.reference[f], cur, self.bins)
            ks = ks_2samp(self.reference[f], cur)
            out[f] = {
                "psi": value,
                "level": level(value),
                "ks_stat": float(ks.statistic),
                "ks_pvalue": float(ks.pvalue),
            }
        worst = max(out.values(), key=lambda d: d["psi"])["level"]
        return {"rows": n, "status": worst, "features": out}
