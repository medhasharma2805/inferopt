"""Per-replica capacity tables (SIMULATED on MEASURED service times).

Usage:  python -m inferopt.cost.capacity [--device cpu]

capacity(B, τ, SLA) = the largest arrival rate λ (bisection) with simulated p95 ≤ SLA AND ρ = λ / μ_B ≤ 0.85,
where μ_B = max over b ≤ B of b / E[S(b)] is the policy's best measured throughput. The cap matters: a finite
simulation past ρ = 1 can still "pass" because the queue has not grown long enough yet, and it keeps headroom.

The first version capped the simulated *busy fraction* at 0.85 instead. Rejected: with zero-wait batching the server
is busy most of the time even with spare throughput (batches grow with load), so that cap bound every SLA at the
same 426.7 req/s. Evidence: data/simulated/capacity_tables_busycap_rejected.json.
Used by /recommend (Phase 4 table, artifacts/capacity_tables.json, offline calibration, unchanged defaults).

Phase 6 extensions (used by experiments/cost_model.py; the defaults above keep the Phase 4 table reproducible):
- `scaled_model` / `inserver_model`: the offline profile rescaled per batch size by the MEASURED in-server/offline
  ratio from Phase 5 (data/measured/service_inserver_vs_offline.csv), or by a uniform slowdown factor.
- `capacity(..., checks=True)`: also requires no rejections, simulated throughput >= 95 % of the offered rate, no
  upward latency trend inside the run (stability), and re-checks the answer with a fresh seed.
- `guard` and `allowance_ms`: the SLA is tested on guard * simulated p95 + allowance_ms, where guard is the MEASURED
  ratio (real / simulated p95) above 70 % load and allowance_ms is the MEASURED HTTP overhead p95.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping

import numpy as np
import pandas as pd

from inferopt import config
from inferopt.physics.service import ServiceTimeModel
from inferopt.simulation.simulator import REJECTED, simulate

BATCHES = (1, 2, 4, 8, 16, 24, 32, 64)
WAITS_MS = (0.0, 2.0, 5.0, 10.0)
UTIL_CAP = 0.85
MIN_THROUGHPUT_FRAC = 0.95  # simulated served rate must reach 95 % of the offered rate
TREND_LIMIT = 1.5  # mean latency of the last quarter of a run may not exceed 1.5x that of the second quarter


def policy_throughput(b: int, svc: ServiceTimeModel) -> float:
    """μ_B: best back-to-back throughput reachable with batches of at most b (measured sizes only)."""
    return max(svc.capacity_rps(int(x)) for x in svc.batch_sizes if x <= b)


def scaled_model(svc: ServiceTimeModel, factors: Mapping[int, float] | float) -> ServiceTimeModel:
    """Every quantile of S(b) multiplied by factors[b] (or one uniform factor). Exact: the 201 knots are reused."""
    f = {int(b): float(factors) for b in svc.batch_sizes} if np.isscalar(factors) else factors
    return ServiceTimeModel({int(b): svc.quantiles(int(b)) * f[int(b)] for b in svc.batch_sizes})


def inserver_ratios(svc: ServiceTimeModel, table: pd.DataFrame, min_batches: int = 30) -> dict[int, dict]:
    """Per profiled batch size: the MEASURED in-server/offline mean ratio, or, for sizes the server never ran with
    at least `min_batches` batches (here 32, 48, 64), the ratio of the largest size it did run (extrapolated)."""
    ok = table[table["n_batches"] >= min_batches].set_index("batch_size")
    largest = int(ok.index.max())
    out = {}
    for b in (int(x) for x in svc.batch_sizes):
        if b in ok.index:
            out[b] = {
                "ratio": float(ok.loc[b, "ratio_mean"]),
                "source": "measured",
                "n_batches": int(ok.loc[b, "n_batches"]),
            }
        else:
            out[b] = {
                "ratio": float(ok.loc[largest, "ratio_mean"]),
                "source": f"extrapolated from b={largest}",
                "n_batches": 0,
            }
    return out


def inserver_model(svc: ServiceTimeModel, table: pd.DataFrame, min_batches: int = 30) -> ServiceTimeModel:
    return scaled_model(svc, {b: r["ratio"] for b, r in inserver_ratios(svc, table, min_batches).items()})


def _checked_summary(res) -> dict:
    s = res.summary()
    lat = res.latency_ms
    n = len(lat)
    q2, q4 = lat[n // 4 : n // 2], lat[3 * n // 4 :]
    served = res.status != REJECTED
    s["trend_ratio"] = float(np.nanmean(q4[served[3 * n // 4 :]]) / max(np.nanmean(q2[served[n // 4 : n // 2]]), 1e-9))
    return s


def feasible(
    rate: float,
    b: int,
    w: float,
    sla: float,
    svc: ServiceTimeModel,
    n: int,
    seed: int,
    *,
    util_cap: float = UTIL_CAP,
    guard: float = 1.0,
    allowance_ms: float = 0.0,
    checks: bool = False,
) -> tuple[bool, dict]:
    res = simulate(rate, b, w, svc, n_requests=n, seed=seed)
    s = _checked_summary(res) if checks else res.summary()
    s["p95_eff_ms"] = guard * s["p95_ms"] + allowance_ms
    ok = s["p95_eff_ms"] <= sla and rate <= util_cap * policy_throughput(b, svc)
    if checks:
        ok = ok and s["rejected_frac"] == 0.0 and s["throughput_rps"] >= MIN_THROUGHPUT_FRAC * rate
        ok = ok and s["trend_ratio"] <= TREND_LIMIT
    return ok, s


def capacity(
    b: int,
    w: float,
    sla: float,
    svc: ServiceTimeModel,
    n: int = 10_000,
    seed: int = config.SEED,
    iters: int = 12,
    *,
    util_cap: float = UTIL_CAP,
    guard: float = 1.0,
    allowance_ms: float = 0.0,
    checks: bool = False,
) -> dict:
    """Largest λ that passes `feasible` (bisection). Assumes feasibility is monotone in λ; with max_wait > 0 the
    simulated p95 can dip as batches fill, so the answer is the boundary bisection finds, not a global search."""
    mu = policy_throughput(b, svc)
    kw = {"util_cap": util_cap, "guard": guard, "allowance_ms": allowance_ms, "checks": checks}
    lo, hi = 0.0, util_cap * mu * 1.0001
    best = None
    for _ in range(iters):
        mid = (lo + hi) / 2
        ok, s = feasible(mid, b, w, sla, svc, n, seed, **kw)
        if ok:
            lo, best = mid, s
        else:
            hi = mid
    out = {
        "max_batch": b,
        "max_wait_ms": w,
        "capacity_rps": lo if best else 0.0,
        "p95_at_capacity_ms": best["p95_ms"] if best else None,
        "rho_at_capacity": (lo / mu) if best else None,
        "busy_fraction_at_capacity": best["utilization"] if best else None,
    }
    if checks:
        out["mu_rps"] = mu
        out["p95_eff_at_capacity_ms"] = best["p95_eff_ms"] if best else None
        out["binding"] = None if not best else ("util_cap" if lo >= 0.99 * util_cap * mu else "sla/stability")
        if best:  # re-check with a fresh seed and twice the requests
            ok2, s2 = feasible(lo, b, w, sla, svc, 2 * n, seed + 1, **kw)
            out["verify_p95_eff_ms"] = s2["p95_eff_ms"]
            out["verified"] = bool(ok2)
        else:
            out["verify_p95_eff_ms"], out["verified"] = None, False
    return out


def build_tables(svc: ServiceTimeModel) -> dict:
    tables = {}
    for sla in config.SLA_CHOICES_MS:
        rows = [capacity(b, w, sla, svc) for b in BATCHES for w in WAITS_MS]
        tables[str(int(sla))] = sorted(rows, key=lambda r: -r["capacity_rps"])
    return tables


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    t0 = time.perf_counter()
    svc = ServiceTimeModel.from_csv(config.MEASURED_DIR / f"service_profile_{a.device}.csv")
    out = {
        "provenance": "SIMULATED capacity on MEASURED service times",
        "device": a.device,
        "rule": f"max λ with simulated p95 <= SLA and λ/μ_B <= {UTIL_CAP} (bisection, 12 steps, 10k requests)",
        "tables": build_tables(svc),
    }
    path = config.ARTIFACTS_DIR / "capacity_tables.json"
    path.write_text(json.dumps(out, indent=2))
    for sla, rows in out["tables"].items():
        top = rows[0]
        print(
            f"SLA {sla} ms: best b={top['max_batch']} wait={top['max_wait_ms']} -> {top['capacity_rps']:.1f} req/s "
            f"(p95 {top['p95_at_capacity_ms']:.1f} ms, rho {top['rho_at_capacity']:.2f}, "
            f"busy {top['busy_fraction_at_capacity']:.2f})"
        )
    print(f"wrote {path} in {time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
