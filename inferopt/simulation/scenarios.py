"""SIMULATED datasets built on the MEASURED service profile.

Usage:  python -m inferopt.simulation.scenarios [--device cpu] [--n-scenarios 800] [--requests 20000]

Writes to data/simulated/:
  scenarios.csv          800 random configurations: pre-run features, out_* outcomes, breach label
  pk_validation.csv      single-request M/G/1 (B=1, wait 0): simulated mean wait vs Pollaczek–Khinchine vs M/M/1
  load_grid.csv          load sweep per batch size: simulated vs analytical p50/p95
  analytic_vs_sim.json   error summary of the analytical model against the simulator
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import pandas as pd

from inferopt import config
from inferopt.ml.features import LABEL, OUTCOME_PREFIX, AITable, pre_run_features
from inferopt.physics.queueing import UNSTABLE_MS, mm1_mean_wait_ms, predict
from inferopt.physics.service import ServiceTimeModel
from inferopt.simulation.simulator import simulate

BATCH_CHOICES = (1, 2, 4, 8, 16, 24, 32, 64)  # spec's set plus 24, the measured capacity knee
WAIT_CHOICES_MS = (1.0, 2.0, 5.0, 10.0, 20.0)
LOAD_RANGE = (0.05, 1.10)  # λ as a fraction of the best measured capacity
RHO_BINS = (0.0, 0.5, 0.7, 0.85, 1.0)


def generate_scenarios(
    svc: ServiceTimeModel, ai: AITable, n: int, n_requests: int, seed: int = config.SEED
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    _, max_cap = svc.best_capacity()
    rows = []
    for idx in range(n):
        frac = rng.uniform(*LOAD_RANGE)
        b = int(rng.choice(BATCH_CHOICES))
        w = float(rng.choice(WAIT_CHOICES_MS))
        sla = float(rng.choice(config.SLA_CHOICES_MS))
        lam = frac * max_cap
        feats = pre_run_features(lam, b, w, sla, svc, ai)
        s = simulate(lam, b, w, svc, n_requests=n_requests, seed=seed + 1 + idx).summary()
        pred = predict(lam, b, w, svc)
        rows.append(
            {
                "scenario_id": idx,
                **feats,
                "load_frac_of_max_capacity": frac,  # bookkeeping: a scaled copy of arrival_rps, not a feature
                "pred_p95_ms": pred.p95_ms,  # analytical, pre-run (shown for the baseline rule)
                "pred_stable": pred.stable,
                **{f"{OUTCOME_PREFIX}{k}": v for k, v in s.items()},
                LABEL: int(s["p95_ms"] > sla),
            }
        )
    return pd.DataFrame(rows)


def pk_validation(svc: ServiceTimeModel, n_requests: int, seed: int = config.SEED) -> pd.DataFrame:
    """B=1, wait=0 is exactly M/G/1 with S = S(1): compare the simulated mean wait to Pollaczek–Khinchine."""
    es, es2 = svc.mean_ms(1), svc.second_moment_ms2(1)
    rows = []
    for rho in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        lam = rho / es * 1000.0
        sim = simulate(lam, 1, 0.0, svc, n_requests=n_requests, seed=seed + int(rho * 100)).summary()
        pk = (lam / 1000.0) * es2 / (2.0 * (1.0 - rho))
        rows.append(
            {
                "rho": rho,
                "arrival_rps": lam,
                "sim_mean_wait_ms": sim["mean_wait_ms"],
                "pk_mean_wait_ms": pk,
                "mm1_mean_wait_ms": mm1_mean_wait_ms(lam, es),
                "pk_rel_error": (pk - sim["mean_wait_ms"]) / sim["mean_wait_ms"],
                "sim_utilization": sim["utilization"],
            }
        )
    return pd.DataFrame(rows)


def load_grid(svc: ServiceTimeModel, n_requests: int, seed: int = config.SEED, wait_ms: float = 2.0) -> pd.DataFrame:
    _, max_cap = svc.best_capacity()
    rows = []
    for b in (1, 8, 24, 64):
        for frac in np.linspace(0.05, 1.10, 22):
            lam = float(frac * max_cap)
            s = simulate(lam, b, wait_ms, svc, n_requests=n_requests, seed=seed + b * 1000 + int(frac * 100)).summary()
            p = predict(lam, b, wait_ms, svc)
            rows.append(
                {
                    "max_batch": b,
                    "max_wait_ms": wait_ms,
                    "load_frac_of_max_capacity": frac,
                    "arrival_rps": lam,
                    "pred_rho": p.rho,
                    "pred_stable": p.stable,
                    "pred_k": p.k,
                    "pred_mean_ms": p.mean_ms,
                    "pred_p95_ms": p.p95_ms,
                    "sim_mean_ms": s["mean_ms"],
                    "sim_p95_ms": s["p95_ms"],
                    "sim_mean_batch": s["mean_batch"],
                    "sim_utilization": s["utilization"],
                }
            )
    return pd.DataFrame(rows)


def error_summary(scen: pd.DataFrame, pk: pd.DataFrame) -> dict:
    stable = scen[scen.pred_stable & (scen.rho < 1.0)].copy()
    stable["ape_p95"] = (stable.pred_p95_ms - stable.out_p95_ms).abs() / stable.out_p95_ms
    stable["signed_p95"] = (stable.pred_p95_ms - stable.out_p95_ms) / stable.out_p95_ms
    by_bin = []
    for lo, hi in zip(RHO_BINS[:-1], RHO_BINS[1:], strict=True):
        g = stable[(stable.rho >= lo) & (stable.rho < hi)]
        by_bin.append(
            {
                "rho_bin": f"[{lo}, {hi})",
                "n": int(len(g)),
                "mape_p95": float(g.ape_p95.mean()) if len(g) else None,
                "median_signed_error_p95": float(g.signed_p95.median()) if len(g) else None,
            }
        )
    rule = (scen.pred_p95_ms > scen.sla_ms).astype(int)
    tp = int(((rule == 1) & (scen[LABEL] == 1)).sum())
    fp = int(((rule == 1) & (scen[LABEL] == 0)).sum())
    fn = int(((rule == 0) & (scen[LABEL] == 1)).sum())
    return {
        "provenance": "SIMULATED (service times MEASURED)",
        "pk_validation": pk[["rho", "pk_rel_error"]].to_dict(orient="records"),
        "pk_max_abs_rel_error_rho_le_0.7": float(pk[pk.rho <= 0.7].pk_rel_error.abs().max()),
        "p95_error_by_rho": by_bin,
        "p95_mape_all_stable": float(stable.ape_p95.mean()),
        "n_predicted_unstable": int((~scen.pred_stable).sum()),
        "rule_pred_p95_gt_sla_on_scenarios": {
            "accuracy": float((rule == scen[LABEL]).mean()),
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
        },
        "unstable_sentinel_ms": UNSTABLE_MS,
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--n-scenarios", type=int, default=800)
    p.add_argument("--requests", type=int, default=20_000)
    p.add_argument("--pk-requests", type=int, default=200_000)
    a = p.parse_args()

    svc = ServiceTimeModel.from_csv(config.MEASURED_DIR / f"service_profile_{a.device}.csv")
    ai = AITable(config.MEASURED_DIR / f"roofline_{a.device}.json")
    out = config.SIMULATED_DIR
    out.mkdir(parents=True, exist_ok=True)
    kb, kc = svc.best_capacity()
    print(f"service model: knee b={kb} capacity={kc:.1f} req/s; E[S(1)]={svc.mean_ms(1):.2f} ms CV={svc.cv(1):.3f}")

    t0 = time.perf_counter()
    pk = pk_validation(svc, a.pk_requests)
    pk.to_csv(out / "pk_validation.csv", index=False)
    print(pk[["rho", "sim_mean_wait_ms", "pk_mean_wait_ms", "mm1_mean_wait_ms", "pk_rel_error"]].round(4).to_string())

    grid = load_grid(svc, a.requests)
    grid.to_csv(out / "load_grid.csv", index=False)

    scen = generate_scenarios(svc, ai, a.n_scenarios, a.requests)
    scen.to_csv(out / "scenarios.csv", index=False)
    summary = error_summary(scen, pk)
    summary["config"] = {
        "n_scenarios": a.n_scenarios,
        "requests_per_run": a.requests,
        "pk_requests": a.pk_requests,
        "warmup_drop_frac": 0.1,
        "batch_choices": list(BATCH_CHOICES),
        "wait_choices_ms": list(WAIT_CHOICES_MS),
        "sla_choices_ms": list(config.SLA_CHOICES_MS),
        "load_range_frac_of_max_capacity": list(LOAD_RANGE),
        "max_capacity_rps": kc,
        "seed": config.SEED,
    }
    summary["dataset"] = {
        "rows": int(len(scen)),
        "breach_rate": float(scen[LABEL].mean()),
        "breach_by_sla": {str(k): float(v) for k, v in scen.groupby("sla_ms")[LABEL].mean().items()},
    }
    (out / "analytic_vs_sim.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({k: summary[k] for k in ("p95_error_by_rho", "p95_mape_all_stable", "dataset")}, indent=1))
    print(f"done in {time.perf_counter() - t0:.0f} s -> {out}")
    return 0 if math.isfinite(summary["p95_mape_all_stable"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
