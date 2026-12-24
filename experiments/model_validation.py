"""Simulation vs reality: do the Phase 2 models predict the MEASURED server latency?

Usage:  python -m experiments.model_validation        (needs data/measured/load_sweep.csv + raw files)

For every VALID open-loop Poisson run with fixed seq_len 64 (the regime the models describe):
  mm1     M/M/1 at the policy's offline peak capacity μ_B = B/E[S(B)]: p50 = ln2/(μ−λ), p95 = ln20/(μ−λ)
  mg1     the Phase 2 batch M/G/1 model (inferopt.physics.queueing.predict); p50 analogue defined below
  des     discrete-event simulator replaying the run's exact scheduled arrival times with OFFLINE service times
All three use only the offline profile (data/measured/service_profile_cpu.csv): they are true predictions.

Diagnostics (use measurements from the same run, so they explain errors; they are NOT predictions):
  des_inserver       DES with service times scaled by the run's measured in-server/offline exec ratio
  des_inserver_http  ... plus the run's measured HTTP/client overhead (client latency − server latency), resampled

Targets: client latency (what users see) and server-side latency (enqueue → result), p50 and p95, over served
requests after the 10 % warm-up. MAPE is reported overall and split at 70 % nominal load (≤ 0.70 vs > 0.70).
Unstable analytical predictions (ρ ≥ 1) are counted and excluded from MAPE, never silently.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from inferopt import config
from inferopt.physics.queueing import predict
from inferopt.physics.service import ServiceTimeModel
from inferopt.simulation.simulator import simulate_trace

WARM_FRAC = 0.1
MIN_SAMPLES = 30


def mm1(rate_rps: float, mu_rps: float) -> tuple[float, float]:
    if rate_rps >= mu_rps:
        return math.inf, math.inf
    s = 1000.0 / (mu_rps - rate_rps)
    return math.log(2) * s, math.log(20) * s


def mg1_p50(rate_rps: float, b: int, w: float, svc: ServiceTimeModel) -> float:
    """Median analogue of the Phase 2 p95 formula: mean fill wait + median service + median queueing wait."""
    q = predict(rate_rps, b, w, svc)
    if not q.stable:
        return math.inf
    wq_p50 = (q.wq_ms / q.rho) * math.log(2 * q.rho) if q.rho > 0.5 else 0.0
    return q.fill_ms / 2.0 + svc.quantile_ms(q.k, 0.5) + wq_p50


def des(arr_ms: np.ndarray, b: int, w: float, svc: ServiceTimeModel, scale: float = 1.0, seed: int = 0):
    rng = np.random.default_rng(config.SEED + seed)
    model = svc if scale == 1.0 else _Scaled(svc, scale)  # same batching rule, slower or faster server
    res = simulate_trace(arr_ms, b, w, model, rng.random(len(arr_ms)))
    return res.latency_ms, res


class _Scaled:
    """ServiceTimeModel view whose samples are multiplied by a constant (in-server slowdown diagnostic)."""

    def __init__(self, svc: ServiceTimeModel, k: float) -> None:
        self.svc, self.k = svc, k

    def sample_ms(self, b, u):
        return self.svc.sample_ms(b, u) * self.k


def mape(pred: pd.Series, meas: pd.Series) -> float:
    m = np.isfinite(pred) & np.isfinite(meas)
    return float(np.mean(np.abs(pred[m] - meas[m]) / meas[m]) * 100) if m.any() else float("nan")


def service_ratio_table(batches: pd.DataFrame, svc: ServiceTimeModel) -> pd.DataFrame:
    g = batches.groupby("batch_size").exec_ms.agg(["count", "mean", "median"]).reset_index()
    g = g[g["count"] >= MIN_SAMPLES].copy()
    g["offline_mean_ms"] = [svc.mean_ms(int(b)) for b in g.batch_size]
    g["ratio_mean"] = g["mean"] / g["offline_mean_ms"]
    g["inserver_capacity_rps"] = 1000.0 * g.batch_size / g["mean"]
    g["offline_capacity_rps"] = [svc.capacity_rps(int(b)) for b in g.batch_size]
    return g.rename(columns={"count": "n_batches", "mean": "inserver_mean_ms", "median": "inserver_median_ms"})


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help="dataset suffix, e.g. _unpinned")
    t = ap.parse_args().tag
    svc = ServiceTimeModel.from_csv(config.MEASURED_DIR / "service_profile_cpu.csv")
    runs = pd.read_csv(config.MEASURED_DIR / f"load_sweep{t}.csv")
    req = pd.read_csv(config.MEASURED_DIR / "raw" / f"load_sweep{t}_requests.csv.gz")
    bat = pd.read_csv(config.MEASURED_DIR / "raw" / f"load_sweep{t}_batches.csv.gz")
    sel = runs[(runs.pattern == "poisson") & (runs.seq == "fixed64")]
    rows = []
    for _, r in sel.iterrows():
        d = req[req.run_id == r.run_id].sort_values("sched_ms")
        arr = d.sched_ms.to_numpy() - d.sched_ms.min()
        cut = int(len(d) * WARM_FRAC)
        steady = d.iloc[cut:]
        ok = steady[steady.status == "ok"]
        b, w = int(r.max_batch), float(r.max_wait_ms)
        lam = float(r.offered_rps)
        rb = bat[(bat.run_id == r.run_id) & (bat.t_ms >= arr[cut] if len(arr) > cut else True)]
        ratio = float(np.median(rb.exec_ms / [svc.mean_ms(int(x)) for x in rb.batch_size])) if len(rb) else np.nan
        q = predict(lam, b, w, svc)
        m1 = mm1(lam, svc.capacity_rps(b))
        lat_des, res_des = des(arr, b, w, svc)
        lat_srv, _ = des(arr, b, w, svc, scale=ratio)
        rng = np.random.default_rng(config.SEED + int(r.run_id))
        http = ok.http_overhead_ms.to_numpy()
        lat_http = lat_srv + rng.choice(http, size=len(lat_srv)) if len(http) else lat_srv * np.nan
        row = {
            "run_id": int(r.run_id),
            "policy": r.policy,
            "load": float(r["load"]),
            "repeat": int(r["repeat"]),
            "valid": bool(r.valid),
            "offered_rps": lam,
            "meas_client_p50": float(ok.latency_ms.median()),
            "meas_client_p95": float(ok.latency_ms.quantile(0.95)),
            "meas_server_p50": float(ok.srv_total_ms.median()),
            "meas_server_p95": float(ok.srv_total_ms.quantile(0.95)),
            "meas_queue_wait_p50": float(ok.srv_queue_wait_ms.median()),
            "meas_queue_wait_p95": float(ok.srv_queue_wait_ms.quantile(0.95)),
            "meas_exec_p50": float(ok.srv_exec_ms.median()),
            "meas_http_p50": float(ok.http_overhead_ms.median()),
            "meas_http_p95": float(ok.http_overhead_ms.quantile(0.95)),
            "meas_mean_batch": float(ok.srv_batch_size.mean()),
            "meas_busy_frac": float(r.busy_frac_measured),
            "inserver_exec_ratio": ratio,
            "mm1_p50": m1[0],
            "mm1_p95": m1[1],
            "mg1_rho": q.rho,
            "mg1_k": q.k,
            "mg1_stable": q.stable,
            "mg1_p50": mg1_p50(lam, b, w, svc),
            "mg1_p95": q.p95_ms if q.stable else math.inf,
            "des_p50": float(np.percentile(lat_des[cut:], 50)),
            "des_p95": float(np.percentile(lat_des[cut:], 95)),
            "des_busy_frac": float(res_des.busy_ms / max(res_des.end_ms, 1.0)),
            "des_mean_batch": float(np.mean(res_des.batch_sizes)),
            "des_inserver_p50": float(np.percentile(lat_srv[cut:], 50)),
            "des_inserver_p95": float(np.percentile(lat_srv[cut:], 95)),
            "des_inserver_http_p50": float(np.percentile(lat_http[cut:], 50)),
            "des_inserver_http_p95": float(np.percentile(lat_http[cut:], 95)),
        }
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(config.MEASURED_DIR / f"model_validation{t}.csv", index=False)

    v = df[df.valid]
    summary: dict = {
        "provenance": "MEASURED targets vs predictions from the offline (MEASURED) profile; "
        "diagnostics use same-run data",
        "note": "des_inserver_http adds client/HTTP overhead, so it is meaningful for client targets only",
        "runs_used": int(len(v)),
        "runs_excluded_invalid": int((~df.valid).sum()),
        "unstable_predictions": {"mm1": int(np.isinf(v.mm1_p95).sum()), "mg1": int(np.isinf(v.mg1_p95).sum())},
        "mape_pct": {},
    }
    models = ["mm1", "mg1", "des", "des_inserver", "des_inserver_http"]
    for target in ("client", "server"):
        for q in ("p50", "p95"):
            for split, part in (("all", v), ("load_le_70", v[v.load <= 0.70]), ("load_gt_70", v[v.load > 0.70])):
                for m in models:
                    key = f"{target}_{q}_{split}"
                    summary["mape_pct"].setdefault(key, {})[m] = round(
                        mape(part[f"{m}_{q}"], part[f"meas_{target}_{q}"]), 1
                    )
    fixed = bat.merge(runs[["run_id", "seq", "pattern"]], on="run_id")
    fixed = fixed[(fixed.seq == "fixed64") & (fixed.slowdown <= 1.0)]
    tab = service_ratio_table(fixed, svc)
    tab.to_csv(config.MEASURED_DIR / f"service_inserver_vs_offline{t}.csv", index=False)
    # Capacity used for overload floors: the measured in-server capacity AT THE KNEE (the batch size the policies run
    # at under load, with the most samples). The max over all b is also reported, but picking a max over noisy
    # sizes with few samples is biased upwards.
    knee = int(max(svc.batch_sizes, key=svc.capacity_rps))
    kr = tab[tab.batch_size == knee]
    best = tab.loc[tab.inserver_capacity_rps.idxmax()] if len(tab) else None
    summary["inserver_capacity"] = (
        {
            "batch_size": knee,
            "capacity_rps": round(float(kr.inserver_capacity_rps.iloc[0]), 1),
            "n_batches": int(kr.n_batches.iloc[0]),
            "inserver_mean_ms": round(float(kr.inserver_mean_ms.iloc[0]), 2),
            "offline_mean_ms": round(float(kr.offline_mean_ms.iloc[0]), 2),
            "offline_capacity_rps": round(float(kr.offline_capacity_rps.iloc[0]), 1),
        }
        if len(kr)
        else None
    )
    summary["inserver_capacity_max_any_b"] = (
        {
            "batch_size": int(best.batch_size),
            "capacity_rps": round(float(best.inserver_capacity_rps), 1),
            "n_batches": int(best.n_batches),
        }
        if best is not None
        else None
    )
    closed = runs[runs.pattern == "closed"]
    if len(closed):
        summary["closed_loop_max_throughput_rps"] = round(float(closed.throughput_rps.max()), 1)
    (config.MEASURED_DIR / f"model_validation{t}_summary.json").write_text(json.dumps(summary, indent=2))
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        cols = [
            "run_id",
            "policy",
            "load",
            "offered_rps",
            "meas_client_p50",
            "meas_client_p95",
            "meas_server_p95",
            "mm1_p95",
            "mg1_p95",
            "des_p95",
            "des_inserver_p95",
            "des_inserver_http_p95",
            "inserver_exec_ratio",
            "meas_http_p50",
            "meas_busy_frac",
            "des_busy_frac",
            "mg1_rho",
        ]
        print(df[cols].round(2).to_string(index=False))
        print(tab.round(2).to_string(index=False))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
