"""Phase 6: per-replica capacity (SIMULATED), sizing and cost (ESTIMATED), cross-check against Phase 5 (MEASURED).

Usage:  python -m experiments.cost_model [--demand 20000] [--quick]

1. Calibration (from MEASURED Phase 5 data)
   - in-server service model: offline profile x per-batch-size in-server/offline ratio
   - guard factor: measured server p95 / simulated p95 on valid, non-collapsed Phase 5 runs above 70 % of the
     in-server throughput (1.0 = optimistic band, median = central band, max = conservative band, the default)
   - HTTP allowance: median measured HTTP-overhead p95 on the same runs
2. Capacity per configuration and SLA (50/100/200 ms): bisection with guard*p95_sim + allowance <= SLA,
   rho <= 0.85, no rejections, throughput >= 95 % of offered, no latency trend, re-verified on a fresh seed.
3. Sizing and cost at the demand scenario (default 20,000 req/s), Pareto frontier, three recommendations.
4. Cross-check of capacities against valid Phase 5 measured runs; sensitivity analysis.

Outputs: artifacts/cost_tables.json, data/simulated/cost_capacity.csv, data/estimated/cost_*.csv/json.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from inferopt import config
from inferopt.cost import model as cm
from inferopt.cost.capacity import (
    BATCHES,
    UTIL_CAP,
    WAITS_MS,
    capacity,
    inserver_model,
    inserver_ratios,
    policy_throughput,
    scaled_model,
)
from inferopt.cost.planner import BANDS, BASELINES, DEFAULT_BAND, LIMITATIONS, CostPlanner, config_key
from inferopt.physics.service import ServiceTimeModel
from inferopt.simulation.simulator import simulate

ESTIMATED_DIR = config.DATA_DIR / "estimated"
CONFIGS = [(1, 0.0)] + [(b, w) for b in BATCHES if b > 1 for w in WAITS_MS]  # b=1 ignores max_wait
CONTENTION_DERATE = 0.10  # ASSUMPTION (not measured): capacity lost per replica when 2 replicas share a host
DEMAND_GRID = (1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000)
SLOWDOWNS = (1.0, 1.1, 1.25, 1.5, 2.0)
UTIL_CAPS = (0.70, 0.85, 0.95)
CURVE_POINTS = 50


def calibration(svc_in: ServiceTimeModel, n: int) -> tuple[dict, pd.DataFrame]:
    """Guard factor and HTTP allowance from the MEASURED Phase 5 sweep vs this script's own simulator."""
    mv = pd.read_csv(config.MEASURED_DIR / "model_validation.csv")
    sweep = pd.read_csv(config.MEASURED_DIR / "load_sweep.csv").set_index("run_id")
    rows = []
    for _, r in mv[mv["valid"]].iterrows():
        b, w = int(r["policy"].split(":")[1]), float(r["policy"].split(":")[2])
        s = simulate(r["offered_rps"], b, w, svc_in, n_requests=n, seed=config.SEED).summary()
        rows.append(
            {
                "run_id": r["run_id"],
                "rho_inserver": r["offered_rps"] / policy_throughput(b, svc_in),
                "policy": r["policy"],
                "load": sweep.loc[r["run_id"], "load"],
                "offered_rps": r["offered_rps"],
                "meas_server_p95": r["meas_server_p95"],
                "meas_client_p95": r["meas_client_p95"],
                "meas_http_p95": r["meas_http_p95"],
                "sim_p95": s["p95_ms"],
            }
        )
    d = pd.DataFrame(rows)
    d["ratio"] = d["meas_server_p95"] / d["sim_p95"]
    # the regime where capacities sit (in-server rho > 0.70); collapsed overload runs say nothing about the ratio
    high = d[(d["rho_inserver"] > 0.70) & (d["meas_server_p95"] < 1000)]
    cal = {
        "guard": {
            "optimistic": 1.0,
            "central": float(high["ratio"].median()),
            "conservative": float(high["ratio"].max()),
        },
        "http_allowance_ms": float(high["meas_http_p95"].median()),
        "n_runs": int(len(high)),
        "runs": high["run_id"].tolist(),
        "ratios": [round(x, 3) for x in high["ratio"]],
        "rule": "valid Phase 5 runs with offered / in-server throughput > 0.70 and measured server p95 < 1 s",
        "default_band": DEFAULT_BAND,
    }
    return cal, d


def capacity_rows(svc: ServiceTimeModel, cal: dict, slas, bands, n: int, util_cap: float = UTIL_CAP) -> list[dict]:
    rows = []
    for b, w in CONFIGS:
        for sla in slas:
            for band in bands:
                g = cal["guard"][band] if band in cal["guard"] else 1.0
                allow = cal["http_allowance_ms"] if band in cal["guard"] else 0.0
                c = capacity(b, w, sla, svc, n=n, util_cap=util_cap, guard=g, allowance_ms=allow, checks=True)
                rows.append({"config": config_key(b, w), "sla_ms": int(sla), "band": band, "guard": g, **c})
    return rows


def p95_curve(svc: ServiceTimeModel, b: int, w: float, n: int) -> dict:
    mu = policy_throughput(b, svc)
    rates = UTIL_CAP * mu * np.linspace(0.02, 1.0, CURVE_POINTS)
    p95 = [simulate(r, b, w, svc, n_requests=n, seed=config.SEED).summary()["p95_ms"] for r in rates]
    return {"rate_rps": [round(float(x), 3) for x in rates], "p95_ms": [round(float(x), 3) for x in p95]}


def build_tables(svc_in, cap_df: pd.DataFrame, cal: dict, ratios: dict, n: int) -> dict:
    cfgs = {}
    for b, w in CONFIGS:
        k = config_key(b, w)
        sub = cap_df[(cap_df["config"] == k) & (cap_df["band"].isin(BANDS))]
        caps = {}
        for sla, g in sub.groupby("sla_ms"):
            caps[str(sla)] = {
                r["band"]: {
                    key: (None if pd.isna(r[key]) else r[key])
                    for key in ("capacity_rps", "rho_at_capacity", "p95_eff_at_capacity_ms", "binding", "verified")
                }
                for _, r in g.iterrows()
            }
        cfgs[k] = {
            "max_batch": b,
            "max_wait_ms": w,
            "mu_rps": policy_throughput(b, svc_in),
            "capacity": caps,
            "p95_curve": p95_curve(svc_in, b, w, n),
        }
    return {
        "provenance": "capacity SIMULATED (in-server-calibrated DES on MEASURED service times); cost ESTIMATED",
        "slas": [int(s) for s in config.SLA_CHOICES_MS],
        "util_cap": UTIL_CAP,
        "guard": cal["guard"],
        "http_allowance_ms": cal["http_allowance_ms"],
        "calibration": cal,
        "inserver_ratios": {str(b): r for b, r in ratios.items()},
        "defaults": {"replicas_per_host": 2, "contention_derate": CONTENTION_DERATE},
        "rule": "capacity = max λ (bisection, 12 steps, 10k requests) with guard*p95_sim + http_allowance <= SLA, "
        f"λ/μ_B <= {UTIL_CAP}, no rejections, throughput >= 95 % of λ, no latency trend; re-verified with a "
        "fresh seed on 20k requests",
        "baselines": BASELINES,
        "limitations": LIMITATIONS,
        "configs": cfgs,
    }


def sizing_table(pl: CostPlanner, demand: float) -> tuple[pd.DataFrame, dict]:
    out, recs, ties = [], {}, {}
    for sla in pl.slas:
        plan = pl.plan(demand, sla)
        alt = {r["config"]: r for r in pl.plan(demand, sla, instance_key="azure_f16s_v2")["rows"]}
        one = {
            r["config"]: r for r in pl.plan(demand, sla, instance_key="aws_c7i_2xlarge", replicas_per_host=1)["rows"]
        }
        rec = plan["recommendations"]
        front = {r["config"] for r in rec["pareto"]}
        picks = {name: rec[name]["config"] for name in ("cost_optimized", "balanced", "latency_optimized") if rec[name]}
        ties[str(sla)] = rec.get("cost_ties", [])
        recs[str(sla)] = {
            name: {
                "config": rec[name]["config"],
                "replicas": rec[name]["replicas"],
                "hosts": rec[name]["hosts"],
                "monthly_usd": cm.money(rec[name]["monthly_usd"]),
                "annual_usd": cm.money(rec[name]["annual_usd"]),
                "p95_ms": round(rec[name]["p95_ms"], 1),
                "capacity_per_replica_rps": round(rec[name]["capacity_per_replica_rps"], 1),
                "above_70pct_load": rec[name]["above_70pct_load"],
                "monthly_usd_band": {k: (cm.money(v) if v else None) for k, v in rec[name]["monthly_usd_band"].items()},
                "savings": {
                    k: (
                        None
                        if v is None
                        else {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()}
                    )
                    for k, v in CostPlanner.savings_vs(rec[name], plan["baselines"]).items()
                },
            }
            for name in picks
        }
        for r in plan["rows"]:
            row = {k: v for k, v in r.items() if k not in ("monthly_usd_band",)}
            if r["feasible"]:
                band = r["monthly_usd_band"]
                row.update(
                    monthly_usd_optimistic=band["optimistic"],
                    monthly_usd_central=band["central"],
                    monthly_usd_azure_f16s_v2=alt[r["config"]]["monthly_usd"],
                    replicas_one_per_host=one[r["config"]]["replicas"],
                    monthly_usd_one_per_host_c7i_2xlarge=one[r["config"]]["monthly_usd"],
                    pareto=r["config"] in front,
                )
            row["recommended_as"] = ",".join(n for n, c in picks.items() if c == r["config"])
            out.append(row)
    return pd.DataFrame(out), recs, ties


def cross_check(pl: CostPlanner, d: pd.DataFrame) -> list[dict]:
    """Estimated capacities vs the MEASURED pass/fail bracket of each SLA for the two policies Phase 5 ran."""
    sweep = pd.read_csv(config.MEASURED_DIR / "load_sweep.csv")
    sweep = sweep[(sweep["pattern"] == "poisson") & (sweep["seq"] == "fixed64") & sweep["valid"]]
    out = []
    for pol, key in (("fixed:24:0", "b24_w0"), ("fixed:8:5", "b8_w5")):
        s = sweep[sweep["policy"] == pol]
        for sla in pl.slas:
            ok = (s["p95_ms"] <= sla) & (s["rejected_frac"] == 0) & (s["error_frac"] == 0) & (s["timeout_frac"] == 0)
            passed, failed = s.loc[ok, "offered_rps"], s.loc[~ok, "offered_rps"]
            hp = float(passed.max()) if len(passed) else None
            lf = float(failed.min()) if len(failed) else None
            row = {
                "policy": pol,
                "config": key,
                "sla_ms": sla,
                "measured_highest_pass_rps": hp,
                "measured_lowest_fail_rps": lf,
            }
            for band in BANDS:
                est = pl.capacity(key, sla, band)
                row[f"est_{band}_rps"] = est
                row[f"{band}_below_lowest_fail"] = None if lf is None else bool(est < lf)
            row["default_vs_highest_pass"] = None if not hp else round(row[f"est_{DEFAULT_BAND}_rps"] / hp - 1, 4)
            row["non_monotone_measurements"] = bool(hp and lf and hp > lf)
            out.append(row)
    return out


def sensitivity(svc_in, cal: dict, pl: CostPlanner, demand: float, keys: list[str], n: int) -> pd.DataFrame:
    rows = []
    sla = 100
    inst = pl.pricing["instances"]["aws_c7i_4xlarge"]

    def add(factor, value, key, cap, mu, **kw):
        if cap <= 0:
            rows.append({"factor": factor, "value": value, "config": key, "capacity_rps": 0.0, "feasible": False})
            return
        if kw.pop("planner", False):  # stored-table factors: same path as /cost (contended p95 re-checked)
            inst_key = next(ik for ik, v in pl.pricing["instances"].items() if v is kw.get("inst", inst))
            s = pl.size_config(
                key, kw.get("demand", demand), sla, inst_key, kw.get("k", 2), kw.get("derate", CONTENTION_DERATE),
                kw.get("price"),
            )  # fmt: skip
            rows.append({"factor": factor, "value": value, "config": key, "capacity_rps": cap, "feasible": True,
                         **{k: s[k] for k in ("demand_rps", "replicas", "hosts", "monthly_usd", "annual_usd",
                                              "utilization_rho")}})  # fmt: skip
            return
        # recomputed capacities (slowdown, utilisation cap) have no stored p95 curve: throughput-only sizing
        s = cm.size(
            kw.pop("demand", demand),
            cap,
            mu,
            kw.pop("inst", inst),
            kw.pop("k", 2),
            kw.pop("derate", CONTENTION_DERATE),
            kw.pop("price", None),
        )
        rows.append(
            {
                "factor": factor,
                "value": value,
                "config": key,
                "capacity_rps": cap,
                "feasible": True,
                **{
                    k: s[k] for k in ("demand_rps", "replicas", "hosts", "monthly_usd", "annual_usd", "utilization_rho")
                },
            }
        )

    mu = {k: pl.t["configs"][k]["mu_rps"] for k in pl.configs()}
    cap = {k: pl.capacity(k, sla) for k in pl.configs()}
    for k in keys:
        for dmd in DEMAND_GRID:
            add("demand_rps", dmd, k, cap[k], mu[k], demand=dmd, planner=True)
        for f in (0.75, 1.0, 1.25):
            add("price_multiplier", f, k, cap[k], mu[k], price=inst.hourly_usd * f, planner=True)
        add("provider", "azure_f16s_v2", k, cap[k], mu[k], inst=pl.pricing["instances"]["azure_f16s_v2"], planner=True)
        add(
            "density",
            "1/host c7i.2xlarge",
            k,
            cap[k],
            mu[k],
            inst=pl.pricing["instances"]["aws_c7i_2xlarge"],
            k=1,
            derate=0.0,
            planner=True,
        )
        for dr in (0.0, 0.10, 0.25):
            add("density", f"2/host derate {dr:.2f}", k, cap[k], mu[k], derate=dr, planner=True)
    # service-time slowdown and utilisation cap need fresh capacities (all configs, SLA 100, default band)
    for sd in SLOWDOWNS:
        svc = svc_in if sd == 1.0 else scaled_model(svc_in, sd)
        for c in capacity_rows(svc, cal, [sla], [DEFAULT_BAND], n):
            b = pl.t["configs"][c["config"]]
            add("slowdown", sd, c["config"], c["capacity_rps"], policy_throughput(b["max_batch"], svc))
    for uc in UTIL_CAPS:
        for c in capacity_rows(svc_in, cal, [sla], [DEFAULT_BAND], n, util_cap=uc):
            add("util_cap", uc, c["config"], c["capacity_rps"], mu[c["config"]])
    return pd.DataFrame(rows)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--demand", type=float, default=20_000.0)
    p.add_argument("--quick", action="store_true", help="2k-request simulations (smoke test only)")
    a = p.parse_args()
    n = 2_000 if a.quick else 10_000
    t0 = time.perf_counter()
    ESTIMATED_DIR.mkdir(parents=True, exist_ok=True)
    svc_off = ServiceTimeModel.from_csv(config.MEASURED_DIR / "service_profile_cpu.csv")
    ratio_tbl = pd.read_csv(config.MEASURED_DIR / "service_inserver_vs_offline.csv")
    ratios = inserver_ratios(svc_off, ratio_tbl)
    svc_in = inserver_model(svc_off, ratio_tbl)

    cal, per_run = calibration(svc_in, 2 * n)
    print(f"guard {cal['guard']}  http allowance {cal['http_allowance_ms']:.2f} ms  ({cal['n_runs']} runs)")
    slas = config.SLA_CHOICES_MS
    rows = capacity_rows(svc_in, cal, slas, list(BANDS), n)
    rows += [dict(r, band="offline_uncalibrated") for r in capacity_rows(svc_off, cal, slas, ["offline"], n)]
    cap_df = pd.DataFrame(rows)
    print(f"capacities done in {time.perf_counter() - t0:.0f} s")

    tables = build_tables(svc_in, cap_df, cal, ratios, 2 * n)
    (config.ARTIFACTS_DIR / "cost_tables.json").write_text(json.dumps(tables, indent=1))
    pl = CostPlanner(tables, cm.load_pricing())

    sizing, recs, ties = sizing_table(pl, a.demand)
    xc = cross_check(pl, per_run)
    keys = sorted({v["config"] for r in recs.values() for v in r.values()} | set(BASELINES.values()) | {"b8_w5"})
    sens = sensitivity(svc_in, cal, pl, a.demand, keys, n)

    cap_df.to_csv(config.SIMULATED_DIR / "cost_capacity.csv", index=False)
    per_run.to_csv(config.SIMULATED_DIR / "cost_calibration_runs.csv", index=False)
    sizing.to_csv(ESTIMATED_DIR / "cost_sizing.csv", index=False)
    sens.to_csv(ESTIMATED_DIR / "cost_sensitivity.csv", index=False)
    inst = pl.pricing["instances"]
    summary = {
        "provenance": {
            "capacity": "SIMULATED on MEASURED in-server service times, guard from MEASURED simulator error",
            "sizing_and_cost": "ESTIMATED (hypothetical deployment; laptop CPU, not a cloud instance)",
        },
        "demand_rps": a.demand,
        "calibration": cal,
        "reference_capacities_rps": {
            "offline_knee_b24_MEASURED_offline": round(svc_off.capacity_rps(24), 1),
            "inserver_knee_b24_MEASURED": 557.7,
            "inserver_b24_mu_model": round(policy_throughput(24, svc_in), 1),
        },
        "defaults": {"instance": pl.pricing["default"], "replicas_per_host": 2, "contention_derate": CONTENTION_DERATE},
        "pricing": {
            k: {
                "provider": v.provider,
                "type": v.instance_type,
                "region": v.region,
                "vcpu": v.vcpu,
                "memory_gib": v.memory_gib,
                "hourly_usd": v.hourly_usd,
                "status": v.status,
                "retrieved": v.retrieved,
                "source_url": v.source_url,
            }
            for k, v in inst.items()
        },
        "recommendations": recs,
        "cost_ties": ties,
        "recommendation_rule": "only capacities that passed the fresh-seed re-check are eligible (rule added after "
        "the first full run showed fragile SLA-50 boundaries); ties at the lowest cost are listed in cost_ties",
        "cross_check": xc,
        "quick": a.quick,
    }
    (ESTIMATED_DIR / "cost_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    for sla, r in recs.items():
        for name, v in r.items():
            print(
                f"SLA {sla}: {name:17s} {v['config']:8s} R={v['replicas']:4d} H={v['hosts']:4d} "
                f"${v['monthly_usd']:>10,.2f}/mo p95 {v['p95_ms']} ms"
            )
    print(f"done in {time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
