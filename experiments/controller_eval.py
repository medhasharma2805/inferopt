"""Controller evaluation on identical seeded traces.

Usage:  python -m experiments.controller_eval --mode sim       [--sla 100] [--duration 20]   SIMULATED
        python -m experiments.controller_eval --mode real      [--sla 100] [--duration 20]   MEASURED (real server)
        python -m experiments.controller_eval --mode fix-check                                SIMULATED, unseen traces

--mode real replays the SAME seeded traces (same seeds, same duration) against experiments/server.py with the real
TorchBackend, restarting the server for every (trace, policy) so the adaptive controller starts from the same state.
The `degraded` trace's slowdown is INJECTED (extra sleep on the inference thread, factor 1.6 in the middle third).
Server pinned to the P-cores and load generator to the E-cores (experiments/server.py SERVER_CPUS / CLIENT_CPUS).

--mode fix-check judges the Phase 5 candidate fix (ControllerConfig.own_batch="exact") on traces that were never used
in Phase 4 or in the real evaluation (different seeds, slowdown factors, windows and load levels).
Adoption rule, fixed before running: adopt only if, on the unseen traces, (a) adaptive_exact keeps p95 ≤ SLA on EVERY
trace and (b) its mean violation rate is lower than adaptive's. Otherwise keep the spec formula as the default.

Metrics per (trace, policy), counted over ALL offered requests:
  violation_rate   (late + rejected + errored + timed out) / offered
  goodput_rps      requests served within the SLA per second
  p50/p95/p99      over served requests only (rejections are reported separately, never hidden)
  overload_floor   1 − capacity / offered: the least any policy must shed or delay when offered > capacity
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from experiments import traffic
from inferopt import config
from inferopt.physics.service import ServiceTimeModel
from inferopt.serving.policies import (
    AdaptiveBatchController,
    ControllerConfig,
    FixedPolicy,
    NaiveUtilizationPolicy,
    load_activation_mb,
)
from inferopt.simulation.simulator import REJECTED, SimClock, simulate_policy


def traces(capacity_rps: float, duration_s: float, seed: int) -> dict[str, tuple[np.ndarray, object]]:
    """name -> (arrivals_ms, service_scale or None). Each trace has its own fixed seed."""

    def rng(k: int) -> np.random.Generator:
        return np.random.default_rng(seed + k)

    third = duration_s / 3
    out: dict[str, tuple[np.ndarray, object]] = {}
    for k, frac in enumerate((0.30, 0.60, 0.85, 1.10)):
        out[f"steady_{int(frac * 100)}"] = (traffic.poisson(frac * capacity_rps, duration_s, rng(k)), None)
    out["step_30_85_30"] = (
        traffic.piecewise(
            [(0.30 * capacity_rps, third), (0.85 * capacity_rps, third), (0.30 * capacity_rps, third)], rng(10)
        ),
        None,
    )
    out["bursty"] = (traffic.mmpp2(0.55 * capacity_rps, duration_s, rng(11)), None)
    out["bursty_heavy"] = (traffic.mmpp2(0.80 * capacity_rps, duration_s, rng(12)), None)
    lo, hi = third * 1000.0, 2 * third * 1000.0
    out["degraded"] = (
        traffic.poisson(0.80 * capacity_rps, duration_s, rng(13)),
        lambda t: 1.6 if lo <= t < hi else 1.0,
    )
    return out


def policies(svc: ServiceTimeModel, sla_ms: float, activation: dict[int, float] | None, clock: SimClock) -> dict:
    knee = AdaptiveBatchController(svc, ControllerConfig(sla_ms=sla_ms), activation, clock).knee
    out = {f"fixed_b{b}": FixedPolicy(b, 5.0) for b in (1, 4, 8, 16, 32)}
    out["greedy_64"] = FixedPolicy(64, 0.0)
    out[f"greedy_knee_b{knee}"] = FixedPolicy(knee, 0.0)
    out["adaptive"] = AdaptiveBatchController(svc, ControllerConfig(sla_ms=sla_ms), activation, clock)
    out["adaptive_nocal"] = AdaptiveBatchController(
        svc, ControllerConfig(sla_ms=sla_ms, ewma_alpha=0.0), activation, clock
    )
    out["naive_rho75"] = NaiveUtilizationPolicy(svc, clock)
    return out


def score(res, sla_ms: float, duration_s: float, capacity_rps: float) -> dict:
    offered = len(res.arrivals_ms)
    served = res.status != REJECTED
    lat = res.latency_ms[served]
    late = int((lat > sla_ms).sum())
    rejected = int((~served).sum())
    within = int((lat <= sla_ms).sum())
    offered_rps = offered / duration_s
    return {
        "offered": offered,
        "offered_rps": offered_rps,
        "accepted_rps": float(served.sum() / duration_s),
        "rejected_frac": rejected / offered if offered else 0.0,
        "late_frac": late / offered if offered else 0.0,
        "violation_rate": (late + rejected) / offered if offered else 0.0,  # errors/timeouts: none in simulation
        "goodput_rps": within / duration_s,
        "p50_ms": float(np.percentile(lat, 50)) if len(lat) else float("nan"),
        "p95_ms": float(np.percentile(lat, 95)) if len(lat) else float("nan"),
        "p99_ms": float(np.percentile(lat, 99)) if len(lat) else float("nan"),
        "mean_batch": float(np.mean(res.batch_sizes)) if res.batch_sizes else float("nan"),
        "overload_floor": max(0.0, 1.0 - capacity_rps / offered_rps) if offered_rps else 0.0,
    }


REAL_TRACES = ("steady_60", "steady_110", "step_30_85_30", "bursty", "bursty_heavy", "degraded")
SLOWDOWN = 1.6


def real_policies(knee: int, sla_ms: float) -> dict[str, str]:
    return {
        "fixed_b8": "fixed:8:5",
        "greedy_64": "fixed:64:0",
        f"greedy_knee_b{knee}": f"fixed:{knee}:0",
        "adaptive": f"adaptive:{sla_ms:g}",
    }


def run_real(sla_ms: float, duration_s: float, seed: int, extra: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """MEASURED. extra: {policy_name: [trace names]} for diagnostic runs (e.g. adaptive_exact)."""
    import asyncio
    import time

    import httpx

    from experiments import loadgen
    from experiments.server import CLIENT_CPUS, RUN_DIR, SERVER_CPUS, ServerProcess, high_res_timer, pin

    pin(CLIENT_CPUS)  # server on the P-cores, load generator on the E-cores (see experiments/core_check.py)
    high_res_timer(True)
    svc = ServiceTimeModel.from_csv(config.MEASURED_DIR / "service_profile_cpu.csv")
    _, cap = svc.best_capacity()
    knee = AdaptiveBatchController(svc, ControllerConfig(sla_ms=sla_ms)).knee
    mv = config.MEASURED_DIR / "model_validation_summary.json"
    cap_srv = json.loads(mv.read_text())["inserver_capacity"]["capacity_rps"] if mv.exists() else float("nan")
    specs = real_policies(knee, sla_ms)
    jobs = [(t, n, specs[n]) for t in REAL_TRACES for n in specs]
    for name, tr in (extra or {}).items():
        jobs += [(t, name, f"{name}:{sla_ms:g}") for t in tr]
    all_traces = traces(cap, duration_s, seed)
    third = duration_s * 1000.0 / 3
    rows, raw = [], []
    out = RUN_DIR / "phase5"
    out.mkdir(parents=True, exist_ok=True)
    for tname, pname, spec in jobs:
        arr, _ = all_traces[tname]
        events = []
        if tname == "degraded":

            async def slow(s, f=SLOWDOWN):
                async with s.post("/_admin/slowdown", params={"factor": f}) as r:
                    await r.read()

            async def fast(s):
                async with s.post("/_admin/slowdown", params={"factor": 1.0}) as r:
                    await r.read()

            events = [(third, slow), (2 * third, fast)]
        with ServerProcess(spec, cpus=SERVER_CPUS) as srv:
            with loadgen.ResourceMonitor(server_pid=srv.pid) as mon:
                recs, t0 = asyncio.run(
                    loadgen.open_loop(srv.url, arr, [config.MODEL_SEQ_LEN] * len(arr), events=events)
                )
            state = httpx.get(srv.url + "/stats", timeout=10).json()["policy"]
        df = loadgen.to_frame(recs, t0)
        summ = loadgen.summarize(df, sla_ms, duration_s, warm_frac=0.0)
        res = mon.summary()
        ok, reasons = loadgen.gate(summ, res)
        row = {
            "mode": "real",
            "trace": tname,
            "policy": pname,
            "spec": spec,
            "sla_ms": sla_ms,
            **summ,
            **res,
            "overload_floor_offline_cap": max(0.0, 1 - cap / summ["offered_rps"]),
            "overload_floor_inserver_cap": max(0.0, 1 - cap_srv / summ["offered_rps"])
            if cap_srv == cap_srv
            else np.nan,
            "final_slowdown": state.get("slowdown", np.nan),
            "valid": ok,
            "invalid_reasons": "; ".join(reasons),
        }
        if tname == "degraded":  # the middle third, where the host is slowed
            mid = df[(df.sched_ms >= third) & (df.sched_ms < 2 * third)]
            m_ok = mid[mid.status == "ok"]
            row["mid_rejected_frac"] = float((mid.status == "rejected").mean())
            row["mid_late_frac"] = float((m_ok.latency_ms > sla_ms).sum() / len(mid)) if len(mid) else np.nan
            row["mid_floor_inserver_cap"] = max(0.0, 1 - (cap_srv / SLOWDOWN) / (len(mid) / (third / 1000.0)))
        rows.append(row)
        df["trace"], df["policy"] = tname, pname
        raw.append(df)
        print(
            f"{tname:14s} {pname:16s} off={summ['offered_rps']:.0f} good={summ['goodput_rps']:.0f} "
            f"p95={summ.get('p95_ms', float('nan')):.1f} rej={summ['rejected_frac']:.3f} "
            f"viol={summ['violation_rate']:.3f} to={summ['timeout_frac']:.3f} valid={ok} {'; '.join(reasons)}",
            flush=True,
        )
        time.sleep(2.0)
    pd.concat(raw).to_csv(out / "controller_eval_real_requests.csv.gz", index=False)
    return pd.DataFrame(rows)


def replay_slowdown(df: pd.DataFrame, svc: ServiceTimeModel, alpha: float = 0.05, bounds=(0.5, 20.0)) -> pd.Series:
    """Recompute the controller's EWMA slowdown from per-request server timings (same formula, same inputs).

    Requests of one batch share (srv_exec_ms, srv_batch_size); batches are replayed in completion order.
    Returns the slowdown after each batch, indexed by the batch's completion time (client clock, ms).
    """
    ok = df[df.status == "ok"]
    b = ok.groupby(["srv_exec_ms", "srv_batch_size"]).recv_ms.min().reset_index().sort_values("recv_ms")
    s, out = 1.0, []
    for e, k in zip(b.srv_exec_ms, b.srv_batch_size, strict=True):
        s = min(bounds[1], max(bounds[0], (1 - alpha) * s + alpha * e / svc.mean_ms(int(k))))
        out.append(s)
    return pd.Series(out, index=b.recv_ms.to_numpy())


def add_replayed_slowdown(rows: pd.DataFrame, raw: pd.DataFrame, duration_s: float) -> pd.DataFrame:
    svc = ServiceTimeModel.from_csv(config.MEASURED_DIR / "service_profile_cpu.csv")
    third = duration_s * 1000.0 / 3
    for i, r in rows.iterrows():
        if not str(r.policy).startswith("adaptive"):
            continue
        sd = replay_slowdown(raw[(raw.trace == r.trace) & (raw.policy == r.policy)], svc)
        rows.loc[i, "slowdown_final_replayed"] = sd.iloc[-1]
        rows.loc[i, "slowdown_mean_replayed"] = sd.mean()
        rows.loc[i, "slowdown_mid_third_replayed"] = sd[(sd.index >= third) & (sd.index < 2 * third)].mean()
    return rows


def unseen_traces(capacity_rps: float, duration_s: float, seed: int) -> dict[str, tuple[np.ndarray, object]]:
    """Fix-check traces: new seeds, slowdown factors, windows and load levels (none used before)."""

    def rng(k: int) -> np.random.Generator:
        return np.random.default_rng(seed + 5000 + k)

    def window(f: float, a: float, b: float):
        lo, hi = a * duration_s * 1000.0, b * duration_s * 1000.0
        return lambda t: f if lo <= t < hi else 1.0

    c, out = capacity_rps, {}
    for k, (load, f, a, b) in enumerate(
        [(0.7, 1.4, 0.2, 0.6), (0.6, 1.8, 0.4, 0.9), (0.9, 1.3, 0.0, 0.5), (0.5, 2.2, 0.3, 0.7), (0.75, 1.6, 0.5, 1.0)]
    ):
        out[f"slow{f}_load{int(load * 100)}"] = (traffic.poisson(load * c, duration_s, rng(k)), window(f, a, b))
    for k, load in enumerate((1.05, 1.2, 1.4)):
        out[f"overload_{int(load * 100)}"] = (traffic.poisson(load * c, duration_s, rng(20 + k)), None)
    out["bursty_90"] = (traffic.mmpp2(0.9 * c, duration_s, rng(30)), None)
    out["bursty_65_slow1.5"] = (traffic.mmpp2(0.65 * c, duration_s, rng(31)), window(1.5, 0.25, 0.75))
    third = duration_s / 3
    out["step_40_100_40"] = (traffic.piecewise([(0.4 * c, third), (1.0 * c, third), (0.4 * c, third)], rng(40)), None)
    return out


def run_fix_check(sla_ms: float, duration_s: float, seed: int) -> pd.DataFrame:
    svc = ServiceTimeModel.from_csv(config.MEASURED_DIR / "service_profile_cpu.csv")
    roof = config.MEASURED_DIR / "roofline_cpu.json"
    activation = load_activation_mb(roof) if roof.exists() else None
    _, cap = svc.best_capacity()
    rows = []
    for tname, (arr, scale) in unseen_traces(cap, duration_s, seed).items():
        for pname, own in (("adaptive", "knee"), ("adaptive_exact", "exact")):
            clock = SimClock()
            pol = AdaptiveBatchController(svc, ControllerConfig(sla_ms=sla_ms, own_batch=own), activation, clock)
            res = simulate_policy(arr, pol, svc, clock=clock, seed=seed + 7, service_scale=scale)
            rows.append(
                {
                    "mode": "sim_unseen",
                    "trace": tname,
                    "policy": pname,
                    "sla_ms": sla_ms,
                    **score(res, sla_ms, duration_s, cap),
                    "final_slowdown": pol.slowdown,
                }
            )
    return pd.DataFrame(rows)


def run_sim(sla_ms: float, duration_s: float, seed: int, device: str = "cpu") -> pd.DataFrame:
    svc = ServiceTimeModel.from_csv(config.MEASURED_DIR / f"service_profile_{device}.csv")
    roof = config.MEASURED_DIR / f"roofline_{device}.json"
    activation = load_activation_mb(roof) if roof.exists() else None
    _, cap = svc.best_capacity()
    rows = []
    for tname, (arr, scale) in traces(cap, duration_s, seed).items():
        clock = SimClock()
        for pname, pol in policies(svc, sla_ms, activation, clock).items():
            res = simulate_policy(arr, pol, svc, clock=clock, seed=seed, service_scale=scale)
            row = {
                "mode": "sim",
                "trace": tname,
                "policy": pname,
                "sla_ms": sla_ms,
                **score(res, sla_ms, duration_s, cap),
            }
            if hasattr(pol, "slowdown"):
                row["final_slowdown"] = pol.slowdown
            if hasattr(pol, "switches"):
                row["batch_switches"] = pol.switches
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["sim", "real", "fix-check", "replay-slowdown"], default="sim")
    p.add_argument("--sla", type=float, default=config.DEFAULT_SLA_MS)
    p.add_argument("--duration", type=float, default=20.0)
    p.add_argument("--with-exact", action="store_true", help="real mode: also run adaptive_exact (diagnostic)")
    a = p.parse_args()
    if a.mode == "fix-check":
        df = run_fix_check(a.sla, a.duration, config.SEED)
        df.to_csv(config.SIMULATED_DIR / "controller_fix_unseen.csv", index=False)
        piv = df.pivot_table(index="trace", columns="policy", values=["violation_rate", "p95_ms", "rejected_frac"])
        print(piv.round(3).to_string())
        g = df.groupby("policy")
        adopt = bool(
            (df[df.policy == "adaptive_exact"].p95_ms <= a.sla).all()
            and g.violation_rate.mean()["adaptive_exact"] < g.violation_rate.mean()["adaptive"]
        )
        verdict = {
            "provenance": "SIMULATED (unseen traces)",
            "mean_violation": g.violation_rate.mean().round(4).to_dict(),
            "max_p95_ms": g.p95_ms.max().round(1).to_dict(),
            "adopt_exact": adopt,
        }
        (config.SIMULATED_DIR / "controller_fix_unseen.json").write_text(json.dumps(verdict, indent=2))
        print(json.dumps(verdict, indent=2))
        return 0
    if a.mode == "replay-slowdown":  # post-process saved real runs (no new measurements)
        rows = pd.read_csv(config.MEASURED_DIR / "controller_eval_real.csv")
        raw = pd.read_csv(config.MEASURED_DIR / "raw" / "controller_eval_real_requests.csv.gz")
        rows = add_replayed_slowdown(rows, raw, a.duration)
        rows.to_csv(config.MEASURED_DIR / "controller_eval_real.csv", index=False)
        print(
            rows[rows.policy.str.startswith("adaptive")][
                ["trace", "policy", "slowdown_final_replayed", "slowdown_mean_replayed", "slowdown_mid_third_replayed"]
            ]
            .round(3)
            .to_string(index=False)
        )
        return 0
    if a.mode == "real":
        extra = {"adaptive_exact": ["steady_110", "degraded", "bursty"]} if a.with_exact else None
        df = run_real(a.sla, a.duration, config.SEED, extra)
        from experiments.server import RUN_DIR as _rd

        df = add_replayed_slowdown(df, pd.read_csv(_rd / "phase5" / "controller_eval_real_requests.csv.gz"), a.duration)
        out = config.MEASURED_DIR / "controller_eval_real.csv"
        df.to_csv(out, index=False)
        import shutil

        from experiments.server import RUN_DIR

        (config.MEASURED_DIR / "raw").mkdir(parents=True, exist_ok=True)
        shutil.copy2(
            RUN_DIR / "phase5" / "controller_eval_real_requests.csv.gz",
            config.MEASURED_DIR / "raw" / "controller_eval_real_requests.csv.gz",
        )
        print(
            df[["trace", "policy", "offered_rps", "goodput_rps", "p95_ms", "rejected_frac", "violation_rate", "valid"]]
            .round(3)
            .to_string(index=False)
        )
        print(f"wrote {out}")
        return 0
    df = run_sim(a.sla, a.duration, config.SEED)
    out = config.SIMULATED_DIR / "controller_eval_sim.csv"
    df.to_csv(out, index=False)
    meta = {
        "provenance": "SIMULATED (measured service times)",
        "sla_ms": a.sla,
        "duration_s": a.duration,
        "seed": config.SEED,
        "rows": len(df),
    }
    (config.SIMULATED_DIR / "controller_eval_sim_meta.json").write_text(json.dumps(meta, indent=2))
    cols = [
        "trace",
        "policy",
        "offered_rps",
        "accepted_rps",
        "rejected_frac",
        "late_frac",
        "violation_rate",
        "goodput_rps",
        "p95_ms",
        "mean_batch",
    ]
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(df[cols].round(3).to_string(index=False))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
