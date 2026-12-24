"""Real load sweep (MEASURED): fixed batching policies on the real TorchBackend behind HTTP.

Usage:  D:\\venvs\\inferopt\\Scripts\\python.exe -m experiments.load_sweep [--duration 15] [--repeats 2]

Design (trimmed for the one-day plan; reductions are listed in docs/PROGRESS.md):
  policies     fixed:24:0 (greedy at the measured knee) and fixed:8:5
  poisson      30/50/70/85/95 % of each policy's OFFLINE capacity μ_B = B / E[S(B)], `repeats` repeats with
               different seeds; repeat 1 ascending, repeat 2 descending, so slow host drift is not confused with load
  bursty       MMPP-2 at 50 % and 70 % mean load, both policies
  varlen       fixed:24:0, Poisson 50 % and 70 %, seq_len ~ U{16..112} (mean 64; the profile used 64 only)
  closed loop  fixed:24:0 with 1, 8, 24 and 64 concurrent users
Each run: 15 s, 3 s idle gap, first 10 % of requests dropped as warm-up, validity gates from experiments/loadgen.py.
The server is restarted per policy and warmed up for every batch size before the first run.

Outputs (raw staged on D: during runs, copied into the repo afterwards):
  data/measured/load_sweep.csv                    one row per run, with validity flag and reasons
  data/measured/raw/load_sweep_requests.csv.gz    every request (client and server timings)
  data/measured/raw/load_sweep_batches.csv.gz     every executed batch (in-server exec time)
  data/measured/load_sweep_meta.json              host checks, gates, configuration
"""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import shutil
import time

import numpy as np
import pandas as pd
import psutil

from experiments import loadgen, traffic
from experiments.server import CLIENT_CPUS, RUN_DIR, SERVER_CPUS, ServerProcess, high_res_timer, pin
from inferopt import config
from inferopt.physics.service import ServiceTimeModel
from inferopt.profiling.benchmark import host_gate

SLA_MS = config.DEFAULT_SLA_MS
POLICIES = {"fixed:24:0": (24, 0.0), "fixed:8:5": (8, 5.0)}
LOADS = (0.30, 0.50, 0.70, 0.85, 0.95)
CLOSED = (1, 8, 24, 64)
WARM_FRAC = 0.1


def plan(repeats: int) -> list[dict]:
    runs = []
    for pi, pol in enumerate(POLICIES):
        for r in range(repeats):
            for load in LOADS if r % 2 == 0 else LOADS[::-1]:
                runs.append(
                    dict(
                        policy=pol,
                        pattern="poisson",
                        load=load,
                        repeat=r,
                        seq="fixed64",
                        seed_k=pi * 1000 + r * 100 + int(load * 100),
                    )
                )
        for load in (0.50, 0.70):
            runs.append(
                dict(
                    policy=pol,
                    pattern="bursty",
                    load=load,
                    repeat=0,
                    seq="fixed64",
                    seed_k=pi * 1000 + 500 + int(load * 100),
                )
            )
    for load in (0.50, 0.70):
        runs.append(
            dict(
                policy="fixed:24:0", pattern="poisson", load=load, repeat=0, seq="varlen", seed_k=700 + int(load * 100)
            )
        )
    for c in CLOSED:
        runs.append(
            dict(
                policy="fixed:24:0",
                pattern="closed",
                load=np.nan,
                concurrency=c,
                repeat=0,
                seq="fixed64",
                seed_k=800 + c,
            )
        )
    return runs


def arrivals_for(run: dict, cap: float, duration: float, rng: np.random.Generator) -> np.ndarray:
    if run["pattern"] == "bursty":
        return traffic.mmpp2(run["load"] * cap, duration, rng)
    return traffic.poisson(run["load"] * cap, duration, rng)


def seq_lens_for(run: dict, n: int, rng: np.random.Generator) -> np.ndarray:
    if run["seq"] == "varlen":
        return rng.integers(16, 113, n)
    return np.full(n, config.MODEL_SEQ_LEN)


def wait_idle(url: str, timeout_s: float = 180.0) -> float:
    """Block until the server queue has been empty for 3 polls in a row.

    Needed because a timed-out client does not cancel its request in the server (Starlette does not cancel a handler
    when the client disconnects), so an overloaded run leaves a backlog that would otherwise spill into the next run.
    """
    import httpx

    t0, quiet = time.monotonic(), 0
    while time.monotonic() - t0 < timeout_s:
        q = httpx.get(url + "/stats", timeout=10).json()["queue_len"]
        quiet = quiet + 1 if q == 0 else 0
        if quiet >= 3:
            return time.monotonic() - t0
        time.sleep(0.2)
    raise TimeoutError("server queue did not drain")


def execute(run: dict, srv: ServerProcess, cap: float, duration: float, batch_idx: int):
    rng = np.random.default_rng(config.SEED + run["seed_k"])
    with loadgen.ResourceMonitor(server_pid=srv.pid) as mon:
        if run["pattern"] == "closed":
            recs, t0 = asyncio.run(
                loadgen.closed_loop(srv.url, run["concurrency"], duration, lambda: config.MODEL_SEQ_LEN)
            )
        else:
            arr = arrivals_for(run, cap, duration, rng)
            recs, t0 = asyncio.run(loadgen.open_loop(srv.url, arr, seq_lens_for(run, len(arr), rng)))
    df = loadgen.to_frame(recs, t0)
    batches, nxt = loadgen.fetch_batches(srv.url, batch_idx)
    if not batches.empty:
        batches["t_ms"] -= t0  # perf_counter is system-wide on Windows (QPC), so server and client share the clock
    return df, batches, nxt, mon.summary()


def batch_stats(b: pd.DataFrame, duration: float) -> dict:
    if b.empty:
        return {}
    w = b[(b.t_ms >= duration * 1000 * WARM_FRAC) & (b.t_ms <= duration * 1000)]
    return {
        "batches": len(w),
        "busy_frac_measured": float(w.exec_ms.sum() / (duration * 1000 * (1 - WARM_FRAC))) if len(w) else np.nan,
        "batch_exec_p50_ms": float(w.exec_ms.median()) if len(w) else np.nan,
        "batch_exec_p95_ms": float(w.exec_ms.quantile(0.95)) if len(w) else np.nan,
    }


def resummarize(tag: str = "") -> None:
    """Recompute every run's summary and gate from the raw request file (after a metric definition changes)."""
    runs = pd.read_csv(config.MEASURED_DIR / f"load_sweep{tag}.csv")
    req = pd.read_csv(config.MEASURED_DIR / "raw" / f"load_sweep{tag}_requests.csv.gz")
    out = []
    for _, r in runs.iterrows():
        d = req[req.run_id == r.run_id]
        summ = loadgen.summarize(d, SLA_MS, float(r.duration_s), WARM_FRAC)
        res = {k: r[k] for k in ("min_available_mb", "paging_growth_mb") if k in r}
        ok, reasons = loadgen.gate(summ, res)
        row = r.to_dict()
        row.update(summ, valid=ok, invalid_reasons="; ".join(reasons))
        out.append(row)
    pd.DataFrame(out).to_csv(config.MEASURED_DIR / f"load_sweep{tag}.csv", index=False)
    print(f"re-summarized {len(out)} runs")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=15.0)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--gap", type=float, default=3.0)
    ap.add_argument("--backend", default="torch")
    ap.add_argument("--no-copy", action="store_true", help="smoke runs: keep outputs in the staging dir only")
    ap.add_argument("--resummarize", action="store_true", help="recompute summaries from saved raw data; no runs")
    ap.add_argument("--unpinned", action="store_true", help="let Windows schedule server and client threads freely")
    ap.add_argument("--tag", default="", help="suffix for output file names, e.g. _unpinned")
    a = ap.parse_args()
    if a.resummarize:
        resummarize(a.tag)
        return 0
    server_cpus = "" if a.unpinned else SERVER_CPUS
    pin(None if a.unpinned else CLIENT_CPUS)
    high_res_timer(True)
    svc = ServiceTimeModel.from_csv(config.MEASURED_DIR / "service_profile_cpu.csv")
    pre = host_gate()
    pre["cpu_sys_pct_10s"] = psutil.cpu_percent(interval=2.0)
    batt = psutil.sensors_battery()
    pre["power_plugged"] = bool(batt.power_plugged) if batt else None
    print("pre-check:", pre)
    if not pre["ok"]:
        print("host unsuitable for measurement; stopping before timing runs")
        return 2
    out_dir = RUN_DIR / "phase5"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = plan(a.repeats)
    rows, all_req, all_bat = [], [], []
    t_start = time.time()
    for pol in POLICIES:
        b, w = POLICIES[pol]
        cap = svc.capacity_rps(b)
        todo = [r for r in runs if r["policy"] == pol]
        with ServerProcess(pol, backend=a.backend, cpus=server_cpus) as srv:
            batch_idx = loadgen.fetch_batches(srv.url, 0)[1]  # skip warm-up batches
            for run in todo:
                run_id = len(rows)
                drain_s = wait_idle(srv.url)
                batch_idx = loadgen.fetch_batches(srv.url, batch_idx)[1]  # skip batches that drained a backlog
                df, bat, batch_idx, res = execute(run, srv, cap, a.duration, batch_idx)
                summ = loadgen.summarize(df, SLA_MS, a.duration, WARM_FRAC)
                ok, reasons = loadgen.gate(summ, res)
                row = {
                    "run_id": run_id,
                    **run,
                    "max_batch": b,
                    "max_wait_ms": w,
                    "capacity_offline_rps": cap,
                    "duration_s": a.duration,
                    "pre_run_drain_s": round(drain_s, 2),
                    **summ,
                    **batch_stats(bat, a.duration),
                    **res,
                    "valid": ok,
                    "invalid_reasons": "; ".join(reasons),
                }
                rows.append(row)
                df["run_id"], bat["run_id"] = run_id, run_id
                all_req.append(df)
                all_bat.append(bat)
                print(
                    f"[{run_id:2d}] {pol:11s} {run['pattern']:7s} load={run.get('load')} "
                    f"c={run.get('concurrency', '')} offered={summ['offered_rps']:.0f} "
                    f"thr={summ['throughput_rps']:.0f} p95={summ.get('p95_ms', np.nan):.1f} "
                    f"rej={summ['rejected_frac']:.3f} to={summ['timeout_frac']:.3f} "
                    f"lag99={summ['send_lag_p99_ms']:.2f} "
                    f"valid={ok} {'; '.join(reasons)}",
                    flush=True,
                )
                time.sleep(a.gap)
    pd.DataFrame(rows).to_csv(out_dir / "load_sweep.csv", index=False)
    pd.concat(all_req).to_csv(out_dir / "load_sweep_requests.csv.gz", index=False)
    pd.concat(all_bat).to_csv(out_dir / "load_sweep_batches.csv.gz", index=False)
    meta = {
        "provenance": f"MEASURED ({a.backend} backend over HTTP on localhost; client and server on the same host)",
        "host": {"platform": platform.platform(), "cpu": platform.processor(), "torch_threads": config.TORCH_THREADS},
        "pre_check": pre,
        "gates": loadgen.GATES,
        "sla_ms": SLA_MS,
        "duration_s": a.duration,
        "repeats": a.repeats,
        "warm_frac": WARM_FRAC,
        "server_cpus": server_cpus or "unpinned",
        "client_cpus": "unpinned" if a.unpinned else CLIENT_CPUS,
        "drain_guard": True,
        "wall_s": round(time.time() - t_start, 1),
        "runs": len(rows),
        "valid_runs": int(sum(r["valid"] for r in rows)),
    }
    (out_dir / "load_sweep_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    if a.no_copy:
        print(json.dumps(meta, indent=2, default=str))
        return 0
    raw = config.MEASURED_DIR / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    t = a.tag
    shutil.copy2(out_dir / "load_sweep.csv", config.MEASURED_DIR / f"load_sweep{t}.csv")
    shutil.copy2(out_dir / "load_sweep_meta.json", config.MEASURED_DIR / f"load_sweep{t}_meta.json")
    for f in ("requests", "batches"):
        shutil.copy2(out_dir / f"load_sweep_{f}.csv.gz", raw / f"load_sweep{t}_{f}.csv.gz")
    print(json.dumps(meta, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
