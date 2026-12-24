"""aiohttp load generator: open loop (seeded arrival trace) and closed loop (N concurrent users).

Open loop: request i is *scheduled* at t0 + arrivals_ms[i] whether or not earlier requests have returned, so a
slow server cannot slow the offered load down (no coordinated omission). Each record keeps both clocks:
  send_lag_ms      actual send − scheduled send (generator quality; gated)
  latency_ms       response − actual send            (what the client experienced)
  latency_sched_ms response − scheduled send         (coordinated-omission-corrected)
Closed loop: each of N users sends, waits for the answer, sends again; throughput is an outcome, not an input.

Outcomes: ok (200) | rejected (503) | error (other HTTP status or 500) | timeout | conn_error (client-side failure).
Overall SLA violation counts late + rejected + error + timeout + conn_error over ALL offered requests; latency
percentiles are computed over served (ok) requests only.

Validity gates (fixed before any measured run; Windows-compatible):
  send_lag_p99_ms ≤ 10        the generator kept to its schedule (one tenth of the 100 ms SLA)
  conn_error_frac ≤ 0.01      failures are the server's, not the client's
  min_available_mb ≥ 2048     no memory pressure during the run
  paging_growth_mb ≤ 50       page file did not grow (Windows: psutil swap.used; sout is always 0)
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import aiohttp
import numpy as np
import pandas as pd
import psutil

from inferopt.profiling.benchmark import _paging_counter_mb

GATES = {"send_lag_p99_ms": 10.0, "conn_error_frac": 0.01, "min_available_mb": 2048.0, "paging_growth_mb": 50.0}
STATUS = ("ok", "rejected", "error", "timeout", "conn_error")


def now_ms() -> float:
    return time.perf_counter() * 1000.0


# ---------------------------------------------------------------- resource monitor


@dataclass
class ResourceMonitor:
    """Samples host and process resources on a background thread every `interval_s`."""

    server_pid: int | None = None
    interval_s: float = 0.5
    samples: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._server = psutil.Process(self.server_pid) if self.server_pid else None
        self._me = psutil.Process()

    def _loop(self) -> None:
        psutil.cpu_percent(None)
        if self._server:
            self._server.cpu_percent(None)
        self._me.cpu_percent(None)
        while not self._stop.wait(self.interval_s):
            s = {
                "t_ms": now_ms(),
                "cpu_sys_pct": psutil.cpu_percent(None),
                "loadgen_cpu_pct": self._me.cpu_percent(None),
                "available_mb": psutil.virtual_memory().available / 2**20,
                "paging_mb": _paging_counter_mb(),
            }
            if self._server:
                try:
                    s["server_cpu_pct"] = self._server.cpu_percent(None)
                    s["server_rss_mb"] = self._server.memory_info().rss / 2**20
                except psutil.Error:
                    pass
            self.samples.append(s)

    def __enter__(self) -> ResourceMonitor:
        self._paging0 = _paging_counter_mb()
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        self._paging1 = _paging_counter_mb()

    def summary(self) -> dict:
        df = pd.DataFrame(self.samples)
        out = {"paging_growth_mb": self._paging1 - self._paging0}
        if df.empty:
            return out
        out.update(
            cpu_sys_pct_mean=df.cpu_sys_pct.mean(),
            loadgen_cpu_pct_mean=df.loadgen_cpu_pct.mean(),
            min_available_mb=df.available_mb.min(),
        )
        if "server_cpu_pct" in df:
            out.update(server_cpu_pct_mean=df.server_cpu_pct.mean(), server_rss_mb_max=df.server_rss_mb.max())
        return out


# ---------------------------------------------------------------- requests


async def _one(session: aiohttp.ClientSession, rec: dict) -> None:
    rec["send_ms"] = now_ms()
    try:
        async with session.post("/infer", json={"seq_len": rec["seq_len"]}) as r:
            if r.status == 200:
                body = await r.json()
                rec.update(status="ok", http=200, **{f"srv_{k}": v for k, v in body.items()})
            else:
                await r.read()
                rec.update(status="rejected" if r.status == 503 else "error", http=r.status)
    except TimeoutError:
        rec.update(status="timeout", http=0)
    except (aiohttp.ClientError, OSError) as exc:
        rec.update(status="conn_error", http=0, err=type(exc).__name__)
    rec["recv_ms"] = now_ms()


def _session(base_url: str, timeout_s: float, limit: int) -> aiohttp.ClientSession:
    conn = aiohttp.TCPConnector(limit=limit, force_close=False)
    return aiohttp.ClientSession(base_url, connector=conn, timeout=aiohttp.ClientTimeout(total=timeout_s))


async def _prewarm(session: aiohttp.ClientSession, n: int = 32) -> None:
    async def hit() -> None:
        async with session.get("/health") as r:
            await r.read()

    await asyncio.gather(*(hit() for _ in range(n)))


async def open_loop(
    base_url: str,
    arrivals_ms: np.ndarray,
    seq_lens: Sequence[int],
    timeout_s: float = 5.0,
    limit: int = 2500,
    events: Sequence[tuple[float, Callable[[aiohttp.ClientSession], object]]] = (),
) -> tuple[list[dict], float]:
    """Replay `arrivals_ms` (relative ms). `events`: (t_ms, async fn(session)) control actions on the same clock."""
    recs = [{"i": i, "seq_len": int(seq_lens[i])} for i in range(len(arrivals_ms))]
    async with _session(base_url, timeout_s, limit) as s:
        await _prewarm(s)
        t0 = now_ms() + 100.0
        tasks, ev = [], sorted(events, key=lambda e: e[0])
        for i, a in enumerate(arrivals_ms):
            target = t0 + float(a)
            while ev and t0 + ev[0][0] <= target:
                t_ev, fn = ev.pop(0)
                d = t0 + t_ev - now_ms()
                if d > 0:
                    await asyncio.sleep(d / 1000.0)
                tasks.append(asyncio.create_task(fn(s)))
            d = target - now_ms()
            if d > 0:
                await asyncio.sleep(d / 1000.0)
            recs[i]["sched_ms"] = target
            tasks.append(asyncio.create_task(_one(s, recs[i])))
        for _, fn in ev:
            tasks.append(asyncio.create_task(fn(s)))
        await asyncio.gather(*tasks)
    return recs, t0


async def closed_loop(
    base_url: str, concurrency: int, duration_s: float, seq_len: Callable[[], int], timeout_s: float = 5.0
) -> tuple[list[dict], float]:
    recs: list[dict] = []
    async with _session(base_url, timeout_s, concurrency + 8) as s:
        await _prewarm(s, min(32, concurrency))
        t0 = now_ms()
        end = t0 + duration_s * 1000.0

        async def user() -> None:
            while now_ms() < end:
                rec = {"i": len(recs), "seq_len": int(seq_len())}
                rec["sched_ms"] = now_ms()
                recs.append(rec)
                await _one(s, rec)

        await asyncio.gather(*(user() for _ in range(concurrency)))
    return recs, t0


# ---------------------------------------------------------------- analysis


def to_frame(recs: list[dict], t0: float) -> pd.DataFrame:
    df = pd.DataFrame(recs)
    for c in ("sched_ms", "send_ms", "recv_ms"):
        df[c] = df[c] - t0
    df["send_lag_ms"] = df.send_ms - df.sched_ms
    df["latency_ms"] = df.recv_ms - df.send_ms
    df["latency_sched_ms"] = df.recv_ms - df.sched_ms
    if "srv_total_ms" in df:
        df["http_overhead_ms"] = df.latency_ms - df.srv_total_ms
    return df


def summarize(df: pd.DataFrame, sla_ms: float, duration_s: float, warm_frac: float = 0.0) -> dict:
    """Metrics for one run. `warm_frac` drops the first fraction of requests (by schedule) from every metric."""
    df = df.sort_values("sched_ms")
    df = df.iloc[int(len(df) * warm_frac) :]
    n = len(df)
    span_s = duration_s * (1.0 - warm_frac)
    ok = df[df.status == "ok"]
    w0, w1 = duration_s * 1000.0 * warm_frac, duration_s * 1000.0
    in_window = int(((df.status == "ok") & (df.recv_ms >= w0) & (df.recv_ms <= w1)).sum())
    lat = ok.latency_ms.to_numpy()
    late = int((lat > sla_ms).sum())
    counts = {s: int((df.status == s).sum()) for s in STATUS}
    out = {
        "offered": n,
        "offered_rps": n / span_s,
        "throughput_rps": in_window / span_s,  # responses completed inside the measurement window
        "served_rps": counts["ok"] / span_s,  # eventually served (includes responses after the window closed)
        "goodput_rps": (counts["ok"] - late) / span_s,
        **{f"{s}_frac": counts[s] / n if n else 0.0 for s in STATUS if s != "ok"},
        "late_frac": late / n if n else 0.0,
        "violation_rate": (n - counts["ok"] + late) / n if n else 0.0,
        "send_lag_p50_ms": float(df.send_lag_ms.median()),
        "send_lag_p99_ms": float(df.send_lag_ms.quantile(0.99)),
    }
    if len(lat):
        for q in (50, 95, 99):
            out[f"p{q}_ms"] = float(np.percentile(lat, q))
        out["p95_sched_ms"] = float(np.percentile(ok.latency_sched_ms, 95))
        for c in ("srv_total_ms", "srv_queue_wait_ms", "srv_exec_ms", "http_overhead_ms"):
            if c in ok:
                out[f"{c[4:] if c.startswith('srv_') else c}_p50"] = float(ok[c].median())
                out[f"{c[4:] if c.startswith('srv_') else c}_p95"] = float(ok[c].quantile(0.95))
        out["server_p50_ms"] = out.pop("total_ms_p50", np.nan)
        out["server_p95_ms"] = out.pop("total_ms_p95", np.nan)
        out["mean_batch"] = float(ok.srv_batch_size.mean())
    return out


def gate(summary: dict, resources: dict) -> tuple[bool, list[str]]:
    reasons = []
    if summary.get("send_lag_p99_ms", np.inf) > GATES["send_lag_p99_ms"]:
        reasons.append(f"send lag p99 {summary['send_lag_p99_ms']:.1f} ms > {GATES['send_lag_p99_ms']:.0f}")
    if summary.get("conn_error_frac", 0.0) > GATES["conn_error_frac"]:
        reasons.append(f"client connection errors {summary['conn_error_frac']:.1%}")
    if resources.get("min_available_mb", np.inf) < GATES["min_available_mb"]:
        reasons.append(f"available RAM fell to {resources['min_available_mb']:.0f} MB")
    if resources.get("paging_growth_mb", 0.0) > GATES["paging_growth_mb"]:
        reasons.append(f"page file grew {resources['paging_growth_mb']:.0f} MB")
    return not reasons, reasons


def fetch_batches(base_url: str, since: int = 0) -> tuple[pd.DataFrame, int]:
    import httpx

    r = httpx.get(f"{base_url}/_admin/batches", params={"since": since}, timeout=30).json()
    return pd.DataFrame(r["batches"]), r["next"]
