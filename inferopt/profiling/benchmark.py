"""Service-time profile + roofline for the model under test (all results MEASURED on this host).

Usage:  python -m inferopt.profiling.benchmark --device cpu [--passes 150] [--warmup 15] [--force]

Outputs
  data/measured/service_profile_{device}.csv   every timed pass: batch_size, pass_idx, exec_ms
  data/measured/roofline_{device}.json         host + config, peak FLOP/s, bandwidth, per-batch stats and roofline

The host gate, statistics and knee code here do not import torch, so they can be unit-tested without it.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import shutil
import sys
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any

import numpy as np
import psutil

from inferopt import config
from inferopt.physics import roofline as rl

# ---------------------------------------------------------------- host gate (torch-free)


def _paging_counter_mb() -> float:
    """Paging metric that grows when the host pages.

    Linux/macOS: cumulative bytes swapped out (`sout`). Windows: `sout` is always 0, so use page-file bytes in use.
    """
    swap = psutil.swap_memory()
    value = swap.used if sys.platform.startswith("win") else swap.sout
    return value / 2**20


def host_gate(
    window_s: float = config.GATE_WINDOW_S,
    max_growth_mb: float = config.GATE_MAX_SWAP_GROWTH_MB,
    min_available_mb: float = config.GATE_MIN_AVAILABLE_MB,
    min_disk_free_gb: float = 1.0,
    paging_mb: Callable[[], float] = _paging_counter_mb,
    available_mb: Callable[[], float] = lambda: psutil.virtual_memory().available / 2**20,
    disk_free_gb: Callable[[], float] = lambda: shutil.disk_usage(config.ROOT).free / 2**30,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Refuse to measure while the host is paging, short on RAM or short on disk.

    Gates on paging *growth* over a window, not on total swap: swap stays allocated long after the pressure is gone.
    """
    start = paging_mb()
    sleep(window_s)
    growth = paging_mb() - start
    avail = available_mb()
    disk = disk_free_gb()
    reasons = []
    if growth > max_growth_mb:
        reasons.append(f"paging grew {growth:.0f} MB in {window_s:.0f} s (limit {max_growth_mb:.0f})")
    if avail < min_available_mb:
        reasons.append(f"available RAM {avail:.0f} MB < {min_available_mb:.0f} MB")
    if disk < min_disk_free_gb:
        reasons.append(f"disk free {disk:.1f} GB < {min_disk_free_gb:.1f} GB")
    return {
        "ok": not reasons,
        "reasons": reasons,
        "paging_growth_mb": round(growth, 1),
        "available_mb": round(avail, 0),
        "disk_free_gb": round(disk, 2),
        "window_s": window_s,
    }


# ---------------------------------------------------------------- statistics (torch-free)


def summarize(samples: dict[int, Sequence[float]]) -> list[dict[str, float]]:
    """Per-batch-size latency statistics and throughput from raw per-pass times (ms)."""
    rows = []
    for b in sorted(samples):
        x = np.asarray(samples[b], dtype=float)
        mean = float(x.mean())
        std = float(x.std(ddof=1)) if len(x) > 1 else 0.0
        rows.append(
            {
                "batch_size": b,
                "n": int(len(x)),
                "mean_ms": mean,
                "median_ms": float(np.median(x)),
                "p95_ms": float(np.percentile(x, 95)),
                "p99_ms": float(np.percentile(x, 99)),
                "min_ms": float(x.min()),
                "max_ms": float(x.max()),
                "std_ms": std,
                "cv": std / mean if mean > 0 else float("nan"),
                "throughput_rps": b / mean * 1000.0,  # capacity b / E[S(b)] at back-to-back execution
            }
        )
    return rows


def capacity_knee(rows: list[dict[str, float]]) -> int:
    """Batch size with the highest capacity b / E[S(b)]."""
    return int(max(rows, key=lambda r: r["throughput_rps"])["batch_size"])


# ---------------------------------------------------------------- torch measurements


def measure_peak_gflops(n: int = 2048, reps: int = 10) -> float:
    """fp32 matmul peak with the configured thread count: median of `reps` timed 2048x2048 matmuls."""
    import torch

    a = torch.randn(n, n)
    b = torch.randn(n, n)
    for _ in range(3):
        torch.mm(a, b)
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        torch.mm(a, b)
        times.append(time.perf_counter() - t0)
    return 2.0 * n**3 / float(np.median(times)) / 1e9


def measure_bandwidth_gbs(megabytes: int = 64, reps: int = 20) -> float:
    """Copy bandwidth of an initialised buffer: (read + write) bytes / median copy time.

    Both buffers are written before timing: an untouched `torch.empty` buffer has no physical pages yet, so the first
    copy would measure page faults, not memory bandwidth.
    """
    import torch

    numel = megabytes * 2**20 // 4
    src = torch.ones(numel)
    dst = torch.zeros(numel)
    for _ in range(3):
        dst.copy_(src)
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        dst.copy_(src)
        times.append(time.perf_counter() - t0)
    return 2.0 * numel * 4 / float(np.median(times)) / 1e9


def count_flops(model: Any, batch_size: int, seq_len: int) -> int:
    """Matmul FLOPs of one forward pass, counted in grad mode.

    In inference mode, TransformerEncoderLayer takes a fused fast path whose ops the FLOP counter cannot see (it
    reports 0). Grad mode forces the regular path; the matmul arithmetic is identical.
    """
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    tokens = torch.randint(1, config.MODEL_VOCAB, (batch_size, seq_len))
    with torch.enable_grad(), FlopCounterMode(display=False) as counter:
        model(tokens)
    return int(counter.get_total_flops())


def count_bytes(model: Any, batch_size: int, seq_len: int) -> int:
    """Bytes read + written by every non-view op of one forward pass (operands + results, regular path).

    This assumes nothing is reused from cache, so it *overestimates* DRAM traffic and the AI built on it is a
    conservative lower bound.
    """
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_flatten

    class _ByteCounter(TorchDispatchMode):
        def __init__(self) -> None:
            super().__init__()
            self.total = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # noqa: ANN001
            out = func(*args, **(kwargs or {}))
            if not getattr(func, "is_view", False):
                for t in tree_flatten((args, kwargs, out))[0]:
                    if isinstance(t, torch.Tensor):
                        self.total += t.numel() * t.element_size()
            return out

    tokens = torch.randint(1, config.MODEL_VOCAB, (batch_size, seq_len))
    counter = _ByteCounter()
    with torch.enable_grad(), counter:
        model(tokens)
    return int(counter.total)


def activation_mb_estimate(batch_size: int, seq_len: int) -> float:
    """ESTIMATED peak live activation memory of one encoder layer (fp32): attention scores, FF hidden, ~6 d-wide
    tensors. Used as the controller's memory-budget proxy; process RSS is recorded alongside as the MEASURED value."""
    d, h, ff = config.MODEL_D_MODEL, config.MODEL_N_HEADS, config.MODEL_FF_DIM
    floats = batch_size * seq_len * (h * seq_len + ff + 6 * d)
    return floats * 4 / 2**20


def host_info() -> dict[str, Any]:
    import torch

    vm = psutil.virtual_memory()
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cpus": psutil.cpu_count(),
        "ram_gb": round(vm.total / 2**30, 1),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "mkldnn": bool(torch.backends.mkldnn.is_available()),
    }


def run(device: str, passes: int, warmup: int, seq_len: int, force: bool) -> int:
    from inferopt.backends.torch_backend import TorchBackend

    config.MEASURED_DIR.mkdir(parents=True, exist_ok=True)
    gate = host_gate()
    print(f"host gate: {gate}")
    if not gate["ok"] and not force:
        print("REFUSING to measure: " + "; ".join(gate["reasons"]) + ". Fix the host or pass --force.")
        return 2

    backend = TorchBackend(device=device)
    backend.load()
    paging_start = _paging_counter_mb()
    started = datetime.now(UTC).isoformat(timespec="seconds")

    samples: dict[int, list[float]] = {}
    rss_mb: dict[int, float] = {}
    for b in config.BENCH_BATCH_SIZES:
        lens = [seq_len] * b
        for _ in range(warmup):
            backend.infer(lens)
        samples[b] = [backend.infer(lens) for _ in range(passes)]
        rss_mb[b] = backend.device_memory_bytes() / 2**20
        s = summarize({b: samples[b]})[0]
        print(
            f"  b={b:>3}  median={s['median_ms']:8.2f} ms  p95={s['p95_ms']:8.2f}  cv={s['cv']:.3f}  "
            f"thr={s['throughput_rps']:8.1f} req/s"
        )
    paging_growth = _paging_counter_mb() - paging_start

    csv_path = config.MEASURED_DIR / f"service_profile_{device}.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["device", "batch_size", "seq_len", "pass_idx", "exec_ms"])
        for b, xs in samples.items():
            for i, ms in enumerate(xs):
                w.writerow([device, b, seq_len, i, f"{ms:.4f}"])

    print("roofline: measuring peak FLOP/s and bandwidth ...")
    peak = measure_peak_gflops()
    bw = measure_bandwidth_gbs()
    rows = summarize(samples)
    for r in rows:
        b = r["batch_size"]
        flops = count_flops(backend.model, b, seq_len)
        nbytes = count_bytes(backend.model, b, seq_len)
        ai = rl.arithmetic_intensity(flops, nbytes)
        achieved = flops / (r["median_ms"] / 1000.0) / 1e9
        r.update(
            flops=flops,
            bytes=nbytes,
            arithmetic_intensity=ai,
            achieved_gflops=achieved,
            attainable_gflops=rl.attainable_gflops(ai, peak, bw),
            bound=rl.bound(ai, peak, bw),
            roofline_efficiency=rl.efficiency(achieved, ai, peak, bw),
            rss_mb=rss_mb[b],
            activation_mb_est=activation_mb_estimate(b, seq_len),
        )

    result = {
        "provenance": "MEASURED",
        "started_utc": started,
        "device": device,
        "host": host_info(),
        "config": {
            "batch_sizes": list(config.BENCH_BATCH_SIZES),
            "warmup": warmup,
            "passes": passes,
            "seq_len": seq_len,
            "model": {
                "d_model": config.MODEL_D_MODEL,
                "heads": config.MODEL_N_HEADS,
                "ff": config.MODEL_FF_DIM,
                "layers": config.MODEL_N_LAYERS,
                "vocab": config.MODEL_VOCAB,
            },
        },
        "gate_before": gate,
        "paging_growth_during_run_mb": round(paging_growth, 1),
        "peak_gflops": peak,
        "bandwidth_gbs": bw,
        "ridge_point_flop_per_byte": rl.ridge_point(peak, bw),
        "capacity_knee_batch": capacity_knee(rows),
        "per_batch": rows,
    }
    json_path = config.MEASURED_DIR / f"roofline_{device}.json"
    json_path.write_text(json.dumps(result, indent=2))
    print(
        f"peak={peak:.1f} GFLOP/s  bandwidth={bw:.1f} GB/s  knee=b{result['capacity_knee_batch']}  "
        f"paging growth during run={paging_growth:.0f} MB"
    )
    print(f"wrote {csv_path} and {json_path}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    p.add_argument("--passes", type=int, default=config.BENCH_PASSES)
    p.add_argument("--warmup", type=int, default=config.BENCH_WARMUP)
    p.add_argument("--seq-len", type=int, default=config.MODEL_SEQ_LEN)
    p.add_argument("--force", action="store_true", help="measure even if the host gate fails (results flagged)")
    a = p.parse_args(argv)
    return run(a.device, a.passes, a.warmup, a.seq_len, a.force)


if __name__ == "__main__":
    raise SystemExit(main())
