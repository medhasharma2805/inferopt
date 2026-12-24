"""Hybrid-CPU check (MEASURED): the same model batch timed on each half of the logical CPUs.

Usage:  python -m experiments.core_check [--batch 24] [--passes 40]

Why: on the i5-12500H (4 P-cores + 8 E-cores) Windows may schedule the inference threads on either core type. In the
first Phase 5 sweeps the in-server execution time per server process was ~0.75-1.0x OR ~1.4-2.5x the offline profile.
This script tests the hypothesis directly by pinning the process to CPUs 0-7, then 8-15, then all.
Output: data/measured/core_type_check.json
"""

from __future__ import annotations

import argparse
import json
import statistics

import psutil

from inferopt import config


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--passes", type=int, default=40)
    a = ap.parse_args()
    from inferopt.backends.torch_backend import TorchBackend

    be = TorchBackend()
    be.load()
    me = psutil.Process()
    n = psutil.cpu_count()
    half = n // 2
    sets = {
        f"cpus_0_to_{half - 1}": list(range(half)),
        f"cpus_{half}_to_{n - 1}": list(range(half, n)),
        "all_cpus": list(range(n)),
    }
    out = {
        "provenance": "MEASURED",
        "batch_size": a.batch,
        "passes": a.passes,
        "logical_cpus": n,
        "physical_cores": psutil.cpu_count(logical=False),
        "results": {},
    }
    for name, cpus in sets.items():
        me.cpu_affinity(cpus)
        for _ in range(10):
            be.infer([config.MODEL_SEQ_LEN] * a.batch)
        t = [be.infer([config.MODEL_SEQ_LEN] * a.batch) for _ in range(a.passes)]
        out["results"][name] = {
            "mean_ms": statistics.mean(t),
            "median_ms": statistics.median(t),
            "p95_ms": sorted(t)[int(0.95 * len(t)) - 1],
        }
        print(name, {k: round(v, 1) for k, v in out["results"][name].items()})
    me.cpu_affinity(list(range(n)))
    (config.MEASURED_DIR / "core_type_check.json").write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
