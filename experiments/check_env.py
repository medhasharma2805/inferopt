"""Print the host profile and verify every dependency imports. Read-only; safe to run any time.

Usage:  python -m experiments.check_env
"""

from __future__ import annotations

import importlib
import importlib.metadata as md
import platform
import shutil
import sys

import psutil

from inferopt import config

PACKAGES = [
    "torch",
    "fastapi",
    "uvicorn",
    "httptools",
    "pydantic",
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "joblib",
    "psutil",
    "prometheus_client",
    "aiohttp",
    "matplotlib",
    "mlflow",
    "pytest",
    "httpx",
    "yaml",
]


def main() -> int:
    vm = psutil.virtual_memory()
    sw = psutil.swap_memory()
    disk = shutil.disk_usage(config.ROOT)
    print(f"OS        : {platform.platform()}")
    print(
        f"CPU       : {platform.processor()} | physical={psutil.cpu_count(logical=False)} logical={psutil.cpu_count()}"
    )
    print(f"RAM       : total={vm.total / 2**30:.1f} GB available={vm.available / 2**30:.1f} GB")
    print(f"Swap/page : used={sw.used / 2**20:.0f} MB of {sw.total / 2**20:.0f} MB")
    print(f"Disk free : {disk.free / 2**30:.1f} GB")
    print(f"Python    : {sys.version.split()[0]} ({sys.executable})")

    failures = []
    for name in PACKAGES:
        try:
            importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 - report every failure, keep going
            failures.append(f"{name}: {exc}")
    if failures:
        print("IMPORT FAILURES:\n  " + "\n  ".join(failures))
    else:
        print(f"Imports   : all {len(PACKAGES)} OK")

    import torch

    torch.set_num_threads(config.TORCH_THREADS)
    print(
        f"torch     : {md.version('torch')} threads={torch.get_num_threads()} "
        f"cuda={torch.cuda.is_available()} mkldnn={torch.backends.mkldnn.is_available()}"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
