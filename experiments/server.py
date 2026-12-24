"""Experiment server: the production app (inferopt.serving.app) plus measurement hooks, run in its own process.

Usage (PowerShell):
    D:\\venvs\\inferopt\\Scripts\\python.exe -m experiments.server --backend torch --policy fixed:24:0 --port 8100

What it adds on top of `create_app` (only under /_admin, never in the production app):
  - InstrumentedBackend: records every batch (perf_counter time, size, max seq_len, exec ms) and can inject a
    slowdown factor; warms the model up for every batch size before the server reports healthy.
  - GET  /_admin/batches?since=i   every batch record since index i
  - POST /_admin/slowdown?factor=f injected slowdown (1.0 = none). Used only by the `degraded` controller trace and
    labelled INJECTED in results: the extra time is real sleep on the inference thread, so the server sees a slower
    host.
  - POST /_admin/shutdown           graceful stop (uvicorn should_exit), so no experiment process is left behind.

Binds to 127.0.0.1 only. Uvicorn access logs are off (they cost event-loop time per request).
`ServerProcess` starts/stops this module from load_sweep.py and controller_eval.py.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path

from inferopt import config
from inferopt.backends.base import InferenceBackend

HOST = "127.0.0.1"
# Raw run files and server logs are staged outside OneDrive (D: on the dev machine) so sync I/O cannot disturb runs.
RUN_DIR = Path(
    os.environ.get("INFEROPT_RUN_DIR", "D:/inferopt_runs" if Path("D:/").exists() else config.ROOT / ".runs")
)
WARMUP_SIZES = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)
# Host-specific CPU split, verified by experiments/core_check.py on the i5-12500H: logical CPUs 0-7 are the P-cores
# (b=24 batch ≈ 39 ms, = offline profile), 8-15 the E-cores (≈ 73 ms). Unpinned, Windows mixes them run to run.
SERVER_CPUS = os.environ.get("INFEROPT_SERVER_CPUS", "0-7")
CLIENT_CPUS = os.environ.get("INFEROPT_CLIENT_CPUS", "8-15")


def parse_cpus(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def pin(spec: str | None) -> list[int] | None:
    """Pin the current process (all its threads, including torch's) to the given logical CPUs."""
    if not spec:
        return None
    import psutil

    cpus = parse_cpus(spec)
    psutil.Process().cpu_affinity(cpus)
    return cpus


def high_res_timer(on: bool = True) -> bool:
    """Windows: ask for 1 ms timer resolution so asyncio sleeps/timeouts are not rounded to ~15.6 ms."""
    if not sys.platform.startswith("win"):
        return False
    import ctypes

    winmm = ctypes.WinDLL("winmm")
    return (winmm.timeBeginPeriod(1) if on else winmm.timeEndPeriod(1)) == 0


class InstrumentedBackend(InferenceBackend):
    def __init__(self, inner: InferenceBackend, warmup_passes: int = 5) -> None:
        self.inner = inner
        self.name = getattr(inner, "name", "?")
        self.warmup_passes = warmup_passes
        self.slowdown = 1.0
        self.records: list[tuple[float, int, int, float, float]] = []  # t_ms, size, max_len, exec_ms, slowdown
        self._lock = threading.Lock()

    def load(self) -> None:
        self.inner.load()
        for b in WARMUP_SIZES:
            for _ in range(self.warmup_passes):
                self.inner.infer([config.MODEL_SEQ_LEN] * b)

    def infer(self, seq_lens: Sequence[int]) -> float:
        factor = self.slowdown
        ms = self.inner.infer(seq_lens)
        if factor > 1.0:
            time.sleep(ms * (factor - 1.0) / 1000.0)
            ms *= factor
        with self._lock:
            self.records.append((time.perf_counter() * 1000.0, len(seq_lens), max(seq_lens), ms, factor))
        return ms

    def device_memory_bytes(self) -> int:
        return self.inner.device_memory_bytes()


def build(backend_kind: str, policy_spec: str, max_queue: int):
    import uvicorn

    from inferopt.api.routes import default_paths
    from inferopt.serving.app import create_app, make_backend, make_policy

    backend = InstrumentedBackend(make_backend(backend_kind))
    app = create_app(backend=backend, policy=make_policy(policy_spec, default_paths()), max_queue=max_queue)
    holder: dict = {}

    @app.get("/_admin/batches", include_in_schema=False)
    def batches(since: int = 0) -> dict:
        with backend._lock:
            recs = backend.records[since:]
        cols = ("t_ms", "batch_size", "max_seq_len", "exec_ms", "slowdown")
        return {
            "next": since + len(recs),
            "pid": os.getpid(),
            "batches": [dict(zip(cols, r, strict=True)) for r in recs],
        }

    @app.post("/_admin/slowdown", include_in_schema=False)
    def slowdown(factor: float = 1.0) -> dict:
        backend.slowdown = max(1.0, factor)
        return {"slowdown": backend.slowdown}

    @app.post("/_admin/shutdown", include_in_schema=False)
    def shutdown() -> dict:
        holder["server"].should_exit = True
        return {"stopping": True}

    return app, holder, uvicorn


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--backend", default="torch", choices=["torch", "fake"])
    p.add_argument("--policy", default="fixed:24:0")
    p.add_argument("--port", type=int, default=8100)
    p.add_argument("--max-queue", type=int, default=config.MAX_QUEUE)
    p.add_argument("--cpus", default="", help="pin the server process, e.g. 0-7 (empty: let Windows schedule)")
    a = p.parse_args(argv)
    pin(a.cpus)
    high_res_timer(True)
    os.environ.setdefault("INFEROPT_LOG_LEVEL", "WARNING")
    app, holder, uvicorn = build(a.backend, a.policy, a.max_queue)
    cfg = uvicorn.Config(app, host=HOST, port=a.port, http="httptools", access_log=False, log_level="warning")
    server = uvicorn.Server(cfg)
    holder["server"] = server
    server.run()
    return 0


class ServerProcess:
    """Start `experiments.server` in a child process; stop it gracefully (fallback: terminate) on exit."""

    def __init__(
        self, policy: str, backend: str = "torch", port: int = 8100, startup_timeout_s: float = 120.0, cpus: str = ""
    ):
        self.policy, self.backend, self.port, self.cpus = policy, backend, port, cpus
        self.url = f"http://{HOST}:{port}"
        self.startup_timeout_s = startup_timeout_s
        self.proc: subprocess.Popen | None = None

    def __enter__(self) -> ServerProcess:
        import httpx

        env = dict(os.environ, INFEROPT_LOG_LEVEL="WARNING")
        cmd = [sys.executable, "-m", "experiments.server", "--backend", self.backend, "--policy", self.policy]
        cmd += ["--port", str(self.port), "--cpus", self.cpus]
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        self.log_path = RUN_DIR / f"server_{self.port}.log"
        self._log = open(self.log_path, "w", encoding="utf-8")  # a file, not a pipe: a full pipe would block the server
        self.proc = subprocess.Popen(cmd, cwd=config.ROOT, env=env, stdout=self._log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + self.startup_timeout_s
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                self._log.close()
                err = self.log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                raise RuntimeError(f"server exited during startup: {err}")
            with contextlib.suppress(httpx.HTTPError):
                if httpx.get(self.url + "/health", timeout=1.0).status_code == 200:
                    return self
            time.sleep(0.3)
        self.__exit__(None, None, None)
        raise TimeoutError("server did not become healthy")

    @property
    def pid(self) -> int:
        """PID of the process that actually serves. A venv python.exe on Windows is a launcher that starts the real
        interpreter as a child, so prefer the (single) python child when there is one."""
        import psutil

        assert self.proc is not None
        kids = [c for c in psutil.Process(self.proc.pid).children() if "python" in c.name().lower()]
        return kids[0].pid if kids else self.proc.pid

    def __exit__(self, *exc) -> None:
        import httpx

        if self.proc is None or self.proc.poll() is not None:
            self._close_log()
            return
        with contextlib.suppress(httpx.HTTPError):
            httpx.post(self.url + "/_admin/shutdown", timeout=2.0)
        try:
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            self.proc.wait(timeout=10)
        self._close_log()

    def _close_log(self) -> None:
        log = getattr(self, "_log", None)
        if log is not None and not log.closed:
            log.close()


if __name__ == "__main__":
    raise SystemExit(main())
