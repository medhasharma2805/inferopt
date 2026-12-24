"""Reproduce the project's artifacts in dependency order.

    python -m experiments.run_all                 # reuse MEASURED data; regenerate SIMULATED / ESTIMATED + figures
    python -m experiments.run_all --dry-run       # print the plan only
    python -m experiments.run_all --only cost figures
    python -m experiments.run_all --measure       # also re-measure (needs torch, a quiet machine, ~1.5 h);
                                                  # refuses to replace existing measurements without
                                                  # --overwrite-measured, and backs them up first

Every simulation is seeded (inferopt.config.SEED = 42). After each stage the SHA-256 of its outputs is compared with
the files that were there before: "unchanged" means the stage reproduced the committed artifact byte-for-byte.
Stage logs go to <run dir>/run_all/<stage>.log (run dir: INFEROPT_RUN_DIR, default D:/inferopt_runs or ./.runs).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from inferopt import config

ROOT = config.ROOT
M, S, E, A, F = (
    config.MEASURED_DIR,
    config.SIMULATED_DIR,
    config.DATA_DIR / "estimated",
    config.ARTIFACTS_DIR,
    config.FIGURES_DIR,
)


@dataclass
class Stage:
    name: str
    cmd: list[str]
    outputs: list[Path]
    kind: str  # measured | derived | simulated | figures
    inputs: list[Path] = field(default_factory=list)
    minutes: float = 1.0


PY = [sys.executable, "-m"]
STAGES = [
    # ---- MEASURED (real hardware; only with --measure)
    Stage("benchmark", PY + ["inferopt.profiling.benchmark"], [M / "service_profile_cpu.csv", M / "roofline_cpu.json"],
          "measured", minutes=10),
    Stage("core_check", PY + ["experiments.core_check"], [M / "core_type_check.json"], "measured", minutes=2),
    Stage("load_sweep", PY + ["experiments.load_sweep"], [M / "load_sweep.csv", M / "load_sweep_meta.json"],
          "measured", minutes=25),
    Stage("controller_real", PY + ["experiments.controller_eval", "--mode", "real"], [M / "controller_eval_real.csv"],
          "measured", minutes=15),
    # ---- DERIVED from measured data (deterministic analysis)
    Stage("model_validation", PY + ["experiments.model_validation"],
          [M / "model_validation.csv", M / "model_validation_summary.json", M / "service_inserver_vs_offline.csv"],
          "derived", inputs=[M / "load_sweep.csv", M / "service_profile_cpu.csv"], minutes=2),
    # ---- SIMULATED / ESTIMATED (seeded)
    Stage("scenarios", PY + ["inferopt.simulation.scenarios"],
          [S / "scenarios.csv", S / "load_grid.csv", S / "pk_validation.csv", S / "analytic_vs_sim.json"],
          "simulated", inputs=[M / "service_profile_cpu.csv", M / "roofline_cpu.json"], minutes=10),
    Stage("ml_train", PY + ["inferopt.ml.train", "--no-mlflow"],
          [A / "sla_model.joblib", A / "model_comparison.json", S / "drift_demo.json"],
          "simulated", inputs=[S / "scenarios.csv"], minutes=5),
    Stage("capacity", PY + ["inferopt.cost.capacity"], [A / "capacity_tables.json"], "simulated",
          inputs=[M / "service_profile_cpu.csv"], minutes=3),
    Stage("controller_sim", PY + ["experiments.controller_eval", "--mode", "sim"], [S / "controller_eval_sim.csv"],
          "simulated", inputs=[M / "service_profile_cpu.csv"], minutes=3),
    Stage("controller_fix_check", PY + ["experiments.controller_eval", "--mode", "fix-check"],
          [S / "controller_fix_unseen.csv", S / "controller_fix_unseen.json"], "simulated",
          inputs=[M / "service_profile_cpu.csv"], minutes=3),
    Stage("cost", PY + ["experiments.cost_model"],
          [A / "cost_tables.json", S / "cost_capacity.csv", E / "cost_sizing.csv", E / "cost_sensitivity.csv",
           E / "cost_summary.json"], "simulated",
          inputs=[M / "service_inserver_vs_offline.csv", M / "model_validation.csv", ROOT / "configs" / "pricing.json"],
          minutes=5),
    Stage("figures", PY + ["experiments.figures"], [], "figures", minutes=2),
    Stage("dashboard", [sys.executable, "monitoring/grafana/build_dashboard.py"],
          [ROOT / "monitoring" / "grafana" / "dashboards" / "inferopt.json"], "figures", minutes=0.1),
]  # fmt: skip


def sha(p: Path) -> str | None:
    if not p.exists():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resource_check(measure: bool) -> list[str]:
    """Problems that should stop the run (empty list = ok)."""
    import psutil

    problems = []
    avail_mb = psutil.virtual_memory().available / 2**20
    if avail_mb < config.GATE_MIN_AVAILABLE_MB:
        problems.append(f"available RAM {avail_mb:.0f} MB < {config.GATE_MIN_AVAILABLE_MB:.0f} MB")
    free_gb = shutil.disk_usage(ROOT).free / 2**30
    if free_gb < 1.0:
        problems.append(f"free disk on the project drive {free_gb:.1f} GB < 1 GB")
    if measure:
        try:
            import torch  # noqa: F401
        except ImportError:
            problems.append("--measure needs PyTorch: pip install -r requirements-torch.txt")
    return problems


def run_dir() -> Path:
    default = "D:/inferopt_runs" if Path("D:/").exists() else str(ROOT / ".runs")
    return Path(os.environ.get("INFEROPT_RUN_DIR", default)) / "run_all"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--measure", action="store_true", help="also run the MEASURED benchmarks (slow, hardware-bound)")
    ap.add_argument("--overwrite-measured", action="store_true", help="allow replacing existing measured artifacts")
    ap.add_argument("--only", nargs="+", choices=[s.name for s in STAGES], help="run only these stages")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--keep-going", action="store_true", help="continue after a failed stage")
    a = ap.parse_args(argv)

    plan = [s for s in STAGES if (a.only and s.name in a.only) or (not a.only and (a.measure or s.kind != "measured"))]
    if not a.measure and any(s.kind == "measured" for s in plan):
        ap.error("measured stages were requested with --only; add --measure to confirm")
    print(f"plan ({sum(s.minutes for s in plan):.0f} min estimated):")
    for s in plan:
        print(f"  [{s.kind:9s}] {s.name:22s} {' '.join(s.cmd[1:])}")
    if a.dry_run:
        return 0

    problems = resource_check(a.measure)
    missing = [str(p.relative_to(ROOT)) for s in plan for p in s.inputs if not p.exists() and not any(
        p in t.outputs for t in plan[: plan.index(s)])]  # fmt: skip
    if missing:
        problems.append("missing inputs (run the measured stages or restore them): " + ", ".join(sorted(set(missing))))
    measured_existing = [p for s in plan if s.kind == "measured" for p in s.outputs if p.exists()]
    if measured_existing and not a.overwrite_measured:
        problems.append(
            f"{len(measured_existing)} validated measured artifacts would be replaced "
            "(e.g. " + str(measured_existing[0].relative_to(ROOT)) + "); pass --overwrite-measured to allow it"
        )
    if problems:
        print("\nNOT STARTED:\n  - " + "\n  - ".join(problems))
        return 2

    logs = run_dir()
    logs.mkdir(parents=True, exist_ok=True)
    if measured_existing:
        backup = logs / f"measured_backup_{time.strftime('%Y%m%d_%H%M%S')}"
        backup.mkdir()
        for p in measured_existing:
            shutil.copy2(p, backup / p.name)
        print(f"backed up {len(measured_existing)} measured artifacts to {backup}")

    env = {**os.environ, "PYTHONHASHSEED": "0", "MPLBACKEND": "Agg"}
    report = []
    for s in plan:
        before = {p: sha(p) for p in s.outputs}
        log = logs / f"{s.name}.log"
        t0 = time.perf_counter()
        print(f"\n>> {s.name} ...", flush=True)
        with log.open("w", encoding="utf-8") as fh:
            rc = subprocess.call(s.cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)
        dt = time.perf_counter() - t0
        states = []
        for p in s.outputs:
            after = sha(p)
            states.append("missing" if after is None else "new" if before[p] is None else
                          "unchanged" if after == before[p] else "changed")  # fmt: skip
        summary = ", ".join(f"{p.name}: {st}" for p, st in zip(s.outputs, states, strict=True)) or "-"
        report.append((s.name, rc, dt, summary))
        print(f"   rc={rc}  {dt:.0f} s  {summary}")
        if rc != 0:
            tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
            print("   FAILED - last log lines:\n     " + "\n     ".join(tail))
            if not a.keep_going:
                break
    print("\nsummary:")
    for name, rc, dt, summary in report:
        print(f"  {'ok  ' if rc == 0 else 'FAIL'} {name:22s} {dt:6.0f} s  {summary}")
    print(f"logs: {logs}")
    return 0 if report and all(r[1] == 0 for r in report) and len(report) == len(plan) else 1


if __name__ == "__main__":
    raise SystemExit(main())
