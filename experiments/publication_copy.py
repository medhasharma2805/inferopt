"""Build the clean publication copy of the project (no Git history, no legacy/, no local or secret files).

    python -m experiments.publication_copy --list                 # print the proposed file list
    python -m experiments.publication_copy --dest D:/inferopt_pub  # copy it (destination must not exist)

The copy is an allowlist: anything not matched by INCLUDE is left out, and EXCLUDE wins over INCLUDE.
"""

from __future__ import annotations

import argparse
import fnmatch
import shutil
import sys
from pathlib import Path

from inferopt import config

ROOT = config.ROOT
INCLUDE = [
    "README.md", "LICENSE", "pyproject.toml", "requirements.txt", "requirements-torch.txt", "requirements-dev.txt",
    "Dockerfile", "docker-compose.yml", ".dockerignore", ".gitignore", ".env.example",
    ".github/workflows/*.yml",
    "configs/*.json",
    "inferopt/**/*.py",
    "experiments/*.py",
    "tests/*.py",
    "monitoring/**/*.yml", "monitoring/**/*.json", "monitoring/**/*.py",
    "docs/*.md", "docs/figures/*.png", "docs/screenshots/*.png",
    "artifacts/sla_model.joblib", "artifacts/model_comparison.json", "artifacts/capacity_tables.json",
    "artifacts/cost_tables.json",
    "data/measured/*.csv", "data/measured/*.json", "data/measured/raw/*.csv.gz",
    "data/simulated/*.csv", "data/simulated/*.json",
    "data/estimated/*.csv", "data/estimated/*.json", "data/estimated/pricing_raw/*",
]  # fmt: skip
EXCLUDE = [
    "legacy/*", ".git/*", "venv/*", ".venv/*", ".vscode/*", ".idea/*", ".claude/*", "*/__pycache__/*", "*.pyc",
    ".env", "mlflow.db", "mlruns/*", "*.log", "UPGRADE_PLAN.md", "data/measured/superseded/*", ".runs/*",
]  # fmt: skip


def _match(rel: str, patterns: list[str]) -> bool:
    for pat in patterns:
        if fnmatch.fnmatch(rel, pat):
            return True
        if "**/" in pat and fnmatch.fnmatch(rel, pat.replace("**/", "")):
            return True
    return False


def files() -> list[Path]:
    out = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        if rel.startswith((".git/", "legacy/", "venv/", ".venv/")):
            continue
        if _match(rel, INCLUDE) and not _match(rel, EXCLUDE):
            out.append(p)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dest", type=Path)
    a = ap.parse_args()
    fs = files()
    size = sum(p.stat().st_size for p in fs)
    if a.list or not a.dest:
        for p in fs:
            print(p.relative_to(ROOT).as_posix())
        print(f"{len(fs)} files, {size / 2**20:.1f} MB", file=sys.stderr)
    if a.dest:
        dest = a.dest.resolve()
        if dest.exists():
            print(f"refusing: {dest} already exists", file=sys.stderr)
            return 2
        if ROOT in dest.parents or dest == ROOT:
            print("refusing: destination is inside the project", file=sys.stderr)
            return 2
        for p in fs:
            t = dest / p.relative_to(ROOT)
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, t)
        print(f"copied {len(fs)} files ({size / 2**20:.1f} MB) to {dest}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
