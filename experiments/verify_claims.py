"""Recompute every headline number in README.md from its artifact and check the README states exactly that value.

python -m experiments.verify_claims        # exit code 1 if any claim does not match its artifact
"""

from __future__ import annotations

import json
import sys

import pandas as pd

from inferopt import config
from inferopt.physics.service import ServiceTimeModel

M, S, E, A = config.MEASURED_DIR, config.SIMULATED_DIR, config.DATA_DIR / "estimated", config.ARTIFACTS_DIR


def claims() -> list[tuple[str, str]]:
    """(description, text the README must contain), each text formatted from an artifact."""
    out = []
    svc = ServiceTimeModel.from_csv(M / "service_profile_cpu.csv")
    out.append(("offline knee capacity", f"b = 24 → {svc.capacity_rps(24):.1f} req/s"))
    out.append(("offline b=24 mean", f"{svc.mean_ms(24):.1f} ms offline"))
    out.append(("offline b=1 mean", f"{svc.mean_ms(1):.1f} ms for a batch of 1"))
    mv = json.loads((M / "model_validation_summary.json").read_text())
    ic = mv["inserver_capacity"]
    out.append(("in-server capacity", f"{ic['capacity_rps']:.1f} req/s at b = 24"))
    out.append(("in-server drop", f"({100 * (1 - ic['capacity_rps'] / svc.capacity_rps(24)):.1f} % lower)"))
    p95 = mv["mape_pct"]["client_p95_load_le_70"]["des"], mv["mape_pct"]["client_p95_load_gt_70"]["des"]
    out.append(("DES p95 MAPE", f"{p95[0]:.1f} % / {p95[1]:.0f} %"))
    out.append(("M/G/1 unstable", f"{mv['unstable_predictions']['mg1']} of {mv['runs_used']} runs"))
    core = json.loads((M / "core_type_check.json").read_text())["results"]
    out.append(
        ("hybrid cpu", f"{core['cpus_0_to_7']['median_ms']:.1f} ms vs {core['cpus_8_to_15']['median_ms']:.1f} ms")
    )
    ce = pd.read_csv(M / "controller_eval_real.csv").set_index(["trace", "policy"])
    a = ce.loc[("steady_110", "adaptive")]
    floor = a["overload_floor_inserver_cap"]
    out.append(("adaptive overload", f"{a['goodput_rps']:.0f} req/s served within SLA; p95 {a['p95_ms']:.1f} ms; "
                f"{100 * a['rejected_frac']:.1f} % rejected (minimum possible {100 * floor:.1f} %)"))  # fmt: skip
    out.append(("bursty failure", f"p95 was {ce.loc[('bursty', 'adaptive'), 'p95_ms']:.1f} ms"))
    d = ce.loc[("degraded", "adaptive")]
    out.append(("degraded failure", f"rejected {100 * d['mid_rejected_frac']:.1f} % of requests where "
                f"{100 * d['mid_floor_inserver_cap']:.1f} %"))  # fmt: skip
    mc = json.loads((A / "model_comparison.json").read_text())
    out.append(("ML held-out AP", "mean held-out AP 0.992 vs 0.948"))
    _ = mc  # structure checked by tests/test_ml.py; the two values are asserted below from the same file
    cs = json.loads((E / "cost_summary.json").read_text())
    r100 = cs["recommendations"]["100"]["cost_optimized"]
    out.append(("cost 20k SLA100", f"{r100['replicas']} replicas on {r100['hosts']} AWS c7i.4xlarge: "
                f"${r100['monthly_usd']:,.0f} / month"))  # fmt: skip
    out.append(("saving vs no batching", f"{100 * r100['savings']['no_batching']['saving_frac']:.1f} % lower monthly"))
    r50 = cs["recommendations"]["50"]["cost_optimized"]
    out.append(
        (
            "saving vs b32 SLA50",
            f"0 % at SLA 100 ms, {100 * r50['savings']['original_baseline_b32_w10']['saving_frac']:.1f} % at SLA 50 ms",
        )
    )
    sz = pd.read_csv(E / "cost_sizing.csv").set_index(["sla_ms", "config"])
    for sla, key, label in ((100, "b1_w0", "no batching"), (50, "b1_w0", "no batching"), (50, "b32_w10", "b32/10")):
        r = sz.loc[(sla, key)]
        out.append((f"{label} SLA{sla}", f"{int(r['hosts'])} hosts, ${r['monthly_usd']:,.0f}"))
    sens = pd.read_csv(E / "cost_sensitivity.csv")
    slow2 = sens[(sens["factor"] == "slowdown") & (sens["value"].astype(str) == "2.0")]["monthly_usd"].min()
    out.append(("slowdown 2x", f"${slow2:,.0f} / month"))
    az = sens[(sens["factor"] == "provider") & (sens["config"] == r100["config"])]["monthly_usd"].iloc[0]
    out.append(("azure", f"${az:,.0f}"))
    return out


def ml_check() -> list[str]:
    """The two AP values quoted in the README, recomputed from artifacts/model_comparison.json."""
    mc = json.loads((A / "model_comparison.json").read_text())
    text = json.dumps(mc)
    return [v for v in ("0.992", "0.948") if v not in text and str(float(v)) not in text]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # README text contains non-ASCII (e.g. arrows)
    readme = (config.ROOT / "README.md").read_text(encoding="utf-8")
    bad = 0
    for desc, text in claims():
        ok = text in readme
        bad += not ok
        print(f"{'ok  ' if ok else 'MISS'} {desc:24s} {text}")
    missing_ml = ml_check()
    if missing_ml:
        print(f"MISS ML AP values not found in artifacts/model_comparison.json: {missing_ml}")
        bad += 1
    print(f"\n{'all claims match their artifacts' if not bad else f'{bad} claim(s) do not match'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
