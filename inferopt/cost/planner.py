"""Cost planner over precomputed tables (artifacts/cost_tables.json, built by experiments/cost_model.py).

Shared by the experiment script and the /cost and /recommend endpoints, so the API returns exactly what the
published tables say. Labels: capacity = SIMULATED (calibrated on MEASURED data); sizing and cost = ESTIMATED.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from inferopt import config
from inferopt.cost import model as cm

TABLES_PATH = config.ARTIFACTS_DIR / "cost_tables.json"
BANDS = ("optimistic", "central", "conservative")
REPLICA_VCPU = 8  # MEASURED footprint: one replica ran pinned to 8 logical CPUs (4 P-cores x 2 threads)
DEFAULT_BAND = "conservative"  # the band whose capacities stayed below every measured SLA failure (Phase 5)
BASELINES = {
    "no_batching": "b1_w0",
    "original_baseline_b32_w10": "b32_w10",
    "knee_b24_w0": "b24_w0",
}

LIMITATIONS = [
    "Capacity comes from a laptop CPU (i5-12500H P-cores, pinned) through a simulator; it does not establish the "
    "throughput of any cloud instance. A cloud vCPU is a hyperthread on a different CPU at a different clock.",
    "The simulator underestimates p95 above 70 % in-server load (Phase 5); the guard factor corrects with the MEASURED "
    "error ratio from only 8 runs of 2 policies, and the cross-check uses those same runs (in-sample).",
    "In-server service times for batch sizes 32-64 were never measured; they reuse the b=24 ratio (extrapolated).",
    "Contention between replicas on one host was not measured; contention_derate is an assumption.",
    "Fixed 64-token requests only; Phase 5 measured that mixed lengths roughly double batch cost.",
    "On-demand list prices only; excludes storage, egress, load balancing, support and discounts. "
    "These are estimates, not guaranteed savings.",
]


def config_key(b: int, w: float) -> str:
    return f"b{int(b)}_w{float(w):g}"


class CostPlanner:
    def __init__(self, tables: dict, pricing: dict) -> None:
        self.t = tables
        self.pricing = pricing
        self.guard = tables["guard"]
        self.allowance_ms = tables["http_allowance_ms"]
        self.slas = sorted(int(s) for s in tables["slas"])

    @classmethod
    def load(cls, tables_path: str | Path | None = None, pricing_path: str | Path | None = None) -> CostPlanner:
        return cls(json.loads(Path(tables_path or TABLES_PATH).read_text()), cm.load_pricing(pricing_path))

    # ------------------------------------------------------------------ lookups

    def configs(self) -> list[str]:
        return list(self.t["configs"])

    def capacity(self, key: str, sla: int, band: str = DEFAULT_BAND) -> float:
        return float(self.t["configs"][key]["capacity"][str(sla)][band]["capacity_rps"])

    def p95_at(self, key: str, rate_rps: float, band: str = DEFAULT_BAND, slowdown: float = 1.0) -> float | None:
        """Guarded simulated p95 (+ HTTP allowance) at a per-replica arrival rate, from the precomputed curve.

        With every service time multiplied by `slowdown` (s), the queue at rate λ is the original queue at rate s·λ
        with time stretched by s, so p95_s(λ) = s · p95(s·λ) exactly. Used for co-hosted replicas (s = 1/(1-d))."""
        c = self.t["configs"][key]["p95_curve"]
        rates, p95 = np.asarray(c["rate_rps"]), np.asarray(c["p95_ms"])
        x = rate_rps * slowdown
        if rate_rps <= 0 or x > rates[-1] * 1.0001:
            return None
        raw = slowdown * float(np.interp(x, rates, p95))
        return self.guard[band] * raw + self.allowance_ms

    # ------------------------------------------------------------------ planning

    def size_config(
        self,
        key: str,
        demand_rps: float,
        sla: int,
        instance_key: str | None = None,
        replicas_per_host: int = 2,
        contention_derate: float | None = None,
        hourly_usd: float | None = None,
        band: str = DEFAULT_BAND,
    ) -> dict:
        cfg = self.t["configs"][key]
        inst = self.pricing["instances"][instance_key or self.pricing["default"]]
        derate = self.t["defaults"]["contention_derate"] if contention_derate is None else contention_derate
        cap = cfg["capacity"][str(sla)][band]
        base = {"config": key, "max_batch": cfg["max_batch"], "max_wait_ms": cfg["max_wait_ms"], "sla_ms": sla}
        if cap["capacity_rps"] <= 0:
            return {**base, "feasible": False, "reason": "no arrival rate meets the SLA under the capacity rule"}

        def sized(b: str) -> tuple[dict, float | None]:
            c = cfg["capacity"][str(sla)][b]["capacity_rps"]
            s = cm.size(demand_rps, c, cfg["mu_rps"], inst, replicas_per_host, derate, hourly_usd)
            slow = 1.0 / (1.0 - s["contention_derate"])
            limit = 10 * max(s["replicas"], 1)
            p95 = self.p95_at(key, s["load_per_replica_rps"], b, slow)
            # the capacity rule ran without contention; add replicas until the contended p95 also meets the SLA
            while p95 is not None and p95 > sla and s["replicas"] < limit:
                s = cm.size(
                    demand_rps, c, cfg["mu_rps"], inst, replicas_per_host, derate, hourly_usd,
                    min_replicas=s["replicas"] + 1,
                )  # fmt: skip
                p95 = self.p95_at(key, s["load_per_replica_rps"], b, slow)
            return s, p95

        s, p95 = sized(band)
        slow = 1.0 / (1.0 - s["contention_derate"])
        band_costs = {
            b: (sized(b)[0]["monthly_usd"] if cfg["capacity"][str(sla)][b]["capacity_rps"] > 0 else None) for b in BANDS
        }
        return {
            **base,
            "feasible": True,
            **s,
            "mu_rps": cfg["mu_rps"],
            "rho_at_capacity": cap["rho_at_capacity"],
            "above_70pct_load": bool(cap["rho_at_capacity"] is not None and cap["rho_at_capacity"] > 0.70),
            "binding_constraint": cap["binding"],
            "verified_fresh_seed": cap["verified"],
            "p95_ms": p95,
            "service_slowdown_from_contention": slow,
            "monthly_usd_band": band_costs,
        }

    def plan(
        self,
        demand_rps: float,
        sla: int,
        instance_key: str | None = None,
        replicas_per_host: int = 2,
        contention_derate: float | None = None,
        hourly_usd: float | None = None,
        band: str = DEFAULT_BAND,
    ) -> dict:
        if sla not in self.slas:
            raise ValueError(f"SLA {sla} ms not precomputed; available: {self.slas}")
        kw = {
            "instance_key": instance_key,
            "replicas_per_host": replicas_per_host,
            "contention_derate": contention_derate,
            "hourly_usd": hourly_usd,
            "band": band,
        }
        rows = [self.size_config(k, demand_rps, sla, **kw) for k in self.configs()]
        # recommendations only from capacities that also passed the fresh-seed re-check (fragile ones stay listed)
        feas = [r for r in rows if r["feasible"] and r["p95_ms"] is not None and r["verified_fresh_seed"]]
        rec = cm.recommend(feas)
        base = {name: next(r for r in rows if r["config"] == k) for name, k in BASELINES.items()}
        return {"rows": rows, "recommendations": rec, "baselines": base}

    @staticmethod
    def savings_vs(row: dict, baselines: dict) -> dict:
        out = {}
        for name, b in baselines.items():
            if not (row and row.get("feasible")):
                out[name] = None
            elif not b.get("feasible"):
                out[name] = {"saving_frac": None, "note": "baseline infeasible at this SLA"}
            else:
                out[name] = {
                    "baseline_monthly_usd": cm.money(b["monthly_usd"]),
                    "saving_monthly_usd": cm.money(b["monthly_usd"] - row["monthly_usd"]),
                    "saving_frac": cm.savings(row["monthly_usd"], b["monthly_usd"]),
                }
        return out
