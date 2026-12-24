"""Infrastructure sizing and cost (ESTIMATED): pure functions, no simulation.

Inputs are a per-replica SLA-safe capacity (SIMULATED on MEASURED service times, see capacity.py) and an hourly
on-demand list price (configs/pricing.json). Everything returned here is an ESTIMATE for a hypothetical deployment:
laptop measurements do not establish the throughput of a cloud instance.

Sizing rule for demand D (req/s), per-replica capacity C, replicas per host k, contention derate d:
    effective per-replica capacity   C_eff = C * (1 - d)        d > 0 only when k > 1 (replicas share a host);
                                     d = 0.10 means 10 % less throughput, i.e. service times x 1/(1-d) = 1.111
    replicas                         R = ceil(D / C_eff)
    hosts                            H = ceil(R / k)
    hourly cost                      H * price_per_host_hour
    monthly / annual                 x 730 h / x 8760 h  (the providers' own month convention, 8760 / 12)
Rejected requests are never counted as served: R is sized so that all of D is served within the SLA.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from inferopt import config

HOURS_PER_MONTH = 730.0
HOURS_PER_YEAR = 8760.0
PRICING_PATH = config.ROOT / "configs" / "pricing.json"
_EPS = 1e-9


@dataclass(frozen=True)
class Instance:
    key: str
    provider: str
    instance_type: str
    region: str
    vcpu: int
    memory_gib: float
    hourly_usd: float
    status: str  # "verified" | "pending"
    retrieved: str
    source_url: str

    def __post_init__(self) -> None:
        if not (self.hourly_usd > 0 and math.isfinite(self.hourly_usd)):
            raise ValueError(f"{self.key}: hourly price must be a positive number")
        if self.vcpu <= 0:
            raise ValueError(f"{self.key}: vcpu must be positive")


def load_pricing(path: str | Path | None = None) -> dict:
    """Pricing file -> {"billing": ..., "default": key, "instances": {key: Instance}}. INFEROPT_PRICING overrides."""
    p = Path(path or os.environ.get("INFEROPT_PRICING") or PRICING_PATH)
    raw = json.loads(p.read_text())
    inst = {
        k: Instance(
            key=k,
            provider=v["provider"],
            instance_type=v["instance_type"],
            region=v["region"],
            vcpu=int(v["vcpu"]),
            memory_gib=float(v["memory_gib"]),
            hourly_usd=float(v["hourly_usd"]),
            status=v.get("status", "pending"),
            retrieved=v.get("retrieved", ""),
            source_url=v.get("source_url", ""),
        )
        for k, v in raw["instances"].items()
    }
    return {
        "billing": raw.get("billing", {}),
        "default": raw.get("default_instance"),
        "instances": inst,
        "path": str(p),
    }


# ---------------------------------------------------------------- unit conversions and rounding


def monthly_usd(hourly: float) -> float:
    return hourly * HOURS_PER_MONTH


def annual_usd(hourly: float) -> float:
    return hourly * HOURS_PER_YEAR


def money(x: float) -> float:
    """Round to cents, half-up (not banker's rounding), for presentation only; computations keep full precision."""
    return float(Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def ceil_div(demand: float, cap: float) -> int:
    """ceil(demand / cap), robust to float noise (20000 / 400.0000000001 is 50, not 51)."""
    if cap <= 0 or not math.isfinite(cap):
        raise ValueError("capacity must be a positive finite number")
    if demand < 0:
        raise ValueError("demand must be >= 0")
    return max(0, math.ceil(demand / cap - _EPS))


# ---------------------------------------------------------------- sizing


def size(
    demand_rps: float,
    capacity_rps: float,
    mu_rps: float,
    instance: Instance,
    replicas_per_host: int = 2,
    contention_derate: float = 0.0,
    hourly_usd: float | None = None,
    min_replicas: int = 0,
) -> dict:
    """Replicas, hosts and cost to serve `demand_rps` entirely within the SLA. Raises ValueError if infeasible."""
    if replicas_per_host < 1:
        raise ValueError("replicas_per_host must be >= 1")
    if not 0.0 <= contention_derate < 1.0:
        raise ValueError("contention_derate must be in [0, 1)")
    if capacity_rps <= 0:
        raise ValueError("configuration is infeasible for this SLA (no SLA-safe capacity)")
    price = instance.hourly_usd if hourly_usd is None else float(hourly_usd)
    if not price > 0:
        raise ValueError("hourly price must be positive")
    d = contention_derate if replicas_per_host > 1 else 0.0
    c_eff = capacity_rps * (1.0 - d)
    replicas = max(ceil_div(demand_rps, c_eff), int(min_replicas))
    hosts = ceil_div(replicas, replicas_per_host) if replicas else 0
    hourly = hosts * price
    provisioned = replicas * c_eff
    return {
        "demand_rps": demand_rps,
        "capacity_per_replica_rps": capacity_rps,
        "effective_capacity_per_replica_rps": c_eff,
        "contention_derate": d,
        "replicas": replicas,
        "replicas_per_host": replicas_per_host,
        "hosts": hosts,
        "empty_replica_slots": hosts * replicas_per_host - replicas,
        "provisioned_capacity_rps": provisioned,
        "load_per_replica_rps": demand_rps / replicas if replicas else 0.0,
        "fill_of_safe_capacity": demand_rps / provisioned if provisioned else 0.0,
        "utilization_rho": demand_rps / (replicas * mu_rps * (1.0 - d)) if replicas else 0.0,
        "instance": instance.key,
        "hourly_usd_per_host": price,
        "price_status": instance.status if hourly_usd is None else "user-supplied",
        "hourly_usd": hourly,
        "monthly_usd": monthly_usd(hourly),
        "annual_usd": annual_usd(hourly),
    }


def savings(cost: float, baseline: float) -> float | None:
    """Fractional saving of `cost` relative to `baseline` (negative = more expensive)."""
    return None if baseline <= 0 else 1.0 - cost / baseline


# ---------------------------------------------------------------- Pareto and recommendations


def pareto_mask(costs: list[float], p95s: list[float]) -> list[bool]:
    """True where no other point is <= in both cost and p95 and < in at least one."""
    pts = list(zip(costs, p95s, strict=True))
    out = []
    for i, (c, p) in enumerate(pts):
        dominated = any((c2 <= c and p2 <= p) and (c2 < c or p2 < p) for j, (c2, p2) in enumerate(pts) if j != i)
        out.append(not dominated)
    return out


def recommend(rows: list[dict], cost_key: str = "monthly_usd", p95_key: str = "p95_ms") -> dict:
    """Three picks among feasible rows (each needs cost_key and p95_key).

    cost_optimized    lowest cost; ties (equal cost, i.e. same host count) broken by lower p95.
    latency_optimized lowest p95; ties broken by lower cost.
    balanced          on the Pareto frontier, the lowest  log(cost / min cost) + log(p95 / min p95):
                      both metrics normalised by their best feasible value (scale-free, equal weight, no
                      penalty constants); ties broken by lower p95, then lower cost.
    """
    rows = [r for r in rows if r.get(cost_key) is not None and r.get(p95_key) is not None]
    if not rows:
        return {"cost_optimized": None, "balanced": None, "latency_optimized": None, "pareto": []}
    cmin = min(r[cost_key] for r in rows)
    pmin = min(r[p95_key] for r in rows)
    mask = pareto_mask([r[cost_key] for r in rows], [r[p95_key] for r in rows])
    front = [r for r, m in zip(rows, mask, strict=True) if m]

    def score(r: dict) -> float:
        return math.log(r[cost_key] / cmin) + math.log(max(r[p95_key], 1e-9) / max(pmin, 1e-9))

    return {
        "cost_optimized": min(rows, key=lambda r: (r[cost_key], r[p95_key])),
        "balanced": min(front, key=lambda r: (round(score(r), 12), r[p95_key], r[cost_key])),
        "latency_optimized": min(rows, key=lambda r: (r[p95_key], r[cost_key])),
        "pareto": sorted(front, key=lambda r: r[cost_key]),
        "cost_ties": [r.get("config") for r in rows if r[cost_key] == cmin],
        "balanced_score": "log(cost/min cost) + log(p95/min p95) over the Pareto frontier",
    }


def instance_dict(inst: Instance) -> dict:
    return asdict(inst)
