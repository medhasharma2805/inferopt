"""Planning and monitoring endpoints: /predict /recommend /cost /drift /report.

/cost and the "cost" block of /recommend are ESTIMATES from inferopt/cost (Phase 6).

/predict uses exactly the training feature pipeline (`pre_run_features`) and the saved predictor. Its output is
ADVISORY: it never drives admission control, because that use has not been validated.
"""

from __future__ import annotations

import math
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field, model_validator

from inferopt import config
from inferopt.cost import model as cost_model
from inferopt.cost.planner import BANDS, DEFAULT_BAND, LIMITATIONS, REPLICA_VCPU, config_key
from inferopt.llm.reporter import build_report
from inferopt.ml.features import pre_run_features
from inferopt.physics.queueing import predict as queue_predict

router = APIRouter()


class PredictRequest(BaseModel):
    arrival_rps: float = Field(gt=0, le=100_000, description="Expected arrival rate (requests/s)")
    max_batch: int = Field(ge=1, le=64, description="Batcher max batch size (profiled range 1-64)")
    max_wait_ms: float = Field(ge=0, le=1000, description="Batcher max wait (ms)")
    sla_ms: float = Field(gt=0, le=60_000, description="p95 latency target (ms)")


class PredictResponse(BaseModel):
    breach_probability: float
    predicted_breach: bool
    model: str
    advisory: bool = True
    provenance: str
    physics: dict


class RecommendRequest(BaseModel):
    sla_ms: float = Field(gt=0, description="Must be one of the precomputed SLAs (50, 100, 200)")
    arrival_rps: float = Field(gt=0, le=10_000_000)


class CostRequest(BaseModel):
    demand_rps: float = Field(gt=0, le=10_000_000, description="Total demand to serve within the SLA (req/s)")
    sla_ms: float = Field(gt=0, description="p95 target; must be one of the precomputed SLAs (50, 100, 200)")
    max_batch: int | None = Field(default=None, ge=1, le=64, description="Configuration to cost (with max_wait_ms)")
    max_wait_ms: float | None = Field(default=None, ge=0, le=1000)
    instance: str | None = Field(default=None, description="Key in configs/pricing.json; default from that file")
    replicas_per_host: int = Field(default=2, ge=1, le=8)
    contention_derate: float | None = Field(
        default=None, ge=0, lt=1, description="Assumed capacity loss per replica when replicas share a host"
    )
    hourly_price_usd: float | None = Field(default=None, gt=0, le=1000, description="Override the list price")
    band: Literal["optimistic", "central", "conservative"] = DEFAULT_BAND

    @model_validator(mode="after")
    def _both_or_neither(self) -> CostRequest:
        if (self.max_batch is None) != (self.max_wait_ms is None):
            raise ValueError("give both max_batch and max_wait_ms, or neither")
        return self


def _compact(r: dict | None) -> dict | None:
    if r is None:
        return None
    if not r.get("feasible"):
        return {k: r[k] for k in ("config", "max_batch", "max_wait_ms", "feasible", "reason")}
    band = r["monthly_usd_band"]
    return {
        "config": r["config"],
        "max_batch": r["max_batch"],
        "max_wait_ms": r["max_wait_ms"],
        "feasible": True,
        "capacity_per_replica_rps": round(r["capacity_per_replica_rps"], 1),
        "effective_capacity_per_replica_rps": round(r["effective_capacity_per_replica_rps"], 1),
        "replicas": r["replicas"],
        "hosts": r["hosts"],
        "provisioned_capacity_rps": round(r["provisioned_capacity_rps"], 1),
        "utilization_rho": round(r["utilization_rho"], 3),
        "estimated_p95_ms": None if r["p95_ms"] is None else round(r["p95_ms"], 1),
        "monthly_usd": cost_model.money(r["monthly_usd"]),
        "annual_usd": cost_model.money(r["annual_usd"]),
        "monthly_usd_by_band": {k: (cost_model.money(v) if v is not None else None) for k, v in band.items()},
        "capacity_above_70pct_load": r["above_70pct_load"],
        "binding_constraint": r["binding_constraint"],
    }


def _require(request: Request, attr: str, what: str):
    value = getattr(request.app.state, attr, None)
    if value is None:
        raise HTTPException(status_code=503, detail=f"{what} not available on this server")
    return value


@router.post("/predict", response_model=PredictResponse, tags=["planning"])
def predict(body: PredictRequest, request: Request) -> PredictResponse:
    bundle = _require(request, "predictor", "SLA predictor (artifacts/sla_model.joblib)")
    svc = _require(request, "svc", "service-time profile")
    ai = _require(request, "ai_table", "roofline profile")
    feats = pre_run_features(body.arrival_rps, body.max_batch, body.max_wait_ms, body.sla_ms, svc, ai)
    import pandas as pd

    row = pd.DataFrame([feats])
    model = bundle["model"]
    proba = model.proba(row)
    prob = float(proba[0]) if proba is not None else float(model.predict(row)[0])
    q = queue_predict(body.arrival_rps, body.max_batch, body.max_wait_ms, svc)
    state = request.app.state
    state.drift.update([feats])
    state.metrics.breach_prob.set(prob)
    rep = state.drift.report()
    for f, v in rep.get("features", {}).items():
        state.metrics.drift_psi.labels(feature=f).set(v["psi"])
    return PredictResponse(
        breach_probability=prob,
        predicted_breach=bool(model.predict(row)[0]),
        model=bundle["name"],
        provenance=bundle["provenance"],
        physics={
            "rho": q.rho,
            "effective_batch": q.k,
            "analytical_p95_ms": q.p95_ms,
            "analytical_stable": q.stable,
            "capacity_rps_at_max_batch": svc.capacity_rps(body.max_batch),
            "note": "analytical p95 is conservative and reports 'unstable' in the self-regulating regime "
            "(see docs/PROGRESS.md, Phase 2)",
        },
    )


@router.post("/recommend", tags=["planning"])
def recommend(body: RecommendRequest, request: Request) -> dict:
    cap = _require(request, "capacity", "capacity tables (artifacts/capacity_tables.json)")
    table = cap["tables"].get(str(int(body.sla_ms))) if float(body.sla_ms).is_integer() else None
    if table is None:
        raise HTTPException(
            status_code=422,
            detail=f"no capacity table for SLA {body.sla_ms} ms; available: {sorted(int(k) for k in cap['tables'])}",
        )
    best = table[0]  # sorted by capacity, highest first
    feasible = [r for r in table if r["capacity_rps"] >= body.arrival_rps]
    choice = min(feasible, key=lambda r: (r["p95_at_capacity_ms"], r["max_batch"])) if feasible else best
    replicas = math.ceil(body.arrival_rps / best["capacity_rps"]) if best["capacity_rps"] > 0 else None
    planner = getattr(request.app.state, "cost_planner", None)
    cost = None
    if planner is not None and int(body.sla_ms) in planner.slas:
        plan = planner.plan(body.arrival_rps, int(body.sla_ms))
        rec = plan["recommendations"]
        cost = {
            "provenance": "ESTIMATED (see /cost for assumptions and limitations)",
            **{k: _compact(rec[k]) for k in ("cost_optimized", "balanced", "latency_optimized")},
        }
    return {
        "provenance": cap["provenance"],
        "sla_ms": body.sla_ms,
        "arrival_rps": body.arrival_rps,
        "cost": cost,
        "fits_one_replica": bool(feasible),
        "recommended": choice,
        "replicas_needed_at_best_policy": replicas,
        "best_policy": best,
        "rule": cap["rule"],
        "selection": "among policies whose capacity >= arrival_rps, the lowest p95 at its own capacity; "
        "if none fits, the highest-capacity policy and the replica count it needs",
    }


@router.post("/cost", tags=["planning"])
def cost(body: CostRequest, request: Request) -> dict:
    """Replicas, hosts and monthly cost to serve demand_rps within the SLA (ESTIMATED; see limitations)."""
    pl = _require(request, "cost_planner", "cost tables (artifacts/cost_tables.json) and configs/pricing.json")
    sla = int(body.sla_ms) if float(body.sla_ms).is_integer() else None
    if sla not in pl.slas:
        raise HTTPException(status_code=422, detail=f"SLA {body.sla_ms} ms not precomputed; available: {pl.slas}")
    inst_key = body.instance or pl.pricing["default"]
    inst = pl.pricing["instances"].get(inst_key)
    if inst is None:
        raise HTTPException(
            status_code=422, detail=f"unknown instance {inst_key!r}; known: {sorted(pl.pricing['instances'])}"
        )
    if body.replicas_per_host * REPLICA_VCPU > inst.vcpu:
        raise HTTPException(
            status_code=422,
            detail=f"{inst.instance_type} has {inst.vcpu} vCPU; {body.replicas_per_host} replicas need "
            f"{body.replicas_per_host * REPLICA_VCPU} (one replica = {REPLICA_VCPU} vCPU, as measured on the laptop)",
        )
    key = None
    if body.max_batch is not None:
        key = config_key(body.max_batch, body.max_wait_ms)
        if key not in pl.configs():
            raise HTTPException(
                status_code=422, detail=f"configuration {key} not precomputed; available: {pl.configs()}"
            )
    kw = {
        "instance_key": inst_key,
        "replicas_per_host": body.replicas_per_host,
        "contention_derate": body.contention_derate,
        "hourly_usd": body.hourly_price_usd,
        "band": body.band,
    }
    plan = pl.plan(body.demand_rps, sla, **kw)
    rec = plan["recommendations"]
    selected = next(r for r in plan["rows"] if r["config"] == key) if key else None
    subject = selected if selected is not None else rec["balanced"]
    any_feasible = rec["cost_optimized"] is not None
    derate = pl.t["defaults"]["contention_derate"] if body.contention_derate is None else body.contention_derate
    return {
        "provenance": {
            "capacity": "SIMULATED (in-server-calibrated simulator on MEASURED service times)",
            "cost": "ESTIMATED (hypothetical deployment; list prices x provisioned hours)",
        },
        "request": body.model_dump(),
        "feasible": bool(selected["feasible"]) if selected is not None else any_feasible,
        "reason": (selected or {}).get("reason")
        if selected is not None and not selected["feasible"]
        else (None if any_feasible else "no precomputed configuration meets this SLA"),
        "selected": _compact(selected),
        "recommendations": {k: _compact(rec[k]) for k in ("cost_optimized", "balanced", "latency_optimized")},
        "alternative_if_infeasible": _compact(rec["cost_optimized"])
        if selected is not None and not selected["feasible"]
        else None,
        "baselines": {k: _compact(v) for k, v in plan["baselines"].items()},
        "savings_of": subject["config"] if subject else None,
        "savings": pl.savings_vs(subject, plan["baselines"]) if subject else None,
        "pricing": {
            **cost_model.instance_dict(inst),
            "hourly_usd_used": body.hourly_price_usd or inst.hourly_usd,
            "billing": pl.pricing["billing"],
        },
        "assumptions": {
            "capacity_band": body.band,
            "guard_factor": pl.guard[body.band],
            "http_allowance_ms": round(pl.allowance_ms, 2),
            "utilization_cap": pl.t["util_cap"],
            "replicas_per_host": body.replicas_per_host,
            "contention_derate": derate if body.replicas_per_host > 1 else 0.0,
            "contention_derate_is": "assumed, not measured",
            "replica_vcpu": REPLICA_VCPU,
            "rule": pl.t["rule"],
            "bands": list(BANDS),
        },
        "limitations": LIMITATIONS,
    }


@router.get("/drift", tags=["monitoring"])
def drift(request: Request) -> dict:
    return request.app.state.drift.report()


@router.get("/report", tags=["monitoring"])
def report(request: Request) -> dict:
    st = request.app.state
    stats = st.stats_fn()
    return build_report(stats, st.drift.report(), st.policy_state())


def default_paths(device: str = "cpu") -> dict:
    return {
        "profile": config.MEASURED_DIR / f"service_profile_{device}.csv",
        "roofline": config.MEASURED_DIR / f"roofline_{device}.json",
        "predictor": config.ARTIFACTS_DIR / "sla_model.joblib",
        "capacity": config.ARTIFACTS_DIR / "capacity_tables.json",
        "cost_tables": config.ARTIFACTS_DIR / "cost_tables.json",
        "pricing": config.ROOT / "configs" / "pricing.json",
        "scenarios": config.SIMULATED_DIR / "scenarios.csv",
    }
