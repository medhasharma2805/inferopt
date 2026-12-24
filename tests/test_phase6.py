"""Phase 6: cost arithmetic, unit conversions, rounding, infeasible cases, pricing file, /cost and /recommend."""

import math

import pytest
from fastapi.testclient import TestClient

from inferopt import config
from inferopt.backends.fake import FakeBackend
from inferopt.cost import model as cm
from inferopt.cost.capacity import inserver_ratios, scaled_model
from inferopt.cost.planner import CostPlanner
from inferopt.physics.service import ServiceTimeModel
from inferopt.serving.app import create_app
from inferopt.serving.policies import FixedPolicy

INST = cm.Instance("t", "AWS", "c7i.4xlarge", "us-east-1", 16, 32, 0.714, "verified", "2026-12-19", "https://x")


def test_unit_conversions_and_rounding():
    assert cm.monthly_usd(1.0) == 730.0 and cm.annual_usd(1.0) == 8760.0
    assert math.isclose(cm.annual_usd(0.714), 12 * cm.monthly_usd(0.714))
    assert cm.money(0.125) == 0.13 and cm.money(2.675) == 2.68  # half-up, not banker's / binary-float rounding
    assert cm.money(13030.499999) == 13030.5
    assert cm.ceil_div(20_000, 400) == 50
    assert cm.ceil_div(20_000, 400.0000000001) == 50  # float noise does not add a replica
    assert cm.ceil_div(20_001, 400) == 51 and cm.ceil_div(0, 400) == 0
    for bad in (0, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            cm.ceil_div(100, bad)


def test_sizing_by_hand():
    # C=450, derate 0.10 -> C_eff=405; 20000/405 = 49.38 -> 50 replicas -> 25 hosts x $0.714 = $17.85/h
    s = cm.size(20_000, 450, 550, INST, replicas_per_host=2, contention_derate=0.10)
    assert (s["replicas"], s["hosts"], s["empty_replica_slots"]) == (50, 25, 0)
    assert math.isclose(s["hourly_usd"], 17.85) and math.isclose(s["monthly_usd"], 17.85 * 730)
    assert math.isclose(s["annual_usd"], 17.85 * 8760)
    assert math.isclose(s["provisioned_capacity_rps"], 50 * 405)
    assert math.isclose(s["utilization_rho"], 20_000 / (50 * 550 * 0.9))
    assert s["fill_of_safe_capacity"] <= 1.0  # never provisions below demand
    # one replica per host: the derate does not apply; odd replica counts do not leave empty slots
    one = cm.size(20_000, 450, 550, INST, replicas_per_host=1, contention_derate=0.10)
    assert one["contention_derate"] == 0.0 and (one["replicas"], one["hosts"]) == (45, 45)
    odd = cm.size(1_000, 450, 550, INST, replicas_per_host=2)  # 3 replicas -> 2 hosts, 1 empty slot
    assert (odd["replicas"], odd["hosts"], odd["empty_replica_slots"]) == (3, 2, 1)
    assert cm.size(20_000, 450, 550, INST, hourly_usd=1.0)["price_status"] == "user-supplied"


def test_infeasible_and_invalid_inputs():
    for kw in ({"capacity_rps": 0}, {"capacity_rps": -5}):
        with pytest.raises(ValueError, match="infeasible|positive"):
            cm.size(1000, kw["capacity_rps"], 550, INST)
    with pytest.raises(ValueError):
        cm.size(1000, 450, 550, INST, replicas_per_host=0)
    with pytest.raises(ValueError):
        cm.size(1000, 450, 550, INST, contention_derate=1.0)
    with pytest.raises(ValueError):
        cm.size(1000, 450, 550, INST, hourly_usd=0)
    with pytest.raises(ValueError):
        cm.Instance("bad", "x", "x", "x", 8, 16, -1.0, "pending", "", "")
    assert cm.savings(80, 100) == pytest.approx(0.2) and cm.savings(120, 100) == pytest.approx(-0.2)
    assert cm.savings(1, 0) is None


def test_pareto_and_recommendation_rules():
    rows = [
        {"config": "a", "monthly_usd": 100, "p95_ms": 40},
        {"config": "b", "monthly_usd": 100, "p95_ms": 30},  # cost tie with a -> lower p95 wins
        {"config": "c", "monthly_usd": 150, "p95_ms": 20},
        {"config": "d", "monthly_usd": 300, "p95_ms": 19},
        {"config": "e", "monthly_usd": 200, "p95_ms": 50},  # dominated
    ]
    mask = cm.pareto_mask([r["monthly_usd"] for r in rows], [r["p95_ms"] for r in rows])
    assert mask == [False, True, True, True, False]
    rec = cm.recommend(rows)
    assert rec["cost_optimized"]["config"] == "b" and rec["cost_ties"] == ["a", "b"]
    assert rec["latency_optimized"]["config"] == "d"
    # balanced: log(cost/100) + log(p95/19): b 0.457, c 0.457+... -> computed explicitly
    scores = {
        r["config"]: math.log(r["monthly_usd"] / 100) + math.log(r["p95_ms"] / 19) for r in rows if r["config"] in "bcd"
    }
    assert rec["balanced"]["config"] == min(scores, key=scores.get)
    assert cm.recommend([])["balanced"] is None


def test_scaled_model_is_exact_and_ratios_extrapolate():
    svc = ServiceTimeModel.from_csv(config.MEASURED_DIR / "service_profile_cpu.csv")
    s2 = scaled_model(svc, 2.0)
    for b in (1, 8, 24, 64):
        assert s2.mean_ms(b) == pytest.approx(2 * svc.mean_ms(b), rel=1e-9)
        assert s2.quantile_ms(b, 0.95) == pytest.approx(2 * svc.quantile_ms(b, 0.95), rel=1e-9)
    import pandas as pd

    r = inserver_ratios(svc, pd.read_csv(config.MEASURED_DIR / "service_inserver_vs_offline.csv"))
    assert r[24]["source"] == "measured" and r[24]["ratio"] == pytest.approx(1.118, abs=1e-3)
    assert r[64]["source"].startswith("extrapolated") and r[64]["ratio"] == r[24]["ratio"]


def test_pricing_file_is_sourced():
    p = cm.load_pricing()
    assert p["default"] in p["instances"]
    for inst in p["instances"].values():
        assert inst.hourly_usd > 0 and inst.source_url.startswith("https://")
        assert inst.status in ("verified", "pending") and inst.retrieved


def _synthetic_planner() -> CostPlanner:
    def cfg(b, cap50, cap100):
        mk = lambda c: {"capacity_rps": c, "rho_at_capacity": (c / 500) or None, "binding": "sla", "verified": True}  # noqa: E731
        bands = lambda c: {k: mk(c) for k in ("optimistic", "central", "conservative")}  # noqa: E731
        return {
            "max_batch": b,
            "max_wait_ms": 0.0,
            "mu_rps": 500.0,
            "capacity": {"50": bands(cap50), "100": bands(cap100)},
            "p95_curve": {"rate_rps": [10.0, 425.0], "p95_ms": [5.0, 40.0]},
        }

    tables = {
        "slas": [50, 100],
        "util_cap": 0.85,
        "guard": {"optimistic": 1.0, "central": 1.0, "conservative": 1.0},
        "http_allowance_ms": 0.0,
        "defaults": {"replicas_per_host": 2, "contention_derate": 0.0},
        "rule": "synthetic",
        "configs": {"b1_w0": cfg(1, 0.0, 200.0), "b32_w10": cfg(32, 0.0, 400.0), "b24_w0": cfg(24, 300.0, 400.0)},
    }
    return CostPlanner(tables, cm.load_pricing())


def test_planner_handles_infeasible_configs():
    pl = _synthetic_planner()
    plan = pl.plan(1000, 50)
    rows = {r["config"]: r for r in plan["rows"]}
    assert rows["b1_w0"]["feasible"] is False and "SLA" in rows["b1_w0"]["reason"]
    assert plan["recommendations"]["cost_optimized"]["config"] == "b24_w0"
    sv = pl.savings_vs(rows["b24_w0"], plan["baselines"])
    assert sv["no_batching"]["saving_frac"] is None and "infeasible" in sv["no_batching"]["note"]
    assert pl.savings_vs(rows["b1_w0"], plan["baselines"])["knee_b24_w0"] is None
    with pytest.raises(ValueError):
        pl.plan(1000, 75)
    # SLA 100: everything feasible; b1 needs 5 replicas (3 hosts), b24 needs 3 (2 hosts)
    p100 = pl.plan(1000, 100)
    assert p100["baselines"]["no_batching"]["replicas"] == 5 and p100["baselines"]["no_batching"]["hosts"] == 3
    s = pl.savings_vs(p100["recommendations"]["cost_optimized"], p100["baselines"])
    assert s["no_batching"]["saving_frac"] == pytest.approx(1 - 2 / 3)


needs_tables = pytest.mark.skipif(
    not (config.ARTIFACTS_DIR / "cost_tables.json").exists(), reason="run python -m experiments.cost_model first"
)


def _client():
    return TestClient(create_app(backend=FakeBackend(base_ms=1.0, per_item_ms=0.1), policy=FixedPolicy(4, 2.0)))


@needs_tables
def test_cost_endpoint_matches_planner():
    pl = CostPlanner.load()
    with _client() as c:
        r = c.post("/cost", json={"demand_rps": 20_000, "sla_ms": 100})
        assert r.status_code == 200
        j = r.json()
        assert j["feasible"] is True and j["selected"] is None
        assert set(j["recommendations"]) == {"cost_optimized", "balanced", "latency_optimized"}
        assert set(j["baselines"]) == {"no_batching", "original_baseline_b32_w10", "knee_b24_w0"}
        assert j["pricing"]["status"] == "verified" and j["pricing"]["source_url"].startswith("https://")
        assert j["provenance"]["cost"].startswith("ESTIMATED") and j["limitations"]
        co = j["recommendations"]["cost_optimized"]
        exp = pl.size_config(co["config"], 20_000, 100)
        assert co["replicas"] == exp["replicas"] and co["monthly_usd"] == cm.money(exp["monthly_usd"])
        assert co["monthly_usd"] == cm.money(co["hosts"] * 0.714 * 730)
        assert co["provisioned_capacity_rps"] >= 20_000
        # a named configuration, a price override, and one replica per host
        one = c.post(
            "/cost",
            json={
                "demand_rps": 5000,
                "sla_ms": 200,
                "max_batch": 32,
                "max_wait_ms": 10,
                "instance": "aws_c7i_2xlarge",
                "replicas_per_host": 1,
                "hourly_price_usd": 1.0,
            },
        ).json()
        assert one["selected"]["config"] == "b32_w10" and one["selected"]["hosts"] == one["selected"]["replicas"]
        assert one["selected"]["monthly_usd"] == cm.money(one["selected"]["hosts"] * 730.0)
        assert one["savings_of"] == "b32_w10" and one["assumptions"]["contention_derate"] == 0.0
        # /recommend now carries the cost picks for the same SLA
        rec = c.post("/recommend", json={"sla_ms": 100, "arrival_rps": 20_000}).json()
        assert rec["cost"]["cost_optimized"]["config"] == co["config"]


@needs_tables
def test_cost_endpoint_validation():
    bad = [
        {},
        {"demand_rps": 0, "sla_ms": 100},
        {"demand_rps": -5, "sla_ms": 100},
        {"demand_rps": 1000, "sla_ms": 75},  # not precomputed
        {"demand_rps": 1000, "sla_ms": 100, "max_batch": 24},  # wait missing
        {"demand_rps": 1000, "sla_ms": 100, "max_batch": 20, "max_wait_ms": 0},  # not a precomputed config
        {"demand_rps": 1000, "sla_ms": 100, "instance": "nope"},
        {"demand_rps": 1000, "sla_ms": 100, "instance": "aws_c7i_2xlarge", "replicas_per_host": 2},  # 16 > 8 vCPU
        {"demand_rps": 1000, "sla_ms": 100, "contention_derate": 1.0},
        {"demand_rps": 1000, "sla_ms": 100, "hourly_price_usd": 0},
        {"demand_rps": 1000, "sla_ms": 100, "band": "made_up"},
    ]
    with _client() as c:
        for body in bad:
            assert c.post("/cost", json=body).status_code == 422, body


def test_contention_scales_latency_and_adds_replicas():
    pl = _synthetic_planner()  # curve: p95 rises linearly 5 -> 40 ms between 10 and 425 req/s; guard 1, no allowance
    assert pl.p95_at("b24_w0", 200.0, slowdown=1.0) == pytest.approx(5 + 35 * (190 / 415))
    # p95_s(λ) = s · p95(s·λ): a 25 % throughput loss (s = 4/3) evaluated on the uncontended curve
    s = 1 / 0.75
    assert pl.p95_at("b24_w0", 200.0, slowdown=s) == pytest.approx(s * (5 + 35 * (200 * s - 10) / 415))
    assert pl.p95_at("b24_w0", 400.0, slowdown=s) is None  # beyond the simulated curve
    # SLA 50 with capacity 300 and derate 0.25: the derated sizing alone would run each replica at ~225 req/s,
    # where the contended p95 is s·p95(300) = 4/3 · 29.5 ms = 39 ms <= 50, so no extra replica is needed;
    # with a 35 ms SLA cap the planner must add replicas until it fits
    r = pl.size_config("b24_w0", 1000, 50, contention_derate=0.25)
    assert r["replicas"] == math.ceil(1000 / 225) and r["p95_ms"] <= 50
    pl.t["configs"]["b24_w0"]["capacity"]["50"]["conservative"]["capacity_rps"] = 300.0
    tight = CostPlanner(dict(pl.t, slas=[50, 100]), pl.pricing)
    tight.t["configs"]["b24_w0"]["p95_curve"]["p95_ms"] = [5.0, 80.0]  # steeper curve: contention now breaks 50 ms
    r2 = tight.size_config("b24_w0", 1000, 50, contention_derate=0.25)
    assert r2["p95_ms"] <= 50 and r2["replicas"] > math.ceil(1000 / 225)


def test_metrics_expose_goodput_violations_and_cpu():
    with _client() as c:
        for _ in range(5):
            assert c.post("/infer", json={"seq_len": 16}).status_code == 200
        text = c.get("/metrics").text
    for name in (
        "inferopt_requests_within_sla_total",
        "inferopt_requests_late_total",
        "inferopt_sla_ms",
        "inferopt_process_cpu_percent",
        "inferopt_queue_depth",
        "inferopt_batch_size_bucket",
    ):
        assert name in text, name
    within = next(
        float(line.split()[-1]) for line in text.splitlines() if line.startswith("inferopt_requests_within_sla_total")
    )
    assert within == 5.0  # fake backend: a few ms, far inside the 100 ms SLA
