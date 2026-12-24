"""Generate monitoring/grafana/dashboards/inferopt.json (run: python monitoring/grafana/build_dashboard.py).

All queries use metrics exported by inferopt/serving/metrics.py. Latency here is IN-SERVER latency
(enqueue -> result); client-side latency adds HTTP overhead (1-5 ms measured in Phase 5).
"""

from __future__ import annotations

import json
from pathlib import Path

DS = {"type": "prometheus", "uid": "prometheus"}
W = "$__rate_interval"
TOTAL = f"sum(rate(inferopt_requests_total[{W}]))"
_id = iter(range(1, 1000))


def target(expr: str, legend: str, ref: str = "A") -> dict:
    return {"datasource": DS, "expr": expr, "legendFormat": legend, "refId": ref, "range": True}


def panel(title, exprs, x, y, w=8, h=8, unit="short", kind="timeseries", desc="", minv=None, maxv=None, extra=None):
    p = {
        "id": next(_id),
        "type": kind,
        "title": title,
        "description": desc,
        "datasource": DS,
        "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "targets": [target(e, lg, chr(65 + i)) for i, (e, lg) in enumerate(exprs)],
        "fieldConfig": {"defaults": {"unit": unit, "custom": {"lineWidth": 2, "fillOpacity": 8}}, "overrides": []},
        "options": {"legend": {"displayMode": "list", "placement": "bottom"}, "tooltip": {"mode": "multi"}},
    }
    if minv is not None:
        p["fieldConfig"]["defaults"]["min"] = minv
    if maxv is not None:
        p["fieldConfig"]["defaults"]["max"] = maxv
    if kind == "stat":
        p["options"] = {"reduceOptions": {"calcs": ["lastNotNull"]}, "colorMode": "none", "graphMode": "area"}
        p["fieldConfig"]["defaults"].pop("custom")
    if extra:
        p["fieldConfig"]["defaults"].update(extra)
    return p


def q(quant: float, metric: str) -> str:
    return f"histogram_quantile({quant}, sum(rate({metric}_bucket[{W}])) by (le))"


def build() -> dict:
    lat = "inferopt_request_latency_ms"
    viol = (
        f"(sum(rate(inferopt_requests_late_total[{W}])) + "
        f'sum(rate(inferopt_requests_total{{outcome=~"rejected|error"}}[{W}]))) / {TOTAL}'
    )
    panels = [
        # row 1: headline stats
        panel(
            "Throughput (served)",
            [(f'sum(rate(inferopt_requests_total{{outcome="ok"}}[{W}]))', "ok")],
            0,
            0,
            6,
            4,
            "reqps",
            "stat",
        ),
        panel(
            "Goodput (served within SLA)",
            [(f"sum(rate(inferopt_requests_within_sla_total[{W}]))", "goodput")],
            6,
            0,
            6,
            4,
            "reqps",
            "stat",
        ),
        panel("p95 in-server latency", [(q(0.95, lat), "p95")], 12, 0, 6, 4, "ms", "stat"),
        panel(
            "SLA violation rate (late + rejected + errors)",
            [(viol, "violations")],
            18,
            0,
            6,
            4,
            "percentunit",
            "stat",
            minv=0,
            maxv=1,
        ),
        # row 2: traffic and latency
        panel(
            "Request rate by outcome",
            [(f"sum by (outcome) (rate(inferopt_requests_total[{W}]))", "{{outcome}}")],
            0,
            4,
            8,
            8,
            "reqps",
            desc="ok / rejected (503, admission control or shutdown) / error (500)",
        ),
        panel(
            "In-server latency p50 / p95 / p99",
            [(q(0.50, lat), "p50"), (q(0.95, lat), "p95"), (q(0.99, lat), "p99"), ("inferopt_sla_ms", "SLA")],
            8,
            4,
            8,
            8,
            "ms",
            desc="Histogram quantiles (bucket-interpolated). Dashed reference: SLA.",
        ),
        panel(
            "Goodput vs throughput",
            [
                (f'sum(rate(inferopt_requests_total{{outcome="ok"}}[{W}]))', "throughput (served)"),
                (f"sum(rate(inferopt_requests_within_sla_total[{W}]))", "goodput (within SLA)"),
                (f"sum(rate(inferopt_requests_late_total[{W}]))", "served late"),
            ],
            16,
            4,
            8,
            8,
            "reqps",
        ),
        # row 3: queue and batching
        panel("Queue depth", [("inferopt_queue_depth", "waiting requests")], 0, 12, 8, 7, "short", minv=0),
        panel(
            "Batch size (mean, p95)",
            [
                (f"sum(rate(inferopt_batch_size_sum[{W}])) / sum(rate(inferopt_batch_size_count[{W}]))", "mean"),
                (q(0.95, "inferopt_batch_size"), "p95"),
            ],
            8,
            12,
            8,
            7,
            "short",
            minv=0,
        ),
        panel(
            "Queue wait and batch execution p95",
            [(q(0.95, "inferopt_queue_wait_ms"), "queue wait p95"), (q(0.95, "inferopt_batch_exec_ms"), "exec p95")],
            16,
            12,
            8,
            7,
            "ms",
            minv=0,
        ),
        # row 4: admission and controller
        panel(
            "Rejection rate",
            [(f'sum(rate(inferopt_requests_total{{outcome="rejected"}}[{W}])) / {TOTAL}', "rejected / offered")],
            0,
            19,
            8,
            7,
            "percentunit",
            minv=0,
            maxv=1,
        ),
        panel(
            "Controller state",
            [
                ("inferopt_policy_max_batch", "max batch (knee)"),
                ("inferopt_policy_max_wait_ms", "max wait ms"),
                ("inferopt_controller_slowdown", "slowdown estimate"),
            ],
            8,
            19,
            8,
            7,
            "short",
            desc="Adaptive controller: knee batch and EWMA slowdown (measured exec / profiled exec).",
        ),
        panel(
            "SLA-breach probability (/predict, advisory)",
            [("inferopt_breach_probability", "probability")],
            16,
            19,
            8,
            7,
            "percentunit",
            minv=0,
            maxv=1,
        ),
        # row 5: resources and drift
        panel(
            "Server CPU", [("inferopt_process_cpu_percent", "cpu % (100 = one core)")], 0, 26, 8, 7, "percent", minv=0
        ),
        panel("Server memory (RSS)", [("inferopt_process_rss_bytes", "rss")], 8, 26, 8, 7, "bytes", minv=0),
        panel(
            "Input drift (PSI per feature)",
            [("inferopt_drift_psi", "{{feature}}")],
            16,
            26,
            8,
            7,
            "short",
            desc="PSI of /predict inputs vs training scenarios; > 0.2 usually treated as significant drift.",
            minv=0,
        ),
    ]
    return {
        "uid": "inferopt-serving",
        "title": "InferOpt - inference serving",
        "tags": ["inferopt"],
        "timezone": "browser",
        "schemaVersion": 39,
        "version": 1,
        "refresh": "5s",
        "time": {"from": "now-15m", "to": "now"},
        "editable": False,
        "panels": panels,
    }


if __name__ == "__main__":
    out = Path(__file__).parent / "dashboards" / "inferopt.json"
    out.write_text(json.dumps(build(), indent=2) + "\n")
    print(f"wrote {out}")
