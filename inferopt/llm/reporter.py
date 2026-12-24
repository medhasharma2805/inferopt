"""Operational report: deterministic rule-based alerts rendered with a template.

The optional LLM narrative from the spec is deferred (one-day scope). `generator` is always "template", and no
API key is read or required.
"""

from __future__ import annotations

from typing import Any


def alerts(stats: dict[str, Any], drift: dict[str, Any], policy_state: dict[str, Any]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    submitted = max(stats.get("submitted", 0), 1)
    rej = stats.get("rejected", 0) / submitted
    err = stats.get("error", 0) / submitted
    if rej > 0.05:
        out.append(
            {
                "severity": "warning",
                "rule": "rejection_rate>5%",
                "detail": f"{rej:.1%} of requests rejected (load shedding or queue full)",
            }
        )
    if err > 0:
        out.append({"severity": "critical", "rule": "backend_errors>0", "detail": f"{err:.1%} of requests failed"})
    p95, sla = stats.get("recent_p95_ms"), policy_state.get("sla_ms")
    if p95 is not None and sla is not None and p95 > sla:
        out.append({"severity": "warning", "rule": "p95>SLA", "detail": f"recent p95 {p95:.1f} ms > SLA {sla:.0f} ms"})
    slow = policy_state.get("slowdown")
    if slow is not None and slow > 1.5:
        out.append(
            {
                "severity": "warning",
                "rule": "slowdown>1.5",
                "detail": f"host executes {slow:.2f}x slower than its offline profile",
            }
        )
    if drift.get("status") in ("moderate", "major"):
        worst = max(drift["features"].items(), key=lambda kv: kv[1]["psi"])
        out.append(
            {
                "severity": "warning" if drift["status"] == "moderate" else "critical",
                "rule": "input_drift",
                "detail": f"{drift['status']} drift; worst feature {worst[0]} (PSI {worst[1]['psi']:.2f})",
            }
        )
    return out


def build_report(stats: dict[str, Any], drift: dict[str, Any], policy_state: dict[str, Any]) -> dict[str, Any]:
    found = alerts(stats, drift, policy_state)
    lines = [
        f"Requests: {stats.get('submitted', 0)} submitted, {stats.get('ok', 0)} served, "
        f"{stats.get('rejected', 0)} rejected, {stats.get('error', 0)} failed, {stats.get('cancelled', 0)} cancelled.",
        f"Policy: {policy_state.get('policy')} (batch {policy_state.get('knee', policy_state.get('max_batch'))}).",
        f"Drift status: {drift.get('status', 'unknown')} over {drift.get('rows', 0)} /predict inputs.",
    ]
    lines += [f"[{a['severity'].upper()}] {a['detail']}" for a in found] or ["No alerts."]
    return {"generator": "template", "alerts": found, "text": "\n".join(lines)}
