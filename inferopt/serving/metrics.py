"""Prometheus metrics (prefix `inferopt_`), registered on a per-app registry so tests can build many apps."""

from __future__ import annotations

import psutil
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

LATENCY_BUCKETS_MS = (1, 2, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500, 1000, 2000, 5000)
BATCH_BUCKETS = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)


class Metrics:
    def __init__(self) -> None:
        r = self.registry = CollectorRegistry()
        self.requests = Counter("inferopt_requests", "Requests by outcome", ["outcome"], registry=r)
        self.latency = Histogram(
            "inferopt_request_latency_ms",
            "In-server latency (enqueue -> result), ms",
            buckets=LATENCY_BUCKETS_MS,
            registry=r,
        )
        self.queue_wait = Histogram(
            "inferopt_queue_wait_ms", "Enqueue -> batch dispatch, ms", buckets=LATENCY_BUCKETS_MS, registry=r
        )
        self.batch_exec = Histogram(
            "inferopt_batch_exec_ms", "Backend execution time per batch, ms", buckets=LATENCY_BUCKETS_MS, registry=r
        )
        self.batch_size = Histogram("inferopt_batch_size", "Requests per batch", buckets=BATCH_BUCKETS, registry=r)
        self.queue_depth = Gauge("inferopt_queue_depth", "Requests waiting", registry=r)
        self.policy_max_batch = Gauge("inferopt_policy_max_batch", "Current max batch size", registry=r)
        self.policy_max_wait = Gauge("inferopt_policy_max_wait_ms", "Current max wait, ms", registry=r)
        self.slowdown = Gauge("inferopt_controller_slowdown", "Adaptive controller slowdown estimate", registry=r)
        self.rss = Gauge("inferopt_process_rss_bytes", "Resident memory of the server process", registry=r)
        self.breach_prob = Gauge("inferopt_breach_probability", "Last /predict SLA-breach probability", registry=r)
        self.sla_ms = Gauge("inferopt_sla_ms", "SLA used for the within-SLA / late counters, ms", registry=r)
        self.within_sla = Counter(
            "inferopt_requests_within_sla", "Served with in-server latency <= SLA (goodput numerator)", registry=r
        )
        self.late = Counter("inferopt_requests_late", "Served but in-server latency > SLA", registry=r)
        self.cpu = Gauge("inferopt_process_cpu_percent", "CPU of the server process (100 = one core)", registry=r)
        self._proc = psutil.Process()
        self._proc.cpu_percent(None)  # prime: the first call always returns 0
        self.drift_psi = Gauge("inferopt_drift_psi", "PSI of /predict inputs vs training data", ["feature"], registry=r)

    def refresh_process(self, queue_len: int, policy) -> None:
        self.queue_depth.set(queue_len)
        self.rss.set(self._proc.memory_info().rss)
        self.cpu.set(self._proc.cpu_percent(None))  # average since the previous scrape
        st = policy.state() if hasattr(policy, "state") else {}  # side-effect free, unlike current()
        b = st.get("knee", st.get("max_batch", st.get("batch")))
        if b is not None:
            self.policy_max_batch.set(b)
        self.policy_max_wait.set(st.get("max_wait_ms", 0.0))
        if "slowdown" in st:
            self.slowdown.set(st["slowdown"])

    def render(self) -> bytes:
        return generate_latest(self.registry)
