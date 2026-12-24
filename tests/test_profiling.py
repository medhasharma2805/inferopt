"""Torch-free tests: fake backend, roofline maths, benchmark statistics and the host gate."""

import pytest

from inferopt.backends.fake import FakeBackend
from inferopt.physics import roofline as rl
from inferopt.profiling.benchmark import capacity_knee, host_gate, summarize


def test_fake_backend_sleeps_and_records_calls():
    be = FakeBackend(base_ms=2.0, per_item_ms=1.0)
    be.load()
    ms = be.infer([64] * 3)
    assert be.calls == [3]
    assert ms >= 5.0 * 0.95  # never faster than requested; upper bound left loose for slow CI hosts


def test_fake_backend_injected_failure():
    be = FakeBackend(base_ms=0.0, per_item_ms=0.0, fail_on_call=1)
    be.infer([1])
    with pytest.raises(RuntimeError):
        be.infer([1])
    assert be.calls == [1, 1]


def test_roofline_bound_and_attainable():
    peak, bw = 200.0, 20.0  # ridge = 10 FLOP/byte
    assert rl.ridge_point(peak, bw) == 10.0
    assert rl.bound(5.0, peak, bw) == "memory"
    assert rl.bound(50.0, peak, bw) == "compute"
    assert rl.attainable_gflops(5.0, peak, bw) == 100.0
    assert rl.attainable_gflops(50.0, peak, bw) == 200.0
    assert rl.efficiency(50.0, 5.0, peak, bw) == 0.5


def test_summarize_and_knee():
    # b=1 -> 1 req / 10 ms = 100 rps; b=4 -> 4 / 20 ms = 200 rps; b=8 -> 8 / 50 ms = 160 rps
    rows = summarize({1: [10.0] * 5, 4: [20.0] * 5, 8: [50.0] * 5})
    assert [r["batch_size"] for r in rows] == [1, 4, 8]
    assert rows[1]["throughput_rps"] == pytest.approx(200.0)
    assert rows[0]["cv"] == 0.0
    assert capacity_knee(rows) == 4


def test_summarize_percentiles():
    row = summarize({2: list(range(1, 101))})[0]
    assert row["median_ms"] == pytest.approx(50.5)
    assert row["p95_ms"] == pytest.approx(95.05)
    assert row["p99_ms"] == pytest.approx(99.01)


def _gate(paging_seq, avail_mb=8000.0, disk_gb=50.0):
    it = iter(paging_seq)
    return host_gate(
        window_s=0.0,
        paging_mb=lambda: next(it),
        available_mb=lambda: avail_mb,
        disk_free_gb=lambda: disk_gb,
        sleep=lambda s: None,
    )


def test_host_gate_passes_on_quiet_host():
    assert _gate([1000.0, 1010.0])["ok"]


def test_host_gate_rejects_paging_growth_not_total_swap():
    assert _gate([5000.0, 5000.0])["ok"]  # large but stable swap is fine
    g = _gate([1000.0, 1200.0])
    assert not g["ok"] and "paging grew" in g["reasons"][0]


def test_host_gate_rejects_low_ram_and_disk():
    g = _gate([0.0, 0.0], avail_mb=500.0, disk_gb=0.2)
    assert len(g["reasons"]) == 2
