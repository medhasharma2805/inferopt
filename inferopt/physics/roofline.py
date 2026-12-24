"""Roofline model: attainable throughput = min(peak compute, arithmetic intensity x memory bandwidth).

Units: FLOPs and bytes per batch, GFLOP/s, GB/s (1e9). Arithmetic intensity (AI) is FLOP per byte.
"""

from __future__ import annotations


def arithmetic_intensity(flops: float, bytes_moved: float) -> float:
    if bytes_moved <= 0:
        raise ValueError("bytes_moved must be positive")
    return flops / bytes_moved


def ridge_point(peak_gflops: float, bandwidth_gbs: float) -> float:
    """AI at which the compute roof and the memory roof meet (FLOP/byte)."""
    return peak_gflops / bandwidth_gbs


def attainable_gflops(ai: float, peak_gflops: float, bandwidth_gbs: float) -> float:
    return min(peak_gflops, ai * bandwidth_gbs)


def bound(ai: float, peak_gflops: float, bandwidth_gbs: float) -> str:
    return "compute" if ai >= ridge_point(peak_gflops, bandwidth_gbs) else "memory"


def efficiency(achieved_gflops: float, ai: float, peak_gflops: float, bandwidth_gbs: float) -> float:
    """Fraction of the roofline ceiling actually achieved at this AI."""
    return achieved_gflops / attainable_gflops(ai, peak_gflops, bandwidth_gbs)
