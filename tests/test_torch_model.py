"""Torch tests; skipped automatically where torch is not installed (the CI test job)."""

import pytest

torch = pytest.importorskip("torch")

from inferopt.backends.torch_backend import TorchBackend  # noqa: E402
from inferopt.profiling.benchmark import count_bytes, count_flops  # noqa: E402
from inferopt.profiling.model import build_model, make_batch  # noqa: E402


def test_model_output_shape_and_padding_mask():
    model = build_model()
    tokens, mask = make_batch([5, 9, 3], torch.Generator().manual_seed(0))
    assert tokens.shape == (3, 9) and mask is not None and mask.sum().item() == (9 - 5) + (9 - 3)
    with torch.inference_mode():
        out = model(tokens, mask)
    assert out.shape == (3, 2) and torch.isfinite(out).all()


def test_equal_lengths_need_no_mask():
    _, mask = make_batch([8, 8], torch.Generator().manual_seed(0))
    assert mask is None


def test_flop_count_nonzero_and_linear_in_batch():
    model = build_model()
    f1, f2 = count_flops(model, 1, 16), count_flops(model, 2, 16)
    assert f1 > 0
    assert f2 == pytest.approx(2 * f1, rel=0.01)


def test_byte_count_positive():
    assert count_bytes(build_model(), 1, 16) > 0


def test_torch_backend_times_a_batch():
    be = TorchBackend(device="cpu", threads=1)
    be.load()
    assert be.infer([16, 8]) > 0
    assert be.device_memory_bytes() > 0
