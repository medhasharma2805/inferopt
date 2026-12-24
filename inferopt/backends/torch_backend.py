"""PyTorch backend for cpu / mps / cuda.

Timing rule: inputs are built *before* the clock starts (the legacy benchmark timed random-number generation), and the
device is synchronised before the clock stops (GPU kernels launch asynchronously; without a sync you time the launch).
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import psutil
import torch

from inferopt import config
from inferopt.backends.base import InferenceBackend
from inferopt.profiling.model import build_model, make_batch


class TorchBackend(InferenceBackend):
    name = "torch"

    def __init__(self, device: str = "cpu", threads: int = config.TORCH_THREADS, seed: int = config.SEED) -> None:
        self.device = torch.device(device)
        self.threads = threads
        self.seed = seed
        self.model: torch.nn.Module | None = None
        self._generator = torch.Generator().manual_seed(seed)

    def load(self) -> None:
        torch.set_num_threads(self.threads)
        self.model = build_model(self.seed).to(self.device)

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()

    def infer(self, seq_lens: Sequence[int]) -> float:
        if self.model is None:
            raise RuntimeError("call load() first")
        tokens, mask = make_batch(seq_lens, self._generator)
        tokens = tokens.to(self.device)
        mask = mask.to(self.device) if mask is not None else None
        self._sync()
        start = time.perf_counter()
        with torch.inference_mode():
            self.model(tokens, mask)
        self._sync()
        return (time.perf_counter() - start) * 1000.0

    def device_memory_bytes(self) -> int:
        if self.device.type == "cuda":
            return int(torch.cuda.memory_allocated(self.device))
        if self.device.type == "mps":
            return int(torch.mps.current_allocated_memory())
        return int(psutil.Process().memory_info().rss)
