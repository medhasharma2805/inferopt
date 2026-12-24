"""Backend interface shared by the benchmark, the simulator's calibration and the server."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence


class InferenceBackend(ABC):
    """Executes one batch synchronously and reports how long the execution itself took."""

    name: str = "base"

    @abstractmethod
    def load(self) -> None:
        """Load weights and set up the device. Called once before the first `infer`."""

    @abstractmethod
    def infer(self, seq_lens: Sequence[int]) -> float:
        """Run one batch (one request per entry, each with its sequence length). Returns execution time in ms."""

    @abstractmethod
    def device_memory_bytes(self) -> int:
        """Memory currently held on the execution device (process RSS for CPU)."""
