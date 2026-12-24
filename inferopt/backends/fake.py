"""Deterministic stand-in backend for tests: sleeps `base_ms + per_item_ms * n` and records batch sizes."""

from __future__ import annotations

import time
from collections.abc import Sequence

from inferopt.backends.base import InferenceBackend


class FakeBackend(InferenceBackend):
    name = "fake"

    def __init__(self, base_ms: float = 5.0, per_item_ms: float = 1.0, fail_on_call: int | None = None) -> None:
        self.base_ms = base_ms
        self.per_item_ms = per_item_ms
        self.fail_on_call = fail_on_call  # 0-based call index that raises, for error-path tests
        self.calls: list[int] = []
        self.loaded = False

    def load(self) -> None:
        self.loaded = True

    def expected_ms(self, n: int) -> float:
        return self.base_ms + self.per_item_ms * n

    def infer(self, seq_lens: Sequence[int]) -> float:
        n = len(seq_lens)
        call_index = len(self.calls)
        self.calls.append(n)
        if self.fail_on_call is not None and call_index == self.fail_on_call:
            raise RuntimeError(f"injected failure on call {call_index}")
        start = time.perf_counter()
        time.sleep(self.expected_ms(n) / 1000.0)
        return (time.perf_counter() - start) * 1000.0

    def device_memory_bytes(self) -> int:
        return 0
