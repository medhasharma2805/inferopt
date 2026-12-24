"""asyncio dynamic batcher: collects requests and runs them as batches on ONE executor thread.

Request lifecycle
  1. `submit(seq_len)`: reject immediately (raise `Overloaded`) if the queue is full or `policy.admit` says no;
     otherwise enqueue a future and wake the loop.
  2. `_run` loop: ask `policy.current()` for (max_batch, max_wait); wait until the batch is full or the oldest
     request's deadline passes.
  3. Take up to max_batch live requests (futures cancelled by a disconnected client are skipped) and run
     `backend.infer` via `run_in_executor` on a single worker thread.
     - One thread because the model already uses all its intra-op threads; two concurrent batches would compete for
       the same cores and both get slower. It also keeps the event loop free to accept requests while a batch runs.
  4. Resolve each future (skip already-done ones), or on error fail *only this batch*; then `policy.observe(...)`,
     the metrics callback, and a bounded history entry.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from inferopt import config
from inferopt.backends.base import InferenceBackend
from inferopt.serving.policies import BatchObservation, BatchPolicy

log = logging.getLogger("inferopt.batcher")


class Overloaded(Exception):
    """Request rejected at admission (queue bound or policy shedding)."""


class ShuttingDown(Exception):
    """Batcher is stopping; no new work accepted."""


class BatchFailed(Exception):
    """The backend raised while executing this request's batch."""


@dataclass(frozen=True)
class InferResult:
    exec_ms: float  # backend execution time of the batch
    queue_wait_ms: float  # enqueue -> batch dispatch
    total_ms: float  # enqueue -> result (in-server latency)
    batch_size: int


@dataclass(frozen=True)
class BatchRecord:
    t_ms: float
    batch_size: int
    exec_ms: float
    queue_len_after: int
    ok: bool


@dataclass
class _Pending:
    seq_len: int
    future: asyncio.Future
    enqueued_ms: float


def _now_ms() -> float:
    return time.perf_counter() * 1000.0


class DynamicBatcher:
    def __init__(
        self,
        backend: InferenceBackend,
        policy: BatchPolicy,
        max_queue: int = config.MAX_QUEUE,
        on_batch: Callable[[BatchRecord, list[InferResult]], None] | None = None,
        history: int = 1000,
    ) -> None:
        self.backend = backend
        self.policy = policy
        self.max_queue = max_queue
        self.on_batch = on_batch
        self.history: deque[BatchRecord] = deque(maxlen=history)
        self._queue: deque[_Pending] = deque()
        self._wakeup = asyncio.Event()
        self._executor: ThreadPoolExecutor | None = None
        self._task: asyncio.Task | None = None
        self._stopping = False
        self.counts = {"submitted": 0, "rejected": 0, "ok": 0, "error": 0, "cancelled": 0}

    # ------------------------------------------------------------------ lifecycle

    async def start(self) -> None:
        if self._task is not None:
            return
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inferopt-infer")
        self._stopping = False
        self._task = asyncio.create_task(self._run(), name="inferopt-batcher")
        log.info("batcher started", extra={"policy": repr(self.policy), "max_queue": self.max_queue})

    async def stop(self) -> None:
        """Stop accepting work, finish the batch in flight, fail anything still queued, release the thread."""
        self._stopping = True
        self._wakeup.set()
        if self._task is not None:
            await self._task
            self._task = None
        while self._queue:
            p = self._queue.popleft()
            if not p.future.done():
                p.future.set_exception(ShuttingDown("server shutting down"))
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        log.info("batcher stopped", extra=dict(self.counts))

    @property
    def queue_len(self) -> int:
        return len(self._queue)

    # ------------------------------------------------------------------ submit

    async def submit(self, seq_len: int) -> InferResult:
        if self._stopping or self._task is None:
            raise ShuttingDown("batcher is not running")
        self.counts["submitted"] += 1
        depth = len(self._queue)
        if depth >= self.max_queue or not self.policy.admit(depth):
            self.counts["rejected"] += 1
            raise Overloaded(f"rejected at queue depth {depth}")
        fut = asyncio.get_running_loop().create_future()
        self._queue.append(_Pending(seq_len, fut, _now_ms()))
        self._wakeup.set()
        try:
            return await fut
        except asyncio.CancelledError:
            self.counts["cancelled"] += 1  # client went away; the batch loop skips done futures
            raise

    # ------------------------------------------------------------------ loop

    def _drop_cancelled_head(self) -> None:
        while self._queue and self._queue[0].future.done():
            self._queue.popleft()

    async def _wait_for_batch(self, max_batch: int, max_wait_ms: float) -> None:
        deadline = self._queue[0].enqueued_ms + max_wait_ms
        while len(self._queue) < max_batch and not self._stopping:
            remaining = deadline - _now_ms()
            if remaining <= 0:
                return
            self._wakeup.clear()
            try:
                await asyncio.wait_for(self._wakeup.wait(), remaining / 1000.0)
            except TimeoutError:
                return

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            if self._stopping:
                return  # the batch in flight has finished; stop() fails whatever is still queued
            self._drop_cancelled_head()
            if not self._queue:
                self._wakeup.clear()
                await self._wakeup.wait()
                continue
            max_batch, max_wait_ms = self.policy.current()
            await self._wait_for_batch(max_batch, max_wait_ms)
            batch: list[_Pending] = []
            while self._queue and len(batch) < max_batch:
                p = self._queue.popleft()
                if not p.future.done():
                    batch.append(p)
            if not batch:
                continue
            dispatch_ms = _now_ms()
            try:
                exec_ms = await loop.run_in_executor(self._executor, self.backend.infer, [p.seq_len for p in batch])
            except Exception as exc:  # noqa: BLE001 - isolate the failure to this batch
                log.error("batch failed", extra={"batch_size": len(batch), "error": repr(exc)})
                for p in batch:
                    if not p.future.done():
                        p.future.set_exception(BatchFailed(str(exc)))
                self.counts["error"] += len(batch)
                rec = BatchRecord(_now_ms(), len(batch), float("nan"), len(self._queue), ok=False)
                self.history.append(rec)
                if self.on_batch:
                    self.on_batch(rec, [])
                continue
            done_ms = _now_ms()
            results = []
            for p in batch:
                r = InferResult(exec_ms, dispatch_ms - p.enqueued_ms, done_ms - p.enqueued_ms, len(batch))
                results.append(r)
                if not p.future.done():
                    p.future.set_result(r)
                    self.counts["ok"] += 1
            obs = BatchObservation(len(batch), exec_ms, len(self._queue), done_ms)
            self.policy.observe(obs)
            rec = BatchRecord(done_ms, len(batch), exec_ms, len(self._queue), ok=True)
            self.history.append(rec)
            if self.on_batch:
                self.on_batch(rec, results)
