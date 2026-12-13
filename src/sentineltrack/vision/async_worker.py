"""Async non-blocking and sync deterministic embedding execution worker."""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class EmbeddingStats:
    """Execution counters for monitoring queue drops vs deterministic sync execution."""

    submitted: int
    completed: int
    dropped: int
    errors: int


class EmbeddingExecutor:
    """Dispatches embedding jobs either synchronously (--sync-embeddings) or on a worker thread.

    In live mode (sync=False), a bounded queue drops the oldest stale job when full so
    the main detection/ByteTrack loop never blocks during track-birth bursts.
    In evaluation mode (sync=True), every job executes inline with zero dropped tasks.
    """

    def __init__(self, *, sync: bool = False, max_queue_size: int = 16) -> None:
        self.sync = bool(sync)
        self._queue: queue.Queue[Callable[[], None] | None] = queue.Queue(
            maxsize=max(1, int(max_queue_size))
        )
        self._lock = threading.RLock()
        self._submitted = 0
        self._completed = 0
        self._dropped = 0
        self._errors = 0
        self._thread: threading.Thread | None = None
        self._running = False

    def start(self) -> None:
        """Start background worker thread when running in async mode."""
        if self.sync:
            return
        with self._lock:
            if self._running:
                return
            self._running = True
            self._thread = threading.Thread(
                target=self._worker_loop,
                name="async-embedding-worker",
                daemon=True,
            )
            self._thread.start()

    def submit(self, task: Callable[[], None]) -> bool:
        """Execute task inline (sync) or enqueue without blocking (async). Returns True if queued/run."""
        with self._lock:
            self._submitted += 1
        if self.sync:
            self._run_safe(task)
            return True

        if not self._running:
            self.start()

        if self._queue.full():
            try:
                self._queue.get_nowait()
                self._queue.task_done()
                with self._lock:
                    self._dropped += 1
            except queue.Empty:
                pass
        try:
            self._queue.put_nowait(task)
            return True
        except queue.Full:
            with self._lock:
                self._dropped += 1
            return False

    def _run_safe(self, task: Callable[[], None]) -> None:
        try:
            task()
            with self._lock:
                self._completed += 1
        except Exception:  # noqa: BLE001 - worker boundary must isolate task failures
            with self._lock:
                self._errors += 1

    def _worker_loop(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                self._run_safe(item)
            finally:
                self._queue.task_done()

    def drain(self, timeout_s: float = 5.0) -> None:
        """Wait for currently queued async embedding tasks to complete."""
        if self.sync:
            return
        done = threading.Event()

        def _join() -> None:
            self._queue.join()
            done.set()

        t = threading.Thread(target=_join, daemon=True)
        t.start()
        done.wait(timeout=timeout_s)

    def stop(self, timeout_s: float = 2.0) -> None:
        """Gracefully shut down background worker thread."""
        with self._lock:
            if not self._running:
                return
            self._running = False
            thread = self._thread
        try:
            self._queue.put(None, timeout=timeout_s)
        except queue.Full:
            pass
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout_s)

    def stats(self) -> EmbeddingStats:
        with self._lock:
            return EmbeddingStats(
                submitted=self._submitted,
                completed=self._completed,
                dropped=self._dropped,
                errors=self._errors,
            )
