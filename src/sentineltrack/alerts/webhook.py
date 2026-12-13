"""Asynchronous webhook dispatcher with local JSON spool for Warning/Critical alerts."""

from __future__ import annotations

import json
import logging
import queue
import threading
import urllib.error
import urllib.request
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from sentineltrack.config import AppConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WebhookEvent:
    """Payload dispatched to configured webhook URLs and local webhook spool."""

    incident_id: str
    asset_id: str
    severity: str
    threat_score: int
    reasons: list[dict[str, Any]]
    occurred_at: str
    camera_id: str
    person_label: str | None = None


class WebhookDispatcher:
    """Non-blocking background worker delivering Warning/Critical webhook notifications."""

    def __init__(self, app_cfg: AppConfig, *, max_queue_size: int = 128) -> None:
        self.app_cfg = app_cfg
        self.spool_dir = Path(app_cfg.webhook_log_dir)
        self.spool_dir.mkdir(parents=True, exist_ok=True)
        self._queue: queue.Queue[WebhookEvent | None] = queue.Queue(maxsize=max_queue_size)
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._running = False
        self._dispatched_count = 0

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
            self._thread = threading.Thread(
                target=self._run_loop,
                name="webhook-dispatcher",
                daemon=True,
            )
            self._thread.start()

    def enqueue(self, payload: WebhookEvent) -> None:
        """Queue a webhook payload without blocking the calling camera/API thread."""
        if not self._running:
            self.start()
        try:
            self._queue.put_nowait(payload)
        except queue.Full:
            logger.warning("Webhook queue full; dropping alert for %s", payload.incident_id)

    def _deliver(self, payload: WebhookEvent) -> None:
        body_dict = asdict(payload)
        body_bytes = json.dumps(body_dict, indent=2).encode("utf-8")

        stamp = payload.occurred_at.replace(":", "-")
        out_file = self.spool_dir / f"{stamp}_{payload.incident_id}_{uuid.uuid4().hex[:6]}.json"
        out_file.write_bytes(body_bytes)

        for url in self.app_cfg.webhook_urls:
            req = urllib.request.Request(
                url,
                data=body_bytes,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=3):
                    pass
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                logger.warning("Webhook POST to %s failed: %s", url, exc)

        with self._lock:
            self._dispatched_count += 1

    def _run_loop(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                self._deliver(item)
            except Exception as exc:  # noqa: BLE001 - isolate background delivery error
                logger.warning("Webhook worker error: %s", exc)
            finally:
                self._queue.task_done()

    def drain(self, timeout_s: float = 3.0) -> None:
        done = threading.Event()

        def _join() -> None:
            self._queue.join()
            done.set()

        t = threading.Thread(target=_join, daemon=True)
        t.start()
        done.wait(timeout=timeout_s)

    def stop(self, timeout_s: float = 2.0) -> None:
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

    @property
    def dispatched_count(self) -> int:
        with self._lock:
            return self._dispatched_count
