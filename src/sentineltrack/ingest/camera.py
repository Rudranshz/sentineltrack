"""Threaded camera / RTSP / video file ingestion integrating with Clock and RingBuffer."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Protocol

import cv2
import numpy as np

from sentineltrack.clock import Clock, VideoPTSClock
from sentineltrack.ingest.ring_buffer import FrameRingBuffer, RingBufferFrame


class FrameSource(Protocol):
    """Abstract frame source for OpenCV streams and deterministic test sources."""

    def open(self) -> bool: ...

    def read(self) -> tuple[bool, np.ndarray | None]: ...

    def source_fps(self) -> float: ...

    def release(self) -> None: ...


class OpenCVCameraSource:
    """OpenCV VideoCapture wrapper handling webcam indices, RTSP URLs, and video files."""

    def __init__(
        self,
        source: str | int,
        *,
        fallback_fps: float = 12.0,
        loop: bool = False,
    ) -> None:
        self.source: str | int = int(source) if isinstance(source, str) and source.isdigit() else source
        self.fallback_fps = fallback_fps
        self.loop = loop
        self._cap: cv2.VideoCapture | None = None

    def open(self) -> bool:
        self._cap = cv2.VideoCapture(self.source)
        return bool(self._cap.isOpened())

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._cap is None:
            return False, None
        ok, frame = self._cap.read()
        if (not ok or frame is None) and self.loop and isinstance(self.source, str):
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()
        if not ok or frame is None:
            return False, None
        return True, frame

    def source_fps(self) -> float:
        if self._cap is None:
            return self.fallback_fps
        fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        return fps if fps > 0.1 else self.fallback_fps

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class CameraIngestWorker:
    """Background reader thread pushing frames into FrameRingBuffer and calling frame hooks."""

    def __init__(
        self,
        *,
        camera_id: str,
        source: FrameSource,
        ring_buffer: FrameRingBuffer,
        clock: Clock,
        target_fps: float = 12.0,
        accelerated: bool = False,
        on_frame: Callable[[np.ndarray, RingBufferFrame], None] | None = None,
    ) -> None:
        self.camera_id = camera_id
        self.source = source
        self.ring_buffer = ring_buffer
        self.clock = clock
        self.target_fps = max(1.0, float(target_fps))
        self.accelerated = accelerated
        self.on_frame = on_frame

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._frame_count = 0
        self._lock = threading.RLock()
        self._last_error: str | None = None

    def process_available(self, max_frames: int | None = None) -> int:
        """Synchronously ingest frames from source (ideal for offline eval and tests)."""
        if not self.source.open():
            raise RuntimeError(f"Failed to open frame source for camera '{self.camera_id}'")
        processed = 0
        src_fps = self.source.source_fps()
        try:
            while not self._stop_event.is_set():
                if max_frames is not None and processed >= max_frames:
                    break
                ok, frame = self.source.read()
                if not ok or frame is None:
                    break
                if isinstance(self.clock, VideoPTSClock):
                    self.clock.set_frame(self._frame_count, src_fps)
                ts = self.clock.now_ts()
                entry = self.ring_buffer.push(frame, frame_idx=self._frame_count, ts=ts)
                if self.on_frame is not None:
                    self.on_frame(frame, entry)
                with self._lock:
                    self._frame_count += 1
                processed += 1
                if not self.accelerated:
                    time.sleep(1.0 / self.target_fps)
        finally:
            self.source.release()
        return processed

    def start(self) -> None:
        """Launch ingestion in a daemon background thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"ingest-{self.camera_id}",
            daemon=True,
        )
        self._thread.start()

    def _run_loop(self) -> None:
        try:
            self.process_available()
        except (OSError, RuntimeError, ValueError) as exc:  # pragma: no cover - guarded thread boundary
            with self._lock:
                self._last_error = str(exc)

    def stop(self, timeout_s: float = 2.0) -> None:
        """Signal ingestion thread to stop and wait up to timeout_s."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout_s)

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def frame_count(self) -> int:
        with self._lock:
            return self._frame_count

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error
