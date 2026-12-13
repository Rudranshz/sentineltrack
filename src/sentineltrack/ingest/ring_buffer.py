"""Thread-safe compressed JPEG ring buffer for pre- and post-event video slicing."""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class RingBufferFrame:
    """Single compressed frame entry stored in RAM inside FrameRingBuffer."""

    frame_idx: int
    pts_ts: float
    camera_id: str
    jpeg_bytes: bytes
    width: int
    height: int


class FrameRingBuffer:
    """In-memory sliding window buffer holding recent JPEG-encoded camera frames."""

    def __init__(
        self,
        camera_id: str,
        *,
        window_seconds: float = 12.0,
        jpeg_quality: int = 85,
        max_frames_cap: int = 1200,
    ) -> None:
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        self.camera_id = camera_id
        self.window_seconds = float(window_seconds)
        self.jpeg_quality = int(jpeg_quality)
        self.max_frames_cap = int(max_frames_cap)
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._frames: deque[RingBufferFrame] = deque()
        self._total_bytes = 0
        self._latest_annotated: RingBufferFrame | None = None
        self._stream_seq = 0

    def push(self, frame_bgr: np.ndarray, *, frame_idx: int, ts: float) -> RingBufferFrame:
        """Encode BGR frame as JPEG and append to the rolling time window."""
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 BGR frame, got shape {frame_bgr.shape}")
        ok, buf = cv2.imencode(
            ".jpg",
            frame_bgr,
            [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
        )
        if not ok:
            raise RuntimeError("Failed to JPEG-encode frame for ring buffer")

        height, width = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        jpeg_bytes = buf.tobytes()
        entry = RingBufferFrame(
            frame_idx=frame_idx,
            pts_ts=float(ts),
            camera_id=self.camera_id,
            jpeg_bytes=jpeg_bytes,
            width=width,
            height=height,
        )
        with self._lock:
            self._frames.append(entry)
            self._total_bytes += len(jpeg_bytes)
            self._prune_locked(latest_ts=entry.pts_ts)
            self._stream_seq += 1
            self._cond.notify_all()
        return entry

    def set_latest_annotated(
        self, frame_bgr: np.ndarray, *, frame_idx: int, ts: float
    ) -> RingBufferFrame:
        """Encode and publish the latest overlay-annotated frame for MJPEG streaming."""
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 BGR frame, got shape {frame_bgr.shape}")
        ok, buf = cv2.imencode(
            ".jpg",
            frame_bgr,
            [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
        )
        if not ok:
            raise RuntimeError("Failed to JPEG-encode annotated frame")
        height, width = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        entry = RingBufferFrame(
            frame_idx=frame_idx,
            pts_ts=float(ts),
            camera_id=self.camera_id,
            jpeg_bytes=buf.tobytes(),
            width=width,
            height=height,
        )
        with self._lock:
            self._latest_annotated = entry
            self._stream_seq += 1
            self._cond.notify_all()
        return entry

    def latest_stream_frame(self) -> tuple[int, RingBufferFrame | None]:
        """Return (sequence_id, newest annotated frame or raw frame fallback)."""
        with self._lock:
            raw = self._frames[-1] if self._frames else None
            ann = self._latest_annotated
            chosen: RingBufferFrame | None
            if ann is not None and (raw is None or ann.frame_idx >= raw.frame_idx):
                chosen = ann
            else:
                chosen = raw
            return self._stream_seq, chosen

    def wait_for_stream_frame(
        self,
        last_seq: int,
        *,
        timeout_s: float = 0.25,
        stop_event: threading.Event | None = None,
    ) -> tuple[int, RingBufferFrame | None]:
        """Wait up to timeout_s for a newer frame than last_seq."""
        with self._cond:
            if (stop_event is None or not stop_event.is_set()) and self._stream_seq == last_seq:
                self._cond.wait(timeout=timeout_s)
            return self.latest_stream_frame()

    def wake_waiters(self) -> None:
        """Wake any MJPEG stream waiters on application shutdown."""
        with self._cond:
            self._cond.notify_all()

    def _prune_locked(self, *, latest_ts: float) -> None:
        cutoff = latest_ts - self.window_seconds
        while self._frames and (
            self._frames[0].pts_ts < cutoff or len(self._frames) > self.max_frames_cap
        ):
            evicted = self._frames.popleft()
            self._total_bytes -= len(evicted.jpeg_bytes)

    def slice_window(self, start_ts: float, end_ts: float) -> list[RingBufferFrame]:
        """Return ordered frames falling within [start_ts, end_ts]."""
        with self._lock:
            return [f for f in self._frames if start_ts <= f.pts_ts <= end_ts]

    def latest(self) -> RingBufferFrame | None:
        """Return the most recently pushed frame entry, or None if empty."""
        with self._lock:
            return self._frames[-1] if self._frames else None

    @staticmethod
    def decode(entry: RingBufferFrame) -> np.ndarray:
        """Decode a RingBufferFrame back into a BGR numpy array."""
        arr = np.frombuffer(entry.jpeg_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Corrupt JPEG bytes in RingBufferFrame")
        return frame

    def count(self) -> int:
        with self._lock:
            return len(self._frames)

    def size_bytes(self) -> int:
        with self._lock:
            return self._total_bytes

    def clear(self) -> None:
        with self._lock:
            self._frames.clear()
            self._total_bytes = 0
            self._latest_annotated = None
            self._stream_seq += 1
            self._cond.notify_all()
