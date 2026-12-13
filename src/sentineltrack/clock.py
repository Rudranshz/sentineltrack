"""Clock abstractions supporting real-time WallClock and deterministic VideoPTSClock."""

from __future__ import annotations

import threading
import time
from datetime import UTC, datetime
from typing import Protocol


class Clock(Protocol):
    """Protocol for obtaining timestamps across live and accelerated offline runs."""

    @property
    def mode(self) -> str:
        """Return clock identifier ('wall' or 'video_pts')."""
        ...

    def now_ts(self) -> float:
        """Current Unix epoch timestamp in seconds."""
        ...

    def now_dt(self) -> datetime:
        """Current timezone-aware UTC datetime."""
        ...

    def iso_now(self) -> str:
        """ISO-8601 UTC timestamp string."""
        ...


class WallClock:
    """Real-time UTC wall clock for live webcam and RTSP streams."""

    @property
    def mode(self) -> str:
        return "wall"

    def now_ts(self) -> float:
        return time.time()

    def now_dt(self) -> datetime:
        return datetime.now(UTC)

    def iso_now(self) -> str:
        return self.now_dt().isoformat()


class VideoPTSClock:
    """Deterministic video-PTS clock for accelerated offline video evaluation.

    All stateful timers (e.g., 30 s missing timeout, 120 s cooldown, 20 s loitering)
    read from this clock so processing at max CPU speed without sleep pacing
    preserves exact real-world durations.
    """

    def __init__(self, base_dt: datetime | None = None) -> None:
        if base_dt is None:
            base_dt = datetime.now(UTC)
        elif base_dt.tzinfo is None:
            base_dt = base_dt.replace(tzinfo=UTC)
        self._base_ts = base_dt.timestamp()
        self._offset_s = 0.0
        self._lock = threading.RLock()

    @property
    def mode(self) -> str:
        return "video_pts"

    def set_pts(self, pts_seconds: float) -> None:
        """Set clock offset directly to a stream presentation timestamp in seconds."""
        if pts_seconds < 0:
            raise ValueError(f"pts_seconds must be non-negative, got {pts_seconds}")
        with self._lock:
            self._offset_s = float(pts_seconds)

    def set_frame(self, frame_idx: int, source_fps: float) -> None:
        """Advance clock deterministically from frame index and source video FPS."""
        if frame_idx < 0:
            raise ValueError(f"frame_idx must be non-negative, got {frame_idx}")
        if source_fps <= 0:
            raise ValueError(f"source_fps must be positive, got {source_fps}")
        self.set_pts(frame_idx / source_fps)

    def advance(self, delta_s: float) -> None:
        """Increment clock offset by delta_s seconds."""
        if delta_s < 0:
            raise ValueError(f"delta_s must be non-negative, got {delta_s}")
        with self._lock:
            self._offset_s += float(delta_s)

    def now_ts(self) -> float:
        with self._lock:
            return self._base_ts + self._offset_s

    def now_dt(self) -> datetime:
        return datetime.fromtimestamp(self.now_ts(), tz=UTC)

    def iso_now(self) -> str:
        return self.now_dt().isoformat()


def create_clock(accelerated: bool, base_dt: datetime | None = None) -> Clock:
    """Create the appropriate Clock implementation for live vs accelerated eval mode."""
    if accelerated:
        return VideoPTSClock(base_dt=base_dt)
    return WallClock()
