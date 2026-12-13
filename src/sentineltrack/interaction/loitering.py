"""Head-yaw reversal detection from YOLO11n-pose keypoints and Clock-gated loitering."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from sentineltrack.config import ThresholdsConfig
from sentineltrack.tracking.asset_tracker import AssetRuntimeState
from sentineltrack.tracking.bytetrack import Track
from sentineltrack.tracking.person_id import PersonIdentityState
from sentineltrack.vision.pose import PersonPose


@dataclass(frozen=True)
class LoiteringSignal:
    """Per-(person_track, asset) loitering & head-scan telemetry."""

    person_track_id: int
    person_id: str | None
    person_label: str
    asset_id: str
    dwell_s: float
    yaw_reversals: int
    loitering_head_scan: bool
    latest_yaw_deg: float | None


@dataclass
class _PairLoiterState:
    dwell_start_ts: float
    last_near_ts: float


@dataclass
class _PersonYawBuffer:
    samples: deque[tuple[float, float]] = field(default_factory=deque)


def _bbox_distance(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    dx = max(0.0, max(a[0] - b[2], b[0] - a[2]))
    dy = max(0.0, max(a[1] - b[3], b[1] - a[3]))
    return float(np.hypot(dx, dy))


def count_yaw_reversals(
    samples: list[tuple[float, float]] | deque[tuple[float, float]],
    *,
    min_swing_deg: float = 30.0,
) -> int:
    """Count directional head-yaw reversals >= min_swing_deg within a window."""
    if len(samples) < 2:
        return 0
    yaws = [y for _t, y in samples]
    ext = yaws[0]
    direction = 0  # +1 moving positive, -1 moving negative
    reversals = 0

    for y in yaws[1:]:
        if direction == 0:
            if abs(y - ext) >= min_swing_deg:
                direction = 1 if y > ext else -1
                ext = y
        elif direction == 1:
            if y > ext:
                ext = y
            elif (ext - y) >= min_swing_deg:
                reversals += 1
                direction = -1
                ext = y
        else:
            if y < ext:
                ext = y
            elif (y - ext) >= min_swing_deg:
                reversals += 1
                direction = 1
                ext = y
    return reversals


class LoiteringAndYawTracker:
    """Tracks Clock-gated unauthorized dwell > 20 s and facial-keypoint yaw reversals."""

    def __init__(
        self,
        *,
        thresholds: ThresholdsConfig,
        proximity_ratio: float = 1.5,
        yaw_window_s: float = 10.0,
        min_yaw_swing_deg: float = 30.0,
        min_yaw_reversals: int = 3,
        grace_gap_s: float = 1.5,
    ) -> None:
        self.thresholds = thresholds
        self.proximity_ratio = float(proximity_ratio)
        self.yaw_window_s = float(yaw_window_s)
        self.min_yaw_swing_deg = float(min_yaw_swing_deg)
        self.min_yaw_reversals = int(min_yaw_reversals)
        self.grace_gap_s = float(grace_gap_s)

        self._pair_states: dict[tuple[int, str], _PairLoiterState] = {}
        self._yaw_buffers: dict[int, _PersonYawBuffer] = {}

    def update(
        self,
        *,
        person_tracks: list[Track],
        poses_by_track: dict[int, PersonPose],
        identities: dict[int, PersonIdentityState],
        assets: dict[str, AssetRuntimeState],
        authorized_lookup: dict[tuple[int, str], bool],
        ts: float,
    ) -> dict[tuple[int, str], LoiteringSignal]:
        """Update yaw buffers and unauthorized loitering dwell windows on Clock ts."""
        active_tids = {t.track_id for t in person_tracks}
        signals: dict[tuple[int, str], LoiteringSignal] = {}

        # Update sliding yaw window per visible person track
        for p_trk in person_tracks:
            tid = p_trk.track_id
            buf = self._yaw_buffers.setdefault(tid, _PersonYawBuffer())
            pose = poses_by_track.get(tid)
            if pose is not None:
                yaw = pose.head_yaw_deg_proxy(min_conf=0.25)
                if yaw is not None:
                    buf.samples.append((ts, yaw))
            cutoff = ts - self.yaw_window_s
            while buf.samples and buf.samples[0][0] < cutoff:
                buf.samples.popleft()

        # Prune stale buffers for disappeared tracks
        for tid in list(self._yaw_buffers.keys()):
            if tid not in active_tids:
                del self._yaw_buffers[tid]

        # Track unauthorized dwell near each asset
        for p_trk in person_tracks:
            tid = p_trk.track_id
            p_h = max(1.0, p_trk.bbox_xyxy[3] - p_trk.bbox_xyxy[1])
            ident = identities.get(tid)
            pid = ident.person_id if ident else None
            plabel = ident.label if ident else f"Track #{tid}"

            yaw_buf = self._yaw_buffers.get(tid)
            reversals = (
                count_yaw_reversals(yaw_buf.samples, min_swing_deg=self.min_yaw_swing_deg)
                if yaw_buf is not None
                else 0
            )
            latest_yaw = yaw_buf.samples[-1][1] if (yaw_buf and yaw_buf.samples) else None

            for aid, asset in assets.items():
                key = (tid, aid)
                if authorized_lookup.get(key, False):
                    self._pair_states.pop(key, None)
                    continue

                ref_box = asset.last_bbox or asset.home_bbox
                dist = _bbox_distance(p_trk.bbox_xyxy, ref_box)
                if dist <= (self.proximity_ratio * p_h):
                    st = self._pair_states.get(key)
                    if st is None:
                        st = _PairLoiterState(dwell_start_ts=ts, last_near_ts=ts)
                        self._pair_states[key] = st
                    else:
                        st.last_near_ts = ts
                    dwell_s = max(0.0, ts - st.dwell_start_ts)
                    loiter_scan = (
                        dwell_s > self.thresholds.loitering_s
                        and reversals >= self.min_yaw_reversals
                    )
                    signals[key] = LoiteringSignal(
                        person_track_id=tid,
                        person_id=pid,
                        person_label=plabel,
                        asset_id=aid,
                        dwell_s=dwell_s,
                        yaw_reversals=reversals,
                        loitering_head_scan=loiter_scan,
                        latest_yaw_deg=latest_yaw,
                    )
                else:
                    existing = self._pair_states.get(key)
                    if existing is not None and (ts - existing.last_near_ts) > self.grace_gap_s:
                        del self._pair_states[key]

        # Clean up pairs whose person track vanished beyond grace gap
        for key in list(self._pair_states.keys()):
            if key[0] not in active_tids and (ts - self._pair_states[key].last_near_ts) > self.grace_gap_s:
                del self._pair_states[key]

        return signals
