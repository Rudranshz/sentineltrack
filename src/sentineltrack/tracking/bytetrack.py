"""NumPy Kalman-filter ByteTrack multi-object tracker for persistent IDs across occlusions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sentineltrack.vision.detector import Detection


def bbox_iou_matrix(
    boxes_a: np.ndarray,
    boxes_b: np.ndarray,
) -> np.ndarray:
    """Compute pairwise IoU matrix of shape (len(a), len(b)) for xyxy boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.empty((len(boxes_a), len(boxes_b)), dtype=np.float32)

    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]

    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)

    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih

    area_a = np.maximum(1e-6, (ax2 - ax1) * (ay2 - ay1))
    area_b = np.maximum(1e-6, (bx2 - bx1) * (by2 - by1))
    return (inter / np.maximum(1e-6, area_a + area_b - inter)).astype(np.float32)


def _greedy_iou_assignment(
    iou_mat: np.ndarray,
    iou_threshold: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Deterministic greedy max-IoU matching above iou_threshold."""
    n_tracks, n_dets = iou_mat.shape
    if n_tracks == 0 or n_dets == 0:
        return [], list(range(n_tracks)), list(range(n_dets))

    matched: list[tuple[int, int]] = []
    used_tracks: set[int] = set()
    used_dets: set[int] = set()

    pairs: list[tuple[float, int, int]] = []
    rows, cols = np.where(iou_mat >= iou_threshold)
    for r, c in zip(rows.tolist(), cols.tolist(), strict=True):
        pairs.append((float(iou_mat[r, c]), r, c))
    pairs.sort(key=lambda item: item[0], reverse=True)

    for _score, r, c in pairs:
        if r not in used_tracks and c not in used_dets:
            used_tracks.add(r)
            used_dets.add(c)
            matched.append((r, c))

    unmatched_tracks = [i for i in range(n_tracks) if i not in used_tracks]
    unmatched_dets = [j for j in range(n_dets) if j not in used_dets]
    return matched, unmatched_tracks, unmatched_dets


def _xyxy_to_cxcywh(bbox: tuple[float, float, float, float]) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    return np.array([x1 + 0.5 * w, y1 + 0.5 * h, w, h], dtype=np.float32)


class _KalmanBoxState:
    """8-state constant-velocity Kalman filter over [cx, cy, w, h, vx, vy, vw, vh]."""

    _F = np.eye(8, dtype=np.float32)
    _F[0, 4] = 1.0
    _F[1, 5] = 1.0
    _F[2, 6] = 1.0
    _F[3, 7] = 1.0
    _H = np.eye(4, 8, dtype=np.float32)

    def __init__(self, bbox_xyxy: tuple[float, float, float, float]) -> None:
        z = _xyxy_to_cxcywh(bbox_xyxy)
        self.x = np.zeros(8, dtype=np.float32)
        self.x[:4] = z
        scale = max(10.0, float(z[3]))
        self.P: np.ndarray = np.diag(
            [
                (0.05 * scale) ** 2,
                (0.05 * scale) ** 2,
                (0.05 * scale) ** 2,
                (0.05 * scale) ** 2,
                (0.1 * scale) ** 2,
                (0.1 * scale) ** 2,
                (0.05 * scale) ** 2,
                (0.05 * scale) ** 2,
            ]
        ).astype(np.float32)

    def predict(self) -> tuple[float, float, float, float]:
        # Damp velocity slightly when predicting forward without measurement
        if self.x[2] + self.x[6] <= 1.0:
            self.x[6] = 0.0
        if self.x[3] + self.x[7] <= 1.0:
            self.x[7] = 0.0
        self.x = self._F @ self.x
        h = max(10.0, float(self.x[3]))
        q = np.diag(
            [
                (0.02 * h) ** 2,
                (0.02 * h) ** 2,
                (0.02 * h) ** 2,
                (0.02 * h) ** 2,
                (0.04 * h) ** 2,
                (0.04 * h) ** 2,
                (0.02 * h) ** 2,
                (0.02 * h) ** 2,
            ]
        ).astype(np.float32)
        self.P = (self._F @ self.P @ self._F.T + q).astype(np.float32)
        return self.bbox_xyxy

    def update(self, bbox_xyxy: tuple[float, float, float, float]) -> None:
        z = _xyxy_to_cxcywh(bbox_xyxy)
        h = max(10.0, float(self.x[3]))
        r = np.diag([(0.05 * h) ** 2] * 4).astype(np.float32)
        y = z - (self._H @ self.x)
        s = self._H @ self.P @ self._H.T + r
        k = self.P @ self._H.T @ np.linalg.inv(s)
        self.x = self.x + k @ y
        self.P = ((np.eye(8, dtype=np.float32) - k @ self._H) @ self.P).astype(np.float32)

    @property
    def bbox_xyxy(self) -> tuple[float, float, float, float]:
        cx, cy, w, h = float(self.x[0]), float(self.x[1]), max(1.0, float(self.x[2])), max(1.0, float(self.x[3]))
        return (cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h)

    @property
    def velocity_xy(self) -> tuple[float, float]:
        return (float(self.x[4]), float(self.x[5]))


@dataclass(frozen=True)
class Track:
    """Public snapshot of an active or recently occluded track."""

    track_id: int
    bbox_xyxy: tuple[float, float, float, float]
    class_id: int
    class_name: str
    confidence: float
    velocity_xy: tuple[float, float]
    hits: int
    time_since_update: int


class _InternalTrack:
    def __init__(self, track_id: int, det: Detection, frame_idx: int) -> None:
        self.track_id = track_id
        self.kf = _KalmanBoxState(det.bbox_xyxy)
        self.class_id = det.class_id
        self.class_name = det.class_name
        self.confidence = det.confidence
        self.hits = 1
        self.time_since_update = 0
        self.last_frame_idx = frame_idx

    def predict(self) -> tuple[float, float, float, float]:
        self.time_since_update += 1
        return self.kf.predict()

    def update(self, det: Detection, frame_idx: int) -> None:
        self.kf.update(det.bbox_xyxy)
        self.class_id = det.class_id
        self.class_name = det.class_name
        self.confidence = det.confidence
        self.hits += 1
        self.time_since_update = 0
        self.last_frame_idx = frame_idx

    def snapshot(self) -> Track:
        return Track(
            track_id=self.track_id,
            bbox_xyxy=self.kf.bbox_xyxy,
            class_id=self.class_id,
            class_name=self.class_name,
            confidence=self.confidence,
            velocity_xy=self.kf.velocity_xy,
            hits=self.hits,
            time_since_update=self.time_since_update,
        )


class ByteTracker:
    """2-stage ByteTrack tracker preserving IDs across short occlusions and low-conf dips."""

    def __init__(
        self,
        *,
        high_conf_thresh: float = 0.35,
        low_conf_thresh: float = 0.15,
        match_iou_thresh: float = 0.25,
        second_stage_iou_thresh: float = 0.35,
        max_lost_frames: int = 30,
        class_aware: bool = True,
    ) -> None:
        self.high_conf_thresh = float(high_conf_thresh)
        self.low_conf_thresh = float(low_conf_thresh)
        self.match_iou_thresh = float(match_iou_thresh)
        self.second_stage_iou_thresh = float(second_stage_iou_thresh)
        self.max_lost_frames = int(max_lost_frames)
        self.class_aware = bool(class_aware)
        self._next_id = 1
        self._tracks: list[_InternalTrack] = []

    def update(self, detections: list[Detection], frame_idx: int) -> list[Track]:
        """Advance Kalman states and return currently matched/active Track snapshots."""
        high_dets = [d for d in detections if d.confidence >= self.high_conf_thresh]
        low_dets = [
            d for d in detections if self.low_conf_thresh <= d.confidence < self.high_conf_thresh
        ]

        for trk in self._tracks:
            trk.predict()

        # Stage 1: match active + recently lost tracks with high-confidence detections
        matched_tracks: set[int] = set()
        if self._tracks and high_dets:
            t_boxes = np.array([t.kf.bbox_xyxy for t in self._tracks], dtype=np.float32)
            d_boxes = np.array([d.bbox_xyxy for d in high_dets], dtype=np.float32)
            ious = bbox_iou_matrix(t_boxes, d_boxes)
            if self.class_aware:
                for ti, t in enumerate(self._tracks):
                    for di, d in enumerate(high_dets):
                        if t.class_id != d.class_id:
                            ious[ti, di] = 0.0
            m1, unmatched_t1, unmatched_d1 = _greedy_iou_assignment(ious, self.match_iou_thresh)
            for ti, di in m1:
                self._tracks[ti].update(high_dets[di], frame_idx)
                matched_tracks.add(self._tracks[ti].track_id)
        else:
            unmatched_t1 = list(range(len(self._tracks)))
            unmatched_d1 = list(range(len(high_dets)))

        # Stage 2: recover occluded tracks using low-confidence detections
        active_unmatched = [
            ti for ti in unmatched_t1 if self._tracks[ti].time_since_update <= 2
        ]
        if active_unmatched and low_dets:
            t_boxes_2 = np.array(
                [self._tracks[ti].kf.bbox_xyxy for ti in active_unmatched], dtype=np.float32
            )
            d_boxes_2 = np.array([d.bbox_xyxy for d in low_dets], dtype=np.float32)
            ious_2 = bbox_iou_matrix(t_boxes_2, d_boxes_2)
            if self.class_aware:
                for row_i, ti in enumerate(active_unmatched):
                    for di, d in enumerate(low_dets):
                        if self._tracks[ti].class_id != d.class_id:
                            ious_2[row_i, di] = 0.0
            m2, _u_t2, _u_d2 = _greedy_iou_assignment(ious_2, self.second_stage_iou_thresh)
            for row_i, di in m2:
                ti = active_unmatched[row_i]
                self._tracks[ti].update(low_dets[di], frame_idx)
                matched_tracks.add(self._tracks[ti].track_id)

        # Spawn new tracks from remaining high-confidence detections
        for di in unmatched_d1:
            new_trk = _InternalTrack(self._next_id, high_dets[di], frame_idx)
            self._next_id += 1
            self._tracks.append(new_trk)

        # Prune tracks lost beyond max_lost_frames
        self._tracks = [
            t for t in self._tracks if t.time_since_update <= self.max_lost_frames
        ]

        # Return tracks updated on this frame (active tracks); lost tracks stay internal until max_lost_frames
        return [t.snapshot() for t in self._tracks if t.time_since_update == 0]

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1
