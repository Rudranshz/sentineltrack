"""YOLO11n-pose ONNX estimator and selective proximity-based pose scheduler."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import cv2
import numpy as np

from sentineltrack.vision.detector import letterbox_image
from sentineltrack.vision.embedders import _build_ort_session
from sentineltrack.vision.interfaces import ModelLoadError

# COCO 17-keypoint indices
KP_NOSE = 0
KP_LEFT_EYE = 1
KP_RIGHT_EYE = 2
KP_LEFT_EAR = 3
KP_RIGHT_EAR = 4
KP_LEFT_WRIST = 9
KP_RIGHT_WRIST = 10


@dataclass(frozen=True)
class PersonPose:
    """Pose keypoints and derived wrist / head-yaw signals for a detected person."""

    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    keypoints: np.ndarray  # shape (17, 3) -> (x, y, vis)

    def wrists(self, min_conf: float = 0.25) -> list[tuple[float, float]]:
        """Return visible (x, y) wrist positions."""
        pts: list[tuple[float, float]] = []
        for idx in (KP_LEFT_WRIST, KP_RIGHT_WRIST):
            x, y, conf = self.keypoints[idx]
            if float(conf) >= min_conf:
                pts.append((float(x), float(y)))
        return pts

    def head_yaw_deg_proxy(self, min_conf: float = 0.25) -> float | None:
        """Estimate signed horizontal head yaw proxy in degrees from nose/eye/ear geometry."""
        nose = self.keypoints[KP_NOSE]
        if float(nose[2]) < min_conf:
            return None
        le, re = self.keypoints[KP_LEFT_EYE], self.keypoints[KP_RIGHT_EYE]
        if float(le[2]) >= min_conf and float(re[2]) >= min_conf:
            eye_dist = abs(float(re[0]) - float(le[0]))
            if eye_dist >= 4.0:
                eye_mid_x = 0.5 * (float(le[0]) + float(re[0]))
                ratio = (float(nose[0]) - eye_mid_x) / eye_dist
                return float(np.clip(ratio * 60.0, -75.0, 75.0))
        la, ra = self.keypoints[KP_LEFT_EAR], self.keypoints[KP_RIGHT_EAR]
        if float(la[2]) >= min_conf and float(ra[2]) >= min_conf:
            ear_dist = abs(float(ra[0]) - float(la[0]))
            if ear_dist >= 6.0:
                ear_mid_x = 0.5 * (float(la[0]) + float(ra[0]))
                ratio = (float(nose[0]) - ear_mid_x) / (0.5 * ear_dist)
                return float(np.clip(ratio * 45.0, -75.0, 75.0))
        return None


@runtime_checkable
class PoseEstimator(Protocol):
    """Protocol for 17-keypoint human pose estimation."""

    @property
    def backend_name(self) -> str: ...

    @property
    def model_path(self) -> str: ...

    def estimate(self, frame_bgr: np.ndarray) -> list[PersonPose]: ...


class Yolo11PoseOnnx:
    """YOLO11n-pose ONNX Runtime estimator."""

    def __init__(
        self,
        onnx_path: Path,
        *,
        input_size: int = 320,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        intra_threads: int = 4,
    ) -> None:
        self._backend_name = f"yolo11_pose_onnx_{input_size}"
        self._model_path = str(onnx_path)
        self.input_size = int(input_size)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self._sess = _build_ort_session(onnx_path, intra_threads=intra_threads)
        self._input_name = self._sess.get_inputs()[0].name

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def model_path(self) -> str:
        return self._model_path

    def estimate(self, frame_bgr: np.ndarray) -> list[PersonPose]:
        if frame_bgr.size == 0:
            return []
        orig_h, orig_w = frame_bgr.shape[:2]
        canvas, scale, pad_x, pad_y = letterbox_image(frame_bgr, self.input_size)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[np.newaxis, ...])

        raw_out = self._sess.run(None, {self._input_name: blob})[0]
        # YOLO11-pose output shape is [1, 56, anchors] -> transpose to [anchors, 56]
        preds = raw_out[0].T
        confs = preds[:, 4]
        mask = confs >= self.conf_threshold
        if not np.any(mask):
            return []

        preds_f = preds[mask]
        confs_f = confs[mask]
        cx, cy, bw, bh = preds_f[:, 0], preds_f[:, 1], preds_f[:, 2], preds_f[:, 3]
        x1 = cx - bw / 2.0
        y1 = cy - bh / 2.0

        nms_boxes = [
            [float(x1[i]), float(y1[i]), float(bw[i]), float(bh[i])] for i in range(len(preds_f))
        ]
        idxs = cv2.dnn.NMSBoxes(
            nms_boxes, confs_f.tolist(), self.conf_threshold, self.iou_threshold
        )
        if len(idxs) == 0:
            return []

        poses: list[PersonPose] = []
        for idx_raw in np.asarray(idxs).reshape(-1):
            i = int(idx_raw)
            bx1 = max(0.0, min(float(orig_w), (float(x1[i]) - pad_x) / scale))
            by1 = max(0.0, min(float(orig_h), (float(y1[i]) - pad_y) / scale))
            bx2 = max(bx1, min(float(orig_w), (float(x1[i] + bw[i]) - pad_x) / scale))
            by2 = max(by1, min(float(orig_h), (float(y1[i] + bh[i]) - pad_y) / scale))

            kps = preds_f[i, 5:].reshape(17, 3).copy()
            kps[:, 0] = np.clip((kps[:, 0] - pad_x) / scale, 0.0, float(orig_w))
            kps[:, 1] = np.clip((kps[:, 1] - pad_y) / scale, 0.0, float(orig_h))
            poses.append(
                PersonPose(
                    bbox_xyxy=(bx1, by1, bx2, by2),
                    confidence=float(confs_f[i]),
                    keypoints=kps,
                )
            )
        return poses


class FallbackEmptyPoseEstimator:
    """Test-only no-op pose estimator when require_real_models=False."""

    def __init__(self) -> None:
        self._backend_name = "fallback_noop_pose"
        self._model_path = "fallback://noop_pose"

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def model_path(self) -> str:
        return self._model_path

    def estimate(self, frame_bgr: np.ndarray) -> list[PersonPose]:
        return []


def _bbox_distance(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    dx = max(0.0, max(a[0] - b[2], b[0] - a[2]))
    dy = max(0.0, max(a[1] - b[3], b[1] - a[3]))
    return float(np.hypot(dx, dy))


def should_run_pose(
    *,
    frame_idx: int,
    person_boxes: list[tuple[float, float, float, float]],
    asset_and_zone_boxes: list[tuple[float, float, float, float]],
    proximity_ratio: float = 1.5,
) -> bool:
    """Run pose every frame when a person is near an asset/zone; else every 3rd frame."""
    if not person_boxes:
        return False
    for p_box in person_boxes:
        person_h = max(1.0, p_box[3] - p_box[1])
        thresh = proximity_ratio * person_h
        for a_box in asset_and_zone_boxes:
            if _bbox_distance(p_box, a_box) <= thresh:
                return True
    return (frame_idx % 3) == 0


def create_pose_estimator(
    *,
    models_dir: Path | str = "models",
    model_name: str = "yolo11n-pose",
    input_size: int = 320,
    conf_threshold: float = 0.35,
    require_real_models: bool = False,
    intra_threads: int = 4,
) -> PoseEstimator:
    """Create YOLO11n-pose ONNX estimator or raise ModelLoadError if required and absent."""
    onnx_path = Path(models_dir) / f"{model_name}.onnx"
    if onnx_path.exists():
        try:
            return Yolo11PoseOnnx(
                onnx_path,
                input_size=input_size,
                conf_threshold=conf_threshold,
                intra_threads=intra_threads,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            if require_real_models:
                raise ModelLoadError(f"Failed loading {onnx_path}: {exc}") from exc

    if require_real_models:
        raise ModelLoadError(f"Required pose estimator ONNX missing: {onnx_path}")
    return FallbackEmptyPoseEstimator()
