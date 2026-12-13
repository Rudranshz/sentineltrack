"""YOLO11n ONNX object detector and COCO asset class mappings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import cv2
import numpy as np

from sentineltrack.vision.embedders import _build_ort_session
from sentineltrack.vision.interfaces import ModelLoadError

COCO_CLASSES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
)

BAG_CLASSES: frozenset[str] = frozenset({"backpack", "handbag", "suitcase"})
ASSET_COCO_CLASSES: frozenset[str] = frozenset(
    {
        "backpack",
        "handbag",
        "suitcase",
        "tv",
        "laptop",
        "mouse",
        "remote",
        "keyboard",
        "cell phone",
        "book",
        "clock",
        "bottle",
        "cup",
    }
)


@dataclass(frozen=True)
class Detection:
    """Single object detection in original frame pixel coordinates."""

    bbox_xyxy: tuple[float, float, float, float]
    class_id: int
    class_name: str
    confidence: float


@runtime_checkable
class ObjectDetector(Protocol):
    """Protocol for frame-level object detection."""

    @property
    def backend_name(self) -> str: ...

    @property
    def model_path(self) -> str: ...

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]: ...


def letterbox_image(
    image_bgr: np.ndarray,
    target_size: int,
    *,
    pad_value: int = 114,
) -> tuple[np.ndarray, float, float, float]:
    """Resize preserving aspect ratio onto a square target_size x target_size canvas."""
    h, w = image_bgr.shape[:2]
    scale = min(target_size / float(w), target_size / float(h))
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_w = (target_size - new_w) / 2.0
    pad_h = (target_size - new_h) / 2.0
    left = round(pad_w - 0.1)
    top = round(pad_h - 0.1)
    canvas = np.full((target_size, target_size, 3), pad_value, dtype=np.uint8)
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas, scale, float(left), float(top)


class Yolo11OnnxDetector:
    """YOLO11n ONNX Runtime CPU detector (configurable 480x480 or 640x640 input)."""

    def __init__(
        self,
        onnx_path: Path,
        *,
        input_size: int = 480,
        conf_threshold: float = 0.15,
        iou_threshold: float = 0.45,
        intra_threads: int = 4,
        allowed_classes: frozenset[str] | None = None,
    ) -> None:
        self._backend_name = f"yolo11_onnx_{input_size}"
        self._model_path = str(onnx_path)
        self.input_size = int(input_size)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.allowed_classes = allowed_classes
        self._sess = _build_ort_session(onnx_path, intra_threads=intra_threads)
        self._input_name = self._sess.get_inputs()[0].name

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def model_path(self) -> str:
        return self._model_path

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        if frame_bgr.size == 0:
            return []
        orig_h, orig_w = frame_bgr.shape[:2]
        canvas, scale, pad_x, pad_y = letterbox_image(frame_bgr, self.input_size)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[np.newaxis, ...])

        raw_out = self._sess.run(None, {self._input_name: blob})[0]
        # YOLO11 output shape is [1, 84, anchors] -> transpose to [anchors, 84]
        preds = raw_out[0].T
        class_scores = preds[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        confs = class_scores[np.arange(preds.shape[0]), class_ids]

        mask = confs >= self.conf_threshold
        if not np.any(mask):
            return []

        preds_f = preds[mask]
        cids_f = class_ids[mask]
        confs_f = confs[mask]

        cx, cy, bw, bh = preds_f[:, 0], preds_f[:, 1], preds_f[:, 2], preds_f[:, 3]
        x1 = cx - bw / 2.0
        y1 = cy - bh / 2.0

        # Class-offset NMS keeps distinct overlapping classes (e.g. person holding laptop)
        offsets = cids_f.astype(np.float32) * 4096.0
        nms_boxes = [
            [float(x1[i] + offsets[i]), float(y1[i] + offsets[i]), float(bw[i]), float(bh[i])]
            for i in range(len(preds_f))
        ]
        idxs = cv2.dnn.NMSBoxes(
            nms_boxes, confs_f.tolist(), self.conf_threshold, self.iou_threshold
        )
        if len(idxs) == 0:
            return []

        detections: list[Detection] = []
        for idx_raw in np.asarray(idxs).reshape(-1):
            i = int(idx_raw)
            cid = int(cids_f[i])
            cname = COCO_CLASSES[cid] if cid < len(COCO_CLASSES) else f"class_{cid}"
            if self.allowed_classes is not None and cname not in self.allowed_classes:
                continue
            bx1 = max(0.0, min(float(orig_w), (float(x1[i]) - pad_x) / scale))
            by1 = max(0.0, min(float(orig_h), (float(y1[i]) - pad_y) / scale))
            bx2 = max(bx1, min(float(orig_w), (float(x1[i] + bw[i]) - pad_x) / scale))
            by2 = max(by1, min(float(orig_h), (float(y1[i] + bh[i]) - pad_y) / scale))
            if (bx2 - bx1) < 2.0 or (by2 - by1) < 2.0:
                continue
            detections.append(
                Detection(
                    bbox_xyxy=(bx1, by1, bx2, by2),
                    class_id=cid,
                    class_name=cname,
                    confidence=float(confs_f[i]),
                )
            )
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections


class FallbackEmptyDetector:
    """Test-only no-op detector when require_real_models=False and ONNX is absent."""

    def __init__(self) -> None:
        self._backend_name = "fallback_noop_detector"
        self._model_path = "fallback://noop_detector"

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def model_path(self) -> str:
        return self._model_path

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        return []


def create_object_detector(
    *,
    models_dir: Path | str = "models",
    model_name: str = "yolo11n",
    input_size: int = 480,
    low_conf_threshold: float = 0.15,
    require_real_models: bool = False,
    intra_threads: int = 4,
) -> ObjectDetector:
    """Create YOLO11n ONNX detector or raise ModelLoadError if required and absent."""
    onnx_path = Path(models_dir) / f"{model_name}.onnx"
    if onnx_path.exists():
        try:
            return Yolo11OnnxDetector(
                onnx_path,
                input_size=input_size,
                conf_threshold=low_conf_threshold,
                intra_threads=intra_threads,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            if require_real_models:
                raise ModelLoadError(f"Failed loading {onnx_path}: {exc}") from exc

    if require_real_models:
        raise ModelLoadError(f"Required object detector ONNX missing: {onnx_path}")
    return FallbackEmptyDetector()
