"""512-d ONNX and fallback embedders for assets (MobileCLIP), faces (SCRFD+ArcFace), and body (OSNet)."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from sentineltrack.vision.interfaces import (
    DEFAULT_EMBEDDING_DIM,
    BodyReIDEmbedder,
    FaceEmbedder,
    ImageEmbedder,
    ModelLoadError,
    normalize_embedding,
)

logger = logging.getLogger(__name__)

# Standard ArcFace 112x112 destination template for 5-point facial landmarks.
ARCFACE_DST_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


@dataclass(frozen=True)
class DetectedFace:
    """Single detected and embedded face returned by full-frame/ROI SCRFD + ArcFace."""

    bbox_xyxy: tuple[float, float, float, float]
    det_score: float
    landmarks_5x2: np.ndarray
    embedding: np.ndarray


def _build_ort_session(onnx_path: Path, intra_threads: int = 0) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.inter_op_num_threads = 1
    if intra_threads > 0:
        opts.intra_op_num_threads = int(intra_threads)
    return ort.InferenceSession(
        str(onnx_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def _deterministic_projection(seed: int, in_dim: int, out_dim: int) -> np.ndarray:
    """Create a reproducible orthonormal random projection matrix."""
    rng = np.random.default_rng(seed)
    mat = rng.normal(size=(in_dim, out_dim)).astype(np.float32)
    q, _ = np.linalg.qr(mat)
    return (
        q[:, :out_dim].astype(np.float32)
        if in_dim >= out_dim
        else (mat / np.maximum(np.linalg.norm(mat, axis=0, keepdims=True), 1e-6))
    )


def _extract_spatial_color_gradient_features(image_bgr: np.ndarray) -> np.ndarray:
    """Extract compact multi-grid HSV color + edge orientation features (512-d)."""
    resized = cv2.resize(image_bgr, (96, 96), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.arctan2(gy, gx) + np.pi) * (8.0 / (2.0 * np.pi))

    parts: list[np.ndarray] = []
    for r in range(2):
        for c in range(2):
            y0, y1 = r * 48, (r + 1) * 48
            x0, x1 = c * 48, (c + 1) * 48
            patch_hsv = hsv[y0:y1, x0:x1]
            h_hist = cv2.calcHist([patch_hsv], [0], None, [24], [0, 180]).flatten()
            s_hist = cv2.calcHist([patch_hsv], [1], None, [16], [0, 256]).flatten()
            v_hist = cv2.calcHist([patch_hsv], [2], None, [16], [0, 256]).flatten()
            ori_bins = np.zeros(8, dtype=np.float32)
            p_ang = np.clip(ang[y0:y1, x0:x1].astype(np.int32), 0, 7)
            np.add.at(ori_bins, p_ang.ravel(), mag[y0:y1, x0:x1].ravel())
            region = np.concatenate([h_hist, s_hist, v_hist, ori_bins]).astype(np.float32)
            region_norm = np.linalg.norm(region)
            if region_norm > 1e-6:
                region /= region_norm
            parts.append(region)

    thumb = cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA).flatten()
    thumb = thumb - float(np.mean(thumb))
    t_norm = float(np.linalg.norm(thumb))
    if t_norm > 1e-6:
        thumb = thumb / t_norm
    parts.append(thumb.astype(np.float32))
    return np.concatenate(parts).astype(np.float32)


class OnnxImageEmbedder:
    """ONNX Runtime 512-d image embedder (MobileCLIP-S0 or fallback ONNX)."""

    def __init__(
        self,
        image_onnx_path: Path,
        *,
        text_onnx_path: Path | None = None,
        preprocess_json: Path | None = None,
        backend: str = "mobileclip_s0",
        dim: int = DEFAULT_EMBEDDING_DIM,
        intra_threads: int = 4,
    ) -> None:
        self._dim = dim
        self._backend = backend
        self.model_path = str(image_onnx_path)
        self._img_sess = _build_ort_session(image_onnx_path, intra_threads=intra_threads)
        inp = self._img_sess.get_inputs()[0]
        self._img_input = inp.name
        h = inp.shape[2] if len(inp.shape) >= 4 and isinstance(inp.shape[2], int) else 256
        w = inp.shape[3] if len(inp.shape) >= 4 and isinstance(inp.shape[3], int) else 256
        self.input_hw = (int(h), int(w))

        self.do_normalize = False
        self.mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
        self.std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
        if preprocess_json and preprocess_json.exists():
            prep = json.loads(preprocess_json.read_text(encoding="utf-8"))
            self.do_normalize = bool(prep.get("do_normalize", False))
            if "image_mean" in prep:
                self.mean = np.array(prep["image_mean"], dtype=np.float32)
            if "image_std" in prep:
                self.std = np.array(prep["image_std"], dtype=np.float32)
        elif backend == "onnx_fallback":
            self.do_normalize = True

        self._text_sess = (
            _build_ort_session(text_onnx_path, intra_threads=intra_threads)
            if text_onnx_path and text_onnx_path.exists()
            else None
        )

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def backend_name(self) -> str:
        return self._backend

    def embed_image(self, image_bgr: np.ndarray) -> np.ndarray:
        if image_bgr.size == 0:
            raise ValueError("Cannot embed empty image")
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        in_h, in_w = self.input_hw
        resized = cv2.resize(rgb, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
        arr = resized.astype(np.float32) / 255.0
        if self.do_normalize:
            arr = (arr - self.mean) / self.std
        chw = np.transpose(arr, (2, 0, 1))[np.newaxis, ...]
        outputs = self._img_sess.run(None, {self._img_input: chw})
        return normalize_embedding(outputs[0][0], dim=self._dim)

    def embed_text(self, query: str) -> np.ndarray | None:
        if self._text_sess is None or not query.strip():
            return None
        return None


class VisualFallbackImageEmbedder:
    """Deterministic 512-d fallback image embedder for unit tests only."""

    def __init__(self, dim: int = DEFAULT_EMBEDDING_DIM) -> None:
        self._dim = dim
        self.model_path = "fallback://cv_512d"

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def backend_name(self) -> str:
        return "cv_fallback_512d"

    def embed_image(self, image_bgr: np.ndarray) -> np.ndarray:
        if image_bgr.size == 0:
            raise ValueError("Cannot embed empty image")
        raw = _extract_spatial_color_gradient_features(image_bgr)
        return normalize_embedding(raw, dim=self._dim)

    def embed_text(self, query: str) -> np.ndarray | None:
        return None


class ScrfdArcFaceEmbedder:
    """Real InsightFace SCRFD-500M detector + ArcFace w600k_mbf 512-d embedder via ONNX."""

    def __init__(
        self,
        *,
        det_onnx_path: Path,
        rec_onnx_path: Path,
        dim: int = DEFAULT_EMBEDDING_DIM,
        det_size: int = 640,
        score_thresh: float = 0.45,
        nms_thresh: float = 0.40,
        intra_threads: int = 4,
    ) -> None:
        self._dim = dim
        self.det_size = det_size
        self.score_thresh = score_thresh
        self.nms_thresh = nms_thresh
        self.model_path = f"{det_onnx_path} + {rec_onnx_path}"
        self.backend_name = "scrfd_arcface_onnx"

        self._det_sess = _build_ort_session(det_onnx_path, intra_threads=intra_threads)
        self._det_input = self._det_sess.get_inputs()[0].name
        self._rec_sess = _build_ort_session(rec_onnx_path, intra_threads=intra_threads)
        self._rec_input = self._rec_sess.get_inputs()[0].name

        self._strides = (8, 16, 32)
        self._num_anchors = 2
        self._anchor_centers = {
            s: self._make_anchors(det_size // s, det_size // s, s) for s in self._strides
        }

    @property
    def dim(self) -> int:
        return self._dim

    def _make_anchors(self, fh: int, fw: int, stride: int) -> np.ndarray:
        ys, xs = np.mgrid[:fh, :fw]
        centers = np.stack([xs, ys], axis=-1).astype(np.float32) * float(stride)
        centers = np.repeat(centers[:, :, np.newaxis, :], self._num_anchors, axis=2)
        return centers.reshape(-1, 2)

    def detect_faces(self, image_bgr: np.ndarray) -> list[tuple[tuple[float, float, float, float], float, np.ndarray]]:
        """Detect faces using det_500m.onnx and return [(xyxy, score, kps_5x2), ...]."""
        if image_bgr.size == 0:
            return []
        orig_h, orig_w = image_bgr.shape[:2]
        scale = min(self.det_size / float(orig_w), self.det_size / float(orig_h))
        new_w = max(1, round(orig_w * scale))
        new_h = max(1, round(orig_h * scale))
        resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        canvas = np.zeros((self.det_size, self.det_size, 3), dtype=np.uint8)
        canvas[:new_h, :new_w] = resized
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32)
        normed = (rgb - 127.5) / 128.0
        blob = np.transpose(normed, (2, 0, 1))[np.newaxis, ...]

        outputs = self._det_sess.run(None, {self._det_input: blob})
        by_shape: dict[tuple[int, int], np.ndarray] = {
            (int(arr.shape[0]), int(arr.shape[1])): arr for arr in outputs
        }

        all_boxes: list[np.ndarray] = []
        all_scores: list[np.ndarray] = []
        all_kps: list[np.ndarray] = []

        for stride in self._strides:
            n_rows = (self.det_size // stride) * (self.det_size // stride) * self._num_anchors
            scores = by_shape[(n_rows, 1)].reshape(-1)
            bbox_preds = by_shape[(n_rows, 4)] * float(stride)
            kps_preds = by_shape[(n_rows, 10)] * float(stride)

            keep = np.where(scores >= self.score_thresh)[0]
            if keep.size == 0:
                continue

            centers = self._anchor_centers[stride][keep]
            bp = bbox_preds[keep]
            kp = kps_preds[keep]
            x1 = centers[:, 0] - bp[:, 0]
            y1 = centers[:, 1] - bp[:, 1]
            x2 = centers[:, 0] + bp[:, 2]
            y2 = centers[:, 1] + bp[:, 3]
            boxes = np.stack([x1, y1, x2, y2], axis=1) / scale

            kps = np.empty((keep.size, 5, 2), dtype=np.float32)
            for idx_pt in range(5):
                kps[:, idx_pt, 0] = (centers[:, 0] + kp[:, idx_pt * 2]) / scale
                kps[:, idx_pt, 1] = (centers[:, 1] + kp[:, idx_pt * 2 + 1]) / scale

            all_boxes.append(boxes)
            all_scores.append(scores[keep])
            all_kps.append(kps)

        if not all_boxes:
            return []

        boxes_cat = np.concatenate(all_boxes, axis=0)
        scores_cat = np.concatenate(all_scores, axis=0)
        kps_cat = np.concatenate(all_kps, axis=0)

        xywh_list = [
            [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in boxes_cat
        ]
        idxs = cv2.dnn.NMSBoxes(xywh_list, scores_cat.tolist(), self.score_thresh, self.nms_thresh)
        if len(idxs) == 0:
            return []

        results: list[tuple[tuple[float, float, float, float], float, np.ndarray]] = []
        for idx_raw in np.asarray(idxs).reshape(-1):
            i = int(idx_raw)
            bx = boxes_cat[i]
            clipped = (
                float(max(0.0, bx[0])),
                float(max(0.0, bx[1])),
                float(min(float(orig_w), bx[2])),
                float(min(float(orig_h), bx[3])),
            )
            results.append((clipped, float(scores_cat[i]), kps_cat[i]))
        results.sort(key=lambda item: item[1], reverse=True)
        return results

    def _align_and_embed(self, image_bgr: np.ndarray, kps_5x2: np.ndarray) -> np.ndarray:
        matrix, _ = cv2.estimateAffinePartial2D(
            kps_5x2.astype(np.float32), ARCFACE_DST_112, method=cv2.LMEDS
        )
        if matrix is None:
            aligned = cv2.resize(image_bgr, (112, 112), interpolation=cv2.INTER_LINEAR)
        else:
            aligned = cv2.warpAffine(image_bgr, matrix, (112, 112), borderValue=0.0)
        rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB).astype(np.float32)
        normed = (rgb - 127.5) / 127.5
        blob = np.transpose(normed, (2, 0, 1))[np.newaxis, ...]
        out = self._rec_sess.run(None, {self._rec_input: blob})
        return normalize_embedding(out[0][0], dim=self._dim)

    def embed_face(self, image_bgr: np.ndarray) -> tuple[np.ndarray, float] | None:
        """Detect highest-confidence face and return (512-d embedding, det_score)."""
        faces = self.detect_faces(image_bgr)
        if not faces:
            return None
        _bbox, score, kps = faces[0]
        return self._align_and_embed(image_bgr, kps), score

    def detect_and_embed_faces(self, image_bgr: np.ndarray) -> list[DetectedFace]:
        """Detect and embed all faces present in image_bgr."""
        faces = self.detect_faces(image_bgr)
        return [
            DetectedFace(
                bbox_xyxy=bbox,
                det_score=score,
                landmarks_5x2=kps,
                embedding=self._align_and_embed(image_bgr, kps),
            )
            for bbox, score, kps in faces
        ]


class FallbackFaceEmbedder:
    """Deterministic 512-d face fallback for unit tests only."""

    def __init__(self, dim: int = DEFAULT_EMBEDDING_DIM) -> None:
        self._dim = dim
        self.backend_name = "cv_face_fallback_512d"
        self.model_path = "fallback://cv_face_512d"
        self._proj = _deterministic_projection(seed=2026, in_dim=512, out_dim=dim)

    @property
    def dim(self) -> int:
        return self._dim

    def embed_face(self, image_bgr: np.ndarray) -> tuple[np.ndarray, float] | None:
        if image_bgr.size == 0 or min(image_bgr.shape[:2]) < 16:
            return None
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        if float(np.std(gray)) < 3.0:
            return None
        h, w = image_bgr.shape[:2]
        y0, y1 = int(h * 0.1), int(h * 0.9)
        x0, x1 = int(w * 0.1), int(w * 0.9)
        crop = image_bgr[y0:y1, x0:x1] if (y1 > y0 and x1 > x0) else image_bgr
        raw = _extract_spatial_color_gradient_features(crop)
        return normalize_embedding(raw @ self._proj, dim=self._dim), 0.85


class OnnxBodyReIDEmbedder:
    """OSNet x0.25 ONNX 512-d body Re-ID embedder (supports static batch=16 or dynamic batch)."""

    def __init__(
        self,
        *,
        osnet_onnx_path: Path,
        dim: int = DEFAULT_EMBEDDING_DIM,
        intra_threads: int = 4,
    ) -> None:
        self._dim = dim
        self.backend_name = "osnet_onnx"
        self.model_path = str(osnet_onnx_path)
        self._sess = _build_ort_session(osnet_onnx_path, intra_threads=intra_threads)
        inp = self._sess.get_inputs()[0]
        self._input_name = inp.name
        batch_dim = inp.shape[0]
        self._fixed_batch = int(batch_dim) if isinstance(batch_dim, int) and batch_dim > 0 else None

    @property
    def dim(self) -> int:
        return self._dim

    def _preprocess_crop(self, crop_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (128, 256), interpolation=cv2.INTER_LINEAR)
        arr = resized.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        return np.transpose(arr, (2, 0, 1))

    def embed_bodies_batch(self, crops_bgr: list[np.ndarray]) -> list[np.ndarray]:
        """Batch-embed body crops efficiently, respecting static ONNX batch shapes."""
        if not crops_bgr:
            return []
        results: list[np.ndarray] = []
        chunk_size = self._fixed_batch or len(crops_bgr)
        for start in range(0, len(crops_bgr), chunk_size):
            chunk = crops_bgr[start : start + chunk_size]
            tensor_batch = np.stack([self._preprocess_crop(c) for c in chunk], axis=0)
            if self._fixed_batch is not None and len(chunk) < self._fixed_batch:
                pad = np.zeros(
                    (self._fixed_batch - len(chunk), 3, 256, 128), dtype=np.float32
                )
                tensor_batch = np.concatenate([tensor_batch, pad], axis=0)
            out = self._sess.run(None, {self._input_name: tensor_batch})[0]
            for i in range(len(chunk)):
                results.append(normalize_embedding(out[i], dim=self._dim))
        return results

    def embed_body(self, person_crop_bgr: np.ndarray) -> np.ndarray:
        if person_crop_bgr.size == 0:
            raise ValueError("Cannot embed empty body crop")
        return self.embed_bodies_batch([person_crop_bgr])[0]


class FallbackBodyReIDEmbedder:
    """Deterministic 512-d body fallback for unit tests only."""

    def __init__(self, dim: int = DEFAULT_EMBEDDING_DIM) -> None:
        self._dim = dim
        self.backend_name = "cv_body_fallback_512d"
        self.model_path = "fallback://cv_body_512d"
        self._proj = _deterministic_projection(seed=4096, in_dim=512, out_dim=dim)

    @property
    def dim(self) -> int:
        return self._dim

    def embed_body(self, person_crop_bgr: np.ndarray) -> np.ndarray:
        if person_crop_bgr.size == 0:
            raise ValueError("Cannot embed empty body crop")
        raw = _extract_spatial_color_gradient_features(person_crop_bgr)
        return normalize_embedding(raw @ self._proj, dim=self._dim)


def create_image_embedder(
    *,
    models_dir: Path | str = "models",
    preferred_backend: str = "mobileclip_s0",
    dim: int = DEFAULT_EMBEDDING_DIM,
    require_real_models: bool = False,
    intra_threads: int = 4,
) -> ImageEmbedder:
    """Instantiate MobileCLIP-S0 ONNX, fallback ONNX, or test-only CV fallback."""
    base = Path(models_dir)
    clip_img = base / "mobileclip_s0_image.onnx"
    clip_txt = base / "mobileclip_s0_text.onnx"
    clip_prep = base / "mobileclip_preprocess.json"
    fallback_onnx = base / "image_fallback.onnx"

    if preferred_backend == "mobileclip_s0" and clip_img.exists():
        try:
            return OnnxImageEmbedder(
                clip_img,
                text_onnx_path=clip_txt,
                preprocess_json=clip_prep,
                backend="mobileclip_s0",
                dim=dim,
                intra_threads=intra_threads,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            if require_real_models and not fallback_onnx.exists():
                raise ModelLoadError(f"Failed loading {clip_img}: {exc}") from exc
            logger.warning("Failed to load MobileCLIP-S0 ONNX (%s); trying fallback", exc)

    if fallback_onnx.exists():
        try:
            return OnnxImageEmbedder(
                fallback_onnx,
                backend="onnx_fallback",
                dim=dim,
                intra_threads=intra_threads,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            if require_real_models:
                raise ModelLoadError(f"Failed loading {fallback_onnx}: {exc}") from exc
            logger.warning("Failed to load fallback ONNX (%s); using CV fallback", exc)

    if require_real_models:
        raise ModelLoadError(
            f"Real image embedder ONNX missing in '{base}' "
            f"(expected {clip_img.name} or {fallback_onnx.name})"
        )
    return VisualFallbackImageEmbedder(dim=dim)


def create_face_embedder(
    *,
    models_dir: Path | str = "models",
    dim: int = DEFAULT_EMBEDDING_DIM,
    require_real_models: bool = False,
    intra_threads: int = 4,
) -> FaceEmbedder:
    """Instantiate SCRFD + ArcFace ONNX when available, or test-only CV fallback."""
    base = Path(models_dir)
    det_path = base / "det_500m.onnx"
    rec_path = base / "w600k_mbf.onnx"
    if det_path.exists() and rec_path.exists():
        try:
            return ScrfdArcFaceEmbedder(
                det_onnx_path=det_path,
                rec_onnx_path=rec_path,
                dim=dim,
                intra_threads=intra_threads,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            if require_real_models:
                raise ModelLoadError(f"Failed loading SCRFD/ArcFace ONNX: {exc}") from exc
            logger.warning("Failed loading SCRFD/ArcFace ONNX (%s); using CV fallback", exc)

    if require_real_models:
        raise ModelLoadError(
            f"Real face ONNX models missing in '{base}' (expected det_500m.onnx & w600k_mbf.onnx)"
        )
    return FallbackFaceEmbedder(dim=dim)


def create_body_embedder(
    *,
    models_dir: Path | str = "models",
    dim: int = DEFAULT_EMBEDDING_DIM,
    require_real_models: bool = False,
    intra_threads: int = 4,
) -> BodyReIDEmbedder:
    """Instantiate OSNet ONNX when available, or test-only CV fallback."""
    osnet_path = Path(models_dir) / "osnet_x0_25.onnx"
    if osnet_path.exists():
        try:
            return OnnxBodyReIDEmbedder(
                osnet_onnx_path=osnet_path,
                dim=dim,
                intra_threads=intra_threads,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            if require_real_models:
                raise ModelLoadError(f"Failed loading {osnet_path}: {exc}") from exc
            logger.warning("Failed loading OSNet ONNX (%s); using CV fallback", exc)

    if require_real_models:
        raise ModelLoadError(f"Real OSNet ONNX missing: {osnet_path}")
    return FallbackBodyReIDEmbedder(dim=dim)
