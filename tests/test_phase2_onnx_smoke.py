"""Smoke test exercising real ONNX models in models/ (skipped only if models absent)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from sentineltrack.config import load_settings
from sentineltrack.main import build_runtime

MODELS_DIR = Path("models")
REQUIRED_ONNX = (
    "yolo11n.onnx",
    "yolo11n-pose.onnx",
    "det_500m.onnx",
    "w600k_mbf.onnx",
    "osnet_x0_25.onnx",
    "mobileclip_s0_image.onnx",
)


@pytest.mark.skipif(
    not all((MODELS_DIR / name).exists() for name in REQUIRED_ONNX),
    reason="Real ONNX models not present in models/ (run scripts/setup_models.py)",
)
def test_real_onnx_pipeline_smoke(tmp_path, pts_clock) -> None:
    cfg = load_settings(
        config_dir="configs",
        data_dir_override=tmp_path / "data",
        models_dir_override=MODELS_DIR,
        require_real_models=True,
        sync_embeddings=True,
        accelerated=True,
    )
    rt = build_runtime(settings=cfg, clock=pts_clock)
    try:
        backends = rt.active_model_backends()
        assert backends["detector"]["backend"] == "yolo11_onnx_480"
        assert backends["pose"]["backend"] == "yolo11_pose_onnx_320"
        assert backends["image"]["backend"] == "mobileclip_s0"
        assert backends["face"]["backend"] == "scrfd_arcface_onnx"
        assert backends["body"]["backend"] == "osnet_onnx"

        # Verify image & body embedders output normalized 512-d vectors on real ONNX graphs
        sample = np.full((320, 320, 3), 120, dtype=np.uint8)
        cv2.rectangle(sample, (60, 60), (260, 240), (30, 80, 200), -1)
        img_vec = rt.image_embedder.embed_image(sample)
        body_vec = rt.body_embedder.embed_body(sample)
        assert img_vec.shape == (512,)
        assert body_vec.shape == (512,)
        assert np.linalg.norm(img_vec) == pytest.approx(1.0, abs=1e-4)
        assert np.linalg.norm(body_vec) == pytest.approx(1.0, abs=1e-4)

        # Verify pipeline processes real frames via YOLO11n + YOLO11n-pose
        pipeline = rt.build_camera_pipeline("cam-01")
        frame = np.full((480, 640, 3), 180, dtype=np.uint8)
        tel = pipeline.process_frame(frame, frame_idx=0)
        assert tel.total_ms > 0.0
    finally:
        rt.embedding_executor.stop()
        rt.db.close()
