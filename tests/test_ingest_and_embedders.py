"""Tests for Phase 1 ring buffer, camera ingestion worker, embedders, and async/sync worker."""

from __future__ import annotations

import threading
import time

import cv2
import numpy as np
import pytest

from sentineltrack.clock import VideoPTSClock
from sentineltrack.ingest.camera import CameraIngestWorker
from sentineltrack.ingest.ring_buffer import FrameRingBuffer
from sentineltrack.vision.async_worker import EmbeddingExecutor
from sentineltrack.vision.embedders import (
    VisualFallbackImageEmbedder,
    create_body_embedder,
    create_face_embedder,
    create_image_embedder,
)


def make_synthetic_pattern(seed: int, *, hue_bgr: tuple[int, int, int]) -> np.ndarray:
    """Create a deterministic structured 128x128 BGR image for visual embedding tests."""
    rng = np.random.default_rng(seed)
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    img[:, :] = hue_bgr
    # Add distinct geometric structure per seed
    if seed % 2 == 0:
        cv2.rectangle(img, (20, 20), (108, 108), (240, 240, 240), thickness=4)
        cv2.circle(img, (64, 64), 22, (20, 20, 220), thickness=-1)
    else:
        cv2.line(img, (10, 118), (118, 10), (255, 255, 0), thickness=6)
        cv2.rectangle(img, (40, 40), (92, 92), (30, 220, 30), thickness=-1)
    noise = rng.integers(0, 12, size=img.shape, dtype=np.uint8)
    return cv2.add(img, noise)


class SyntheticFrameSource:
    """Deterministic in-memory FrameSource for testing CameraIngestWorker."""

    def __init__(self, total_frames: int, fps: float = 10.0) -> None:
        self.total_frames = total_frames
        self._fps = fps
        self._idx = 0
        self.opened = False

    def open(self) -> bool:
        self.opened = True
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._idx >= self.total_frames:
            return False, None
        frame = make_synthetic_pattern(self._idx % 2, hue_bgr=(40, 80, 140))
        cv2.putText(
            frame,
            f"F{self._idx}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        self._idx += 1
        return True, frame

    def source_fps(self) -> float:
        return self._fps

    def release(self) -> None:
        self.opened = False


def test_ring_buffer_prunes_window_and_slices_accurately() -> None:
    buf = FrameRingBuffer("cam-01", window_seconds=2.0, jpeg_quality=80)
    frame = make_synthetic_pattern(0, hue_bgr=(30, 50, 90))

    # Push 5 frames at 1.0s intervals: t = 100..104
    for i in range(5):
        buf.push(frame, frame_idx=i, ts=100.0 + i)

    # Window 2.0s from latest (104.0) keeps [102.0, 103.0, 104.0]
    assert buf.count() == 3
    sliced = buf.slice_window(102.5, 104.0)
    assert [f.frame_idx for f in sliced] == [3, 4]
    latest = buf.latest()
    assert latest is not None
    decoded = buf.decode(latest)
    assert decoded.shape == frame.shape
    assert buf.size_bytes() > 0


def test_camera_ingest_worker_accelerated_pts_clock() -> None:
    clock = VideoPTSClock()
    start_ts = clock.now_ts()
    buf = FrameRingBuffer("cam-01", window_seconds=5.0)
    src = SyntheticFrameSource(total_frames=25, fps=10.0)
    seen_indices: list[int] = []

    worker = CameraIngestWorker(
        camera_id="cam-01",
        source=src,
        ring_buffer=buf,
        clock=clock,
        accelerated=True,
        on_frame=lambda _bgr, entry: seen_indices.append(entry.frame_idx),
    )
    processed = worker.process_available()
    assert processed == 25
    assert len(seen_indices) == 25
    # Frame 24 at 10 FPS = 2.4s elapsed
    assert clock.now_ts() - start_ts == pytest.approx(2.4)
    assert not src.opened


def test_embedders_produce_512d_and_discriminate_distinct_assets(tmp_path) -> None:
    img_emb = create_image_embedder(models_dir=tmp_path / "missing_models")
    assert isinstance(img_emb, VisualFallbackImageEmbedder)
    assert img_emb.dim == 512

    laptop_a = make_synthetic_pattern(0, hue_bgr=(20, 20, 40))
    laptop_a_crop = make_synthetic_pattern(0, hue_bgr=(22, 22, 42))
    laptop_b = make_synthetic_pattern(1, hue_bgr=(180, 160, 140))

    vec_a1 = img_emb.embed_image(laptop_a)
    vec_a2 = img_emb.embed_image(laptop_a_crop)
    vec_b = img_emb.embed_image(laptop_b)

    assert vec_a1.shape == (512,)
    assert np.linalg.norm(vec_a1) == pytest.approx(1.0, abs=1e-5)
    assert float(np.dot(vec_a1, vec_a2)) > float(np.dot(vec_a1, vec_b))

    # Face embedder rejects blank images and embeds structured portrait crops
    face_emb = create_face_embedder(models_dir=tmp_path / "missing_models")
    blank = np.full((128, 128, 3), 120, dtype=np.uint8)
    assert face_emb.embed_face(blank) is None
    face_res = face_emb.embed_face(laptop_a)
    assert face_res is not None
    f_vec, f_score = face_res
    assert f_vec.shape == (512,)
    assert 0.0 < f_score <= 1.0

    body_emb = create_body_embedder(models_dir=tmp_path / "missing_models")
    b_vec = body_emb.embed_body(laptop_b)
    assert b_vec.shape == (512,)
    assert np.linalg.norm(b_vec) == pytest.approx(1.0, abs=1e-5)


def test_embedding_executor_sync_vs_async_drop_oldest() -> None:
    # Sync mode executes deterministically with zero drops
    sync_exec = EmbeddingExecutor(sync=True)
    results: list[int] = []
    for i in range(25):
        sync_exec.submit(lambda val=i: results.append(val))
    sync_stats = sync_exec.stats()
    assert results == list(range(25))
    assert sync_stats.completed == 25
    assert sync_stats.dropped == 0

    # Async bounded mode never blocks caller when worker is temporarily slow
    gate = threading.Event()
    async_exec = EmbeddingExecutor(sync=False, max_queue_size=2)
    async_exec.start()
    try:
        async_exec.submit(lambda: gate.wait(timeout=2.0))
        time.sleep(0.02)
        for _ in range(8):
            async_exec.submit(lambda: None)
        gate.set()
        async_exec.drain(timeout_s=2.0)
        a_stats = async_exec.stats()
        assert a_stats.submitted == 9
        assert a_stats.dropped >= 1
        assert a_stats.completed + a_stats.dropped == 9
    finally:
        gate.set()
        async_exec.stop()
