"""Phase 2 CPU benchmark running real ONNX models and reporting per-stage latency & FPS."""

from __future__ import annotations

import argparse
import logging
import tempfile
from pathlib import Path

import cv2
import numpy as np

from sentineltrack.clock import VideoPTSClock
from sentineltrack.config import load_settings
from sentineltrack.main import build_runtime


def generate_sample_video(out_path: Path, *, num_frames: int = 90, fps: float = 15.0) -> Path:
    """Create a 640x480 synthetic office walk-by video for reproducible CPU benchmarking."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (640, 480),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {out_path}")
    try:
        for i in range(num_frames):
            frame = np.full((480, 640, 3), 210, dtype=np.uint8)
            # Desk and laptop-like block
            cv2.rectangle(frame, (80, 280), (560, 460), (145, 115, 90), -1)
            cv2.rectangle(frame, (180, 220), (300, 290), (45, 45, 55), -1)
            # Moving person-like figure across room
            px = 60 + (i * 5) % 480
            cv2.rectangle(frame, (px, 110), (px + 70, 360), (60, 90, 140), -1)
            cv2.circle(frame, (px + 35, 85), 24, (170, 195, 225), -1)
            writer.write(frame)
    finally:
        writer.release()
    return out_path


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Benchmark Phase 2 real ONNX pipeline on CPU")
    parser.add_argument("--video", default=None, help="Optional input video path")
    parser.add_argument("--frames", type=int, default=90, help="Frames to benchmark")
    parser.add_argument(
        "--sync-embeddings",
        action="store_true",
        help="Run embeddings inline (default: async worker thread)",
    )
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        video_path = (
            Path(args.video)
            if args.video
            else generate_sample_video(tmp_dir / "bench_sample.mp4", num_frames=args.frames)
        )
        cfg = load_settings(
            config_dir="configs",
            data_dir_override=tmp_dir / "data",
            models_dir_override="models",
            require_real_models=True,
            sync_embeddings=args.sync_embeddings,
            accelerated=True,
        )
        clock = VideoPTSClock()
        rt = build_runtime(settings=cfg, clock=clock)
        try:
            # Register a benchmark asset so home-zone embedding/EMA & FSM execute every frame
            ref_crop = np.full((80, 120, 3), 60, dtype=np.uint8)
            cv2.rectangle(ref_crop, (10, 10), (110, 70), (220, 220, 220), 2)
            ref_emb = rt.image_embedder.embed_image(ref_crop)
            rt.asset_repo.register_asset(
                asset_id="LAP-BENCH",
                name="Benchmark Laptop",
                category="laptop",
                value=1500.0,
                high_value=True,
                owner_id=None,
                home_camera_id="cam-01",
                home_polygon=[[180, 220], [300, 220], [300, 290], [180, 290]],
                home_crop_embedding=ref_emb,
                visual_signature=ref_emb,
                last_seen_at=clock.iso_now(),
            )
            rt.asset_manager.sync_from_repository()

            pipeline = rt.build_camera_pipeline("cam-01")
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                raise RuntimeError(f"Could not open video: {video_path}")

            frames: list[np.ndarray] = []
            while len(frames) < args.frames:
                ok, frm = cap.read()
                if not ok:
                    break
                frames.append(frm)
            cap.release()
            if not frames:
                raise RuntimeError("No frames read from benchmark video")

            # Warmup ONNX Runtime execution caches
            for w_idx in range(min(3, len(frames))):
                pipeline.process_frame(frames[w_idx], frame_idx=w_idx, ts=w_idx / 15.0)

            detect_ms: list[float] = []
            pose_ms: list[float] = []
            track_ms: list[float] = []
            total_ms: list[float] = []
            pose_runs = 0

            for idx, frame in enumerate(frames):
                clock.set_frame(idx, 15.0)
                tel = pipeline.process_frame(frame, frame_idx=idx, ts=clock.now_ts())
                detect_ms.append(tel.detect_ms)
                if tel.pose_ran:
                    pose_runs += 1
                    pose_ms.append(tel.pose_ms)
                track_ms.append(tel.track_ms)
                total_ms.append(tel.total_ms)

            rt.embedding_executor.drain(timeout_s=5.0)
            avg_total = float(np.mean(total_ms))
            p95_total = float(np.percentile(total_ms, 95))
            sustained_fps = 1000.0 / avg_total if avg_total > 0 else 0.0
            emb_stats = rt.embedding_executor.stats()

            print("\n=== Phase 2 Real ONNX CPU Benchmark ===")
            print(f"Frames evaluated : {len(frames)}")
            print(f"Sync embeddings  : {args.sync_embeddings}")
            print(f"Detect (mean)    : {float(np.mean(detect_ms)):.2f} ms")
            print(
                f"Pose (when run)  : "
                f"{float(np.mean(pose_ms)) if pose_ms else 0.0:.2f} ms "
                f"({pose_runs}/{len(frames)} frames)"
            )
            print(f"Track/FSM (mean) : {float(np.mean(track_ms)):.2f} ms")
            print(f"Total (mean/p95) : {avg_total:.2f} ms / {p95_total:.2f} ms")
            print(f"Sustained FPS    : {sustained_fps:.2f} FPS (target >= 10.0 FPS)")
            print(
                f"Embedding queue  : submitted={emb_stats.submitted}, "
                f"completed={emb_stats.completed}, dropped={emb_stats.dropped}, errors={emb_stats.errors}"
            )
            if pose_runs == 0:
                # Measure real selective yolo11n-pose.onnx overhead when a person is in frame (every 3rd frame)
                pose_latencies: list[float] = []
                comb_latencies: list[float] = []
                for idx in range(min(30, len(frames))):
                    tel = pipeline.process_frame(frames[idx], frame_idx=idx, ts=idx / 15.0)
                    p_ms = 0.0
                    if idx % 3 == 0:
                        t_p0 = cv2.getTickCount()
                        rt.pose_estimator.estimate(frames[idx])
                        p_ms = ((cv2.getTickCount() - t_p0) / cv2.getTickFrequency()) * 1000.0
                        pose_latencies.append(p_ms)
                    comb_latencies.append(tel.total_ms + p_ms)
                avg_comb = float(np.mean(comb_latencies))
                print(
                    f"Pose (1/3 active): {float(np.mean(pose_latencies)):.2f} ms/call -> "
                    f"Combined Detect+1/3 Pose: {1000.0 / avg_comb:.2f} FPS ({avg_comb:.2f} ms/frame)"
                )
        finally:
            rt.embedding_executor.stop()
            rt.db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
