"""Clean demo auto-seed helper for local .venv and 2-container Docker deployments."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from sentineltrack.ingest.camera import CameraIngestWorker, OpenCVCameraSource

if TYPE_CHECKING:
    from sentineltrack.ingest.ring_buffer import RingBufferFrame
    from sentineltrack.main import AppRuntime

logger = logging.getLogger(__name__)


def _draw_office_scene(
    frame_idx: int, *, total_frames: int = 96, width: int = 640, height: int = 480
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render an office scene frame along with synthetic reference portrait & asset crop."""
    frame = np.full((height, width, 3), 215, dtype=np.uint8)
    # Walls & floor contrast
    cv2.rectangle(frame, (0, 340), (width, height), (185, 185, 190), -1)
    # Desk surface
    cv2.rectangle(frame, (80, 250), (560, 440), (140, 112, 86), -1)
    # Home workstation laptop inside home_polygon [180, 220, 300, 290]
    cv2.rectangle(frame, (182, 222), (298, 288), (42, 48, 60), -1)
    cv2.rectangle(frame, (192, 228), (288, 268), (85, 145, 210), -1)
    cv2.putText(
        frame,
        "LAB-WS",
        (198, 252),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (240, 245, 255),
        1,
    )
    # Door exit zone on right edge
    cv2.rectangle(frame, (545, 60), (635, 390), (160, 165, 175), 2)
    cv2.putText(frame, "EXIT", (560, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (70, 70, 180), 1)

    # Periodic walking employee silhouette across background
    phase = (frame_idx % max(1, total_frames)) / float(max(1, total_frames))
    px = int(70 + phase * 420)
    cv2.rectangle(frame, (px, 125), (px + 56, 330), (65, 95, 140), -1)
    cv2.circle(frame, (px + 28, 102), 20, (175, 200, 225), -1)

    cv2.putText(
        frame,
        f"SENTINELTRACK DEMO CAM-01 | F{frame_idx:04d}",
        (14, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (40, 40, 40),
        1,
    )

    portrait = np.full((160, 160, 3), (200, 210, 220), dtype=np.uint8)
    cv2.circle(portrait, (80, 80), 42, (175, 198, 222), -1)
    cv2.circle(portrait, (64, 68), 6, (30, 30, 30), -1)
    cv2.circle(portrait, (96, 68), 6, (30, 30, 30), -1)
    cv2.ellipse(portrait, (80, 98), (15, 7), 0, 0, 180, (80, 60, 140), 2)

    asset_crop = frame[220:290, 180:300].copy()
    return frame, portrait, asset_crop


def ensure_demo_video(
    out_path: Path, *, num_frames: int = 96, fps: float = 12.0
) -> Path:
    """Create bundled sample MP4 clip if missing or empty."""
    if out_path.exists() and out_path.stat().st_size > 1024:
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter.fourcc(*"mp4v"),
        fps,
        (640, 480),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to create sample demo video at {out_path}")
    try:
        for i in range(num_frames):
            frame, _p, _c = _draw_office_scene(i, total_frames=num_frames)
            writer.write(frame)
    finally:
        writer.release()
    return out_path


def seed_demo_environment(
    runtime: AppRuntime,
    *,
    start_worker: bool = True,
) -> dict[str, Any]:
    """Seed sample person + workstation asset and start a looping cam-01 demo stream."""
    video_path = ensure_demo_video(Path(runtime.settings.app.demo_video_path))
    base_frame, portrait_img, asset_crop = _draw_office_scene(0)
    seeded_items: list[str] = []

    if not runtime.person_repo.list_persons():
        ok_p, p_buf = cv2.imencode(".png", portrait_img)
        if not ok_p:
            raise RuntimeError("Failed to encode demo portrait image")
        face_res = runtime.face_embedder.embed_face(portrait_img)
        face_vec = (
            face_res[0]
            if face_res is not None
            else runtime.image_embedder.embed_image(portrait_img)
        )
        person_id = runtime.privacy_service.enroll_person(
            name="Alice Vance",
            role="employee",
            department="Engineering",
            consent_given=True,
            consent_version="v1",
            org_employee_id="EMP-001",
            face_embedding=face_vec,
            ref_photo_bytes=p_buf.tobytes(),
            actor="demo_autostart",
        )
        seeded_items.append(f"person:{person_id}")

    if runtime.asset_repo.get_asset("DEMO-LAPTOP-01") is None:
        persons = runtime.person_repo.list_persons()
        owner_id = str(persons[0]["id"]) if persons else None
        sig_vec = runtime.image_embedder.embed_image(asset_crop)
        baseline_path = Path(runtime.settings.app.baselines_dir) / "DEMO-LAPTOP-01.png"
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(baseline_path), asset_crop)
        runtime.asset_repo.register_asset(
            asset_id="DEMO-LAPTOP-01",
            name="Lab Demo Workstation",
            category="laptop",
            value=1850.0,
            high_value=True,
            owner_id=owner_id,
            home_camera_id="cam-01",
            home_polygon=[[180.0, 220.0], [300.0, 220.0], [300.0, 290.0], [180.0, 290.0]],
            home_crop_embedding=sig_vec,
            visual_signature=sig_vec,
            last_seen_at=runtime.clock.iso_now(),
        )
        runtime.hydrate_asset_index()
        runtime.asset_manager.sync_from_repository()
        seeded_items.append("asset:DEMO-LAPTOP-01")

    if seeded_items:
        runtime.audit_repo.log(
            action="DEMO_AUTOSTART_SEEDED",
            actor="demo_autostart",
            target_type="system",
            target_id="demo",
            created_at=runtime.clock.iso_now(),
            metadata={"seeded": seeded_items, "video_path": str(video_path)},
        )

    cam_id = "cam-01"
    ring_buf = runtime.get_or_create_ring_buffer(cam_id)
    pipeline = runtime.build_camera_pipeline(cam_id)

    # Publish frame 0 immediately so /, /cameras/{id}/latest.jpg, and /stream never start empty
    ts0 = runtime.clock.now_ts()
    ring_buf.push(base_frame, frame_idx=0, ts=ts0)
    pipeline.process_frame(base_frame, frame_idx=0, ts=ts0)

    if start_worker and cam_id not in runtime.camera_workers:
        src = OpenCVCameraSource(
            str(video_path),
            fallback_fps=float(runtime.settings.pipeline.target_fps_cpu),
            loop=True,
        )

        def _on_frame(frame_bgr: np.ndarray, entry: RingBufferFrame) -> None:
            pipeline.process_frame(frame_bgr, frame_idx=entry.frame_idx, ts=entry.pts_ts)

        worker = CameraIngestWorker(
            camera_id=cam_id,
            source=src,
            ring_buffer=ring_buf,
            clock=runtime.clock,
            target_fps=float(runtime.settings.pipeline.target_fps_cpu),
            accelerated=runtime.settings.pipeline.accelerated,
            on_frame=_on_frame,
        )
        runtime.camera_workers[cam_id] = worker
        worker.start()

    logger.info("Demo environment ready (video=%s, seeded=%s)", video_path, seeded_items)
    return {"video_path": str(video_path), "seeded": seeded_items, "worker_started": start_worker}
