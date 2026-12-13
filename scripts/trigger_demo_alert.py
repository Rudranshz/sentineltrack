"""Replay bag_concealment_01.mp4 against the active DB, evidence dir, and configured SMTP server."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eval.evaluate import FixtureBoxDetector, FixturePoseEstimator
from eval.schema import EvalDatasetManifest
from sentineltrack.clock import VideoPTSClock
from sentineltrack.config import load_settings
from sentineltrack.evidence.builder import sha256_file
from sentineltrack.main import build_runtime


def _register_entities_idempotent(
    rt: Any, manifest: EvalDatasetManifest, dataset_dir: Path
) -> dict[str, str]:
    """Ensure manifest persons & assets exist in active DB without duplicating enrolled people."""
    existing_by_name = {p["name"]: p["id"] for p in rt.person_repo.list_persons()}
    key_to_uuid: dict[str, str] = {}

    for p in manifest.enrolled_persons:
        if p.person_key.endswith("_lookalike"):
            continue
        if p.name in existing_by_name:
            key_to_uuid[p.person_key] = existing_by_name[p.name]
            continue

        embs = []
        raw_photo: bytes | None = None
        for rel in p.photo_paths:
            img_path = dataset_dir / rel
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            if raw_photo is None:
                raw_photo = img_path.read_bytes()
            ext = rt.face_embedder.embed_face(img)
            if ext is not None:
                embs.append(ext[0])
        if not embs:
            continue
        pid = rt.privacy_service.enroll_person(
            name=p.name,
            role=p.role,
            department=p.department,
            consent_given=True,
            consent_version="v1",
            face_embeddings=embs,
            ref_photo_bytes=raw_photo,
            actor="trigger_demo_alert",
        )
        key_to_uuid[p.person_key] = pid

    for asset in manifest.assets:
        img_bgr = cv2.imread(str(dataset_dir / asset.photo_path))
        if img_bgr is None:
            raise RuntimeError(f"Missing asset photo: {dataset_dir / asset.photo_path}")
        vis_vec = rt.image_embedder.embed_image(img_bgr)
        home_vec = vis_vec
        if asset.baseline_frame_path:
            base_bgr = cv2.imread(str(dataset_dir / asset.baseline_frame_path))
            if base_bgr is not None:
                xs = [pt[0] for pt in asset.home_polygon]
                ys = [pt[1] for pt in asset.home_polygon]
                crop = base_bgr[int(min(ys)) : int(max(ys)), int(min(xs)) : int(max(xs))]
                if crop.size > 0:
                    home_vec = rt.image_embedder.embed_image(crop)
        rt.asset_repo.register_asset(
            asset_id=asset.asset_id,
            name=asset.name,
            category=asset.category,
            value=asset.value,
            high_value=asset.high_value,
            owner_id=key_to_uuid.get(asset.owner_key or ""),
            home_camera_id=asset.home_camera_id,
            home_polygon=asset.home_polygon,
            home_crop_embedding=home_vec,
            visual_signature=vis_vec,
            last_seen_at=rt.clock.iso_now(),
        )

    rt.hydrate_asset_index()
    rt.asset_manager.sync_from_repository()
    return key_to_uuid


def _verify_pack_manifest(ev_dir: Path) -> bool:
    manifest_path = ev_dir / "manifest.sha256"
    if not manifest_path.exists():
        return False
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", maxsplit=1)
        target = ev_dir / rel.replace("\\", "/")
        if not target.exists() or sha256_file(target) != digest:
            return False
    return True


def trigger_demo_alert(
    *,
    dataset_dir: Path = Path("eval/dataset"),
    clip_id: str = "clip_bag_concealment_01",
    video_path_override: Path | None = None,
    config_dir: Path | None = None,
    data_dir_override: Path | None = None,
    models_dir_override: Path | None = None,
    require_real_models: bool | None = None,
) -> dict[str, Any]:
    """Replay bag_concealment_01.mp4 against active DB, evidence store, and SMTP."""
    manifest = EvalDatasetManifest.load(dataset_dir / "manifest.json")
    clip = next(c for c in manifest.clips if c.clip_id == clip_id)
    video_path = video_path_override or (dataset_dir / clip.video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Demo alert clip not found: {video_path}")

    cfg = load_settings(
        config_dir=config_dir or (ROOT_DIR / "configs"),
        data_dir_override=data_dir_override,
        models_dir_override=models_dir_override,
        require_real_models=require_real_models,
        sync_embeddings=True,
        accelerated=True,
    )
    clock = VideoPTSClock(base_dt=datetime.now(UTC))
    frames_by_idx = {f.frame_idx: f for f in clip.frames}
    det = FixtureBoxDetector(frames_by_idx) if clip.synthetic_fixture else None
    pose = FixturePoseEstimator(frames_by_idx) if clip.synthetic_fixture else None

    rt = build_runtime(settings=cfg, clock=clock, detector=det, pose_estimator=pose)
    emitted_incident_ids: list[str] = []
    try:
        _register_entities_idempotent(rt, manifest, dataset_dir)
        pipeline = rt.build_camera_pipeline(clip.camera_id)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video clip: {video_path}")

        f_idx = 0
        try:
            while True:
                ok, frm = cap.read()
                if not ok or frm is None:
                    break
                clock.set_frame(f_idx, clip.fps)
                if det is not None:
                    det.set_frame_idx(f_idx)
                if pose is not None:
                    pose.set_frame_idx(f_idx)
                pipeline.process_frame(frm, frame_idx=f_idx, ts=clock.now_ts())
                f_idx += 1
        finally:
            cap.release()

        built_dirs = rt.evidence_builder.flush_pending(wait=True)
        for p in built_dirs:
            if p.name and p.name not in emitted_incident_ids:
                emitted_incident_ids.append(p.name)
        for alert in rt.incident_manager.recent_alerts(limit=100):
            if alert.incident_id and alert.incident_id not in emitted_incident_ids:
                emitted_incident_ids.append(alert.incident_id)

        clip_asset_ids = (
            {ev.asset_id for ev in clip.hoi_events}
            | {ab.asset_id for f in clip.frames for ab in f.asset_boxes}
            | {a.asset_id for a in manifest.assets}
        )
        _, persisted_rows = rt.incident_repo.list_incidents(limit=20)
        for p_row in persisted_rows:
            pid = str(p_row["id"])
            if pid in emitted_incident_ids:
                continue
            if str(p_row["asset_id"]) in clip_asset_ids or (
                str(p_row["severity"]) == "CRITICAL" and int(p_row["threat_score"]) >= 70
            ):
                emitted_incident_ids.append(pid)

        critical_inc = None
        for iid in emitted_incident_ids:
            row = rt.incident_repo.get_incident(iid)
            if row and row["severity"] == "CRITICAL" and int(row["threat_score"]) >= 70:
                critical_inc = row
                break

        if critical_inc is None:
            raise RuntimeError(
                f"Expected CRITICAL incident (score >= 70) from {clip_id}, got ids={emitted_incident_ids}"
            )

        ev_dir = (
            Path(str(critical_inc["evidence_dir"]))
            if critical_inc.get("evidence_dir")
            else built_dirs[0]
        )
        return {
            "incident_id": critical_inc["id"],
            "asset_id": critical_inc["asset_id"],
            "severity": critical_inc["severity"],
            "threat_score": int(critical_inc["threat_score"]),
            "primary_actor": critical_inc.get("primary_person_label"),
            "db_path": cfg.app.db_path.as_posix(),
            "evidence_dir": ev_dir.as_posix(),
            "manifest_verified": _verify_pack_manifest(ev_dir),
            "built_packs": [p.as_posix() for p in built_dirs],
            "mailhog_enabled": cfg.app.mailhog_enabled,
            "smtp_host": cfg.app.smtp_host,
            "smtp_port": cfg.app.smtp_port,
        }
    finally:
        rt.evidence_builder.shutdown()
        rt.webhook_dispatcher.stop()
        rt.embedding_executor.stop()
        rt.db.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Trigger a live CRITICAL incident & MailHog alert from bag_concealment_01.mp4"
    )
    parser.add_argument("--dataset-dir", default="eval/dataset")
    parser.add_argument("--clip-id", default="clip_bag_concealment_01")
    parser.add_argument("--video-path", default=None)
    parser.add_argument("--config-dir", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--models-dir", default=None)
    parser.add_argument(
        "--allow-fallback-models",
        action="store_true",
        default=False,
        help="Allow CV fallback embedders if ONNX models are not present",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    res = trigger_demo_alert(
        dataset_dir=Path(args.dataset_dir),
        clip_id=args.clip_id,
        video_path_override=Path(args.video_path) if args.video_path else None,
        config_dir=Path(args.config_dir) if args.config_dir else None,
        data_dir_override=Path(args.data_dir) if args.data_dir else None,
        models_dir_override=Path(args.models_dir) if args.models_dir else None,
        require_real_models=False if args.allow_fallback_models else None,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
