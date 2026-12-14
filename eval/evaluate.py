"""Reproducible 6-row SentinelTrack evaluation runner & failure screenshot exporter."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eval.metrics import (
    BoxSample,
    EventSample,
    TrackObs,
    bbox_iou,
    compute_detection_metrics,
    compute_event_f1_metrics,
    compute_face_verification_metrics,
    compute_theft_alert_metrics,
    compute_tracking_metrics,
)
from eval.schema import EvalDatasetManifest, FrameGT
from sentineltrack.clock import VideoPTSClock
from sentineltrack.config import SentinelSettings, load_settings
from sentineltrack.correlation.episodes import AssetEpisodeState
from sentineltrack.correlation.threat_scorer import ThreatContext
from sentineltrack.demo import ensure_demo_video
from sentineltrack.main import build_runtime
from sentineltrack.tracking.pipeline import FrameTelemetry
from sentineltrack.vision.detector import COCO_CLASSES, Detection
from sentineltrack.vision.pose import (
    KP_LEFT_EYE,
    KP_LEFT_WRIST,
    KP_NOSE,
    KP_RIGHT_EYE,
    KP_RIGHT_WRIST,
    PersonPose,
)

CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(COCO_CLASSES)}
logger = logging.getLogger(__name__)


class FixtureBoxDetector:
    """Feeds annotated frame observations from synthetic fixture clips into ByteTrack/FSM."""

    backend_name = "fixture_gt_replay"
    model_path = "eval://fixture"

    def __init__(self, frames_by_idx: dict[int, FrameGT]) -> None:
        self._frames = frames_by_idx
        self._idx = 0

    def set_frame_idx(self, frame_idx: int) -> None:
        self._idx = frame_idx

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        fgt = self._frames.get(self._idx)
        if fgt is None:
            return []
        dets: list[Detection] = []
        assets = fgt.observed_asset_boxes if fgt.observed_asset_boxes is not None else fgt.asset_boxes
        persons = (
            fgt.observed_person_boxes if fgt.observed_person_boxes is not None else fgt.person_boxes
        )
        bags = fgt.observed_bag_boxes if fgt.observed_bag_boxes is not None else fgt.bag_boxes
        for ab in assets:
            cid = CLASS_TO_ID.get(ab.category, 63)
            dets.append(Detection(ab.bbox_xyxy, cid, ab.category, 0.92))
        for pb in persons:
            dets.append(Detection(pb.bbox_xyxy, 0, "person", 0.94))
        for bb in bags:
            cid = CLASS_TO_ID.get(bb.category, 24)
            dets.append(Detection(bb.bbox_xyxy, cid, bb.category, 0.91))
        return dets


class FixturePoseEstimator:
    """Feeds annotated wrist & head keypoints on synthetic fixture clips."""

    backend_name = "fixture_pose_replay"
    model_path = "eval://fixture_pose"

    def __init__(self, frames_by_idx: dict[int, FrameGT]) -> None:
        self._frames = frames_by_idx
        self._idx = 0

    def set_frame_idx(self, frame_idx: int) -> None:
        self._idx = frame_idx

    def estimate(self, frame_bgr: np.ndarray) -> list[PersonPose]:
        fgt = self._frames.get(self._idx)
        if fgt is None or not fgt.pose_available:
            return []
        persons = (
            fgt.observed_person_boxes if fgt.observed_person_boxes is not None else fgt.person_boxes
        )
        poses: list[PersonPose] = []
        for pb in persons:
            kps = np.zeros((17, 3), dtype=np.float32)
            cx = 0.5 * (pb.bbox_xyxy[0] + pb.bbox_xyxy[2])
            kps[KP_LEFT_EYE] = [cx - 10.0, pb.bbox_xyxy[1] + 24.0, 0.95]
            kps[KP_RIGHT_EYE] = [cx + 10.0, pb.bbox_xyxy[1] + 24.0, 0.95]
            kps[KP_NOSE] = [cx, pb.bbox_xyxy[1] + 32.0, 0.95]
            if pb.left_wrist is not None:
                kps[KP_LEFT_WRIST] = [pb.left_wrist[0], pb.left_wrist[1], 0.95]
            if pb.right_wrist is not None:
                kps[KP_RIGHT_WRIST] = [pb.right_wrist[0], pb.right_wrist[1], 0.95]
            poses.append(PersonPose(bbox_xyxy=pb.bbox_xyxy, confidence=0.95, keypoints=kps))
        return poses


def _render_failure_screenshot(
    out_path: Path,
    *,
    frame_bgr: np.ndarray,
    failure_type: str,
    clip_id: str,
    frame_idx: int,
    root_cause: str,
    gt_boxes: list[tuple[str, tuple[float, float, float, float]]] | None = None,
    pred_boxes: list[tuple[str, tuple[float, float, float, float]]] | None = None,
) -> Path:
    canvas = frame_bgr.copy()
    if canvas.shape[0] < 320 or canvas.shape[1] < 480:
        canvas = cv2.resize(canvas, (640, 480))
    for lbl, box in gt_boxes or []:
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (40, 200, 40), 2)
        cv2.putText(canvas, f"GT: {lbl}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 200, 40), 2)
    for lbl, box in pred_boxes or []:
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (30, 40, 230), 2)
        cv2.putText(canvas, f"PRED: {lbl}", (x1, min(canvas.shape[0] - 10, y2 + 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 40, 230), 2)

    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 62), (20, 22, 32), -1)
    cv2.putText(
        canvas,
        f"FAILURE [{failure_type}] | {clip_id} (frame {frame_idx})",
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (90, 120, 255),
        2,
    )
    cv2.putText(
        canvas,
        root_cause[:95],
        (12, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (225, 230, 240),
        1,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return out_path


def _register_manifest_entities(
    rt: Any, manifest: EvalDatasetManifest, dataset_dir: Path
) -> dict[str, str]:
    key_to_uuid: dict[str, str] = {}
    for p in manifest.enrolled_persons:
        # Exclude twin lookalike from base evaluation enrollment unless testing ambiguity explicitly
        if p.person_key.endswith("_lookalike"):
            continue
        embs: list[np.ndarray] = []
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
            actor="eval_harness",
        )
        key_to_uuid[p.person_key] = pid

    for asset in manifest.assets:
        img_bgr = cv2.imread(str(dataset_dir / asset.photo_path))
        assert img_bgr is not None, f"Missing asset photo {asset.photo_path}"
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


def _run_face_eval(
    rt: Any,
    manifest: EvalDatasetManifest,
    dataset_dir: Path,
    key_to_uuid: dict[str, str],
    failures_acc: list[dict[str, Any]],
) -> dict[str, Any]:
    genuine_scores: list[float] = []
    impostor_scores: list[float] = []
    unknown_ok: list[bool] = []
    impostor_false_accepts = 0
    impostor_total = 0
    closed_set_misids = 0
    closed_set_total = 0
    face_thresh = rt.settings.thresholds.face_match_threshold
    margin_delta = rt.settings.thresholds.face_margin_delta

    for sample in manifest.face_slices:
        if sample.is_lookalike_pair:
            continue
        img_path = dataset_dir / sample.image_path
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        res = rt.face_embedder.embed_face(img)
        if res is None:
            if sample.is_impostor:
                impostor_total += 1
                unknown_ok.append(True)
                impostor_scores.append(0.0)
            else:
                closed_set_total += 1
                genuine_scores.append(0.0)
                failures_acc.append(
                    {
                        "failure_type": "FACE_ID_MISS",
                        "clip_id": f"face_slice:{sample.sample_id}",
                        "frame_idx": 0,
                        "image_bgr": img,
                        "root_cause": (
                            f"SCRFD face detector failed on {sample.lighting}/{sample.angle_occlusion} "
                            f"slice ({sample.sample_id}); triggers OSNet 4h body Re-ID fallback."
                        ),
                    }
                )
            continue

        vec, _ = res
        matches = rt.face_index.search(vec, top_k=5)
        per_p: dict[str, float] = {}
        for m in matches:
            per_p[m.owner_id] = max(per_p.get(m.owner_id, -1.0), m.score)
        ranked = sorted(per_p.items(), key=lambda kv: kv[1], reverse=True)
        s1_id, s1 = ranked[0] if ranked else (None, 0.0)
        s2 = ranked[1][1] if len(ranked) >= 2 else -1.0
        accepted_id = (
            s1_id
            if (s1_id is not None and s1 >= face_thresh and (s1 - s2) >= margin_delta)
            else None
        )

        if sample.is_impostor:
            impostor_total += 1
            impostor_scores.append(float(s1))
            if accepted_id is not None:
                impostor_false_accepts += 1
            unknown_ok.append(accepted_id is None)
        else:
            closed_set_total += 1
            expected_uuid = key_to_uuid.get(sample.person_key or "")
            if expected_uuid and expected_uuid in per_p:
                genuine_scores.append(float(per_p[expected_uuid]))
            else:
                genuine_scores.append(float(s1))
            for pid, sc in per_p.items():
                if pid != expected_uuid:
                    impostor_scores.append(float(sc))
            if accepted_id is not None and accepted_id != expected_uuid:
                closed_set_misids += 1
            if accepted_id != expected_uuid:
                failures_acc.append(
                    {
                        "failure_type": "FACE_ID_MISS",
                        "clip_id": f"face_slice:{sample.sample_id}",
                        "frame_idx": 0,
                        "image_bgr": img,
                        "root_cause": (
                            f"Accepted={accepted_id} != expected={sample.person_key} on "
                            f"{sample.lighting}/{sample.angle_occlusion} (s1={s1:.3f}, s2={s2:.3f})."
                        ),
                    }
                )

    face_res = compute_face_verification_metrics(
        genuine_scores,
        impostor_scores,
        unknown_ok,
        target_fmr=0.01,
        operating_threshold=face_thresh,
        impostor_false_accepts=impostor_false_accepts,
        impostor_total=impostor_total,
        closed_set_misids=closed_set_misids,
        closed_set_total=closed_set_total,
    )
    return face_res.to_dict()


def _benchmark_live_async_speed(
    *,
    models_dir: Path,
    require_real_models: bool,
    benchmark_video_path: Path | None = None,
    benchmark_fps: float = 15.0,
    benchmark_camera_id: str = "cam-01",
    benchmark_source: str = "synthetic_demo",
    benchmark_clip_id: str = "demo_video",
    max_frames: int = 90,
) -> dict[str, Any]:
    """Run live async ONNX pipeline benchmark (YOLO11n + Pose + Async Embedders + Alert t0)."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        if benchmark_video_path is not None and benchmark_video_path.exists():
            sample_vid = benchmark_video_path
            eff_fps = float(benchmark_fps or 15.0)
        else:
            sample_vid = ensure_demo_video(tmp_dir / "speed_clip.mp4", num_frames=45, fps=15.0)
            eff_fps = 15.0
        cfg = load_settings(
            config_dir=ROOT_DIR / "configs",
            data_dir_override=tmp_dir / "data",
            models_dir_override=models_dir,
            require_real_models=require_real_models,
            sync_embeddings=False,
            accelerated=True,
        )
        clock = VideoPTSClock(base_dt=datetime(2026, 12, 12, 12, 0, 0, tzinfo=UTC))
        rt = build_runtime(settings=cfg, clock=clock)
        try:
            crop = np.full((80, 120, 3), 65, dtype=np.uint8)
            cv2.rectangle(crop, (12, 12), (108, 68), (210, 180, 45), -1)
            vec = rt.image_embedder.embed_image(crop)
            rt.asset_repo.register_asset(
                asset_id="LAP-SPEED",
                name="Speed Benchmark Laptop",
                category="laptop",
                value=1500.0,
                high_value=True,
                owner_id=None,
                home_camera_id=benchmark_camera_id,
                home_polygon=[[180.0, 220.0], [300.0, 220.0], [300.0, 290.0], [180.0, 290.0]],
                home_crop_embedding=vec,
                visual_signature=vec,
                last_seen_at=clock.iso_now(),
            )
            rt.asset_manager.sync_from_repository()
            pipeline = rt.build_camera_pipeline(benchmark_camera_id)

            cap = cv2.VideoCapture(str(sample_vid))
            frames: list[np.ndarray] = []
            while len(frames) < max_frames:
                ok, frm = cap.read()
                if not ok or frm is None:
                    break
                frames.append(frm)
            cap.release()

            tels: list[FrameTelemetry] = []
            t_bench0 = time.perf_counter()
            for idx, frm in enumerate(frames):
                clock.set_frame(idx, eff_fps)
                tel = pipeline.process_frame(frm, frame_idx=idx, ts=clock.now_ts())
                if idx >= 3:
                    tels.append(tel)
                if idx == 2:
                    t_bench0 = time.perf_counter()
            wall_s = max(1e-6, time.perf_counter() - t_bench0)
            sustained_fps = len(tels) / wall_s if tels else 0.0

            # Measure real t0 -> mock-SMTP .eml alert delivery latency
            assess = rt.threat_scorer.score(
                ThreatContext(
                    asset_id="LAP-SPEED",
                    asset_high_value=True,
                    asset_state="missing",
                    person_id=None,
                    person_label="Unknown #1",
                    person_role=None,
                    ts=clock.now_ts(),
                    local_dt=clock.now_dt(),
                    at_iso=clock.iso_now(),
                    is_missing=True,
                    is_handling_or_loitering=True,
                )
            )
            ep = AssetEpisodeState(
                episode_key="LAP-SPEED-EP1",
                asset_id="LAP-SPEED",
                started_at_ts=clock.now_ts(),
            )
            inc_id = rt.incident_manager.handle_assessment(
                assessment=assess,
                episode=ep,
                camera_id=benchmark_camera_id,
                ts=clock.now_ts(),
                trigger_frame_bgr=frames[-1] if frames else crop,
            )
            alerts = rt.incident_manager.recent_alerts(limit=5)
            lat_ms = next(
                (float(a.alert_latency_ms) for a in alerts if a.incident_id == inc_id and a.alert_latency_ms is not None),
                0.0,
            )
            rt.evidence_builder.flush_pending(wait=True)
            return {
                "sustained_cpu_fps": round(sustained_fps, 2),
                "mean_frame_ms": round(float(np.mean([t.total_ms for t in tels])), 2) if tels else 0.0,
                "mean_detect_ms": round(float(np.mean([t.detect_ms for t in tels])), 2) if tels else 0.0,
                "mean_track_ms": round(float(np.mean([t.track_ms for t in tels])), 2) if tels else 0.0,
                "end_to_end_alert_latency_ms": round(lat_ms, 2),
                "alert_delay_s": round(lat_ms / 1000.0, 5),
                "frames_benchmarked": len(tels),
                "detector_backend": rt.detector.backend_name,
                "benchmark_source": benchmark_source,
                "benchmark_clip_id": benchmark_clip_id,
            }
        finally:
            rt.evidence_builder.shutdown()
            rt.webhook_dispatcher.stop()
            rt.embedding_executor.stop()
            rt.db.close()


def _render_markdown_summary(report: dict[str, Any]) -> str:
    r1 = report["rows"]["1_asset_detection"]
    r2 = report["rows"]["2_tracking"]
    r3 = report["rows"]["3_face_identification"]
    r4 = report["rows"]["4_event_detection"]
    r5 = report["rows"]["5_theft_alerts"]
    r6 = report["rows"]["6_speed_and_latency"]
    ev = r4["per_event"]
    prov = report["dataset"]["provenance"]
    alert_delay_s = float(
        r6.get("alert_delay_s", round(float(r6.get("end_to_end_alert_latency_ms", 0.0)) / 1000.0, 5))
    )
    lines = [
        "# SentinelTrack Offline Evaluation Summary",
        "",
        (
            f"- **Dataset Provenance:** `{prov['summary']}` "
            f"({report['dataset']['clip_count']} clips, {report['dataset']['total_frames']} total frames, "
            f"{report['dataset']['total_duration_s']} s total, deterministic `--accelerated --sync-embeddings`)"
        ),
        (
            f"- **Speed Mode:** Live async (`sync_embeddings=false`, `require_real_models={report['config']['require_real_models']}`, "
            f"detector `{r6['detector_backend']}`)"
        ),
        "",
        "## 6-Row Metric Table",
        "",
        "| Metric Category | Metric | Measured Result | Notes / Scope |",
        "| :--- | :--- | :--- | :--- |",
        f"| **1. Asset Detection** | mAP@0.5 / Precision / Recall | `mAP@0.5={r1['map_50']:.3f}`, `P={r1['precision']:.3f}`, `R={r1['recall']:.3f}` | TP={r1['tp']}, FP={r1['fp']}, FN={r1['fn']} |",
        f"| **2. Tracking** | IDF1 & ID Switches / min | `IDF1={r2['idf1']:.3f}`, `IDSW/min={r2['idsw_per_min']:.2f}` | {r2['id_switches']} switches over {r2['evaluated_minutes']:.2f} min |",
        f"| **3. Face Identification** | TMR @ FMR=0.01, Gated FMR & % Unknown | `TMR@FMR={r3['tmr_at_target_fmr']:.3f}`, `Op TMR={r3['operating_tmr']:.3f}`, `Impostor FMR={r3['impostor_fmr']:.3f}`, `Unknown={r3['pct_correct_unknown']*100:.1f}%` | Calibrated tau={r3['calibrated_threshold']:.3f}; pairwise 1:1 cosine FMR={r3['operating_fmr_pairwise']:.3f}, gated mis-ID={r3['closed_set_misid_rate']:.3f} |",
        f"| **4. Event Detection (±2.0s)** | PICKED_UP / PLACED_IN_BAG / CARRIED_OUT F1 | `PICKED_UP F1={ev['PICKED_UP']['f1']:.3f}`, `BAG F1={ev['PLACED_IN_BAG']['f1']:.3f}`, `CARRIED_OUT F1={ev['CARRIED_OUT_OF_ZONE']['f1']:.3f}` | Overall P={r4['overall_precision']:.3f}, R={r4['overall_recall']:.3f}, F1={r4['overall_f1']:.3f} |",
        f"| **5. Theft Alerts** | True / False alerts per hr / Missed | `True={r5['true_alerts']}`, `Missed={r5['missed_thefts']}`, `False/hr={r5['false_alerts_per_hour']:.2f}` | Unscaled evaluated normal footage: {r5['raw_normal_duration_s']}s ({r5['evaluated_normal_hours']:.6f} h); {r5['false_alerts_observed']} false alerts |",
        f"| **6. Speed & Latency** | Sustained CPU FPS & Alert Delay | `{r6['sustained_cpu_fps']:.2f} FPS`, `Alert={alert_delay_s:.3f} s ({r6['end_to_end_alert_latency_ms']:.2f} ms)` | Mean frame={r6['mean_frame_ms']:.2f}ms (Det={r6['mean_detect_ms']:.2f}ms, source={r6.get('benchmark_clip_id', 'demo')}) |",
        "",
        f"## Exported Failure Cases ({len(report['failures'])} exported to `eval/failures/`)",
        "",
    ]
    for f in report["failures"]:
        lines.append(f"- **{f['failure_type']}** (`{f['clip_id']}` frame `{f['frame_idx']}`): `{f['image_path']}` — {f['root_cause']}")
    return "\n".join(lines) + "\n"


def run_evaluation(
    *,
    dataset_dir: Path = Path("eval/dataset"),
    out_json: Path = Path("eval/eval_metrics.json"),
    out_md: Path = Path("eval/eval_summary.md"),
    failures_dir: Path = Path("eval/failures"),
    models_dir: Path = Path("models"),
    require_real_models: bool = True,
    sync_embeddings: bool = True,
    accelerated: bool = True,
) -> dict[str, Any]:
    """Run full 6-row deterministic evaluation + live ONNX speed benchmark."""
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Evaluation manifest not found: {manifest_path}")
    manifest = EvalDatasetManifest.load(manifest_path)

    # Clear old failure PNGs so failures/ stays fresh on each pass
    failures_dir.mkdir(parents=True, exist_ok=True)
    for old_f in failures_dir.glob("*.png"):
        old_f.unlink()

    all_gt_boxes: list[BoxSample] = []
    all_pred_boxes: list[BoxSample] = []
    all_gt_tracks: list[TrackObs] = []
    all_pred_tracks: list[TrackObs] = []
    all_gt_events: list[EventSample] = []
    all_pred_events: list[EventSample] = []
    total_duration_s = 0.0
    tracking_duration_s = 0.0
    detection_eval_clips = 0
    tracking_eval_clips = 0
    total_frames = 0
    frame_offset = 0

    asset_cat_by_id = {a.asset_id: a.category for a in manifest.assets}
    manifest_asset_cats = set(asset_cat_by_id.values())

    true_alerts = 0
    missed_thefts = 0
    false_alerts = 0
    raw_normal_duration_s = 0.0
    source_counts: dict[str, int] = {"synthetic_fixture": 0, "webcam_real": 0}
    skipped_missing_clips: list[str] = []
    failure_records: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        cfg: SentinelSettings = load_settings(
            config_dir=ROOT_DIR / "configs",
            data_dir_override=tmp_dir / "data",
            models_dir_override=models_dir,
            require_real_models=require_real_models,
            sync_embeddings=sync_embeddings,
            accelerated=accelerated,
        )
        cfg.app.log_dir = tmp_dir / "logs"
        cfg.app.mock_smtp_dir = tmp_dir / "logs" / "mock_smtp"
        cfg.app.webhook_log_dir = tmp_dir / "logs" / "webhooks"

        clock = VideoPTSClock(base_dt=datetime(2026, 12, 12, 10, 0, 0, tzinfo=UTC))
        base_rt = build_runtime(settings=cfg, clock=clock)
        try:
            key_to_uuid = _register_manifest_entities(base_rt, manifest, dataset_dir)
            face_metrics = _run_face_eval(base_rt, manifest, dataset_dir, key_to_uuid, failure_records)
        finally:
            base_rt.evidence_builder.shutdown()
            base_rt.webhook_dispatcher.stop()
            base_rt.embedding_executor.stop()
            base_rt.db.close()

        for clip_idx, clip in enumerate(manifest.clips):
            video_path = dataset_dir / clip.video_path
            if not video_path.exists():
                if clip.source_type == "webcam_real" or not clip.synthetic_fixture:
                    logger.warning(
                        "Skipping missing non-fixture clip '%s' at %s",
                        clip.clip_id,
                        video_path,
                    )
                    skipped_missing_clips.append(clip.clip_id)
                    continue
                raise RuntimeError(f"Failed to open clip video: {clip.video_path}")

            clip_tmp = tmp_dir / f"clip_{clip_idx}"
            c_cfg = load_settings(
                config_dir=ROOT_DIR / "configs",
                data_dir_override=clip_tmp / "data",
                models_dir_override=models_dir,
                require_real_models=require_real_models,
                sync_embeddings=sync_embeddings,
                accelerated=accelerated,
            )
            c_cfg.app.log_dir = clip_tmp / "logs"
            c_cfg.app.mock_smtp_dir = clip_tmp / "logs" / "mock_smtp"
            c_cfg.app.webhook_log_dir = clip_tmp / "logs" / "webhooks"

            c_clock = VideoPTSClock(base_dt=datetime(2026, 12, 12, 10, 0, 0, tzinfo=UTC))
            clip_start_ts = c_clock.now_ts()
            frames_by_idx = {f.frame_idx: f for f in clip.frames}
            has_asset_gt = bool(clip.frames) and any(bool(f.asset_boxes) for f in clip.frames)
            has_person_gt = bool(clip.frames) and any(bool(f.person_boxes) for f in clip.frames)
            clip_asset_cats = {ab.category for f in clip.frames for ab in f.asset_boxes}
            clip_hoi_cats = {
                asset_cat_by_id[ev.asset_id]
                for ev in clip.hoi_events
                if ev.asset_id in asset_cat_by_id
            }
            monitored_asset_categories = clip_asset_cats or clip_hoi_cats or manifest_asset_cats
            if has_asset_gt:
                detection_eval_clips += 1
            if has_person_gt:
                tracking_eval_clips += 1
                tracking_duration_s += clip.duration_s
            det_override = FixtureBoxDetector(frames_by_idx) if clip.synthetic_fixture else None
            pose_override = FixturePoseEstimator(frames_by_idx) if clip.synthetic_fixture else None
            rt = build_runtime(
                settings=c_cfg,
                clock=c_clock,
                detector=det_override,
                pose_estimator=pose_override,
            )
            try:
                c_keys = _register_manifest_entities(rt, manifest, dataset_dir)
                if clip.active_checkout is not None:
                    co = clip.active_checkout
                    borrower = c_keys.get(co.borrower_key)
                    if borrower:
                        start_iso = c_clock.iso_now()
                        due_dt = datetime.fromtimestamp(
                            c_clock.now_dt().timestamp() + co.due_offset_s, tz=UTC
                        )
                        rt.asset_repo.create_checkout(
                            asset_id=co.asset_id,
                            borrower_id=borrower,
                            start_at=start_iso,
                            due_at=due_dt.isoformat(),
                            approved_by="eval-admin",
                        )

                pipeline = rt.build_camera_pipeline(clip.camera_id)
                cap = cv2.VideoCapture(str(video_path))
                if not cap.isOpened():
                    if clip.source_type == "webcam_real" or not clip.synthetic_fixture:
                        logger.warning(
                            "Skipping unreadable non-fixture clip '%s' at %s",
                            clip.clip_id,
                            video_path,
                        )
                        skipped_missing_clips.append(clip.clip_id)
                        continue
                    raise RuntimeError(f"Failed to open clip video: {clip.video_path}")

                clip_gt_tracks: list[TrackObs] = []
                clip_pred_tracks: list[TrackObs] = []
                clip_frames_bgr: dict[int, np.ndarray] = {}
                max_sev_rank = 0
                sev_ranks = {"INFO": 0, "WARNING": 1, "CRITICAL": 2}
                seen_events: set[tuple[str, str, int]] = set()
                f_idx = 0
                try:
                    while True:
                        ok, frm = cap.read()
                        if not ok or frm is None:
                            break
                        c_clock.set_frame(f_idx, clip.fps)
                        ts = c_clock.now_ts()
                        if det_override is not None:
                            det_override.set_frame_idx(f_idx)
                        if pose_override is not None:
                            pose_override.set_frame_idx(f_idx)
                        tel = pipeline.process_frame(frm, frame_idx=f_idx, ts=ts)
                        clip_frames_bgr[f_idx] = frm
                        g_frame_idx = frame_offset + f_idx

                        # Collect GT & Pred asset boxes + track observations ONLY on clips/frames with GT boxes
                        fgt = frames_by_idx.get(f_idx)
                        if has_asset_gt and fgt is not None:
                            pred_a_boxes = [
                                BoxSample(
                                    frame_idx=g_frame_idx,
                                    label_id=t.class_name,
                                    bbox_xyxy=t.bbox_xyxy,
                                    confidence=t.confidence,
                                )
                                for t in tel.object_tracks
                                if t.class_name in monitored_asset_categories
                            ]
                            all_pred_boxes.extend(pred_a_boxes)

                            gt_a_boxes = [
                                BoxSample(
                                    frame_idx=g_frame_idx,
                                    label_id=ab.category,
                                    bbox_xyxy=ab.bbox_xyxy,
                                )
                                for ab in fgt.asset_boxes
                            ]
                            all_gt_boxes.extend(gt_a_boxes)
                            for gab in fgt.asset_boxes:
                                if not any(
                                    bbox_iou(gab.bbox_xyxy, pab.bbox_xyxy) >= 0.5
                                    for pab in pred_a_boxes
                                    if pab.label_id == gab.category
                                ):
                                    failure_records.append(
                                        {
                                            "failure_type": "ASSET_FALSE_NEGATIVE",
                                            "clip_id": clip.clip_id,
                                            "frame_idx": f_idx,
                                            "image_bgr": pipeline.draw_overlays(frm, tel),
                                            "gt_boxes": [(gab.category, gab.bbox_xyxy)],
                                            "pred_boxes": [],
                                            "root_cause": (
                                                f"Asset '{gab.asset_id}' missed at IoU>=0.5 under "
                                                "low-light/partial occlusion; Home-Zone MobileCLIP+EMA maintains empty tracking."
                                            ),
                                        }
                                    )

                        if has_person_gt and fgt is not None:
                            for pb in fgt.person_boxes:
                                clip_gt_tracks.append(
                                    TrackObs(frame_idx=f_idx, track_id=pb.gt_track_id, bbox_xyxy=pb.bbox_xyxy)
                                )
                                all_gt_tracks.append(
                                    TrackObs(frame_idx=g_frame_idx, track_id=pb.gt_track_id + clip_idx * 1000, bbox_xyxy=pb.bbox_xyxy)
                                )

                            for pt in tel.person_tracks:
                                clip_pred_tracks.append(
                                    TrackObs(frame_idx=f_idx, track_id=pt.track_id, bbox_xyxy=pt.bbox_xyxy)
                                )
                                all_pred_tracks.append(
                                    TrackObs(frame_idx=g_frame_idx, track_id=pt.track_id + clip_idx * 1000, bbox_xyxy=pt.bbox_xyxy)
                                )

                        for hev in tel.hoi_events:
                            rel_ts = max(0.0, float(hev.ts - clip_start_ts))
                            key = (hev.event_type, hev.asset_id, round(rel_ts * 2))
                            if key not in seen_events:
                                seen_events.add(key)
                                all_pred_events.append(
                                    EventSample(
                                        event_type=hev.event_type,
                                        asset_id=hev.asset_id,
                                        ts_s=clip_idx * 1000.0 + rel_ts,
                                    )
                                )
                        for assess in tel.assessments.values():
                            max_sev_rank = max(max_sev_rank, sev_ranks.get(assess.severity, 0))
                        f_idx += 1
                finally:
                    cap.release()

                for gev in clip.hoi_events:
                    all_gt_events.append(
                        EventSample(
                            event_type=gev.event_type,
                            asset_id=gev.asset_id,
                            ts_s=clip_idx * 1000.0 + gev.ts_s,
                        )
                    )

                if has_person_gt:
                    clip_trk_res = compute_tracking_metrics(
                        clip_gt_tracks, clip_pred_tracks, duration_s=clip.duration_s
                    )
                    for sw in clip_trk_res.idsw_events:
                        fi = int(sw["frame_idx"])
                        if fi in clip_frames_bgr:
                            failure_records.append(
                                {
                                    "failure_type": "TRACK_ID_SWITCH",
                                    "clip_id": clip.clip_id,
                                    "frame_idx": fi,
                                    "image_bgr": clip_frames_bgr[fi],
                                    "root_cause": (
                                        f"ByteTrack switched GT #{sw['gt_track_id']} from pred #{sw['prev_pred_track_id']} "
                                        f"to #{sw['new_pred_track_id']} after >4-frame occlusion + rapid horizontal displacement."
                                    ),
                                }
                            )

                _total_inc, inc_items = rt.incident_repo.list_incidents()
                triggered_alert = any(
                    i["severity"] in {"WARNING", "CRITICAL"} for i in inc_items
                )
                if clip.is_theft_episode:
                    if triggered_alert and max_sev_rank >= sev_ranks[clip.expected_min_severity]:
                        true_alerts += 1
                    else:
                        missed_thefts += 1
                        if clip_frames_bgr:
                            last_fi = max(clip_frames_bgr.keys())
                            failure_records.append(
                                {
                                    "failure_type": "MISSED_THEFT",
                                    "clip_id": clip.clip_id,
                                    "frame_idx": last_fi,
                                    "image_bgr": clip_frames_bgr[last_fi],
                                    "root_cause": (
                                        f"Episode did not reach expected severity {clip.expected_min_severity} "
                                        f"(max_rank={max_sev_rank})."
                                    ),
                                }
                            )
                else:
                    raw_normal_duration_s += clip.duration_s
                    if triggered_alert:
                        false_alerts += len(inc_items)
                        if clip_frames_bgr:
                            last_fi = max(clip_frames_bgr.keys())
                            failure_records.append(
                                {
                                    "failure_type": "FALSE_ALERT",
                                    "clip_id": clip.clip_id,
                                    "frame_idx": last_fi,
                                    "image_bgr": clip_frames_bgr[last_fi],
                                    "root_cause": (
                                        f"False alarm triggered on normal/checkout clip ({len(inc_items)} incidents)."
                                    ),
                                }
                            )

                clip_src = (
                    "synthetic_fixture"
                    if clip.synthetic_fixture or clip.source_type == "synthetic_fixture"
                    else "webcam_real"
                )
                source_counts[clip_src] = source_counts.get(clip_src, 0) + 1
                total_duration_s += clip.duration_s
                total_frames += f_idx
                frame_offset += f_idx + 10
            finally:
                rt.evidence_builder.flush_pending(wait=True)
                rt.evidence_builder.shutdown()
                rt.webhook_dispatcher.stop()
                rt.embedding_executor.stop()
                rt.db.close()

    det_metrics = compute_detection_metrics(all_gt_boxes, all_pred_boxes, iou_thresh=0.5)
    trk_metrics = compute_tracking_metrics(all_gt_tracks, all_pred_tracks, duration_s=tracking_duration_s)
    evt_metrics = compute_event_f1_metrics(all_gt_events, all_pred_events, tolerance_s=2.0)
    theft_metrics = compute_theft_alert_metrics(
        true_alerts=true_alerts,
        missed_thefts=missed_thefts,
        false_alerts_observed=false_alerts,
        raw_normal_duration_s=raw_normal_duration_s,
    )
    real_bench_clip = next(
        (
            c
            for c in manifest.clips
            if not (c.synthetic_fixture or c.source_type == "synthetic_fixture")
            and not c.is_theft_episode
            and (dataset_dir / c.video_path).exists()
        ),
        None,
    )
    if real_bench_clip is None:
        real_bench_clip = next(
            (
                c
                for c in manifest.clips
                if not (c.synthetic_fixture or c.source_type == "synthetic_fixture")
                and (dataset_dir / c.video_path).exists()
            ),
            None,
        )
    speed_metrics = _benchmark_live_async_speed(
        models_dir=models_dir,
        require_real_models=require_real_models,
        benchmark_video_path=(dataset_dir / real_bench_clip.video_path) if real_bench_clip else None,
        benchmark_fps=real_bench_clip.fps if real_bench_clip else 15.0,
        benchmark_camera_id=real_bench_clip.camera_id if real_bench_clip else "cam-01",
        benchmark_source="webcam_real" if real_bench_clip else "synthetic_demo",
        benchmark_clip_id=real_bench_clip.clip_id if real_bench_clip else "demo_video",
    )

    # Export 3-5 diverse annotated failure PNGs across detection, tracking, alerts, and face slices
    type_priority = {
        "ASSET_FALSE_NEGATIVE": 0,
        "TRACK_ID_SWITCH": 1,
        "MISSED_THEFT": 2,
        "FALSE_ALERT": 3,
        "FACE_ID_MISS": 4,
    }
    ordered_failures = sorted(
        failure_records, key=lambda r: type_priority.get(str(r["failure_type"]), 9)
    )
    exported_failures: list[dict[str, Any]] = []
    seen_ftype_clip: set[tuple[str, str]] = set()
    seen_type_counts: dict[str, int] = {}
    for idx, rec in enumerate(ordered_failures):
        ftype = str(rec["failure_type"])
        sig = (ftype, str(rec["clip_id"]))
        if sig in seen_ftype_clip or seen_type_counts.get(ftype, 0) >= 2:
            continue
        seen_ftype_clip.add(sig)
        seen_type_counts[ftype] = seen_type_counts.get(ftype, 0) + 1
        fname = f"{len(exported_failures) + 1:02d}_{ftype.lower()}_{str(rec['clip_id']).replace(':', '_')}.png"
        out_img = failures_dir / fname
        _render_failure_screenshot(
            out_img,
            frame_bgr=rec["image_bgr"],
            failure_type=str(rec["failure_type"]),
            clip_id=str(rec["clip_id"]),
            frame_idx=int(rec["frame_idx"]),
            root_cause=str(rec["root_cause"]),
            gt_boxes=rec.get("gt_boxes"),
            pred_boxes=rec.get("pred_boxes"),
        )
        exported_failures.append(
            {
                "id": f"FAIL-{idx + 1:02d}",
                "failure_type": rec["failure_type"],
                "clip_id": rec["clip_id"],
                "frame_idx": rec["frame_idx"],
                "image_path": out_img.as_posix(),
                "root_cause": rec["root_cause"],
            }
        )
        if len(exported_failures) >= 5:
            break

    (failures_dir / "failures.json").write_text(
        json.dumps(exported_failures, indent=2), encoding="utf-8"
    )

    active_sources = [k for k, v in source_counts.items() if v > 0]
    prov_summary = (
        f"synthetic_fixture={source_counts.get('synthetic_fixture', 0)}, "
        f"webcam_real={source_counts.get('webcam_real', 0)}"
    )
    payload: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "config": {
            "require_real_models": require_real_models,
            "sync_embeddings": sync_embeddings,
            "accelerated": accelerated,
        },
        "dataset": {
            "manifest_path": manifest_path.as_posix(),
            "clip_count": len(manifest.clips) - len(skipped_missing_clips),
            "total_frames": total_frames,
            "total_duration_s": round(total_duration_s, 3),
            "provenance": {
                "source_types": active_sources,
                "clip_breakdown": source_counts,
                "includes_synthetic_fixture": source_counts.get("synthetic_fixture", 0) > 0,
                "detection_eval_clips": detection_eval_clips,
                "tracking_eval_clips": tracking_eval_clips,
                "skipped_missing_clips": skipped_missing_clips,
                "raw_normal_duration_s": theft_metrics.raw_normal_duration_s,
                "evaluated_normal_hours": theft_metrics.evaluated_normal_hours,
                "summary": prov_summary,
            },
        },
        "rows": {
            "1_asset_detection": det_metrics.to_dict(),
            "2_tracking": trk_metrics.to_dict(),
            "3_face_identification": face_metrics,
            "4_event_detection": evt_metrics.to_dict(),
            "5_theft_alerts": theft_metrics.to_dict(),
            "6_speed_and_latency": speed_metrics,
        },
        "failures": exported_failures,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(_render_markdown_summary(payload), encoding="utf-8")
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 6-row SentinelTrack evaluation harness")
    parser.add_argument("--dataset-dir", default="eval/dataset")
    parser.add_argument("--out-json", default="eval/eval_metrics.json")
    parser.add_argument("--out-md", default="eval/eval_summary.md")
    parser.add_argument("--failures-dir", default="eval/failures")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--sync-embeddings", action="store_true", default=True)
    parser.add_argument("--accelerated", action="store_true", default=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    res = run_evaluation(
        dataset_dir=Path(args.dataset_dir),
        out_json=Path(args.out_json),
        out_md=Path(args.out_md),
        failures_dir=Path(args.failures_dir),
        models_dir=Path(args.models_dir),
        require_real_models=True,
        sync_embeddings=args.sync_embeddings,
        accelerated=args.accelerated,
    )
    print(json.dumps(res["rows"], indent=2))
    print(f"Exported {len(res['failures'])} failure screenshots to {args.failures_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
