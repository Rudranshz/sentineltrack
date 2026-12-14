"""Phase 6 tests: metric calculators, fairness schema, MJPEG shutdown, /favicon.ico, and artifacts."""

from __future__ import annotations

import asyncio
import json
import re
import threading
import time
from argparse import Namespace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import anyio
import cv2
import numpy as np
import pytest
from fastapi import Request
from fastapi.testclient import TestClient

from eval.evaluate import run_evaluation
from eval.fairness_check import run_fairness_audit
from eval.metrics import (
    BoxSample,
    EventSample,
    TrackObs,
    compute_detection_metrics,
    compute_event_f1_metrics,
    compute_face_verification_metrics,
    compute_theft_alert_metrics,
    compute_tracking_metrics,
)
from eval.schema import (
    AssetBoxGT,
    AssetGT,
    EnrolledPersonGT,
    EvalClipGT,
    EvalDatasetManifest,
    FaceSliceSampleGT,
    FrameGT,
    PersonBoxGT,
)
from scripts.docker_entrypoint import (
    REQUIRED_MODELS,
    ensure_models_bootstrapped,
    missing_required_models,
)
from scripts.generate_sample_outputs import _verify_pack_dir
from scripts.record_eval_clips import build_headless_eval_dataset, record_webcam_clip
from scripts.trigger_demo_alert import trigger_demo_alert
from sentineltrack.api.routes import stream_camera_mjpeg
from sentineltrack.clock import VideoPTSClock
from sentineltrack.correlation.episodes import AssetEpisodeState
from sentineltrack.correlation.threat_scorer import ThreatContext
from sentineltrack.main import create_app, parse_args


def test_phase6_metric_calculators_exactness() -> None:
    # 1. Asset detection mAP@0.5 + per-asset Precision & Recall
    gt_boxes = [
        BoxSample(0, "laptop", (10.0, 10.0, 110.0, 110.0)),
        BoxSample(1, "laptop", (10.0, 10.0, 110.0, 110.0)),
        BoxSample(2, "laptop", (10.0, 10.0, 110.0, 110.0)),  # missed FN
        BoxSample(0, "cell phone", (200.0, 200.0, 250.0, 280.0)),
    ]
    pred_boxes = [
        BoxSample(0, "laptop", (12.0, 12.0, 110.0, 110.0), confidence=0.95),  # TP
        BoxSample(1, "laptop", (10.0, 10.0, 108.0, 108.0), confidence=0.90),  # TP
        BoxSample(1, "laptop", (300.0, 300.0, 360.0, 360.0), confidence=0.60),  # FP
        BoxSample(0, "cell phone", (200.0, 200.0, 250.0, 280.0), confidence=0.88),  # TP
    ]
    det = compute_detection_metrics(gt_boxes, pred_boxes, iou_thresh=0.5)
    assert det.tp == 3
    assert det.fp == 1
    assert det.fn == 1
    assert det.precision == pytest.approx(0.75, abs=1e-4)
    assert det.recall == pytest.approx(0.75, abs=1e-4)
    assert det.per_asset["laptop"]["precision"] == pytest.approx(2 / 3, abs=1e-3)
    assert det.per_asset["laptop"]["recall"] == pytest.approx(2 / 3, abs=1e-3)
    assert det.per_asset["cell phone"]["ap_50"] == pytest.approx(1.0, abs=1e-4)
    assert 0.8 <= det.map_50 <= 0.85

    # 2. Tracking IDF1 & IDSW/min (forced 1 ID switch across 30s = 2.0 IDSW/min)
    gt_trk = [
        TrackObs(0, 1, (10.0, 10.0, 100.0, 200.0)),
        TrackObs(1, 1, (12.0, 10.0, 102.0, 200.0)),
        TrackObs(2, 1, (14.0, 10.0, 104.0, 200.0)),
        TrackObs(3, 1, (16.0, 10.0, 106.0, 200.0)),
    ]
    pred_trk = [
        TrackObs(0, 10, (10.0, 10.0, 100.0, 200.0)),
        TrackObs(1, 10, (12.0, 10.0, 102.0, 200.0)),
        TrackObs(2, 10, (14.0, 10.0, 104.0, 200.0)),
        TrackObs(3, 99, (16.0, 10.0, 106.0, 200.0)),  # ID switch 10 -> 99
    ]
    trk = compute_tracking_metrics(gt_trk, pred_trk, duration_s=30.0, iou_thresh=0.5)
    assert trk.id_switches == 1
    assert trk.idsw_per_min == pytest.approx(2.0, abs=1e-3)
    assert trk.idf1 == pytest.approx(0.75, abs=1e-4)

    # 3. Face verification TMR @ FMR=0.01, raw pairwise FMR vs gated impostor FMR & % Unknown
    genuine = [0.82, 0.71, 0.65, 0.40]
    impostor = [0.35, 0.41, 0.28, 0.50]
    face_m = compute_face_verification_metrics(
        genuine,
        impostor,
        [True, True, True, False],
        target_fmr=0.01,
        operating_threshold=0.48,
        impostor_false_accepts=0,
        impostor_total=2,
        closed_set_misids=0,
        closed_set_total=4,
    )
    assert face_m.calibrated_threshold > 0.50
    assert face_m.tmr_at_target_fmr == pytest.approx(0.75, abs=1e-4)
    assert face_m.operating_tmr == pytest.approx(0.75, abs=1e-4)
    assert face_m.operating_fmr_pairwise == pytest.approx(0.25, abs=1e-4)
    assert face_m.impostor_fmr == pytest.approx(0.0, abs=1e-4)
    assert face_m.closed_set_misid_rate == pytest.approx(0.0, abs=1e-4)
    assert face_m.pct_correct_unknown == pytest.approx(0.75, abs=1e-4)

    # 4. Event F1 within +/- 2.0 s tolerance
    gt_ev = [
        EventSample("PICKED_UP", "LAP-1", 10.0),
        EventSample("PLACED_IN_BAG", "LAP-1", 15.0),
        EventSample("CARRIED_OUT_OF_ZONE", "LAP-1", 20.0),
    ]
    pred_ev = [
        EventSample("PICKED_UP", "LAP-1", 11.5),  # within 2.0s -> TP
        EventSample("PLACED_IN_BAG", "LAP-1", 18.2),  # 3.2s diff -> FP + FN
        EventSample("CARRIED_OUT_OF_ZONE", "LAP-1", 19.0),  # within 2.0s -> TP
    ]
    ev_m = compute_event_f1_metrics(gt_ev, pred_ev, tolerance_s=2.0)
    assert ev_m.per_event["PICKED_UP"]["f1"] == pytest.approx(1.0, abs=1e-4)
    assert ev_m.per_event["PLACED_IN_BAG"]["f1"] == pytest.approx(0.0, abs=1e-4)
    assert ev_m.per_event["CARRIED_OUT_OF_ZONE"]["f1"] == pytest.approx(1.0, abs=1e-4)
    assert ev_m.overall_f1 == pytest.approx(2 / 3, abs=1e-3)

    # 5. Unscaled evaluated normal hours & false alerts / hr
    th_m = compute_theft_alert_metrics(
        true_alerts=4,
        missed_thefts=1,
        false_alerts_observed=1,
        raw_normal_duration_s=900.0,  # 15 min = 0.25 hr
    )
    assert th_m.evaluated_normal_hours == pytest.approx(900.0 / 3600.0, abs=1e-6)
    assert th_m.false_alerts_per_hour == pytest.approx(4.0, abs=1e-3)


@pytest.mark.skipif(
    not (Path("models/det_500m.onnx").exists() and Path("models/w600k_mbf.onnx").exists()),
    reason="Real SCRFD/ArcFace ONNX models required for fairness schema test",
)
def test_fairness_check_real_onnx_and_output_schema(tmp_path: Path) -> None:
    ds_dir = tmp_path / "dataset"
    build_headless_eval_dataset(ds_dir)
    out_json = tmp_path / "fairness_report.json"

    rep = run_fairness_audit(dataset_dir=ds_dir, models_dir=Path("models"), out_json=out_json)
    assert out_json.exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))

    for key in (
        "models",
        "gate_thresholds",
        "overall",
        "by_lighting",
        "by_angle_occlusion",
        "by_subgroup",
        "max_subgroup_tmr_gap",
        "lookalike_gate_audit",
    ):
        assert key in loaded

    assert set(loaded["by_lighting"].keys()) >= {"normal", "dim", "backlit"}
    assert set(loaded["by_angle_occlusion"].keys()) >= {"frontal", "profile", "glasses", "mask"}
    assert loaded["lookalike_gate_audit"]["lookalike_margin_rejection_rate"] == pytest.approx(1.0)
    assert rep["overall"]["impostor_fmr"] == pytest.approx(0.0)
    for grp in loaded["by_lighting"].values():
        assert {"tmr", "fmr", "pct_unknown", "lookalike_margin_rejection_rate"} <= set(grp.keys())


def test_favicon_204_and_clean_mjpeg_shutdown_no_traceback(tmp_settings) -> None:
    app = create_app(settings=tmp_settings)
    with TestClient(app) as client:
        fav = client.get("/favicon.ico")
        assert fav.status_code == 204
        assert fav.content == b""

        rt = app.state.runtime
        buf = rt.get_or_create_ring_buffer("cam-01")
        buf.push(np.zeros((120, 160, 3), dtype=np.uint8), frame_idx=0, ts=0.0)

        # Simulate long-lived active MJPEG client interrupted by shutdown_event & CancelledError
        scope = {
            "type": "http",
            "method": "GET",
            "path": "/cameras/cam-01/stream",
            "headers": [],
            "app": app,
        }
        async def _noop_receive() -> dict[str, Any]:
            await asyncio.sleep(10.0)
            return {"type": "http.disconnect"}

        fake_request = Request(scope, receive=_noop_receive)  # type: ignore[arg-type]

        async def _drive_and_shutdown() -> tuple[list[bytes], bool]:
            resp = await stream_camera_mjpeg(fake_request, "cam-01", max_frames=None)
            gen = resp.body_iterator
            chunks: list[bytes] = []
            first = await anext(gen)  # type: ignore[arg-type]
            chunks.append(bytes(first) if isinstance(first, (bytes, bytearray)) else first.encode())

            # Trigger server shutdown teardown cleanly
            def _trigger_shutdown() -> None:
                time.sleep(0.05)
                rt.shutdown_event.set()
                buf.wake_waiters()

            threading.Thread(target=_trigger_shutdown, daemon=True).start()
            async for chunk in gen:
                chunks.append(bytes(chunk) if isinstance(chunk, (bytes, bytearray)) else chunk.encode())
            return chunks, True

        chunks, exited_cleanly = anyio.run(_drive_and_shutdown)
        assert exited_cleanly is True
        assert len(chunks) >= 1
        assert b"--frame\r\nContent-Type: image/jpeg" in chunks[0]

        # Also verify CancelledError directly exits _mjpeg_generator cleanly
        async def _drive_cancelled() -> None:
            rt.shutdown_event.clear()
            resp = await stream_camera_mjpeg(fake_request, "cam-01", max_frames=None)
            gen = resp.body_iterator
            _ = await anext(gen)  # type: ignore[arg-type]
            task = asyncio.create_task(anext(gen))  # type: ignore[arg-type]
            await asyncio.sleep(0.02)
            task.cancel()
            with pytest.raises((StopAsyncIteration, asyncio.CancelledError)):
                await task

        anyio.run(_drive_cancelled)


def test_headless_webcam_recorder_fallback_on_cv2_error(tmp_path: Path, monkeypatch) -> None:
    # Build tiny synthetic camera source video
    src_vid = tmp_path / "cam_src.mp4"
    writer = cv2.VideoWriter(str(src_vid), cv2.VideoWriter.fourcc(*"mp4v"), 12.0, (320, 240))
    assert writer.isOpened()
    try:
        for i in range(5):
            writer.write(np.full((240, 320, 3), 40 + i * 20, dtype=np.uint8))
    finally:
        writer.release()

    def _raise_gui(*_args: Any, **_kwargs: Any) -> Any:
        raise cv2.error("Simulated headless opencv-python-headless GUI error")

    monkeypatch.setattr(cv2, "imshow", _raise_gui)
    monkeypatch.setattr(cv2, "destroyAllWindows", _raise_gui)

    out_dir = tmp_path / "dataset"
    args = Namespace(
        output_dir=str(out_dir),
        camera=str(src_vid),
        camera_id="cam-01",
        clip_id="webcam_headless_01",
        scenario="bag_concealment",
        asset_id="LAP-014",
        duration_s=2.0,
        fps=12.0,
        no_gui=False,
    )
    manifest_path = record_webcam_clip(args)
    assert manifest_path.exists()
    manifest = EvalDatasetManifest.load(manifest_path)
    assert len(manifest.clips) == 1
    clip = manifest.clips[0]
    assert clip.clip_id == "webcam_headless_01"
    assert clip.source_type == "webcam_real"
    assert clip.synthetic_fixture is False
    assert clip.num_frames == 5
    assert clip.frames == []
    assert (out_dir / clip.video_path).exists()


def test_recorder_auto_detects_phone_home_polygon_on_first_frames(tmp_path: Path) -> None:
    from sentineltrack.vision.detector import Detection

    src_vid = tmp_path / "phone_cam.mp4"
    writer = cv2.VideoWriter(str(src_vid), cv2.VideoWriter.fourcc(*"mp4v"), 12.0, (320, 240))
    assert writer.isOpened()
    try:
        for _ in range(4):
            frm = np.full((240, 320, 3), 120, dtype=np.uint8)
            cv2.rectangle(frm, (100, 80), (160, 170), (20, 20, 20), -1)
            writer.write(frm)
    finally:
        writer.release()

    class _FakePhoneDetector:
        def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
            return [
                Detection((10.0, 10.0, 90.0, 90.0), 58, "potted plant", 0.90),
                Detection((100.0, 80.0, 160.0, 170.0), 67, "cell phone", 0.88),
            ]

    out_dir = tmp_path / "dataset"
    args = Namespace(
        output_dir=str(out_dir),
        camera=str(src_vid),
        camera_id="cam-01",
        clip_id="phone_theft_01",
        scenario="bag_concealment",
        asset_id=None,
        asset_category="cell phone",
        duration_s=2.0,
        fps=12.0,
        no_gui=True,
        detector=_FakePhoneDetector(),
    )
    manifest_path = record_webcam_clip(args)
    manifest = EvalDatasetManifest.load(manifest_path)
    assert len(manifest.assets) == 1
    phone_asset = manifest.assets[0]
    assert phone_asset.asset_id == "PHONE-01"
    assert phone_asset.category == "cell phone"
    assert phone_asset.home_polygon == [
        [100.0, 80.0],
        [160.0, 80.0],
        [160.0, 170.0],
        [100.0, 170.0],
    ]
    assert (out_dir / phone_asset.photo_path).exists()
    assert phone_asset.baseline_frame_path is not None
    assert (out_dir / phone_asset.baseline_frame_path).exists()


def test_unannotated_webcam_normal_clips_do_not_pollute_detection_or_tracking(
    tmp_path: Path, monkeypatch
) -> None:
    from sentineltrack.vision.detector import Detection

    ds_dir = tmp_path / "ds"
    (ds_dir / "faces").mkdir(parents=True, exist_ok=True)
    (ds_dir / "assets").mkdir(parents=True, exist_ok=True)
    (ds_dir / "clips").mkdir(parents=True, exist_ok=True)

    # Asset photo & ref face (non-empty portrait fallback is fine with require_real_models=False)
    ref_img = np.full((120, 120, 3), 180, dtype=np.uint8)
    cv2.circle(ref_img, (60, 60), 32, (90, 110, 150), -1)
    cv2.imwrite(str(ds_dir / "faces/alice.png"), ref_img)

    asset_img = np.full((100, 120, 3), 60, dtype=np.uint8)
    cv2.rectangle(asset_img, (10, 10), (110, 90), (200, 160, 50), -1)
    cv2.imwrite(str(ds_dir / "assets/lap.png"), asset_img)

    # Clip A: Labeled real clip (5 frames, 0.5s) where background COCO noise also fires
    vid_a = ds_dir / "clips/annotated.mp4"
    vid_b = ds_dir / "clips/real_normal_unannotated.mp4"
    for p, n in ((vid_a, 5), (vid_b, 12)):
        w = cv2.VideoWriter(str(p), cv2.VideoWriter.fourcc(*"mp4v"), 10.0, (320, 240))
        assert w.isOpened()
        try:
            for _ in range(n):
                w.write(np.full((240, 320, 3), 140, dtype=np.uint8))
        finally:
            w.release()

    ann_frames = [
        FrameGT(
            frame_idx=i,
            asset_boxes=[AssetBoxGT(asset_id="LAP-1", category="laptop", bbox_xyxy=(40.0, 40.0, 120.0, 100.0))],
            person_boxes=[PersonBoxGT(gt_track_id=1, person_key=None, bbox_xyxy=(160.0, 30.0, 240.0, 200.0))],
        )
        for i in range(5)
    ]
    # Include empty FrameGT stubs on unannotated normal clip (same shape as recorded real clips)
    unann_frames = [FrameGT(frame_idx=i) for i in range(12)]

    manifest = EvalDatasetManifest(
        enrolled_persons=[EnrolledPersonGT(person_key="alice", name="Alice", photo_paths=["faces/alice.png"])],
        assets=[
            AssetGT(
                asset_id="LAP-1",
                name="Laptop 1",
                category="laptop",
                owner_key="alice",
                home_camera_id="cam-01",
                home_polygon=[[40.0, 40.0], [120.0, 40.0], [120.0, 100.0], [40.0, 100.0]],
                photo_path="assets/lap.png",
            )
        ],
        face_slices=[
            FaceSliceSampleGT(sample_id="f1", image_path="faces/alice.png", person_key="alice")
        ],
        clips=[
            EvalClipGT(
                clip_id="labeled_clip_01",
                scenario="normal",
                video_path="clips/annotated.mp4",
                fps=10.0,
                num_frames=5,
                duration_s=0.5,
                is_theft_episode=False,
                expected_min_severity="INFO",
                source_type="webcam_real",
                synthetic_fixture=False,
                frames=ann_frames,
            ),
            EvalClipGT(
                clip_id="unannotated_normal_01",
                scenario="normal",
                video_path="clips/real_normal_unannotated.mp4",
                fps=10.0,
                num_frames=12,
                duration_s=10.0,
                is_theft_episode=False,
                expected_min_severity="INFO",
                source_type="webcam_real",
                synthetic_fixture=False,
                frames=unann_frames,
            ),
        ],
    )
    manifest.save(ds_dir / "manifest.json")

    class _NoisyCocoDetector:
        backend_name = "mock_coco_noise"
        model_path = "mock://coco"

        def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
            return [
                Detection((40.0, 40.0, 120.0, 100.0), 63, "laptop", 0.95),
                Detection((160.0, 30.0, 240.0, 200.0), 0, "person", 0.95),
                Detection((10.0, 10.0, 50.0, 60.0), 58, "potted plant", 0.90),
                Detection((0.0, 120.0, 300.0, 230.0), 60, "dining table", 0.88),
                Detection((200.0, 10.0, 250.0, 70.0), 77, "teddy bear", 0.85),
                Detection((260.0, 10.0, 300.0, 50.0), 74, "clock", 0.84),
                Detection((20.0, 15.0, 110.0, 80.0), 62, "tv", 0.86),
                Detection((140.0, 140.0, 180.0, 190.0), 67, "cell phone", 0.82),
            ]

    import sentineltrack.main as st_main

    monkeypatch.setattr(st_main, "create_object_detector", lambda *a, **kw: _NoisyCocoDetector())

    res = run_evaluation(
        dataset_dir=ds_dir,
        out_json=tmp_path / "metrics.json",
        out_md=tmp_path / "summary.md",
        failures_dir=tmp_path / "failures",
        models_dir=tmp_path / "no_models",
        require_real_models=False,
        sync_embeddings=True,
        accelerated=True,
    )
    r1 = res["rows"]["1_asset_detection"]
    r2 = res["rows"]["2_tracking"]
    r5 = res["rows"]["5_theft_alerts"]
    r6 = res["rows"]["6_speed_and_latency"]

    # Irrelevant COCO classes + unannotated normal clip do not pollute mAP or precision
    assert r1["tp"] == 5
    assert r1["fp"] == 0
    assert r1["fn"] == 0
    assert r1["precision"] == pytest.approx(1.0)
    assert r1["map_50"] == pytest.approx(1.0)

    # Unannotated clip tracks & duration do not dilute IDF1 or tracking minutes
    assert r2["idf1"] == pytest.approx(1.0)
    assert r2["evaluated_minutes"] == pytest.approx(0.5 / 60.0, abs=1e-4)

    # Both normal clips still count toward unscaled normal footage duration & speed benchmark
    assert r5["raw_normal_duration_s"] == pytest.approx(10.5, abs=1e-4)
    assert r5["evaluated_normal_hours"] == pytest.approx(10.5 / 3600.0, abs=1e-6)
    assert r5["false_alerts_observed"] == 0
    assert r6["benchmark_source"] == "webcam_real"
    assert r6["alert_delay_s"] == pytest.approx(
        round(r6["end_to_end_alert_latency_ms"] / 1000.0, 5), abs=1e-6
    )


def test_docker_entrypoint_model_bootstrap_and_dockerfile(tmp_path: Path) -> None:
    dockerfile_text = Path("Dockerfile").read_text(encoding="utf-8")
    assert "scripts/docker_entrypoint.py" in dockerfile_text
    assert Path("scripts/docker_entrypoint.py").exists()

    models_dir = tmp_path / "models"
    assert len(missing_required_models(models_dir)) == len(REQUIRED_MODELS)

    calls: list[list[str]] = []

    def _fake_setup(argv: list[str]) -> int:
        calls.append(argv)
        models_dir.mkdir(parents=True, exist_ok=True)
        for fname in REQUIRED_MODELS:
            (models_dir / fname).write_bytes(b"onnx-weights")
        return 0

    bootstrapped = ensure_models_bootstrapped(
        models_dir, require_real_models=True, setup_runner=_fake_setup
    )
    assert set(bootstrapped) == set(REQUIRED_MODELS)
    assert calls == [["--models-dir", str(models_dir)]]
    assert missing_required_models(models_dir) == []

    # Second run sees all models present and does NOT re-download
    again = ensure_models_bootstrapped(
        models_dir, require_real_models=True, setup_runner=_fake_setup
    )
    assert again == []
    assert len(calls) == 1


def test_phase6_generated_artifacts_exist_and_verify() -> None:
    eval_path = Path("eval/eval_metrics.json")
    fair_path = Path("eval/fairness_report.json")
    fail_json = Path("eval/failures/failures.json")
    pdf_path = Path("docs/technical_report.pdf")
    md_path = Path("docs/technical_report.md")
    sample_summary = Path("sample_outputs/summary.json")

    if not eval_path.exists() or not pdf_path.exists() or not sample_summary.exists():
        pytest.skip("Run Phase 6 generation scripts before artifact verification")

    metrics = json.loads(eval_path.read_text(encoding="utf-8"))
    assert set(metrics["rows"].keys()) == {
        "1_asset_detection",
        "2_tracking",
        "3_face_identification",
        "4_event_detection",
        "5_theft_alerts",
        "6_speed_and_latency",
    }
    prov = metrics["dataset"]["provenance"]
    r5 = metrics["rows"]["5_theft_alerts"]
    assert "source_types" in prov
    assert prov["evaluated_normal_hours"] == pytest.approx(
        prov["raw_normal_duration_s"] / 3600.0, abs=1e-6
    )
    assert r5["evaluated_normal_hours"] == pytest.approx(
        r5["raw_normal_duration_s"] / 3600.0, abs=1e-6
    )
    r3 = metrics["rows"]["3_face_identification"]
    assert {"operating_fmr_pairwise", "impostor_fmr", "closed_set_misid_rate"} <= set(r3.keys())
    r6 = metrics["rows"]["6_speed_and_latency"]
    assert "alert_delay_s" in r6
    assert r6["alert_delay_s"] == pytest.approx(
        round(r6["end_to_end_alert_latency_ms"] / 1000.0, 5), abs=1e-6
    )

    failures = json.loads(fail_json.read_text(encoding="utf-8"))
    assert 3 <= len(failures) <= 5
    for f in failures:
        assert Path(f["image_path"]).exists()

    assert fair_path.exists()
    assert md_path.exists()
    pages = len(re.findall(rb"/Type\s*/Page\b", pdf_path.read_bytes()))
    assert 4 <= pages <= 6

    summary = json.loads(sample_summary.read_text(encoding="utf-8"))
    assert len(summary["packs"]) == 2
    assert len(summary["mock_smtp_outputs"]) >= 2
    for pack in summary["packs"]:
        assert _verify_pack_dir(Path(pack["folder"]))["verified"] is True


def test_missing_webcam_clip_is_skipped_and_missing_fixture_raises(
    tmp_path: Path, caplog
) -> None:
    ds_dir = tmp_path / "ds"
    (ds_dir / "faces").mkdir(parents=True, exist_ok=True)
    (ds_dir / "assets").mkdir(parents=True, exist_ok=True)
    (ds_dir / "clips").mkdir(parents=True, exist_ok=True)

    ref_img = np.full((120, 120, 3), 180, dtype=np.uint8)
    cv2.circle(ref_img, (60, 60), 32, (90, 110, 150), -1)
    cv2.imwrite(str(ds_dir / "faces/alice.png"), ref_img)

    asset_img = np.full((100, 120, 3), 60, dtype=np.uint8)
    cv2.rectangle(asset_img, (10, 10), (110, 90), (200, 160, 50), -1)
    cv2.imwrite(str(ds_dir / "assets/lap.png"), asset_img)

    fix_vid = ds_dir / "clips/fixture_ok.mp4"
    writer = cv2.VideoWriter(str(fix_vid), cv2.VideoWriter.fourcc(*"mp4v"), 10.0, (320, 240))
    assert writer.isOpened()
    try:
        for _ in range(4):
            writer.write(np.full((240, 320, 3), 140, dtype=np.uint8))
    finally:
        writer.release()

    fix_frames = [
        FrameGT(
            frame_idx=i,
            asset_boxes=[AssetBoxGT(asset_id="LAP-1", category="laptop", bbox_xyxy=(40.0, 40.0, 120.0, 100.0))],
        )
        for i in range(4)
    ]

    manifest = EvalDatasetManifest(
        enrolled_persons=[EnrolledPersonGT(person_key="alice", name="Alice", photo_paths=["faces/alice.png"])],
        assets=[
            AssetGT(
                asset_id="LAP-1",
                name="Laptop 1",
                category="laptop",
                owner_key="alice",
                home_camera_id="cam-01",
                home_polygon=[[40.0, 40.0], [120.0, 40.0], [120.0, 100.0], [40.0, 100.0]],
                photo_path="assets/lap.png",
            )
        ],
        face_slices=[
            FaceSliceSampleGT(sample_id="f1", image_path="faces/alice.png", person_key="alice")
        ],
        clips=[
            EvalClipGT(
                clip_id="fixture_present_01",
                scenario="normal",
                video_path="clips/fixture_ok.mp4",
                fps=10.0,
                num_frames=4,
                duration_s=0.4,
                is_theft_episode=False,
                expected_min_severity="INFO",
                source_type="synthetic_fixture",
                synthetic_fixture=True,
                frames=fix_frames,
            ),
            EvalClipGT(
                clip_id="missing_webcam_01",
                scenario="normal",
                video_path="clips/does_not_exist.mp4",
                fps=12.0,
                num_frames=1440,
                duration_s=120.0,
                is_theft_episode=False,
                expected_min_severity="INFO",
                source_type="webcam_real",
                synthetic_fixture=False,
                frames=[],
            ),
        ],
    )
    manifest.save(ds_dir / "manifest.json")

    with caplog.at_level("WARNING"):
        res = run_evaluation(
            dataset_dir=ds_dir,
            out_json=tmp_path / "metrics.json",
            out_md=tmp_path / "summary.md",
            failures_dir=tmp_path / "failures",
            models_dir=tmp_path / "no_models",
            require_real_models=False,
            sync_embeddings=True,
            accelerated=True,
        )

    assert res["dataset"]["provenance"]["skipped_missing_clips"] == ["missing_webcam_01"]
    assert res["dataset"]["clip_count"] == 1
    assert any("missing_webcam_01" in rec.message for rec in caplog.records)

    # Committed synthetic fixture missing on disk must still fail loudly
    manifest.clips.append(
        EvalClipGT(
            clip_id="missing_fixture_01",
            scenario="normal",
            video_path="clips/missing_fixture.mp4",
            fps=10.0,
            num_frames=4,
            duration_s=0.4,
            is_theft_episode=False,
            expected_min_severity="INFO",
            source_type="synthetic_fixture",
            synthetic_fixture=True,
            frames=fix_frames,
        )
    )
    manifest.save(ds_dir / "manifest.json")
    with pytest.raises(RuntimeError, match="Failed to open clip video"):
        run_evaluation(
            dataset_dir=ds_dir,
            out_json=tmp_path / "metrics2.json",
            out_md=tmp_path / "summary2.md",
            failures_dir=tmp_path / "failures2",
            models_dir=tmp_path / "no_models",
            require_real_models=False,
            sync_embeddings=True,
            accelerated=True,
        )


def test_cross_os_backslash_stored_evidence_paths_resolve_cleanly(tmp_settings) -> None:
    clock = VideoPTSClock(base_dt=datetime(2026, 12, 12, 19, 0, 0, tzinfo=UTC))
    app = create_app(settings=tmp_settings, clock=clock)
    with TestClient(app) as client:
        rt = app.state.runtime
        rt.asset_repo.register_asset(
            asset_id="LAP-POSIX",
            name="Cross-OS Test Laptop",
            category="laptop",
            value=1200.0,
            high_value=True,
            owner_id=None,
            home_camera_id="cam-01",
            home_polygon=[[20, 20], [120, 20], [120, 120], [20, 120]],
            last_seen_at=clock.iso_now(),
        )
        ep = AssetEpisodeState(
            episode_key="LAP-POSIX-EP1",
            asset_id="LAP-POSIX",
            started_at_ts=clock.now_ts(),
        )
        assess = rt.threat_scorer.score(
            ThreatContext(
                asset_id="LAP-POSIX",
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
        inc_id = rt.incident_manager.handle_assessment(
            assessment=assess,
            episode=ep,
            camera_id="cam-01",
            ts=clock.now_ts(),
            trigger_frame_bgr=np.full((480, 640, 3), 130, dtype=np.uint8),
        )
        assert inc_id is not None
        built = rt.evidence_builder.flush_pending(wait=True)
        assert len(built) == 1
        ev_dir = built[0]

        # 1. Confirm newly persisted DB rows use POSIX forward slashes
        with rt.db.read_connection() as conn:
            inc_row = conn.execute(
                "SELECT evidence_dir, report_pdf_path FROM incidents WHERE id = ?",
                (inc_id,),
            ).fetchone()
            ev_rows = conn.execute(
                "SELECT id, file_path FROM evidence_files WHERE incident_id = ?",
                (inc_id,),
            ).fetchall()
        assert "\\" not in str(inc_row["evidence_dir"])
        assert "\\" not in str(inc_row["report_pdf_path"])
        assert ev_rows and all("\\" not in str(r["file_path"]) for r in ev_rows)

        # 2. Rewrite SQLite rows with legacy Windows backslash + foreign drive prefix
        with rt.db.write_transaction() as conn:
            conn.execute(
                "UPDATE incidents SET evidence_dir = ?, report_pdf_path = ? WHERE id = ?",
                (
                    f"C:\\winhost\\data\\evidence\\{inc_id}",
                    f"C:\\winhost\\data\\evidence\\{inc_id}\\report.pdf",
                    inc_id,
                ),
            )
            for r in ev_rows:
                rel = Path(str(r["file_path"])).relative_to(ev_dir).as_posix().replace("/", "\\")
                conn.execute(
                    "UPDATE evidence_files SET file_path = ? WHERE id = ?",
                    (f"C:\\winhost\\data\\evidence\\{inc_id}\\{rel}", r["id"]),
                )

        # 3. Verify detail, /verify, report, clip, and artifact routes resolve cleanly
        detail_res = client.get(f"/incidents/{inc_id}")
        assert detail_res.status_code == 200
        detail = detail_res.json()
        assert detail["artifacts"]
        assert all("\\" not in a["url"] for a in detail["artifacts"])

        verify_res = client.get(f"/incidents/{inc_id}/verify")
        assert verify_res.status_code == 200
        v_body = verify_res.json()
        assert v_body["verified"] is True
        assert v_body["manifest_valid"] is True
        assert v_body["missing_files"] == []
        assert v_body["tampered_files"] == []

        assert client.get(f"/incidents/{inc_id}/report", params={"format": "pdf"}).status_code == 200
        assert client.get(f"/incidents/{inc_id}/clip").status_code == 200
        assert client.get(f"/incidents/{inc_id}/artifacts/frames\\01_approach.jpg").status_code == 200
        assert client.get(f"/incidents/{inc_id}/artifacts/incident.json").status_code == 200


@pytest.mark.skipif(
    not Path("eval/dataset/clips/bag_concealment_01.mp4").exists(),
    reason="Fixture bag_concealment_01.mp4 required for live demo alert replay",
)
def test_trigger_demo_alert_creates_critical_incident_visible_in_api(
    tmp_path: Path, tmp_settings, monkeypatch
) -> None:
    monkeypatch.setenv("SENTINEL_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("SENTINEL_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("MAILHOG_ENABLED", "false")

    out = trigger_demo_alert(
        dataset_dir=Path("eval/dataset"),
        clip_id="clip_bag_concealment_01",
        data_dir_override=tmp_path / "data",
        models_dir_override=Path("models"),
        require_real_models=Path("models/yolo11n.onnx").exists(),
    )
    assert out["severity"] == "CRITICAL"
    assert out["threat_score"] >= 70
    assert out["manifest_verified"] is True
    assert Path(out["evidence_dir"]).exists()
    assert len(list((tmp_path / "logs" / "mock_smtp").glob("*.eml"))) >= 1

    # Verify a live server instance against that active DB exposes it on /alerts & /incidents
    app = create_app(settings=tmp_settings.__class__.model_validate(
        {
            **tmp_settings.model_dump(),
            "app": {
                **tmp_settings.app.model_dump(),
                "data_dir": tmp_path / "data",
                "db_path": tmp_path / "data" / "sentineltrack.db",
                "vault_dir": tmp_path / "data" / "vault",
                "baselines_dir": tmp_path / "data" / "baselines",
                "evidence_dir": tmp_path / "data" / "evidence",
            },
        }
    ))
    with TestClient(app) as client:
        alerts = client.get("/alerts").json()
        assert any(
            a["incident_id"] == out["incident_id"]
            and a["severity"] == "CRITICAL"
            and a["threat_score"] >= 70
            for a in alerts
        )
        inc_list = client.get("/incidents", params={"severity": "CRITICAL"}).json()
        assert any(i["id"] == out["incident_id"] for i in inc_list["items"])
        v_res = client.get(f"/incidents/{out['incident_id']}/verify").json()
        assert v_res["verified"] is True


def test_cli_source_override_parses_and_ingests_video(tmp_settings, tmp_path: Path) -> None:
    assert parse_args(["--source", "0"]).source == "0"
    assert parse_args(["--source", "path/to/video.mp4"]).source == "path/to/video.mp4"

    vid = tmp_path / "cli_source.mp4"
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter.fourcc(*"mp4v"), 15.0, (320, 240))
    assert writer.isOpened()
    try:
        for i in range(4):
            writer.write(np.full((240, 320, 3), 80 + i * 20, dtype=np.uint8))
    finally:
        writer.release()

    app = create_app(settings=tmp_settings, source_override=str(vid))
    with TestClient(app) as client:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            cams = client.get("/cameras").json()
            if cams and cams[0]["buffered_frames"] >= 1:
                break
            time.sleep(0.05)
        cams = client.get("/cameras").json()
        assert cams[0]["buffered_frames"] >= 1
