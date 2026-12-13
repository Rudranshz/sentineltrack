"""Phase 4 tests: episode deduplication, t0 alerts, evidence packs, PDF, and SHA-256 verification."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
from conftest import make_unit_vector
from fastapi.testclient import TestClient

from sentineltrack.clock import VideoPTSClock
from sentineltrack.correlation.episodes import AssetEpisodeState
from sentineltrack.correlation.threat_scorer import ThreatContext
from sentineltrack.main import create_app
from sentineltrack.vision.detector import Detection
from sentineltrack.vision.pose import (
    KP_LEFT_EYE,
    KP_LEFT_WRIST,
    KP_NOSE,
    KP_RIGHT_EYE,
    KP_RIGHT_WRIST,
    PersonPose,
)


class ScriptedPhase4Detector:
    backend_name = "phase4_detector"
    model_path = "test://phase4_detector"

    def __init__(self) -> None:
        self.next_detections: list[Detection] = []

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        return list(self.next_detections)


class ScriptedPhase4Pose:
    backend_name = "phase4_pose"
    model_path = "test://phase4_pose"

    def __init__(self) -> None:
        self.next_poses: list[PersonPose] = []

    def estimate(self, frame_bgr: np.ndarray) -> list[PersonPose]:
        return list(self.next_poses)


def _encode_png(img_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img_bgr)
    assert ok
    return buf.tobytes()


def _portrait(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    bg = (int(rng.integers(40, 220)), int(rng.integers(40, 220)), int(rng.integers(40, 220)))
    img = np.full((160, 160, 3), bg, dtype=np.uint8)
    skin = (int(rng.integers(100, 230)), int(rng.integers(120, 210)), int(rng.integers(140, 240)))
    cv2.circle(img, (80, 80), 42, skin, -1)
    cv2.rectangle(img, (15, 15), (45 + (seed % 40), 45), (255 - bg[0], 30, 220), -1)
    cv2.circle(img, (63, 68), 6, (20, 20, 20), -1)
    cv2.circle(img, (97, 68), 6, (20, 20, 20), -1)
    cv2.ellipse(img, (80, 98), (16, 8), 0, 0, 180, (70, 50, 140), 3)
    return img


def _pose(person_box: tuple[float, float, float, float], wrist: tuple[float, float]) -> PersonPose:
    kps = np.zeros((17, 3), dtype=np.float32)
    cx = 0.5 * (person_box[0] + person_box[2])
    kps[KP_LEFT_EYE] = [cx - 10, person_box[1] + 24, 0.95]
    kps[KP_RIGHT_EYE] = [cx + 10, person_box[1] + 24, 0.95]
    kps[KP_NOSE] = [cx, person_box[1] + 32, 0.95]
    kps[KP_LEFT_WRIST] = [wrist[0], wrist[1], 0.95]
    kps[KP_RIGHT_WRIST] = [wrist[0] + 10, wrist[1], 0.95]
    return PersonPose(bbox_xyxy=person_box, confidence=0.95, keypoints=kps)


def test_episode_deduplication_escalation_and_cooldown(runtime) -> None:
    owner_id = runtime.privacy_service.enroll_person(
        name="Owner", role="employee", consent_given=True, face_embedding=make_unit_vector(1)
    )
    intruder_id = runtime.privacy_service.enroll_person(
        name="Bob", role="employee", consent_given=True, face_embedding=make_unit_vector(2)
    )
    runtime.asset_repo.register_asset(
        asset_id="LAP-014",
        name="Lab Laptop",
        category="laptop",
        value=2500.0,
        high_value=True,
        owner_id=owner_id,
        home_camera_id="cam-01",
        home_polygon=[[100, 100], [250, 100], [250, 200], [100, 200]],
        last_seen_at=runtime.clock.iso_now(),
    )

    ep = AssetEpisodeState(
        episode_key="LAP-014-EP1",
        asset_id="LAP-014",
        started_at_ts=runtime.clock.now_ts(),
    )

    # 1. INFO does not create incident or email
    a_info = runtime.threat_scorer.score(
        ThreatContext(
            asset_id="LAP-014",
            asset_high_value=True,
            asset_state="moved",
            person_id=owner_id,
            person_label="Owner",
            person_role="employee",
            ts=runtime.clock.now_ts(),
            local_dt=runtime.clock.now_dt(),
            at_iso=runtime.clock.iso_now(),
            is_handling_or_loitering=True,
        )
    )
    assert a_info.severity == "INFO"
    assert (
        runtime.incident_manager.handle_assessment(
            assessment=a_info, episode=ep, camera_id="cam-01", ts=runtime.clock.now_ts()
        )
        is None
    )

    # 2. WARNING creates 1 incident + webhook (no Critical email yet)
    runtime.clock.advance(1.0)
    a_warn = runtime.threat_scorer.score(
        ThreatContext(
            asset_id="LAP-014",
            asset_high_value=True,
            asset_state="in_place",
            person_id=None,
            person_label="Unknown #1",
            person_role=None,
            ts=runtime.clock.now_ts(),
            local_dt=runtime.clock.now_dt(),
            at_iso=runtime.clock.iso_now(),
            loitering_head_scan=True,
            is_handling_or_loitering=True,
        )
    )
    assert a_warn.severity == "WARNING"
    inc_id = runtime.incident_manager.handle_assessment(
        assessment=a_warn, episode=ep, camera_id="cam-01", ts=runtime.clock.now_ts()
    )
    assert inc_id is not None
    assert len(list(runtime.settings.app.mock_smtp_dir.glob("*.eml"))) == 0

    # 3. Repeated WARNING in same episode does not duplicate or re-notify
    runtime.clock.advance(2.0)
    inc_id_2 = runtime.incident_manager.handle_assessment(
        assessment=a_warn, episode=ep, camera_id="cam-01", ts=runtime.clock.now_ts()
    )
    assert inc_id_2 == inc_id
    total, _ = runtime.incident_repo.list_incidents()
    assert total == 1

    # 4. Escalation WARNING -> CRITICAL updates same incident and sends immediate t0 email
    runtime.clock.advance(3.0)
    a_crit = runtime.threat_scorer.score(
        ThreatContext(
            asset_id="LAP-014",
            asset_high_value=True,
            asset_state="concealed",
            person_id=intruder_id,
            person_label="Bob",
            person_role="employee",
            ts=runtime.clock.now_ts(),
            local_dt=runtime.clock.now_dt(),
            at_iso=runtime.clock.iso_now(),
            concealed=True,
            moving_to_exit=True,
            is_handling_or_loitering=True,
        )
    )
    assert a_crit.severity == "CRITICAL"
    inc_id_esc = runtime.incident_manager.handle_assessment(
        assessment=a_crit, episode=ep, camera_id="cam-01", ts=runtime.clock.now_ts()
    )
    assert inc_id_esc == inc_id
    total_after, items = runtime.incident_repo.list_incidents()
    assert total_after == 1
    assert items[0]["severity"] == "CRITICAL"
    assert items[0]["alert_latency_ms"] is not None
    assert len(list(runtime.settings.app.mock_smtp_dir.glob("*.eml"))) == 1

    # 5. Repeated CRITICAL does not spam duplicate email
    runtime.clock.advance(2.0)
    runtime.incident_manager.handle_assessment(
        assessment=a_crit, episode=ep, camera_id="cam-01", ts=runtime.clock.now_ts()
    )
    assert len(list(runtime.settings.app.mock_smtp_dir.glob("*.eml"))) == 1

    # 6. New episode WARNING within 120s cooldown is suppressed
    runtime.clock.advance(30.0)
    ep_new = AssetEpisodeState(
        episode_key="LAP-014-EP2",
        asset_id="LAP-014",
        started_at_ts=runtime.clock.now_ts(),
    )
    suppressed = runtime.incident_manager.handle_assessment(
        assessment=a_warn, episode=ep_new, camera_id="cam-01", ts=runtime.clock.now_ts()
    )
    assert suppressed is None
    runtime.evidence_builder.flush_pending(wait=True)


def test_phase4_evidence_pack_pdf_audit_and_tamper_verify(tmp_settings) -> None:
    clock = VideoPTSClock(base_dt=datetime(2026, 12, 12, 14, 0, 0, tzinfo=UTC))
    det = ScriptedPhase4Detector()
    pose = ScriptedPhase4Pose()
    app = create_app(settings=tmp_settings, clock=clock, detector=det, pose_estimator=pose)

    with TestClient(app) as client:
        rt = app.state.runtime
        owner_id = client.post(
            "/persons/enroll",
            data={"name": "Owner Alice", "role": "employee", "consent_given": "true"},
            files=[("photos", ("a.png", _encode_png(_portrait(11)), "image/png"))],
        ).json()["person_id"]

        bob_img = _portrait(77)
        bob_id = client.post(
            "/persons/enroll",
            data={
                "name": "Bob Intruder",
                "role": "employee",
                "department": "Facilities",
                "consent_given": "true",
            },
            files=[("photos", ("b.png", _encode_png(bob_img), "image/png"))],
        ).json()["person_id"]

        lap_img = np.full((120, 160, 3), 50, dtype=np.uint8)
        cv2.rectangle(lap_img, (20, 20), (140, 100), (220, 190, 40), -1)
        scene_home = np.full((720, 1280, 3), 185, dtype=np.uint8)
        scene_home[200:320, 150:310] = lap_img

        client.post(
            "/assets",
            data={
                "id": "LAP-014",
                "name": "Lab Laptop 14",
                "category": "laptop",
                "value": "900",
                "high_value": "false",
                "owner_id": owner_id,
                "home_camera_id": "cam-01",
                "home_polygon_json": json.dumps([150, 200, 310, 320]),
            },
            files=[
                ("photos", ("lap.png", _encode_png(lap_img), "image/png")),
                ("baseline_frame", ("home.png", _encode_png(scene_home), "image/png")),
            ],
        )

        pipeline = rt.build_camera_pipeline("cam-01")
        scene_empty = np.full((720, 1280, 3), 185, dtype=np.uint8)

        # Frame 0: asset in place
        clock.set_pts(0.0)
        det.next_detections = [Detection((150.0, 200.0, 310.0, 320.0), 63, "laptop", 0.92)]
        pipeline.process_frame(scene_home, frame_idx=0, ts=clock.now_ts())

        # Frames 1..3: Bob picks up LAP-014
        bob_box = (500.0, 100.0, 660.0, 480.0)
        scene_ho = scene_empty.copy()
        scene_ho[100:260, 500:660] = bob_img
        scene_ho[240:360, 400:560] = lap_img
        for f in range(1, 4):
            clock.set_pts(f * 0.2)
            det.next_detections = [
                Detection(bob_box, 0, "person", 0.93),
                Detection((400.0, 240.0, 560.0, 360.0), 63, "laptop", 0.90),
            ]
            pose.next_poses = [_pose(bob_box, (480.0, 290.0))]
            pipeline.process_frame(scene_ho, frame_idx=f, ts=clock.now_ts())

        # Frames 4..6: Bob puts laptop into backpack
        for f in range(4, 7):
            clock.set_pts(f * 0.2)
            det.next_detections = [
                Detection(bob_box, 0, "person", 0.93),
                Detection((390.0, 220.0, 580.0, 380.0), 24, "backpack", 0.90),
            ]
            pose.next_poses = []
            pipeline.process_frame(scene_ho, frame_idx=f, ts=clock.now_ts())

        # Frames 7..13: Bob carries backpack across exit polygon -> CRITICAL (80)
        for step_i, bx in enumerate((580.0, 670.0, 760.0, 850.0, 940.0, 1030.0, 1110.0), start=7):
            clock.set_pts(step_i * 0.2)
            b_box = (bx, 100.0, bx + 160.0, 480.0)
            bag_box = (bx - 40.0, 220.0, bx + 100.0, 380.0)
            scene_walk = scene_empty.copy()
            scene_walk[100:260, int(bx) : int(bx) + 160] = bob_img
            det.next_detections = [
                Detection(b_box, 0, "person", 0.93),
                Detection(bag_box, 24, "backpack", 0.90),
            ]
            pipeline.process_frame(scene_walk, frame_idx=step_i, ts=clock.now_ts())

        # Immediate t0 alert email must ALREADY exist before flush_pending
        eml_files = list(tmp_settings.app.mock_smtp_dir.glob("*.eml"))
        assert len(eml_files) == 1
        eml_text = eml_files[0].read_text(encoding="utf-8")
        assert "Bob Intruder" in eml_text
        assert "clip.mp4" in eml_text

        # Finalize short-clip pending evidence cleanly via flush_pending()
        built = rt.evidence_builder.flush_pending(wait=True)
        assert len(built) == 1

        inc_list = client.get("/incidents", params={"severity": "CRITICAL", "asset_id": "LAP-014"}).json()
        assert inc_list["total"] == 1
        inc_id = inc_list["items"][0]["id"]
        assert inc_list["items"][0]["alert_latency_ms"] is not None

        detail = client.get(f"/incidents/{inc_id}").json()
        ev_dir = Path(detail["evidence_dir"])
        assert detail["identity_card"]["display_name"] == "Bob Intruder"
        assert detail["identity_card"]["department"] == "Facilities"

        # Verify clip.mp4 is readable and non-empty (frame_count > 0)
        clip_path = ev_dir / "clip.mp4"
        assert clip_path.exists()
        cap = cv2.VideoCapture(str(clip_path))
        assert cap.isOpened()
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        assert frame_count > 0

        # Verify 1-page PDF & HTML reports exist and are downloadable
        pdf_path = ev_dir / "report.pdf"
        html_path = ev_dir / "report.html"
        assert pdf_path.exists() and html_path.exists()
        pdf_bytes = pdf_path.read_bytes()
        assert pdf_bytes.startswith(b"%PDF-")
        # Single-page PDF check (fpdf2 writes /Count 1 on the Pages dictionary)
        assert re.search(rb"/Count\s+1\b", pdf_bytes) is not None

        assert client.get(f"/incidents/{inc_id}/report", params={"format": "pdf"}).status_code == 200
        assert client.get(f"/incidents/{inc_id}/report", params={"format": "html"}).status_code == 200

        # Verify vault thumbnail access was audit-logged under actor='evidence_builder'
        vault_logs = rt.audit_repo.list_logs(action="IDENTITY_CARD_PHOTO_ACCESSED", target_id=bob_id)
        assert len(vault_logs) == 1
        assert vault_logs[0]["actor"] == "evidence_builder"
        assert vault_logs[0]["metadata"]["incident_id"] == inc_id

        # Review workflow
        rev = client.patch(
            f"/incidents/{inc_id}/review",
            json={"review_status": "TRUE_ALARM", "reviewed_by": "sec-lead"},
        )
        assert rev.status_code == 200
        assert rev.json()["review_status"] == "TRUE_ALARM"
        assert len(rt.audit_repo.list_logs(action="INCIDENT_REVIEWED", target_id=inc_id)) == 1

        # Verify passes initially
        v_ok = client.get(f"/incidents/{inc_id}/verify").json()
        assert v_ok["verified"] is True
        assert v_ok["manifest_valid"] is True
        assert v_ok["tampered_files"] == []
        assert v_ok["missing_files"] == []

        # Tamper with report.html -> /verify MUST fail and identify tampered file
        html_path.write_text(html_path.read_text(encoding="utf-8") + "<!-- tampered -->", encoding="utf-8")
        v_bad = client.get(f"/incidents/{inc_id}/verify").json()
        assert v_bad["verified"] is False
        assert v_bad["manifest_valid"] is False
        assert html_path.as_posix() in v_bad["tampered_files"]


def test_unknown_actor_identity_card_never_guesses_or_calls_vault(tmp_settings) -> None:
    clock = VideoPTSClock(base_dt=datetime(2026, 12, 12, 16, 0, 0, tzinfo=UTC))
    app = create_app(settings=tmp_settings, clock=clock)
    with TestClient(app) as client:
        rt = app.state.runtime
        rt.asset_repo.register_asset(
            asset_id="LAP-UNK",
            name="Unattended Laptop",
            category="laptop",
            value=1500.0,
            high_value=True,
            owner_id=None,
            home_camera_id="cam-01",
            home_polygon=[[10, 10], [100, 10], [100, 100], [10, 100]],
            last_seen_at=clock.iso_now(),
        )
        ep = AssetEpisodeState(
            episode_key="LAP-UNK-EP1",
            asset_id="LAP-UNK",
            started_at_ts=clock.now_ts(),
        )
        assess = rt.threat_scorer.score(
            ThreatContext(
                asset_id="LAP-UNK",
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
            trigger_frame_bgr=np.full((480, 640, 3), 120, dtype=np.uint8),
        )
        assert inc_id is not None
        rt.evidence_builder.flush_pending(wait=True)

        detail = client.get(f"/incidents/{inc_id}").json()
        assert (
            detail["identity_card"]["display_name"]
            == "Unknown #1 — Unregistered (No External Lookup)"
        )
        assert rt.audit_repo.list_logs(action="IDENTITY_CARD_PHOTO_ACCESSED") == []
        assert client.get(f"/incidents/{inc_id}/verify").json()["verified"] is True
