"""Phase 3 clip-replay and M6 API tests (/location, /history, /query, debounced trails)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import cv2
import numpy as np
from fastapi.testclient import TestClient

from sentineltrack.clock import VideoPTSClock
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


class ReplayDetector:
    backend_name = "replay_detector"
    model_path = "test://replay_detector"

    def __init__(self) -> None:
        self.next_detections: list[Detection] = []

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        return list(self.next_detections)


class ReplayPoseEstimator:
    backend_name = "replay_pose"
    model_path = "test://replay_pose"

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


def test_phase3_clip_replay_trails_and_m6_api(tmp_settings) -> None:
    clock = VideoPTSClock(base_dt=datetime(2026, 12, 12, 14, 0, 0, tzinfo=UTC))
    det = ReplayDetector()
    pose = ReplayPoseEstimator()
    app = create_app(settings=tmp_settings, clock=clock, detector=det, pose_estimator=pose)

    with TestClient(app) as client:
        rt = app.state.runtime

        # Enroll Owner & Unauthorized Employee
        owner_id = client.post(
            "/persons/enroll",
            data={"name": "Owner Alice", "role": "employee", "consent_given": "true"},
            files=[("photos", ("a.png", _encode_png(_portrait(11)), "image/png"))],
        ).json()["person_id"]
        bob_img = _portrait(77)
        bob_id = client.post(
            "/persons/enroll",
            data={"name": "Bob Intruder", "role": "employee", "consent_given": "true"},
            files=[("photos", ("b.png", _encode_png(bob_img), "image/png"))],
        ).json()["person_id"]

        # Register standard laptop LAP-014 (value=900, high_value=false -> 35+25+20=80)
        lap_img = np.full((120, 160, 3), 50, dtype=np.uint8)
        cv2.rectangle(lap_img, (20, 20), (140, 100), (220, 190, 40), -1)
        scene_home = np.full((720, 1280, 3), 185, dtype=np.uint8)
        scene_home[200:320, 150:310] = lap_img

        resp_asset = client.post(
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
        assert resp_asset.status_code == 201

        pipeline = rt.build_camera_pipeline("cam-01")
        scene_empty = np.full((720, 1280, 3), 185, dtype=np.uint8)

        # Frame 0: LAP-014 in_place
        clock.set_pts(0.0)
        det.next_detections = [Detection((150.0, 200.0, 310.0, 320.0), 63, "laptop", 0.92)]
        pipeline.process_frame(scene_home, frame_idx=0, ts=clock.now_ts())

        # Frames 1..15 (0.3 s steps -> 4.5 s): Unknown #1 picks up LAP-014 and moves across room
        # Verify debounced trail writes (>= 2 s interval, not every frame)
        scene_carry = scene_empty.copy()
        scene_carry[240:360, 350:510] = lap_img
        for f in range(1, 16):
            clock.set_pts(f * 0.3)
            x_shift = 340.0 + f * 4.0
            p1_box = (x_shift - 30.0, 100.0, x_shift + 130.0, 480.0)
            lap_box = (x_shift, 240.0, x_shift + 160.0, 360.0)
            det.next_detections = [
                Detection(p1_box, 0, "person", 0.9),
                Detection(lap_box, 63, "laptop", 0.88),
            ]
            pose.next_poses = [_pose(p1_box, (x_shift + 50.0, 280.0))]
            pipeline.process_frame(scene_carry, frame_idx=f, ts=clock.now_ts())

        # Verify debounced trail wrote far fewer rows than 15 frames
        hist_mid = client.get("/assets/LAP-014/history").json()
        loc_updates = [e for e in hist_mid["trail"] if e["event_type"] == "LOCATION_UPDATE"]
        assert 1 <= len(loc_updates) <= 3
        assert any(e["event_type"] == "PICKED_UP" for e in hist_mid["trail"])

        # Frame 16: Hand over to Bob Intruder (distinct face portrait inside upper body)
        clock.set_pts(5.0)
        bob_box = (500.0, 100.0, 660.0, 480.0)
        scene_ho = scene_empty.copy()
        scene_ho[100:260, 500:660] = bob_img
        scene_ho[240:360, 400:560] = lap_img
        det.next_detections = [
            Detection(bob_box, 0, "person", 0.93),
            Detection((400.0, 240.0, 560.0, 360.0), 63, "laptop", 0.88),
        ]
        pose.next_poses = [_pose(bob_box, (480.0, 290.0))]
        tel_ho = pipeline.process_frame(scene_ho, frame_idx=16, ts=clock.now_ts())
        assert any(e.event_type == "HANDED_OVER" for e in tel_ho.hoi_events)

        # Frames 17..19: Bob puts laptop in backpack overlapping laptop & Bob
        for f in range(17, 20):
            clock.set_pts(5.2 + (f - 16) * 0.2)
            det.next_detections = [
                Detection(bob_box, 0, "person", 0.93),
                Detection((390.0, 220.0, 580.0, 380.0), 24, "backpack", 0.90),
            ]
            pose.next_poses = []
            pipeline.process_frame(scene_ho, frame_idx=f, ts=clock.now_ts())

        # Frames 20..26: Bob walks smoothly carrying backpack into exit polygon [[1120,100],[1279,100],[1279,680],[1120,680]]
        walk_hoi_types: list[str] = []
        tel_exit = None
        for step_i, bx in enumerate((580.0, 670.0, 760.0, 850.0, 940.0, 1030.0, 1110.0), start=20):
            clock.set_pts(5.8 + (step_i - 19) * 0.2)
            b_box = (bx, 100.0, bx + 160.0, 480.0)
            bag_box = (bx - 40.0, 220.0, bx + 100.0, 380.0)
            scene_walk = scene_empty.copy()
            scene_walk[100:260, int(bx) : int(bx) + 160] = bob_img
            det.next_detections = [
                Detection(b_box, 0, "person", 0.93),
                Detection(bag_box, 24, "backpack", 0.90),
            ]
            tel_exit = pipeline.process_frame(scene_walk, frame_idx=step_i, ts=clock.now_ts())
            walk_hoi_types.extend(e.event_type for e in tel_exit.hoi_events)
        assert tel_exit is not None
        assert "CARRIED_OUT_OF_ZONE" in walk_hoi_types
        assert tel_exit.assessments["LAP-014"].threat_score == 80
        assert tel_exit.assessments["LAP-014"].severity == "CRITICAL"

        # Test M6 GET /assets/{id}/location
        loc_resp = client.get("/assets/LAP-014/location")
        assert loc_resp.status_code == 200
        loc = loc_resp.json()
        assert loc["current_state"] == "concealed"
        assert loc["current_holder"]["person_id"] == bob_id
        assert loc["latest_threat"]["threat_score"] == 80
        assert loc["latest_threat"]["severity"] == "CRITICAL"

        # Test M6 GET /assets/{id}/history
        hist_resp = client.get("/assets/LAP-014/history")
        assert hist_resp.status_code == 200
        hist = hist_resp.json()
        assert hist["initial_position"]["camera_id"] == "cam-01"
        assert hist["current_position"]["state"] == "concealed"
        assert len(hist["handover_chain"]) == 1
        assert hist["handover_chain"][0]["to_person_id"] == bob_id
        ev_types = [e["event_type"] for e in hist["trail"]]
        for expected in ("PICKED_UP", "HANDED_OVER", "PLACED_IN_BAG", "CARRIED_OUT_OF_ZONE"):
            assert expected in ev_types

        # Test M6 GET /query
        q_where = client.get("/query", params={"q": "Where is asset LAP-014 now?"}).json()
        assert q_where["intent"] == "asset_location"
        assert q_where["found"] is True
        assert "concealed" in q_where["answer"]

        q_who_today = client.get("/query", params={"q": "Who touched it today?"}).json()
        assert q_who_today["intent"] == "who_touched"
        assert q_who_today["asset_id"] == "LAP-014"
        assert "Bob Intruder" in q_who_today["actors"]

        # Seed a touch event for yesterday and test "yesterday" query
        yest_iso = (clock.now_dt() - timedelta(days=1)).isoformat()
        rt.event_repo.append_event(
            asset_id="LAP-014",
            camera_id="cam-01",
            event_type="PICKED_UP",
            occurred_at=yest_iso,
            person_id=owner_id,
        )
        q_yest = client.get("/query", params={"q": "Who touched LAP-014 yesterday?"}).json()
        assert q_yest["time_window"] == "yesterday"
        assert q_yest["actors"] == ["Owner Alice"]

        q_state = client.get("/query", params={"q": "Which assets are concealed?"}).json()
        assert q_state["intent"] == "asset_status_list"
        assert [a["id"] for a in q_state["assets"]] == ["LAP-014"]
