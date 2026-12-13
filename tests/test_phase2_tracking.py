"""Phase 2 tests: require_real_models gate, ByteTrack, lookalike gate, decay, and asset FSM."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from conftest import make_unit_vector

from sentineltrack.config import load_settings
from sentineltrack.main import build_runtime
from sentineltrack.tracking.bytetrack import ByteTracker
from sentineltrack.tracking.pipeline import CameraTrackingPipeline
from sentineltrack.vision.detector import Detection
from sentineltrack.vision.interfaces import ModelLoadError
from sentineltrack.vision.pose import KP_LEFT_WRIST, KP_RIGHT_WRIST, PersonPose, should_run_pose


class ScriptedDetector:
    """Deterministic scripted ObjectDetector for testing ByteTrack & AssetStateManager."""

    backend_name = "scripted_detector"
    model_path = "test://scripted_detector"

    def __init__(self) -> None:
        self.next_detections: list[Detection] = []

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        return list(self.next_detections)


class ScriptedPoseEstimator:
    """Deterministic scripted PoseEstimator for testing wrist proximity & selective scheduling."""

    backend_name = "scripted_pose"
    model_path = "test://scripted_pose"

    def __init__(self) -> None:
        self.next_poses: list[PersonPose] = []
        self.call_count = 0

    def estimate(self, frame_bgr: np.ndarray) -> list[PersonPose]:
        self.call_count += 1
        return list(self.next_poses)


def _make_pose_with_wrist(
    person_bbox: tuple[float, float, float, float],
    wrist_xy: tuple[float, float],
) -> PersonPose:
    kps = np.zeros((17, 3), dtype=np.float32)
    kps[KP_LEFT_WRIST] = [wrist_xy[0], wrist_xy[1], 0.95]
    kps[KP_RIGHT_WRIST] = [wrist_xy[0] + 15.0, wrist_xy[1], 0.95]
    return PersonPose(bbox_xyxy=person_bbox, confidence=0.92, keypoints=kps)


def _make_desk_scene(
    *,
    laptop_a_at_home: bool = True,
    laptop_a_box: tuple[int, int, int, int] = (100, 120, 220, 200),
    laptop_b_box: tuple[int, int, int, int] = (400, 120, 520, 200),
) -> np.ndarray:
    img = np.full((480, 640, 3), 185, dtype=np.uint8)
    # Draw distinct dark Laptop B on right desk
    cv2.rectangle(
        img,
        (laptop_b_box[0], laptop_b_box[1]),
        (laptop_b_box[2], laptop_b_box[3]),
        (30, 30, 35),
        thickness=-1,
    )
    cv2.rectangle(
        img,
        (laptop_b_box[0] + 15, laptop_b_box[1] + 15),
        (laptop_b_box[0] + 55, laptop_b_box[1] + 55),
        (0, 0, 230),
        thickness=-1,
    )
    if laptop_a_at_home:
        cv2.rectangle(
            img,
            (laptop_a_box[0], laptop_a_box[1]),
            (laptop_a_box[2], laptop_a_box[3]),
            (220, 180, 40),
            thickness=-1,
        )
        cv2.circle(
            img,
            (laptop_a_box[0] + 60, laptop_a_box[1] + 40),
            18,
            (255, 255, 255),
            thickness=-1,
        )
    return img


def test_require_real_models_raises_when_onnx_missing(tmp_path) -> None:
    cfg = load_settings(
        config_dir="configs",
        data_dir_override=tmp_path / "data",
        models_dir_override=tmp_path / "empty_models",
        require_real_models=True,
    )
    with pytest.raises(ModelLoadError):
        build_runtime(settings=cfg)


def test_bytetrack_recovers_low_conf_and_short_occlusion() -> None:
    tracker = ByteTracker(
        high_conf_thresh=0.35,
        low_conf_thresh=0.15,
        match_iou_thresh=0.25,
        max_lost_frames=10,
    )
    box = (100.0, 100.0, 200.0, 200.0)

    # Frame 0-2: steady high-conf detections
    t0 = tracker.update([Detection(box, 63, "laptop", 0.85)], frame_idx=0)
    assert len(t0) == 1
    tid = t0[0].track_id

    for f in (1, 2):
        res = tracker.update([Detection((102.0, 100.0, 202.0, 200.0), 63, "laptop", 0.80)], f)
        assert res[0].track_id == tid

    # Frame 3: low-confidence occluded detection recovered via Stage 2
    res_low = tracker.update([Detection((103.0, 100.0, 203.0, 200.0), 63, "laptop", 0.22)], 3)
    assert len(res_low) == 1
    assert res_low[0].track_id == tid

    # Frames 4-6: completely occluded (no detections)
    for f in (4, 5, 6):
        assert tracker.update([], frame_idx=f) == []

    # Frame 7: reappears near predicted position -> same persistent track_id
    res_back = tracker.update([Detection((105.0, 100.0, 205.0, 200.0), 63, "laptop", 0.78)], 7)
    assert len(res_back) == 1
    assert res_back[0].track_id == tid


def test_selective_pose_scheduler() -> None:
    asset_box = [(100.0, 100.0, 200.0, 180.0)]
    far_person = [(500.0, 100.0, 560.0, 220.0)]  # H=120, dist=300 > 1.5*120=180
    near_person = [(180.0, 90.0, 240.0, 250.0)]  # H=160, overlaps/adjacent

    far_runs = [
        should_run_pose(frame_idx=i, person_boxes=far_person, asset_and_zone_boxes=asset_box)
        for i in range(6)
    ]
    assert far_runs == [True, False, False, True, False, False]

    near_runs = [
        should_run_pose(frame_idx=i, person_boxes=near_person, asset_and_zone_boxes=asset_box)
        for i in range(6)
    ]
    assert near_runs == [True, True, True, True, True, True]


def test_lookalike_rejection_body_decay_and_live_eviction(runtime) -> None:
    base_vec = make_unit_vector(50)
    # Create Twin A and Twin B with very close embeddings (cosine diff < 0.06)
    twin_a_vec = base_vec
    twin_b_vec = base_vec + 0.12 * make_unit_vector(51)
    twin_b_vec = twin_b_vec / np.linalg.norm(twin_b_vec)

    pid_a = runtime.privacy_service.enroll_person(
        name="Twin Alice", consent_given=True, face_embedding=twin_a_vec
    )
    pid_b = runtime.privacy_service.enroll_person(
        name="Twin Alicia", consent_given=True, face_embedding=twin_b_vec
    )

    # Probe between Twin A and Twin B so s1 - s2 < 0.06 while s1 >= 0.48
    probe = 0.52 * twin_a_vec + 0.48 * twin_b_vec
    probe = probe / np.linalg.norm(probe)
    st_ambig = runtime.person_id_manager.match_face_vector(
        track_id=10, face_vec=probe, ts=runtime.clock.now_ts()
    )
    assert st_ambig.person_id is None
    assert st_ambig.auth_method == "ambiguous_lookalike"
    assert "Ambiguous" in st_ambig.label
    assert {c[0] for c in st_ambig.ambiguous_candidates} == {pid_a, pid_b}

    # Clear single-person match when distinct employee enrolled
    distinct_vec = make_unit_vector(99)
    pid_c = runtime.privacy_service.enroll_person(
        name="Distinct Charlie", consent_given=True, face_embedding=distinct_vec
    )
    st_clear = runtime.person_id_manager.match_face_vector(
        track_id=11, face_vec=distinct_vec, ts=runtime.clock.now_ts()
    )
    assert st_clear.person_id == pid_c
    assert st_clear.label == "Distinct Charlie"
    assert st_clear.auth_method == "face"

    # Ephemeral OSNet body Re-ID fallback + exponential decay below 0.45
    body_vec = make_unit_vector(300)
    t0 = runtime.clock.now_ts()
    runtime.body_gallery.add(pid_c, body_vec, ts=t0)

    runtime.clock.advance(60.0)
    st_body = runtime.person_id_manager.match_body_vector(
        track_id=12, body_vec=body_vec, ts=runtime.clock.now_ts()
    )
    assert st_body.person_id == pid_c
    assert st_body.auth_method == "body_reid"
    assert st_body.confidence > 0.90

    # Advance past tau=1800s so c_eff = 1.0 * exp(-1800/1800) ~= 0.368 < 0.45 -> Unknown #N
    runtime.clock.advance(1740.0)
    runtime.person_id_manager.refresh_decay(runtime.clock.now_ts())
    st_decayed = runtime.person_id_manager.get_identity(12)
    assert st_decayed is not None
    assert st_decayed.person_id is None
    assert st_decayed.auth_method == "unknown"
    assert st_decayed.label.startswith("Unknown #")

    # Live eviction on DELETE /persons/{id} clears active face-tracked track 11 immediately
    evict_summary = runtime.privacy_service.delete_person(pid_c)
    assert evict_summary["memory_evictions"]["person_id_manager"] == 1
    st_evicted = runtime.person_id_manager.get_identity(11)
    assert st_evicted is not None
    assert st_evicted.person_id is None
    assert st_evicted.auth_method == "unknown"


def test_asset_lifecycle_state_machine_and_checkout_suppression(runtime) -> None:
    owner_id = runtime.privacy_service.enroll_person(
        name="Owner", consent_given=True, face_embedding=make_unit_vector(1)
    )
    borrower_id = runtime.privacy_service.enroll_person(
        name="Borrower", consent_given=True, face_embedding=make_unit_vector(2)
    )

    scene_full = _make_desk_scene(laptop_a_at_home=True)
    scene_empty = _make_desk_scene(laptop_a_at_home=False)
    lap_a_crop = scene_full[120:200, 100:220]
    lap_b_crop = scene_full[120:200, 400:520]

    runtime.asset_repo.register_asset(
        asset_id="LAP-A",
        name="Yellow Laptop",
        category="laptop",
        value=2000.0,
        high_value=True,
        owner_id=owner_id,
        home_camera_id="cam-01",
        home_polygon=[[100, 120], [220, 120], [220, 200], [100, 200]],
        home_crop_embedding=runtime.image_embedder.embed_image(lap_a_crop),
        visual_signature=runtime.image_embedder.embed_image(lap_a_crop),
        last_seen_at=runtime.clock.iso_now(),
    )
    runtime.asset_repo.register_asset(
        asset_id="LAP-B",
        name="Dark Laptop",
        category="laptop",
        value=1800.0,
        high_value=False,
        owner_id=owner_id,
        home_camera_id="cam-01",
        home_polygon=[[400, 120], [520, 120], [520, 200], [400, 200]],
        home_crop_embedding=runtime.image_embedder.embed_image(lap_b_crop),
        visual_signature=runtime.image_embedder.embed_image(lap_b_crop),
        last_seen_at=runtime.clock.iso_now(),
    )
    runtime.asset_manager.sync_from_repository()

    det = ScriptedDetector()
    pose = ScriptedPoseEstimator()
    pipeline = CameraTrackingPipeline(
        camera_id="cam-01",
        detector=det,
        pose_estimator=pose,
        person_id_manager=runtime.person_id_manager,
        asset_manager=runtime.asset_manager,
        settings=runtime.settings,
        clock=runtime.clock,
    )

    # Frame 0: both laptops in_place
    det.next_detections = [
        Detection((100.0, 120.0, 220.0, 200.0), 63, "laptop", 0.9),
        Detection((400.0, 120.0, 520.0, 200.0), 63, "laptop", 0.9),
    ]
    pipeline.process_frame(scene_full, frame_idx=0)
    assert runtime.asset_manager.get_states()["LAP-A"].state == "in_place"

    # Occlusion guard: person stands in front of LAP-A home spot -> must NOT mark home empty
    for f in range(1, 5):
        runtime.clock.advance(0.1)
        det.next_detections = [
            Detection((90.0, 60.0, 240.0, 320.0), 0, "person", 0.9),
            Detection((400.0, 120.0, 520.0, 200.0), 63, "laptop", 0.9),
        ]
        pipeline.process_frame(scene_empty, frame_idx=f)
    assert runtime.asset_manager.get_states()["LAP-A"].home_occupied is True

    # Person picks up LAP-A at displaced position with wrist inside box -> in_hand
    # Also draw LAP-A at new position on frame so visual signature embedding matches LAP-A
    scene_moved = _make_desk_scene(laptop_a_at_home=False)
    scene_moved[240:320, 240:360] = lap_a_crop
    p_box = (210.0, 80.0, 370.0, 420.0)
    det.next_detections = [
        Detection(p_box, 0, "person", 0.9),
        Detection((240.0, 240.0, 360.0, 320.0), 63, "laptop", 0.85),
        Detection((400.0, 120.0, 520.0, 200.0), 63, "laptop", 0.9),
    ]
    pose.next_poses = [_make_pose_with_wrist(p_box, (280.0, 270.0))]
    runtime.clock.advance(0.1)
    pipeline.process_frame(scene_moved, frame_idx=5)
    assert runtime.asset_manager.get_states()["LAP-A"].state == "in_hand"

    # Person places LAP-A into backpack (bag covers asset last_bbox) and asset box disappears -> concealed
    for f in range(6, 10):
        runtime.clock.advance(0.1)
        det.next_detections = [
            Detection(p_box, 0, "person", 0.9),
            Detection((230.0, 220.0, 370.0, 350.0), 24, "backpack", 0.85),
            Detection((400.0, 120.0, 520.0, 200.0), 63, "laptop", 0.9),
        ]
        pose.next_poses = []
        pipeline.process_frame(scene_empty, frame_idx=f)
    assert runtime.asset_manager.get_states()["LAP-A"].state == "concealed"
    assert runtime.asset_manager.get_states()["LAP-A"].home_occupied is False

    # Carrier exits FOV -> out_of_view, and after >30s -> missing
    runtime.clock.advance(0.5)
    det.next_detections = [Detection((400.0, 120.0, 520.0, 200.0), 63, "laptop", 0.9)]
    pipeline.process_frame(scene_empty, frame_idx=10)
    assert runtime.asset_manager.get_states()["LAP-A"].state == "out_of_view"

    runtime.clock.advance(31.0)
    pipeline.process_frame(scene_empty, frame_idx=11)
    assert runtime.asset_manager.get_states()["LAP-A"].state == "missing"

    # Verified borrower check-out suppresses missing while active
    runtime.asset_repo.create_checkout(
        asset_id="LAP-A",
        borrower_id=borrower_id,
        start_at=runtime.clock.iso_now(),
        due_at=runtime.clock.now_dt().replace(hour=23).isoformat(),
        approved_by=owner_id,
    )
    # Re-acquire LAP-A briefly in hand of verified borrower then exit
    state_a = runtime.asset_manager.get_states()["LAP-A"]
    state_a.last_holder_person_id = borrower_id
    state_a.last_holder_label = "Borrower"
    state_a.state = "in_hand"
    runtime.clock.advance(35.0)
    pipeline.process_frame(scene_empty, frame_idx=12)
    assert runtime.asset_manager.get_states()["LAP-A"].state == "checked_out"
