"""Phase 3 tests: HOI transitions, handover chains, yaw loitering, and 6 threat-score boundaries."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
from conftest import make_unit_vector

from sentineltrack.config import ExitPolygonConfig
from sentineltrack.correlation.threat_scorer import ThreatContext
from sentineltrack.interaction.hoi import HOIDetector
from sentineltrack.interaction.loitering import LoiteringAndYawTracker
from sentineltrack.tracking.asset_tracker import AssetRuntimeState
from sentineltrack.tracking.bytetrack import Track
from sentineltrack.tracking.person_id import PersonIdentityState
from sentineltrack.vision.pose import (
    KP_LEFT_EYE,
    KP_LEFT_WRIST,
    KP_NOSE,
    KP_RIGHT_EYE,
    KP_RIGHT_WRIST,
    PersonPose,
)


def _pose_with_yaw_and_wrists(
    person_bbox: tuple[float, float, float, float],
    *,
    wrist_xy: tuple[float, float],
    yaw_shift_px: float = 0.0,
) -> PersonPose:
    kps = np.zeros((17, 3), dtype=np.float32)
    cx = 0.5 * (person_bbox[0] + person_bbox[2])
    top_y = person_bbox[1] + 24.0
    kps[KP_LEFT_EYE] = [cx - 12.0, top_y, 0.95]
    kps[KP_RIGHT_EYE] = [cx + 12.0, top_y, 0.95]
    kps[KP_NOSE] = [cx + yaw_shift_px, top_y + 8.0, 0.95]
    kps[KP_LEFT_WRIST] = [wrist_xy[0], wrist_xy[1], 0.95]
    kps[KP_RIGHT_WRIST] = [wrist_xy[0] + 10.0, wrist_xy[1], 0.95]
    return PersonPose(bbox_xyxy=person_bbox, confidence=0.95, keypoints=kps)


def _register_test_assets(runtime, owner_id: str) -> None:
    runtime.asset_repo.register_asset(
        asset_id="STD-001",
        name="Standard Keyboard",
        category="keyboard",
        value=120.0,
        high_value=False,
        owner_id=owner_id,
        home_camera_id="cam-01",
        home_polygon=[[100, 100], [200, 100], [200, 160], [100, 160]],
        last_seen_at=runtime.clock.iso_now(),
    )
    runtime.asset_repo.register_asset(
        asset_id="LAP-HV",
        name="High Value Laptop",
        category="laptop",
        value=3200.0,
        high_value=True,
        owner_id=owner_id,
        home_camera_id="cam-01",
        home_polygon=[[300, 100], [420, 100], [420, 180], [300, 180]],
        last_seen_at=runtime.clock.iso_now(),
    )


def test_all_six_threat_score_boundary_cases(runtime) -> None:
    owner_id = runtime.privacy_service.enroll_person(
        name="Owner", role="employee", consent_given=True, face_embedding=make_unit_vector(1)
    )
    borrower_id = runtime.privacy_service.enroll_person(
        name="Borrower", role="employee", consent_given=True, face_embedding=make_unit_vector(2)
    )
    other_emp_id = runtime.privacy_service.enroll_person(
        name="Bob Unauth", role="employee", consent_given=True, face_embedding=make_unit_vector(3)
    )
    _register_test_assets(runtime, owner_id)

    day_dt = datetime(2026, 12, 12, 14, 0, 0, tzinfo=UTC)
    day_iso = day_dt.isoformat()

    # Case 1: Unknown person loitering + head scan near STANDARD asset = 35 (INFO)
    res_35 = runtime.threat_scorer.score(
        ThreatContext(
            asset_id="STD-001",
            asset_high_value=False,
            asset_state="in_place",
            person_id=None,
            person_label="Unknown #1",
            person_role=None,
            ts=day_dt.timestamp(),
            local_dt=day_dt,
            at_iso=day_iso,
            loitering_head_scan=True,
            is_handling_or_loitering=True,
        )
    )
    assert res_35.threat_score == 35
    assert res_35.severity == "INFO"
    signals_35 = {r.signal for r in res_35.reasons}
    assert signals_35 == {"UNKNOWN_PERSON", "LOITERING_HEAD_SCAN"}

    # Case 2: Unknown person loitering + head scan near HIGH-VALUE asset = 45 (WARNING)
    res_45 = runtime.threat_scorer.score(
        ThreatContext(
            asset_id="LAP-HV",
            asset_high_value=True,
            asset_state="in_place",
            person_id=None,
            person_label="Unknown #1",
            person_role=None,
            ts=day_dt.timestamp(),
            local_dt=day_dt,
            at_iso=day_iso,
            loitering_head_scan=True,
            is_handling_or_loitering=True,
        )
    )
    assert res_45.threat_score == 45
    assert res_45.severity == "WARNING"
    assert {r.signal for r in res_45.reasons} == {
        "UNKNOWN_PERSON",
        "LOITERING_HEAD_SCAN",
        "HIGH_VALUE_ASSET",
    }

    # Case 3: Unauthorized employee concealed in bag + moving to exit (standard asset) = 80 (CRITICAL)
    res_80 = runtime.threat_scorer.score(
        ThreatContext(
            asset_id="STD-001",
            asset_high_value=False,
            asset_state="concealed",
            person_id=other_emp_id,
            person_label="Bob Unauth",
            person_role="employee",
            ts=day_dt.timestamp(),
            local_dt=day_dt,
            at_iso=day_iso,
            concealed=True,
            moving_to_exit=True,
            is_handling_or_loitering=True,
        )
    )
    assert res_80.threat_score == 80
    assert res_80.severity == "CRITICAL"
    assert [r.points for r in res_80.reasons] == [35, 25, 20]

    # Create active check-out for borrower_id on LAP-HV
    runtime.asset_repo.create_checkout(
        asset_id="LAP-HV",
        borrower_id=borrower_id,
        start_at=datetime(2026, 12, 12, 9, 0, 0, tzinfo=UTC).isoformat(),
        due_at=datetime(2026, 12, 12, 20, 0, 0, tzinfo=UTC).isoformat(),
        approved_by=owner_id,
    )

    # Case 4: Verified borrower picks up / conceals / exits checked-out asset = 0 (INFO)
    res_checkout_ok = runtime.threat_scorer.score(
        ThreatContext(
            asset_id="LAP-HV",
            asset_high_value=True,
            asset_state="in_hand",
            person_id=borrower_id,
            person_label="Borrower",
            person_role="employee",
            ts=day_dt.timestamp(),
            local_dt=day_dt,
            at_iso=day_iso,
            concealed=True,
            moving_to_exit=True,
            is_handling_or_loitering=True,
        )
    )
    assert res_checkout_ok.threat_score == 0
    assert res_checkout_ok.severity == "INFO"
    assert res_checkout_ok.is_verified_checkout is True

    # Case 5: Non-borrower employee touching checked-out asset does NOT get score 0
    res_non_borrower = runtime.threat_scorer.score(
        ThreatContext(
            asset_id="LAP-HV",
            asset_high_value=True,
            asset_state="concealed",
            person_id=other_emp_id,
            person_label="Bob Unauth",
            person_role="employee",
            ts=day_dt.timestamp(),
            local_dt=day_dt,
            at_iso=day_iso,
            concealed=True,
            moving_to_exit=True,
            is_handling_or_loitering=True,
        )
    )
    assert res_non_borrower.is_verified_checkout is False
    assert res_non_borrower.threat_score == 90  # 35 + 25 + 20 + 10(high_value)
    assert res_non_borrower.severity == "CRITICAL"

    # Case 6: Missing floor 75 with zero actor signals
    res_missing_75 = runtime.threat_scorer.score(
        ThreatContext(
            asset_id="STD-001",
            asset_high_value=False,
            asset_state="missing",
            person_id=None,
            person_label="Unknown",
            person_role=None,
            ts=day_dt.timestamp(),
            local_dt=day_dt,
            at_iso=day_iso,
            is_missing=True,
            is_handling_or_loitering=False,
        )
    )
    assert res_missing_75.threat_score == 75
    assert res_missing_75.severity == "CRITICAL"
    assert res_missing_75.reasons[0].signal == "ASSET_MISSING_TIMEOUT"


def test_head_yaw_reversals_and_clock_gated_loitering(runtime) -> None:
    tracker = LoiteringAndYawTracker(thresholds=runtime.settings.thresholds)
    p_box = (280.0, 80.0, 380.0, 380.0)  # H=300
    p_trk = Track(1, p_box, 0, "person", 0.9, (0.0, 0.0), 10, 0)
    ident = PersonIdentityState(track_id=1, unknown_num=1, label="Unknown #1")
    asset = AssetRuntimeState(
        asset_id="LAP-HV",
        name="Laptop",
        category="laptop",
        high_value=True,
        home_camera_id="cam-01",
        home_polygon=[[300, 100], [420, 100], [420, 180], [300, 180]],
        home_bbox=(300.0, 100.0, 420.0, 180.0),
        home_crop_embedding=None,
        visual_signature=None,
    )

    # Loiter up to 19 s without crossing 20 s -> loitering_head_scan must stay False
    yaw_shifts = [0.0, -16.0, 16.0, -16.0, 16.0, -16.0, 16.0]
    for idx in range(19):
        runtime.clock.set_pts(float(idx))
        shift = yaw_shifts[idx % len(yaw_shifts)] if idx >= 12 else 0.0
        pose = _pose_with_yaw_and_wrists(p_box, wrist_xy=(330.0, 260.0), yaw_shift_px=shift)
        sigs = tracker.update(
            person_tracks=[p_trk],
            poses_by_track={1: pose},
            identities={1: ident},
            assets={"LAP-HV": asset},
            authorized_lookup={(1, "LAP-HV"): False},
            ts=runtime.clock.now_ts(),
        )
        assert sigs[(1, "LAP-HV")].loitering_head_scan is False

    # Cross > 20 s with >= 3 yaw reversals in last 10 s -> triggers loitering_head_scan
    for idx in (19, 20, 21):
        runtime.clock.set_pts(float(idx))
        shift = 16.0 if idx % 2 == 0 else -16.0
        pose = _pose_with_yaw_and_wrists(p_box, wrist_xy=(330.0, 260.0), yaw_shift_px=shift)
        sigs = tracker.update(
            person_tracks=[p_trk],
            poses_by_track={1: pose},
            identities={1: ident},
            assets={"LAP-HV": asset},
            authorized_lookup={(1, "LAP-HV"): False},
            ts=runtime.clock.now_ts(),
        )
    sig = sigs[(1, "LAP-HV")]
    assert sig.dwell_s > 20.0
    assert sig.yaw_reversals >= 3
    assert sig.loitering_head_scan is True


def test_hoi_all_five_events_and_handover_chain(runtime) -> None:
    hoi = HOIDetector(
        pick_up_dwell_s=0.15,
        put_down_dwell_s=0.25,
        conceal_dwell_s=0.15,
        handover_window_s=2.5,
    )
    exit_poly = [ExitPolygonConfig(name="main_door", points=[[500, 50], [630, 50], [630, 450], [500, 450]])]

    asset = AssetRuntimeState(
        asset_id="LAP-014",
        name="MacBook",
        category="laptop",
        high_value=True,
        home_camera_id="cam-01",
        home_polygon=[[100, 150], [180, 150], [180, 210], [100, 210]],
        home_bbox=(100.0, 150.0, 180.0, 210.0),
        home_crop_embedding=None,
        visual_signature=None,
        state="in_hand",
        track_id=10,
        last_bbox=(220.0, 180.0, 300.0, 240.0),
    )

    p1_box = (180.0, 80.0, 280.0, 380.0)
    p2_box = (270.0, 80.0, 370.0, 380.0)
    p1 = Track(1, p1_box, 0, "person", 0.9, (0.0, 0.0), 5, 0)
    p2 = Track(2, p2_box, 0, "person", 0.9, (0.0, 0.0), 5, 0)
    id1 = PersonIdentityState(track_id=1, unknown_num=1, person_id="p1", label="Alice", confidence=0.9)
    id2 = PersonIdentityState(track_id=2, unknown_num=2, person_id=None, label="Unknown #2", confidence=0.0)

    # 1. PICKED_UP by Alice (dwell >= 0.15s)
    emitted: list[str] = []
    for step in range(3):
        runtime.clock.set_pts(step * 0.1)
        evs = hoi.update(
            camera_id="cam-01",
            assets={"LAP-014": asset},
            person_tracks=[p1],
            object_tracks=[],
            poses_by_track={1: _pose_with_yaw_and_wrists(p1_box, wrist_xy=(260.0, 210.0))},
            identities={1: id1},
            exit_polygons=exit_poly,
            restricted_zones=[],
            ts=runtime.clock.now_ts(),
            occurred_at=runtime.clock.iso_now(),
        )
        emitted.extend(e.event_type for e in evs)
    assert "PICKED_UP" in emitted

    # 2. HANDED_OVER from Alice -> Unknown #2
    runtime.clock.set_pts(0.5)
    evs_ho = hoi.update(
        camera_id="cam-01",
        assets={"LAP-014": asset},
        person_tracks=[p1, p2],
        object_tracks=[],
        poses_by_track={
            1: _pose_with_yaw_and_wrists(p1_box, wrist_xy=(120.0, 100.0)),  # detached
            2: _pose_with_yaw_and_wrists(p2_box, wrist_xy=(260.0, 210.0)),  # coupled
        },
        identities={1: id1, 2: id2},
        exit_polygons=exit_poly,
        restricted_zones=[],
        ts=runtime.clock.now_ts(),
        occurred_at=runtime.clock.iso_now(),
    )
    assert [e.event_type for e in evs_ho] == ["HANDED_OVER"]
    chain = hoi.get_handover_chain("LAP-014")
    assert len(chain) == 1
    assert chain[0].from_label == "Alice"
    assert chain[0].to_label == "Unknown #2"

    # 3. PUT_DOWN by Unknown #2
    emitted_pd: list[str] = []
    for step in range(4):
        runtime.clock.set_pts(1.0 + step * 0.1)
        evs = hoi.update(
            camera_id="cam-01",
            assets={"LAP-014": asset},
            person_tracks=[p2],
            object_tracks=[],
            poses_by_track={2: _pose_with_yaw_and_wrists(p2_box, wrist_xy=(410.0, 360.0))},
            identities={2: id2},
            exit_polygons=exit_poly,
            restricted_zones=[],
            ts=runtime.clock.now_ts(),
            occurred_at=runtime.clock.iso_now(),
        )
        emitted_pd.extend(e.event_type for e in evs)
    assert "PUT_DOWN" in emitted_pd

    # 4. Re-pick & PLACED_IN_BAG (bag covers last_bbox IoA >= 0.55 while asset track disappears)
    for step in range(3):
        runtime.clock.set_pts(2.0 + step * 0.1)
        hoi.update(
            camera_id="cam-01",
            assets={"LAP-014": asset},
            person_tracks=[p2],
            object_tracks=[],
            poses_by_track={2: _pose_with_yaw_and_wrists(p2_box, wrist_xy=(260.0, 210.0))},
            identities={2: id2},
            exit_polygons=exit_poly,
            restricted_zones=[],
            ts=runtime.clock.now_ts(),
            occurred_at=runtime.clock.iso_now(),
        )
    asset.track_id = None
    asset.state = "concealed"
    bag = Track(99, (210.0, 170.0, 310.0, 260.0), 24, "backpack", 0.9, (0.0, 0.0), 3, 0)
    emitted_bag: list[str] = []
    for step in range(3):
        runtime.clock.set_pts(2.4 + step * 0.1)
        evs = hoi.update(
            camera_id="cam-01",
            assets={"LAP-014": asset},
            person_tracks=[p2],
            object_tracks=[bag],
            poses_by_track={},
            identities={2: id2},
            exit_polygons=exit_poly,
            restricted_zones=[],
            ts=runtime.clock.now_ts(),
            occurred_at=runtime.clock.iso_now(),
        )
        emitted_bag.extend(e.event_type for e in evs)
    assert "PLACED_IN_BAG" in emitted_bag

    # 5. CARRIED_OUT_OF_ZONE when carrier enters exit polygon
    p2_exit = Track(2, (520.0, 80.0, 610.0, 380.0), 0, "person", 0.9, (12.0, 0.0), 8, 0)
    runtime.clock.set_pts(3.0)
    evs_exit = hoi.update(
        camera_id="cam-01",
        assets={"LAP-014": asset},
        person_tracks=[p2_exit],
        object_tracks=[bag],
        poses_by_track={},
        identities={2: id2},
        exit_polygons=exit_poly,
        restricted_zones=[],
        ts=runtime.clock.now_ts(),
        occurred_at=runtime.clock.iso_now(),
    )
    assert [e.event_type for e in evs_exit] == ["CARRIED_OUT_OF_ZONE"]
