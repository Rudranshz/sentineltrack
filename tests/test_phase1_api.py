"""Integration tests for Phase 1 Asset Registry, Person Enrollment/Erasure, and Checkouts."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from sentineltrack.main import create_app


def _encode_png(img_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img_bgr)
    assert ok
    return buf.tobytes()


def _make_portrait(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((160, 160, 3), 210, dtype=np.uint8)
    skin = (150 + (seed % 30), 175, 220)
    cv2.circle(img, (80, 80), 45, skin, thickness=-1)
    cv2.circle(img, (63, 68), 6, (30, 30, 30), thickness=-1)
    cv2.circle(img, (97, 68), 6, (30, 30, 30), thickness=-1)
    cv2.ellipse(img, (80, 98), (16, 8), 0, 0, 180, (70, 50, 140), thickness=3)
    noise = rng.integers(0, 8, size=img.shape, dtype=np.uint8)
    return cv2.add(img, noise)


def _make_asset_img(color: tuple[int, int, int], sticker_x: int) -> np.ndarray:
    img = np.full((240, 320, 3), 200, dtype=np.uint8)
    cv2.rectangle(img, (40, 40), (280, 200), color, thickness=-1)
    cv2.rectangle(img, (sticker_x, 70), (sticker_x + 40, 110), (0, 230, 255), thickness=-1)
    return img


def test_phase1_person_enroll_consent_and_atomic_delete(tmp_settings, pts_clock) -> None:
    app = create_app(settings=tmp_settings, clock=pts_clock)
    with TestClient(app) as client:
        rt = app.state.runtime
        portrait = _encode_png(_make_portrait(101))
        blank_img = _encode_png(np.full((120, 120, 3), 128, dtype=np.uint8))

        # 1. Unconsented enrollment rejected with 400
        resp_no_consent = client.post(
            "/persons/enroll",
            data={"name": "No Consent", "consent_given": "false"},
            files=[("photos", ("face.png", portrait, "image/png"))],
        )
        assert resp_no_consent.status_code == 400

        # 2. Blank image without detectable face structure rejected with 422
        resp_blank = client.post(
            "/persons/enroll",
            data={"name": "Blank Face", "consent_given": "true"},
            files=[("photos", ("blank.png", blank_img, "image/png"))],
        )
        assert resp_blank.status_code == 422

        # 3. Valid enrollment with 2 photos succeeds and hydrates live face_index
        portrait_2 = _encode_png(_make_portrait(102))
        resp_ok = client.post(
            "/persons/enroll",
            data={
                "name": "Jane Engineer",
                "role": "engineer",
                "department": "Robotics",
                "consent_given": "true",
                "org_employee_id": "EMP-101",
            },
            files=[
                ("photos", ("face1.png", portrait, "image/png")),
                ("photos", ("face2.png", portrait_2, "image/png")),
            ],
        )
        assert resp_ok.status_code == 201
        enrolled = resp_ok.json()
        pid = enrolled["person_id"]
        assert enrolled["embedding_count"] == 2
        assert enrolled["embedding_dim"] == 512
        assert enrolled["has_vault_photo"] is True
        assert rt.face_index.count() == 2

        # GET /persons returns metadata only (no vectors or vault path)
        persons_list = client.get("/persons").json()
        assert len(persons_list) == 1
        assert persons_list[0]["id"] == pid
        assert "encrypted_ref_photo_path" not in persons_list[0]

        # Seed ephemeral body gallery + track cache hook to verify atomic erasure
        rt.body_gallery.add(pid, np.ones(512, dtype=np.float32), ts=rt.clock.now_ts())
        track_cache = {1: pid, 2: "another-id"}
        rt.erasure_coordinator.register_hook(
            "test_tracks", lambda target: 1 if track_cache.pop(1, None) == target else 0
        )

        # 4. DELETE /persons/{id} erases SQLite, vault, and all RAM caches atomically
        del_resp = client.delete(f"/persons/{pid}")
        assert del_resp.status_code == 200
        del_data = del_resp.json()
        assert del_data["vault_photo_shredded"] is True
        assert del_data["memory_evictions"]["face_index"] == 2
        assert del_data["memory_evictions"]["session_body_gallery"] == 1
        assert del_data["memory_evictions"]["test_tracks"] == 1
        assert rt.face_index.count() == 0
        assert rt.body_gallery.count() == 0
        assert 1 not in track_cache
        assert client.get("/persons").json() == []


def test_phase1_asset_registration_checkout_and_camera_latest(tmp_settings, pts_clock) -> None:
    app = create_app(settings=tmp_settings, clock=pts_clock)
    with TestClient(app) as client:
        rt = app.state.runtime
        portrait = _encode_png(_make_portrait(201))
        owner_id = client.post(
            "/persons/enroll",
            data={"name": "Owner", "consent_given": "true"},
            files=[("photos", ("owner.png", portrait, "image/png"))],
        ).json()["person_id"]
        borrower_id = client.post(
            "/persons/enroll",
            data={"name": "Borrower", "consent_given": "true"},
            files=[("photos", ("borrower.png", _encode_png(_make_portrait(202)), "image/png"))],
        ).json()["person_id"]

        lap_a_img = _make_asset_img((45, 45, 50), sticker_x=70)
        baseline_scene = np.full((480, 640, 3), 180, dtype=np.uint8)
        baseline_scene[100:260, 100:300] = cv2.resize(lap_a_img, (200, 160))

        # Register LAP-014 with bbox shorthand [100,100,300,260] and baseline_frame
        resp_a = client.post(
            "/assets",
            data={
                "id": "LAP-014",
                "name": "Dev Laptop 14",
                "category": "laptop",
                "value": "2400",
                "high_value": "true",
                "owner_id": owner_id,
                "home_camera_id": "cam-01",
                "home_polygon_json": json.dumps([100, 100, 300, 260]),
            },
            files=[
                ("photos", ("lap14.png", _encode_png(lap_a_img), "image/png")),
                ("baseline_frame", ("scene.png", _encode_png(baseline_scene), "image/png")),
            ],
        )
        assert resp_a.status_code == 201
        data_a = resp_a.json()
        assert data_a["baseline_snapshot_saved"] is True
        assert len(data_a["home_polygon"]) == 4
        assert (Path(tmp_settings.app.baselines_dir) / "LAP-014.png").exists()
        assert rt.asset_index.count() == 1

        # Create and return checkout
        due_at = rt.clock.now_dt().replace(hour=23).isoformat()
        co_resp = client.post(
            "/checkouts",
            json={
                "asset_id": "LAP-014",
                "borrower_id": borrower_id,
                "due_at": due_at,
                "approved_by": owner_id,
            },
        )
        assert co_resp.status_code == 201
        checkout_id = co_resp.json()["id"]

        assert (
            rt.asset_repo.is_authorized(borrower_id, "LAP-014", at_iso=rt.clock.iso_now())
            .is_verified_checkout_borrower
            is True
        )

        ret_resp = client.post(f"/checkouts/{checkout_id}/return")
        assert ret_resp.status_code == 200
        assert ret_resp.json()["returned_at"] is not None

        # Verify latest camera frame endpoint reads from ring buffer
        buf = rt.get_or_create_ring_buffer("cam-01")
        buf.push(baseline_scene, frame_idx=0, ts=rt.clock.now_ts())
        jpg_resp = client.get("/cameras/cam-01/latest.jpg")
        assert jpg_resp.status_code == 200
        assert jpg_resp.headers["content-type"] == "image/jpeg"

        # Audit logs include asset registration + checkouts + enrollments
        audit_rows = client.get("/audit-logs?limit=50").json()
        actions = {row["action"] for row in audit_rows}
        assert {"PERSON_ENROLLED", "ASSET_REGISTERED", "CHECKOUT_CREATED", "CHECKOUT_RETURNED"} <= actions
