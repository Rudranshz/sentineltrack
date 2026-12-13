"""Phase 5 tests: retention purge worker, /privacy/status, static dashboard, MJPEG stream, and artifacts."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import yaml
from conftest import make_unit_vector
from fastapi.testclient import TestClient

from sentineltrack.clock import VideoPTSClock
from sentineltrack.config import load_settings
from sentineltrack.correlation.episodes import AssetEpisodeState
from sentineltrack.correlation.threat_scorer import ThreatContext
from sentineltrack.main import create_app
from sentineltrack.tracking.bytetrack import Track


def _encode_png(img_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img_bgr)
    assert ok
    return buf.tobytes()


def test_retention_purge_worker_clock_aware_db_disk_and_audit(tmp_settings) -> None:
    tmp_settings.retention.ephemeral_session_hours = 4
    tmp_settings.retention.routine_events_days = 30
    tmp_settings.retention.evidence_days = 90

    clock = VideoPTSClock(base_dt=datetime(2026, 12, 12, 10, 0, 0, tzinfo=UTC))
    app = create_app(settings=tmp_settings, clock=clock)

    with TestClient(app) as client:
        rt = app.state.runtime

        # Seed ephemeral body Re-ID entry & ephemeral Unknown #N track at t = 0
        person_id = rt.privacy_service.enroll_person(
            name="Target User",
            role="employee",
            consent_given=True,
            face_embedding=make_unit_vector(5),
        )
        rt.body_gallery.add(person_id, make_unit_vector(6), ts=clock.now_ts())
        rt.person_id_manager.process_tracks(
            np.full((240, 320, 3), 128, dtype=np.uint8),
            [
                Track(
                    track_id=42,
                    bbox_xyxy=(20.0, 20.0, 120.0, 220.0),
                    class_id=0,
                    class_name="person",
                    confidence=0.9,
                    velocity_xy=(0.0, 0.0),
                    hits=1,
                    time_since_update=0,
                )
            ],
            frame_idx=0,
            ts=clock.now_ts(),
        )
        assert rt.body_gallery.count() == 1
        assert rt.person_id_manager.ephemeral_unknown_count() == 1

        # Seed asset + routine event at t = 0 + incident with evidence pack (expires +90 d)
        rt.asset_repo.register_asset(
            asset_id="LAP-RET",
            name="Retention Test Laptop",
            category="laptop",
            value=1200.0,
            high_value=True,
            owner_id=person_id,
            home_camera_id="cam-01",
            home_polygon=[[10, 10], [100, 10], [100, 100], [10, 100]],
            last_seen_at=clock.iso_now(),
        )
        old_ev_id = rt.event_repo.append_event(
            asset_id="LAP-RET",
            camera_id="cam-01",
            event_type="LOCATION_UPDATE",
            occurred_at=clock.iso_now(),
            position_bbox=[10.0, 10.0, 100.0, 100.0],
        )

        ep = AssetEpisodeState(
            episode_key="LAP-RET-EP1",
            asset_id="LAP-RET",
            started_at_ts=clock.now_ts(),
        )
        assess = rt.threat_scorer.score(
            ThreatContext(
                asset_id="LAP-RET",
                asset_high_value=True,
                asset_state="missing",
                person_id=None,
                person_label="Unknown #42",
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
            trigger_frame_bgr=np.full((480, 640, 3), 90, dtype=np.uint8),
        )
        assert inc_id is not None
        built = rt.evidence_builder.flush_pending(wait=True)
        assert len(built) == 1
        ev_dir = built[0]
        assert (ev_dir / "clip.mp4").exists()

        # Check /privacy/status before expiry
        st0 = client.get("/privacy/status")
        assert st0.status_code == 200
        body0 = st0.json()
        assert body0["consent_required"] is True
        assert body0["external_lookup_enabled"] is False
        assert body0["counts"]["ephemeral_body_templates"] == 1
        assert body0["counts"]["active_unknown_tracks"] == 1
        assert body0["counts"]["stored_evidence_files"] > 0

        # At 3 hours (< 4h TTL): nothing should be purged
        clock.advance(3 * 3600.0)
        sweep_3h = client.post("/privacy/retention/run").json()
        assert sweep_3h["ephemeral_body_purged"] == 0
        assert sweep_3h["ephemeral_unknown_tracks_purged"] == 0
        assert sweep_3h["routine_events_purged"] == 0
        assert sweep_3h["evidence_files_purged"] == 0

        # At 5 hours (> 4h TTL): ephemeral body Re-ID and Unknown #N tracks purged
        clock.advance(2 * 3600.0)
        sweep_5h = client.post("/privacy/retention/run").json()
        assert sweep_5h["ephemeral_body_purged"] == 1
        assert sweep_5h["ephemeral_unknown_tracks_purged"] == 1
        assert rt.body_gallery.count() == 0
        assert rt.person_id_manager.ephemeral_unknown_count() == 0

        # Advance to +91 days (> 30d event TTL and > 90d evidence TTL); keep a recent event
        clock.set_pts(91 * 86400.0)
        recent_ev_iso = (clock.now_dt() - timedelta(days=1)).isoformat()
        recent_ev_id = rt.event_repo.append_event(
            asset_id="LAP-RET",
            camera_id="cam-01",
            event_type="LOCATION_UPDATE",
            occurred_at=recent_ev_iso,
        )

        sweep_91d = client.post("/privacy/retention/run").json()
        assert sweep_91d["routine_events_purged"] == 1
        assert sweep_91d["evidence_files_purged"] > 0
        assert sweep_91d["evidence_dirs_cleaned"] == 1

        # Verify old event purged while recent event survives
        remaining_events = rt.event_repo.get_asset_history("LAP-RET")
        remaining_ids = {e["id"] for e in remaining_events}
        assert old_ev_id not in remaining_ids
        assert recent_ev_id in remaining_ids

        # Verify evidence files removed from disk and SQLite
        assert not ev_dir.exists()
        st_final = client.get("/privacy/status").json()
        assert st_final["counts"]["stored_evidence_files"] == 0
        assert st_final["counts"]["stored_events"] == 1
        assert st_final["retention_worker"]["total_sweeps"] == 3

        # Verify immutable RETENTION_PURGE audit logs
        purge_logs = rt.audit_repo.list_logs(action="RETENTION_PURGE")
        assert len(purge_logs) == 3
        assert purge_logs[0]["metadata"]["evidence_dirs_cleaned"] == 1


def test_dashboard_static_serving_mjpeg_stream_and_demo_autostart(tmp_settings, tmp_path) -> None:
    tmp_settings.app.demo_autostart = True
    tmp_settings.app.demo_video_path = tmp_path / "demo" / "sample_office_clip.mp4"

    app = create_app(settings=tmp_settings)
    with TestClient(app) as client:
        # Static SPA served cleanly at / and /static/*
        index_res = client.get("/")
        assert index_res.status_code == 200
        assert "text/html" in index_res.headers["content-type"]
        assert "SentinelTrack" in index_res.text
        assert "/static/app.js" in index_res.text

        assert client.get("/static/app.js").status_code == 200
        assert client.get("/static/styles.css").status_code == 200

        # Demo autostart seeded Alice Vance + DEMO-LAPTOP-01 + buffered cam-01 frame
        assets = client.get("/assets").json()
        assert any(a["id"] == "DEMO-LAPTOP-01" for a in assets)
        persons = client.get("/persons").json()
        assert any(p["name"] == "Alice Vance" for p in persons)

        cams = client.get("/cameras").json()
        assert cams[0]["id"] == "cam-01"
        assert cams[0]["buffered_frames"] >= 1

        # Annotated JPEG snapshot works
        snap = client.get("/cameras/cam-01/latest.jpg", params={"annotated": "true"})
        assert snap.status_code == 200
        assert snap.headers["content-type"] == "image/jpeg"
        assert snap.content.startswith(b"\xff\xd8")

        # Live MJPEG /stream yields valid multipart/x-mixed-replace frames
        with client.stream("GET", "/cameras/cam-01/stream", params={"max_frames": 2}) as resp:
            assert resp.status_code == 200
            assert "multipart/x-mixed-replace" in resp.headers["content-type"]
            raw = resp.read()
        assert raw.count(b"--frame\r\nContent-Type: image/jpeg") == 2
        assert b"\xff\xd8" in raw and b"\xff\xd9" in raw


def test_incident_artifact_download_routes_and_traversal_guard(tmp_settings) -> None:
    clock = VideoPTSClock(base_dt=datetime(2026, 12, 12, 18, 0, 0, tzinfo=UTC))
    app = create_app(settings=tmp_settings, clock=clock)

    with TestClient(app) as client:
        rt = app.state.runtime
        rt.asset_repo.register_asset(
            asset_id="LAP-DL",
            name="Download Test Laptop",
            category="laptop",
            value=1000.0,
            high_value=True,
            owner_id=None,
            home_camera_id="cam-01",
            home_polygon=[[20, 20], [120, 20], [120, 120], [20, 120]],
            last_seen_at=clock.iso_now(),
        )
        ep = AssetEpisodeState(
            episode_key="LAP-DL-EP1",
            asset_id="LAP-DL",
            started_at_ts=clock.now_ts(),
        )
        assess = rt.threat_scorer.score(
            ThreatContext(
                asset_id="LAP-DL",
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
            trigger_frame_bgr=np.full((480, 640, 3), 140, dtype=np.uint8),
        )
        assert inc_id is not None
        rt.evidence_builder.flush_pending(wait=True)

        detail = client.get(f"/incidents/{inc_id}").json()
        assert detail["clip_url"] == f"/incidents/{inc_id}/clip"
        assert len(detail["artifacts"]) >= 3

        # Direct clip.mp4 download endpoint
        clip_res = client.get(detail["clip_url"])
        assert clip_res.status_code == 200
        assert clip_res.headers["content-type"] == "video/mp4"
        assert len(clip_res.content) > 500

        # Artifact download for incident.json and keyframes
        json_art = next(a for a in detail["artifacts"] if a["file_type"] == "incident_json")
        art_res = client.get(json_art["url"])
        assert art_res.status_code == 200
        assert json.loads(art_res.content)["id"] == inc_id

        # Path traversal attempt must never leak parent DB or files
        bad_res = client.get(f"/incidents/{inc_id}/artifacts/../../sentineltrack.db")
        assert bad_res.status_code in {403, 404}


def test_docker_files_and_compose_env_overrides(monkeypatch, tmp_path) -> None:
    dockerfile_text = Path("Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.11-slim" in dockerfile_text
    assert "libgl1" in dockerfile_text
    assert "libglib2.0-0" in dockerfile_text
    assert '".[vision]"' in dockerfile_text
    assert "EXPOSE 8001" in dockerfile_text

    compose = yaml.safe_load(Path("docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    assert set(services.keys()) == {"app", "mailhog"}
    assert "mailhog/mailhog" in services["mailhog"]["image"]
    assert "8025:8025" in services["mailhog"]["ports"]
    assert "1025:1025" in services["mailhog"]["ports"]
    app_svc = services["app"]
    assert "${APP_PORT:-8001}:8001" in app_svc["ports"]
    assert app_svc["environment"]["MAILHOG_ENABLED"] == "true"
    assert app_svc["environment"]["SMTP_HOST"] == "mailhog"
    assert app_svc["environment"]["SMTP_PORT"] == "1025"
    assert "./models:/app/models" in app_svc["volumes"]
    assert "./data:/app/data" in app_svc["volumes"]

    monkeypatch.setenv("MAILHOG_ENABLED", "true")
    monkeypatch.setenv("SMTP_HOST", "mailhog")
    monkeypatch.setenv("SMTP_PORT", "1025")
    monkeypatch.setenv("DEMO_AUTOSTART", "true")
    cfg = load_settings(config_dir=Path("configs"), data_dir_override=tmp_path / "data")
    assert cfg.app.mailhog_enabled is True
    assert cfg.app.smtp_host == "mailhog"
    assert cfg.app.smtp_port == 1025
    assert cfg.app.demo_autostart is True
