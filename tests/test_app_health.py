"""Tests for FastAPI /health endpoint and local mock SMTP spooler."""

from __future__ import annotations

import json
from pathlib import Path

from conftest import make_unit_vector
from fastapi.testclient import TestClient

from sentineltrack.alerts.mock_smtp import AlertEmail
from sentineltrack.main import create_app


def test_health_endpoint_reports_wal_and_flags(tmp_settings, pts_clock) -> None:
    app = create_app(settings=tmp_settings, clock=pts_clock)
    with TestClient(app) as client:
        rt = app.state.runtime
        rt.privacy_service.enroll_person(
            name="Test User",
            consent_given=True,
            face_embedding=make_unit_vector(3),
        )
        resp = client.get("/health")

    assert resp.status_code == 200
    payload = resp.json()
    assert payload["status"] == "ok"
    assert payload["clock_mode"] == "video_pts"
    assert payload["db"]["journal_mode"].lower() == "wal"
    assert payload["db"]["busy_timeout_ms"] == 5000
    assert payload["mailhog_enabled"] is False
    assert payload["sync_embeddings"] is True
    assert payload["embedding_dim"] == 512
    assert payload["indexed_face_vectors"] == 1


def test_local_mock_smtp_spool_writes_eml_and_json(runtime) -> None:
    eml_target = runtime.smtp_dispatcher.send(
        AlertEmail(
            subject="[CRITICAL] Asset LAP-014 Missing",
            body_text="Concealed in bag (+35), moving to exit (+25)",
            incident_id="INC-999",
            severity="CRITICAL",
        ),
        sent_at_iso=runtime.clock.iso_now(),
    )
    eml_path = Path(eml_target)
    json_path = eml_path.with_suffix(".json")
    assert eml_path.exists()
    assert json_path.exists()
    assert "Asset LAP-014 Missing" in eml_path.read_text(encoding="utf-8")
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    assert meta["incident_id"] == "INC-999"
    assert meta["severity"] == "CRITICAL"
