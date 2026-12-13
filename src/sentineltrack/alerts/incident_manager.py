"""Episode-level incident deduplication, Clock-driven cooldowns, and t0 alert dispatch."""

from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from sentineltrack.alerts.mock_smtp import AlertEmail, MockSmtpDispatcher
from sentineltrack.alerts.webhook import WebhookDispatcher, WebhookEvent
from sentineltrack.clock import Clock
from sentineltrack.config import SentinelSettings
from sentineltrack.correlation.episodes import AssetEpisodeState
from sentineltrack.correlation.threat_scorer import ThreatAssessment
from sentineltrack.evidence.builder import EvidencePackBuilder
from sentineltrack.ingest.ring_buffer import FrameRingBuffer
from sentineltrack.storage.repositories import (
    AssetRepository,
    AuditRepository,
    IncidentRepository,
    PersonRepository,
)
from sentineltrack.tracking.pipeline import FrameTelemetry

SEVERITY_RANK: dict[str, int] = {
    "INFO": 0,
    "WARNING": 1,
    "CRITICAL": 2,
}


@dataclass
class _EpisodeIncidentTracker:
    incident_id: str
    severity: str
    threat_score: int
    last_notified_ts: float


@dataclass(frozen=True)
class AlertFeedEntry:
    """In-memory alert feed item exposed to dashboard & tests."""

    incident_id: str | None
    asset_id: str
    camera_id: str
    severity: str
    threat_score: int
    sound_alarm: bool
    reasons: list[dict[str, Any]]
    occurred_at: str
    email_target: str | None = None
    alert_latency_ms: float | None = None


class IncidentManager:
    """Deduplicates episodes by (asset_id, episode_key), enforces cooldowns, and alerts at t0."""

    def __init__(
        self,
        *,
        settings: SentinelSettings,
        clock: Clock,
        incident_repo: IncidentRepository,
        asset_repo: AssetRepository,
        person_repo: PersonRepository,
        audit_repo: AuditRepository,
        smtp_dispatcher: MockSmtpDispatcher,
        webhook_dispatcher: WebhookDispatcher,
        evidence_builder: EvidencePackBuilder,
        ring_buffers: dict[str, FrameRingBuffer],
    ) -> None:
        self.settings = settings
        self.clock = clock
        self.incident_repo = incident_repo
        self.asset_repo = asset_repo
        self.person_repo = person_repo
        self.audit_repo = audit_repo
        self.smtp_dispatcher = smtp_dispatcher
        self.webhook_dispatcher = webhook_dispatcher
        self.evidence_builder = evidence_builder
        self.ring_buffers = ring_buffers

        self._lock = threading.RLock()
        self._episodes: dict[tuple[str, str], _EpisodeIncidentTracker] = {}
        self._last_asset_alert_ts: dict[str, float] = {}
        self._recent_alerts: deque[AlertFeedEntry] = deque(maxlen=200)

    def recent_alerts(self, limit: int = 50) -> list[AlertFeedEntry]:
        with self._lock:
            items = list(self._recent_alerts)
        return items[-limit:][::-1]

    def _build_email_identity_summary(
        self,
        *,
        person_id: str | None,
        person_label: str,
        incident_id: str,
    ) -> dict[str, Any]:
        if person_id is None:
            return {
                "display_name": f"{person_label} — Unregistered (No External Lookup)",
                "role": "Unregistered",
                "department": "N/A",
                "authorized_assets": [],
                "past_incidents_count": 0,
            }
        person = self.person_repo.get_person(person_id)
        if person is None:
            return {
                "display_name": f"{person_label} — Unregistered (No External Lookup)",
                "role": "N/A",
                "department": "N/A",
                "authorized_assets": [],
                "past_incidents_count": 0,
            }
        auth_assets = self.incident_repo.get_authorized_assets_for_person(person_id)
        past = self.incident_repo.past_incidents_for_person(
            person_id, exclude_incident_id=incident_id
        )
        return {
            "display_name": person["name"],
            "role": person["role"],
            "department": person["department"],
            "authorized_assets": auth_assets,
            "past_incidents_count": len(past),
        }

    def _write_t0_snapshot(
        self,
        *,
        incident_id: str,
        camera_id: str,
        trigger_frame_bgr: np.ndarray | None,
    ) -> Path | None:
        img = trigger_frame_bgr
        if img is None:
            buf = self.ring_buffers.get(camera_id)
            latest = buf.latest() if buf is not None else None
            if latest is not None:
                img = FrameRingBuffer.decode(latest)
        if img is None:
            return None
        snap_dir = Path(self.settings.app.evidence_dir) / incident_id
        snap_dir.mkdir(parents=True, exist_ok=True)
        snap_path = snap_dir / "t0_snapshot.jpg"
        cv2.imwrite(str(snap_path), img)
        return snap_path

    def _dispatch_t0_alerts(
        self,
        *,
        incident_id: str,
        assessment: ThreatAssessment,
        episode: AssetEpisodeState,
        camera_id: str,
        ts: float,
        trigger_frame_bgr: np.ndarray | None,
    ) -> tuple[str | None, float]:
        t_start = time.perf_counter()
        reasons_dicts = [r.to_dict() for r in assessment.reasons]
        now_iso = assessment.assessed_at_iso

        # Async webhook for both WARNING and CRITICAL
        self.webhook_dispatcher.enqueue(
            WebhookEvent(
                incident_id=incident_id,
                asset_id=assessment.asset_id,
                severity=assessment.severity,
                threat_score=assessment.threat_score,
                reasons=reasons_dicts,
                occurred_at=now_iso,
                camera_id=camera_id,
                person_label=assessment.person_label,
            )
        )

        email_target: str | None = None
        if assessment.severity == "CRITICAL":
            asset = self.asset_repo.get_asset(assessment.asset_id)
            asset_name = asset["name"] if asset else assessment.asset_id
            id_summary = self._build_email_identity_summary(
                person_id=assessment.person_id,
                person_label=assessment.person_label,
                incident_id=incident_id,
            )
            reasons_txt = "\n".join(f"  - {r['label']}" for r in reasons_dicts)
            chain_txt = (
                " -> ".join(f"{h.from_label} -> {h.to_label}" for h in episode.handover_chain)
                or "None"
            )
            clip_ref = f"/incidents/{incident_id} (clip: data/evidence/{incident_id}/clip.mp4)"
            report_ref = f"/incidents/{incident_id}/report?format=pdf"

            body_text = (
                f"SentinelTrack CRITICAL Alert: {incident_id}\n"
                f"Asset: {assessment.asset_id} ({asset_name}) | Camera: {camera_id}\n"
                f"Threat Score: {assessment.threat_score}/100 ({assessment.severity})\n"
                f"Timestamp: {now_iso}\n\n"
                f"Top Threat Reasons:\n{reasons_txt}\n\n"
                f"Handover Chain: {chain_txt}\n\n"
                f"Identity Card (Organisation Registry Only):\n"
                f"  Name: {id_summary['display_name']}\n"
                f"  Role / Dept: {id_summary['role']} / {id_summary['department']}\n"
                f"  Authorised Assets: {', '.join(id_summary['authorized_assets']) or 'None'}\n"
                f"  Past Incidents: {id_summary['past_incidents_count']}\n\n"
                f"Incident & Clip Link: {clip_ref}\n"
                f"Report PDF Link: {report_ref}\n"
            )
            reasons_html = "".join(f"<li>{r['label']}</li>" for r in reasons_dicts)
            body_html = (
                f"<h2>SentinelTrack CRITICAL Alert &mdash; {incident_id}</h2>"
                f"<p><strong>Asset:</strong> {assessment.asset_id} ({asset_name}) | "
                f"<strong>Camera:</strong> {camera_id} | <strong>Score:</strong> {assessment.threat_score}/100</p>"
                f"<ul>{reasons_html}</ul>"
                f"<p><strong>Identity Card:</strong> {id_summary['display_name']} "
                f"({id_summary['role']} / {id_summary['department']})</p>"
                f"<p><a href='{report_ref}'>Download PDF Report</a> | {clip_ref}</p>"
            )

            attachments: list[Path] = []
            t0_snap = self._write_t0_snapshot(
                incident_id=incident_id,
                camera_id=camera_id,
                trigger_frame_bgr=trigger_frame_bgr,
            )
            if t0_snap is not None:
                attachments.append(t0_snap)

            email_target = self.smtp_dispatcher.send(
                AlertEmail(
                    subject=f"[CRITICAL] Asset {assessment.asset_id} ({asset_name}) — Score {assessment.threat_score}/100",
                    body_text=body_text,
                    body_html=body_html,
                    incident_id=incident_id,
                    severity="CRITICAL",
                    attachments=attachments,
                ),
                sent_at_iso=now_iso,
            )

        latency_ms = (time.perf_counter() - t_start) * 1000.0
        self._recent_alerts.append(
            AlertFeedEntry(
                incident_id=incident_id,
                asset_id=assessment.asset_id,
                camera_id=camera_id,
                severity=assessment.severity,
                threat_score=assessment.threat_score,
                sound_alarm=(assessment.severity == "CRITICAL"),
                reasons=reasons_dicts,
                occurred_at=now_iso,
                email_target=email_target,
                alert_latency_ms=latency_ms,
            )
        )
        return email_target, latency_ms

    def handle_assessment(
        self,
        *,
        assessment: ThreatAssessment,
        episode: AssetEpisodeState,
        camera_id: str,
        ts: float,
        trigger_frame_bgr: np.ndarray | None = None,
        telemetry: FrameTelemetry | None = None,
    ) -> str | None:
        """Evaluate assessment for episode deduplication, cooldown, alerting, and evidence."""
        sev = assessment.severity
        if sev == "INFO":
            with self._lock:
                self._recent_alerts.append(
                    AlertFeedEntry(
                        incident_id=None,
                        asset_id=assessment.asset_id,
                        camera_id=camera_id,
                        severity="INFO",
                        threat_score=assessment.threat_score,
                        sound_alarm=False,
                        reasons=[r.to_dict() for r in assessment.reasons],
                        occurred_at=assessment.assessed_at_iso,
                    )
                )
            return None

        ep_key = (assessment.asset_id, episode.episode_key)
        reasons_dicts = [r.to_dict() for r in assessment.reasons]
        chain_dicts = [hl.to_dict() for hl in episode.handover_chain]
        fps = float(self.settings.pipeline.target_fps_cpu)

        with self._lock:
            existing = self._episodes.get(ep_key)

            if existing is None:
                last_ts = self._last_asset_alert_ts.get(assessment.asset_id)
                cooldown_s = float(self.settings.thresholds.incident_cooldown_s)
                if (
                    last_ts is not None
                    and (ts - last_ts) < cooldown_s
                    and sev != "CRITICAL"
                ):
                    return None

                incident_id = f"INC-{uuid.uuid4().hex[:10].upper()}"
                self.incident_repo.create_incident(
                    incident_id=incident_id,
                    episode_key=episode.episode_key,
                    asset_id=assessment.asset_id,
                    camera_id=camera_id,
                    primary_person_id=assessment.person_id,
                    primary_person_label=assessment.person_label,
                    severity=sev,
                    threat_score=assessment.threat_score,
                    top_reasons=reasons_dicts,
                    handover_chain=chain_dicts,
                    alert_latency_ms=None,
                    created_at=assessment.assessed_at_iso,
                )
                email_target, latency_ms = self._dispatch_t0_alerts(
                    incident_id=incident_id,
                    assessment=assessment,
                    episode=episode,
                    camera_id=camera_id,
                    ts=ts,
                    trigger_frame_bgr=trigger_frame_bgr,
                )
                self.incident_repo.update_incident_escalation(
                    incident_id=incident_id,
                    severity=sev,
                    threat_score=assessment.threat_score,
                    top_reasons=reasons_dicts,
                    handover_chain=chain_dicts,
                    primary_person_id=assessment.person_id,
                    primary_person_label=assessment.person_label,
                    alert_latency_ms=latency_ms,
                    updated_at=assessment.assessed_at_iso,
                )
                self.audit_repo.log(
                    action="INCIDENT_CREATED",
                    actor="incident_manager",
                    target_type="incident",
                    target_id=incident_id,
                    created_at=assessment.assessed_at_iso,
                    metadata={
                        "asset_id": assessment.asset_id,
                        "episode_key": episode.episode_key,
                        "severity": sev,
                        "threat_score": assessment.threat_score,
                        "email_target": email_target,
                        "alert_latency_ms": round(latency_ms, 3),
                    },
                )
                self._episodes[ep_key] = _EpisodeIncidentTracker(
                    incident_id=incident_id,
                    severity=sev,
                    threat_score=assessment.threat_score,
                    last_notified_ts=ts,
                )
                self._last_asset_alert_ts[assessment.asset_id] = ts

                self.evidence_builder.trigger_incident(
                    incident_id=incident_id,
                    asset_id=assessment.asset_id,
                    camera_id=camera_id,
                    t0=ts,
                    fps=fps,
                    trigger_frame_bgr=trigger_frame_bgr,
                    telemetry=telemetry,
                )
                return incident_id

            # Existing incident for same (asset_id, episode_key)
            old_rank = SEVERITY_RANK.get(existing.severity, 0)
            new_rank = SEVERITY_RANK.get(sev, 0)
            if new_rank > old_rank:
                # Escalation-only re-notification (updates existing row, zero duplicates)
                email_target, latency_ms = self._dispatch_t0_alerts(
                    incident_id=existing.incident_id,
                    assessment=assessment,
                    episode=episode,
                    camera_id=camera_id,
                    ts=ts,
                    trigger_frame_bgr=trigger_frame_bgr,
                )
                self.incident_repo.update_incident_escalation(
                    incident_id=existing.incident_id,
                    severity=sev,
                    threat_score=assessment.threat_score,
                    top_reasons=reasons_dicts,
                    handover_chain=chain_dicts,
                    primary_person_id=assessment.person_id,
                    primary_person_label=assessment.person_label,
                    alert_latency_ms=latency_ms,
                    updated_at=assessment.assessed_at_iso,
                )
                self.audit_repo.log(
                    action="INCIDENT_ESCALATED",
                    actor="incident_manager",
                    target_type="incident",
                    target_id=existing.incident_id,
                    created_at=assessment.assessed_at_iso,
                    metadata={
                        "from_severity": existing.severity,
                        "to_severity": sev,
                        "threat_score": assessment.threat_score,
                        "email_target": email_target,
                        "alert_latency_ms": round(latency_ms, 3),
                    },
                )
                existing.severity = sev
                existing.threat_score = assessment.threat_score
                existing.last_notified_ts = ts
                self._last_asset_alert_ts[assessment.asset_id] = ts
                self.evidence_builder.trigger_incident(
                    incident_id=existing.incident_id,
                    asset_id=assessment.asset_id,
                    camera_id=camera_id,
                    t0=ts,
                    fps=fps,
                    trigger_frame_bgr=trigger_frame_bgr,
                    telemetry=telemetry,
                )
            elif assessment.threat_score > existing.threat_score:
                self.incident_repo.update_incident_escalation(
                    incident_id=existing.incident_id,
                    severity=existing.severity,
                    threat_score=assessment.threat_score,
                    top_reasons=reasons_dicts,
                    handover_chain=chain_dicts,
                    primary_person_id=assessment.person_id,
                    primary_person_label=assessment.person_label,
                    alert_latency_ms=None,
                    updated_at=assessment.assessed_at_iso,
                )
                existing.threat_score = assessment.threat_score

            return existing.incident_id
