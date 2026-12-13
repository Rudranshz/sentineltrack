"""Async tamper-evident Evidence Pack Builder for Warning & Critical incidents."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from sentineltrack.clock import Clock
from sentineltrack.config import SentinelSettings
from sentineltrack.evidence.report import render_incident_html, render_incident_pdf
from sentineltrack.ingest.ring_buffer import FrameRingBuffer, RingBufferFrame
from sentineltrack.privacy.service import PrivacyService
from sentineltrack.storage.repositories import (
    AuditRepository,
    IncidentRepository,
    PersonRepository,
)
from sentineltrack.tracking.pipeline import FrameTelemetry

logger = logging.getLogger(__name__)


@dataclass
class FrameAnnotationSnapshot:
    """Lightweight detection/tracking snapshot stored alongside post-event frames."""

    frame_idx: int
    pts_ts: float
    person_boxes: list[tuple[int, tuple[float, float, float, float], str | None, str, float]]
    asset_bbox: tuple[float, float, float, float] | None
    asset_state: str
    threat_score: int
    severity: str


@dataclass
class _PendingEvidenceJob:
    incident_id: str
    asset_id: str
    camera_id: str
    t0: float
    deadline_ts: float
    fps: float
    pre_frames: list[RingBufferFrame]
    post_frames: list[RingBufferFrame] = field(default_factory=list)
    annotations: dict[int, FrameAnnotationSnapshot] = field(default_factory=dict)
    hoi_timestamps: dict[str, float] = field(default_factory=dict)
    trigger_frame_bgr: np.ndarray | None = None


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class EvidencePackBuilder:
    """Captures [t0 - 10s, t0 + 10s] frames, renders mp4/keyframes/crops/PDF, and SHA-256 hashes."""

    def __init__(
        self,
        *,
        settings: SentinelSettings,
        clock: Clock,
        incident_repo: IncidentRepository,
        person_repo: PersonRepository,
        audit_repo: AuditRepository,
        privacy_service: PrivacyService,
        ring_buffers: dict[str, FrameRingBuffer],
        sync_build: bool = False,
    ) -> None:
        self.settings = settings
        self.clock = clock
        self.incident_repo = incident_repo
        self.person_repo = person_repo
        self.audit_repo = audit_repo
        self.privacy_service = privacy_service
        self.ring_buffers = ring_buffers
        self.sync_build = sync_build

        self._lock = threading.RLock()
        self._pending: dict[str, _PendingEvidenceJob] = {}
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="evidence-builder")
        self._futures: list[Future[Path]] = []

    def trigger_incident(
        self,
        *,
        incident_id: str,
        asset_id: str,
        camera_id: str,
        t0: float,
        fps: float = 12.0,
        trigger_frame_bgr: np.ndarray | None = None,
        telemetry: FrameTelemetry | None = None,
    ) -> None:
        """Snapshot [t0 - pre_s, t0] from FrameRingBuffer immediately at t0."""
        pre_s = float(self.settings.pipeline.evidence_pre_seconds)
        post_s = float(self.settings.pipeline.evidence_post_seconds)
        buf = self.ring_buffers.get(camera_id)
        pre_frames = buf.slice_window(t0 - pre_s, t0) if buf is not None else []

        with self._lock:
            if incident_id in self._pending:
                return
            job = _PendingEvidenceJob(
                incident_id=incident_id,
                asset_id=asset_id,
                camera_id=camera_id,
                t0=t0,
                deadline_ts=t0 + post_s,
                fps=max(1.0, float(fps)),
                pre_frames=pre_frames,
                trigger_frame_bgr=(
                    trigger_frame_bgr.copy() if trigger_frame_bgr is not None else None
                ),
            )
            if telemetry is not None:
                self._record_telemetry_locked(job, telemetry, ts=t0)
            self._pending[incident_id] = job

    def _record_telemetry_locked(
        self,
        job: _PendingEvidenceJob,
        tel: FrameTelemetry,
        *,
        ts: float,
    ) -> None:
        p_boxes: list[tuple[int, tuple[float, float, float, float], str | None, str, float]] = []
        for trk in tel.person_tracks:
            idn = tel.identities.get(trk.track_id)
            p_boxes.append(
                (
                    trk.track_id,
                    trk.bbox_xyxy,
                    idn.person_id if idn else None,
                    idn.label if idn else f"Track #{trk.track_id}",
                    idn.confidence if idn else 0.0,
                )
            )
        assess = tel.assessments.get(job.asset_id)
        a_bbox: tuple[float, float, float, float] | None = None
        a_state = assess.asset_id if assess else "unknown"
        for t in tel.object_tracks:
            if t.class_name != "person":
                a_bbox = t.bbox_xyxy
                break
        if assess is not None:
            a_state = assess.severity
        job.annotations[tel.frame_idx] = FrameAnnotationSnapshot(
            frame_idx=tel.frame_idx,
            pts_ts=ts,
            person_boxes=p_boxes,
            asset_bbox=a_bbox,
            asset_state=a_state,
            threat_score=assess.threat_score if assess else 0,
            severity=assess.severity if assess else "WARNING",
        )
        for ev in tel.hoi_events:
            if ev.asset_id == job.asset_id:
                job.hoi_timestamps.setdefault(ev.event_type, ev.ts)

    def on_frame_step(
        self,
        *,
        camera_id: str,
        entry: RingBufferFrame | None,
        telemetry: FrameTelemetry | None,
        ts: float,
    ) -> None:
        """Collect post-event frames up to t0 + post_s and finalize ready jobs asynchronously."""
        ready_jobs: list[_PendingEvidenceJob] = []
        with self._lock:
            for inc_id in list(self._pending.keys()):
                job = self._pending[inc_id]
                if job.camera_id != camera_id:
                    continue
                if (
                    entry is not None
                    and entry.pts_ts <= job.deadline_ts
                    and not any(f.frame_idx == entry.frame_idx for f in job.pre_frames)
                    and not any(f.frame_idx == entry.frame_idx for f in job.post_frames)
                ):
                    job.post_frames.append(entry)
                if telemetry is not None:
                    self._record_telemetry_locked(job, telemetry, ts=ts)
                if ts >= job.deadline_ts:
                    ready_jobs.append(self._pending.pop(inc_id))

        for job in ready_jobs:
            self._dispatch_build(job)

    def _dispatch_build(self, job: _PendingEvidenceJob) -> None:
        if self.sync_build:
            self._build_pack(job)
        else:
            fut = self._executor.submit(self._build_pack, job)
            with self._lock:
                self._futures.append(fut)

    def flush_pending(self, *, wait: bool = True) -> list[Path]:
        """Finalize all pending post-event jobs (called on stream EOF, shutdown, or tests)."""
        with self._lock:
            pending_jobs = list(self._pending.values())
            self._pending.clear()

        built_paths: list[Path] = []
        for job in pending_jobs:
            if self.sync_build:
                built_paths.append(self._build_pack(job))
            else:
                fut = self._executor.submit(self._build_pack, job)
                with self._lock:
                    self._futures.append(fut)

        if wait:
            with self._lock:
                futs = list(self._futures)
                self._futures.clear()
            for fut in futs:
                built_paths.append(fut.result())
        return built_paths

    def shutdown(self) -> None:
        """Flush remaining evidence jobs and shut down the background thread pool."""
        self.flush_pending(wait=True)
        self._executor.shutdown(wait=True)

    def _build_identity_card(
        self,
        *,
        incident: dict[str, Any],
        crops_dir: Path,
    ) -> tuple[dict[str, Any], Path | None]:
        """Pull identity details strictly from internal registry with audited vault access."""
        pid: str | None = incident.get("primary_person_id")
        raw_label = incident.get("primary_person_label") or "Unknown #1"

        if pid is None:
            return {
                "person_id": None,
                "display_name": f"{raw_label} — Unregistered (No External Lookup)",
                "role": "Unregistered",
                "department": "N/A",
                "authorized_assets": [],
                "past_incidents": [],
                "source": "internal_registry_only",
            }, None

        person = self.person_repo.get_person(pid)
        if person is None:
            return {
                "person_id": None,
                "display_name": f"{raw_label} — Erased / Unregistered (No External Lookup)",
                "role": "N/A",
                "department": "N/A",
                "authorized_assets": [],
                "past_incidents": [],
                "source": "internal_registry_only",
            }, None

        enrol_path: Path | None = None
        photo_bytes = self.privacy_service.read_vault_photo_for_incident(
            person_id=pid,
            incident_id=incident["id"],
            actor="evidence_builder",
        )
        if photo_bytes:
            enrol_path = crops_dir / "enrolment_card.jpg"
            arr = np.frombuffer(photo_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None:
                cv2.imwrite(str(enrol_path), img)
            else:
                enrol_path.write_bytes(photo_bytes)

        auth_assets = self.incident_repo.get_authorized_assets_for_person(pid)
        past_inc = self.incident_repo.past_incidents_for_person(
            pid, exclude_incident_id=incident["id"]
        )
        return {
            "person_id": pid,
            "org_employee_id": person.get("org_employee_id"),
            "display_name": person["name"],
            "role": person["role"],
            "department": person["department"],
            "authorized_assets": auth_assets,
            "past_incidents": past_inc,
            "has_enrolment_photo": enrol_path is not None,
            "source": "internal_registry_only",
        }, enrol_path

    def _draw_evidence_overlay(
        self,
        frame_bgr: np.ndarray,
        *,
        entry: RingBufferFrame | None,
        ann: FrameAnnotationSnapshot | None,
        incident: dict[str, Any],
    ) -> np.ndarray:
        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]
        sev = str(incident["severity"])
        score = int(incident["threat_score"])
        banner_color = (0, 0, 185) if sev == "CRITICAL" else (0, 130, 220)
        cv2.rectangle(canvas, (0, 0), (w, 28), banner_color, -1)
        pts_txt = f"t={entry.pts_ts:.2f}s" if entry is not None else ""
        cv2.putText(
            canvas,
            f"SentinelTrack | {incident['id']} | {incident['asset_id']} | {sev} {score}/100 | {pts_txt}",
            (10, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            2,
        )
        if ann is not None:
            for tid, box, pid, lbl, conf in ann.person_boxes:
                x1, y1, x2, y2 = [int(v) for v in box]
                color = (0, 200, 80) if pid else (0, 165, 255)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    canvas,
                    f"P{tid}:{lbl} ({conf:.2f})",
                    (x1, max(44, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    color,
                    2,
                )
            if ann.asset_bbox is not None:
                ax1, ay1, ax2, ay2 = [int(v) for v in ann.asset_bbox]
                cv2.rectangle(canvas, (ax1, ay1), (ax2, ay2), (255, 200, 0), 2)
                cv2.putText(
                    canvas,
                    f"{incident['asset_id']} [{ann.asset_state}]",
                    (ax1, min(h - 8, ay2 + 16)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (255, 200, 0),
                    2,
                )
        return canvas

    def _select_keyframes(
        self,
        *,
        job: _PendingEvidenceJob,
        frames_entries: list[tuple[RingBufferFrame | None, np.ndarray]],
        frames_dir: Path,
        incident: dict[str, Any],
    ) -> list[tuple[str, Path]]:
        if not frames_entries:
            return []

        moments: list[tuple[str, float]] = [("01_approach", frames_entries[0][0].pts_ts if frames_entries[0][0] else job.t0)]
        if "PICKED_UP" in job.hoi_timestamps:
            moments.append(("02_pickup", job.hoi_timestamps["PICKED_UP"]))
        if "PLACED_IN_BAG" in job.hoi_timestamps:
            moments.append(("03_concealment", job.hoi_timestamps["PLACED_IN_BAG"]))
        if "CARRIED_OUT_OF_ZONE" in job.hoi_timestamps:
            moments.append(("04_exit", job.hoi_timestamps["CARRIED_OUT_OF_ZONE"]))
        elif len(moments) == 1:
            moments.append(("02_trigger", job.t0))

        def _entry_pts(item: tuple[RingBufferFrame | None, np.ndarray]) -> float:
            rbf = item[0]
            return rbf.pts_ts if rbf is not None else job.t0

        saved: list[tuple[str, Path]] = []
        used_indices: set[int] = set()
        for label, target_ts in moments:
            best_i = min(
                range(len(frames_entries)),
                key=lambda i: abs(_entry_pts(frames_entries[i]) - target_ts),
            )
            if best_i in used_indices and len(frames_entries) > len(used_indices):
                for alt_i in range(len(frames_entries)):
                    if alt_i not in used_indices:
                        best_i = alt_i
                        break
            used_indices.add(best_i)
            _entry, annotated = frames_entries[best_i]
            stamped = annotated.copy()
            ts_str = f"{incident['created_at']} ({label})"
            cv2.putText(
                stamped,
                ts_str,
                (10, stamped.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                2,
            )
            out_path = frames_dir / f"{label}.jpg"
            cv2.imwrite(str(out_path), stamped)
            saved.append((label, out_path))
        return saved

    def _extract_best_crops(
        self,
        *,
        job: _PendingEvidenceJob,
        frames_entries: list[tuple[RingBufferFrame | None, np.ndarray]],
        raw_decoded: list[np.ndarray],
        crops_dir: Path,
        primary_person_id: str | None,
    ) -> dict[str, Path]:
        best_face_score = -1.0
        best_face_img: np.ndarray | None = None
        best_body_score = -1.0
        best_body_img: np.ndarray | None = None

        for (entry, _ann_img), raw_bgr in zip(frames_entries, raw_decoded, strict=True):
            if entry is None:
                continue
            ann = job.annotations.get(entry.frame_idx)
            if ann is None or not ann.person_boxes:
                continue
            for _tid, box, pid, _lbl, _conf in ann.person_boxes:
                if primary_person_id is not None and pid is not None and pid != primary_person_id:
                    continue
                h, w = raw_bgr.shape[:2]
                x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
                x2, y2 = min(w, int(box[2])), min(h, int(box[3]))
                if x2 <= x1 + 8 or y2 <= y1 + 8:
                    continue
                body = raw_bgr[y1:y2, x1:x2]
                head = body[: max(16, int(body.shape[0] * 0.45)), :]
                body_sharp = float(cv2.Laplacian(cv2.cvtColor(body, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
                head_sharp = float(cv2.Laplacian(cv2.cvtColor(head, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
                area_w = float((x2 - x1) * (y2 - y1)) ** 0.25
                if body_sharp * area_w > best_body_score:
                    best_body_score = body_sharp * area_w
                    best_body_img = body.copy()
                if head_sharp * area_w > best_face_score:
                    best_face_score = head_sharp * area_w
                    best_face_img = head.copy()

        crops: dict[str, Path] = {}
        if best_face_img is not None:
            p = crops_dir / "best_face.jpg"
            cv2.imwrite(str(p), best_face_img)
            crops["best_face"] = p
        if best_body_img is not None:
            p = crops_dir / "full_body.jpg"
            cv2.imwrite(str(p), best_body_img)
            crops["full_body"] = p
        return crops

    def _build_pack(self, job: _PendingEvidenceJob) -> Path:
        """Assemble clip.mp4, keyframes, crops, identity card, HTML, PDF, and SHA-256 manifest."""
        incident = self.incident_repo.get_incident(job.incident_id)
        if incident is None:
            raise RuntimeError(f"Incident '{job.incident_id}' missing during evidence build")

        ev_dir = Path(self.settings.app.evidence_dir) / job.incident_id
        frames_dir = ev_dir / "frames"
        crops_dir = ev_dir / "crops"
        ev_dir.mkdir(parents=True, exist_ok=True)
        frames_dir.mkdir(parents=True, exist_ok=True)
        crops_dir.mkdir(parents=True, exist_ok=True)

        # Merge & deduplicate pre- and post-event frames
        seen_idx: set[int] = set()
        merged_entries: list[RingBufferFrame] = []
        for f in sorted([*job.pre_frames, *job.post_frames], key=lambda item: (item.pts_ts, item.frame_idx)):
            if f.frame_idx not in seen_idx:
                seen_idx.add(f.frame_idx)
                merged_entries.append(f)

        raw_decoded: list[np.ndarray] = []
        annotated_entries: list[tuple[RingBufferFrame | None, np.ndarray]] = []
        for entry in merged_entries:
            bgr = FrameRingBuffer.decode(entry)
            raw_decoded.append(bgr)
            ann = job.annotations.get(entry.frame_idx)
            annotated_entries.append(
                (entry, self._draw_evidence_overlay(bgr, entry=entry, ann=ann, incident=incident))
            )

        if not annotated_entries and job.trigger_frame_bgr is not None:
            raw_decoded.append(job.trigger_frame_bgr)
            annotated_entries.append(
                (
                    None,
                    self._draw_evidence_overlay(
                        job.trigger_frame_bgr, entry=None, ann=None, incident=incident
                    ),
                )
            )
        elif not annotated_entries:
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            raw_decoded.append(blank)
            annotated_entries.append(
                (None, self._draw_evidence_overlay(blank, entry=None, ann=None, incident=incident))
            )

        # 1. Write annotated clip.mp4 (mp4v codec)
        clip_path = ev_dir / "clip.mp4"
        fh, fw = annotated_entries[0][1].shape[:2]
        writer = cv2.VideoWriter(
            str(clip_path),
            cv2.VideoWriter.fourcc(*"mp4v"),
            job.fps,
            (fw, fh),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open mp4v VideoWriter for {clip_path}")
        try:
            for _entry, frame_img in annotated_entries:
                if frame_img.shape[:2] != (fh, fw):
                    frame_img = cv2.resize(frame_img, (fw, fh))
                writer.write(frame_img)
        finally:
            writer.release()

        # 2. Chronological stamped keyframes
        keyframes = self._select_keyframes(
            job=job, frames_entries=annotated_entries, frames_dir=frames_dir, incident=incident
        )

        # 3. Sharpest face & body crops + audited registry-only identity card
        crops = self._extract_best_crops(
            job=job,
            frames_entries=annotated_entries,
            raw_decoded=raw_decoded,
            crops_dir=crops_dir,
            primary_person_id=incident.get("primary_person_id"),
        )
        identity_card, enrol_crop = self._build_identity_card(
            incident=incident, crops_dir=crops_dir
        )
        if enrol_crop is not None:
            crops = {"enrolment_photo": enrol_crop, **crops}

        id_card_path = ev_dir / "identity_card.json"
        id_card_path.write_text(json.dumps(identity_card, indent=2), encoding="utf-8")

        incident_json_path = ev_dir / "incident.json"
        incident_record = {
            **incident,
            "identity_card": identity_card,
            "clip_file": "clip.mp4",
            "keyframes": [p.relative_to(ev_dir).as_posix() for _, p in keyframes],
            "crops": {k: p.relative_to(ev_dir).as_posix() for k, p in crops.items()},
        }
        incident_json_path.write_text(json.dumps(incident_record, indent=2), encoding="utf-8")

        # 4. Pre-hash core artifacts for inclusion in HTML/PDF reports, then hash HTML/PDF too
        artifact_list: list[tuple[str, Path]] = [
            ("clip", clip_path),
            ("identity_card", id_card_path),
            ("incident_json", incident_json_path),
        ]
        for lbl, kf_path in keyframes:
            artifact_list.append((f"keyframe_{lbl}", kf_path))
        for lbl, crop_path in crops.items():
            artifact_list.append((f"crop_{lbl}", crop_path))

        hashes: dict[str, str] = {
            p.relative_to(ev_dir).as_posix(): sha256_file(p) for _, p in artifact_list
        }

        html_path = ev_dir / "report.html"
        html_content = render_incident_html(
            incident=incident,
            identity_card=identity_card,
            keyframe_rel_paths=[(lbl, p.relative_to(ev_dir).as_posix()) for lbl, p in keyframes],
            crop_rel_paths={k: p.relative_to(ev_dir).as_posix() for k, p in crops.items()},
            clip_rel_path="clip.mp4",
            hashes=hashes,
        )
        html_path.write_text(html_content, encoding="utf-8")

        pdf_path = ev_dir / "report.pdf"
        render_incident_pdf(
            out_path=pdf_path,
            incident=incident,
            identity_card=identity_card,
            keyframe_paths=keyframes,
            crop_paths=crops,
            hashes=hashes,
        )

        artifact_list.append(("report_html", html_path))
        artifact_list.append(("report_pdf", pdf_path))
        hashes["report.html"] = sha256_file(html_path)
        hashes["report.pdf"] = sha256_file(pdf_path)

        # 5. Write manifest.sha256 & persist EVIDENCE_FILES rows
        manifest_lines = [f"{digest}  {rel}" for rel, digest in sorted(hashes.items())]
        manifest_path = ev_dir / "manifest.sha256"
        manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

        expires_iso = (
            self.clock.now_dt() + timedelta(days=self.settings.retention.evidence_days)
        ).isoformat()
        db_records = [
            {
                "file_type": ftype,
                "file_path": fpath.as_posix(),
                "sha256_hash": hashes[fpath.relative_to(ev_dir).as_posix()],
                "expires_at": expires_iso,
            }
            for ftype, fpath in artifact_list
        ]
        self.incident_repo.replace_evidence_files(job.incident_id, db_records)
        self.incident_repo.set_evidence_paths(
            incident_id=job.incident_id,
            evidence_dir=ev_dir.as_posix(),
            report_pdf_path=pdf_path.as_posix(),
            updated_at=self.clock.iso_now(),
        )
        self.audit_repo.log(
            action="EVIDENCE_PACK_CREATED",
            actor="evidence_builder",
            target_type="incident",
            target_id=job.incident_id,
            created_at=self.clock.iso_now(),
            metadata={"file_count": len(db_records), "evidence_dir": ev_dir.as_posix()},
        )
        return ev_dir
