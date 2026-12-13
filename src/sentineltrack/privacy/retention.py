"""Clock-aware privacy retention purge worker and compliance status reporting."""

from __future__ import annotations

import logging
import shutil
import threading
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from sentineltrack.clock import Clock
from sentineltrack.config import SentinelSettings
from sentineltrack.storage.db import DatabaseManager
from sentineltrack.storage.repositories import AuditRepository
from sentineltrack.storage.vector_index import SessionBodyGallery, VectorIndex
from sentineltrack.tracking.person_id import PersonIdentityManager

logger = logging.getLogger(__name__)


def _parse_iso_utc(raw: str) -> datetime:
    """Parse an ISO-8601 timestamp string into timezone-aware UTC datetime."""
    normalized = raw.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


@dataclass(frozen=True)
class RetentionSweepResult:
    """Summary counts emitted by a single retention purge sweep."""

    swept_at: str
    ephemeral_body_purged: int
    ephemeral_unknown_tracks_purged: int
    routine_events_purged: int
    evidence_files_purged: int
    evidence_dirs_cleaned: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RetentionPurgeWorker:
    """Enforces TTL & retention policies for ephemeral vectors, routine events, and evidence."""

    def __init__(
        self,
        *,
        settings: SentinelSettings,
        clock: Clock,
        db: DatabaseManager,
        face_index: VectorIndex,
        body_gallery: SessionBodyGallery,
        person_id_manager: PersonIdentityManager,
        audit_repo: AuditRepository,
        interval_s: float | None = None,
    ) -> None:
        self.settings = settings
        self.clock = clock
        self.db = db
        self.face_index = face_index
        self.body_gallery = body_gallery
        self.person_id_manager = person_id_manager
        self.audit_repo = audit_repo
        self.interval_s = float(
            interval_s if interval_s is not None else settings.retention.sweep_interval_s
        )

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._total_sweeps = 0
        self._last_sweep: RetentionSweepResult | None = None

    def _safe_unlink_evidence(self, file_path: Path, evidence_root: Path) -> bool:
        try:
            resolved = file_path.resolve()
        except OSError:
            return False
        if resolved != evidence_root and evidence_root not in resolved.parents:
            logger.warning("Refusing to purge evidence file outside evidence_dir: %s", file_path)
            return False
        if file_path.exists() and file_path.is_file():
            file_path.unlink()
            return True
        return False

    def run_sweep(self, *, actor: str = "retention_worker") -> RetentionSweepResult:
        """Synchronously purge expired ephemeral templates, old events, and expired evidence."""
        with self._lock:
            now_ts = self.clock.now_ts()
            now_dt = self.clock.now_dt().astimezone(UTC)
            now_iso = self.clock.iso_now()
            ret_cfg = self.settings.retention

            # 1. Purge ephemeral body Re-ID & Unknown #N track templates older than N hours (4 h)
            ephemeral_ttl_s = float(ret_cfg.ephemeral_session_hours) * 3600.0
            body_purged = self.body_gallery.prune_expired(ts=now_ts, ttl_s=ephemeral_ttl_s)
            unknown_purged = self.person_id_manager.prune_ephemeral(
                ts=now_ts, ttl_s=ephemeral_ttl_s
            )

            # 2. Purge old routine events older than routine_events_days (30 d)
            events_cutoff = now_dt - timedelta(days=int(ret_cfg.routine_events_days))
            with self.db.read_connection() as conn:
                event_rows = conn.execute("SELECT id, occurred_at FROM events").fetchall()
            expired_event_ids = [
                str(r["id"])
                for r in event_rows
                if _parse_iso_utc(str(r["occurred_at"])) < events_cutoff
            ]
            if expired_event_ids:
                with self.db.write_transaction() as conn:
                    for idx in range(0, len(expired_event_ids), 200):
                        batch = expired_event_ids[idx : idx + 200]
                        placeholders = ",".join("?" for _ in batch)
                        conn.execute(
                            f"DELETE FROM events WHERE id IN ({placeholders})",
                            batch,
                        )

            # 3. Purge expired evidence_files on disk & SQLite (evidence_days = 90 d)
            ev_root = Path(self.settings.app.evidence_dir).resolve()
            with self.db.read_connection() as conn:
                ev_rows = conn.execute(
                    "SELECT id, incident_id, file_path, expires_at FROM evidence_files"
                ).fetchall()
            expired_ev = [
                dict(r)
                for r in ev_rows
                if _parse_iso_utc(str(r["expires_at"])) <= now_dt
            ]

            touched_incidents: set[str] = set()
            ev_ids_to_delete: list[str] = []
            for row in expired_ev:
                self._safe_unlink_evidence(
                    Path(str(row["file_path"]).replace("\\", "/")), ev_root
                )
                ev_ids_to_delete.append(str(row["id"]))
                touched_incidents.add(str(row["incident_id"]))

            dirs_cleaned = 0
            if ev_ids_to_delete:
                with self.db.write_transaction() as conn:
                    for idx in range(0, len(ev_ids_to_delete), 200):
                        batch = ev_ids_to_delete[idx : idx + 200]
                        placeholders = ",".join("?" for _ in batch)
                        conn.execute(
                            f"DELETE FROM evidence_files WHERE id IN ({placeholders})",
                            batch,
                        )

                    for inc_id in touched_incidents:
                        rem = conn.execute(
                            "SELECT COUNT(*) AS cnt FROM evidence_files WHERE incident_id = ?",
                            (inc_id,),
                        ).fetchone()
                        if rem is not None and int(rem["cnt"]) == 0:
                            inc_row = conn.execute(
                                "SELECT evidence_dir FROM incidents WHERE id = ?",
                                (inc_id,),
                            ).fetchone()
                            if inc_row and inc_row["evidence_dir"]:
                                inc_dir = Path(str(inc_row["evidence_dir"]).replace("\\", "/"))
                                try:
                                    res_dir = inc_dir.resolve()
                                    if ev_root in res_dir.parents and inc_dir.exists():
                                        shutil.rmtree(inc_dir)
                                        dirs_cleaned += 1
                                except OSError as exc:
                                    logger.warning(
                                        "Failed to clean expired evidence dir %s: %s", inc_dir, exc
                                    )
                            conn.execute(
                                """
                                UPDATE incidents
                                SET evidence_dir = NULL, report_pdf_path = NULL, updated_at = ?
                                WHERE id = ?
                                """,
                                (now_iso, inc_id),
                            )

            result = RetentionSweepResult(
                swept_at=now_iso,
                ephemeral_body_purged=body_purged,
                ephemeral_unknown_tracks_purged=unknown_purged,
                routine_events_purged=len(expired_event_ids),
                evidence_files_purged=len(ev_ids_to_delete),
                evidence_dirs_cleaned=dirs_cleaned,
            )
            self.audit_repo.log(
                action="RETENTION_PURGE",
                actor=actor,
                target_type="retention",
                target_id="system",
                created_at=now_iso,
                metadata=result.to_dict(),
            )
            self._total_sweeps += 1
            self._last_sweep = result
            return result

    def _run_loop(self) -> None:
        wait_s = max(1.0, self.interval_s)
        while not self._stop_event.wait(timeout=wait_s):
            try:
                self.run_sweep(actor="retention_scheduler")
            except Exception:  # pragma: no cover - isolate daemon loop errors
                logger.exception("Retention scheduler sweep failed")

    def start(self) -> None:
        """Start background retention scheduler thread."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run_loop,
                name="retention-purge-worker",
                daemon=True,
            )
            self._thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        """Stop background retention scheduler thread cleanly."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout_s)

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def get_privacy_status(self) -> dict[str, Any]:
        """Return live privacy compliance, store counts, and retention sweep state."""
        with self.db.read_connection() as conn:
            active_persons = int(
                conn.execute("SELECT COUNT(*) FROM persons WHERE deleted_at IS NULL").fetchone()[0]
            )
            stored_events = int(conn.execute("SELECT COUNT(*) FROM events").fetchone()[0])
            stored_incidents = int(conn.execute("SELECT COUNT(*) FROM incidents").fetchone()[0])
            stored_evidence = int(conn.execute("SELECT COUNT(*) FROM evidence_files").fetchone()[0])
            audit_count = int(conn.execute("SELECT COUNT(*) FROM audit_logs").fetchone()[0])

        ret = self.settings.retention
        with self._lock:
            last_dict = self._last_sweep.to_dict() if self._last_sweep is not None else None
            sweeps = self._total_sweeps

        return {
            "consent_required": True,
            "external_lookup_enabled": False,
            "vault_encryption": "AES-256-GCM",
            "retention_policy": {
                "ephemeral_session_hours": ret.ephemeral_session_hours,
                "routine_events_days": ret.routine_events_days,
                "evidence_days": ret.evidence_days,
                "sweep_interval_s": self.interval_s,
            },
            "counts": {
                "active_persons": active_persons,
                "active_face_vectors": self.face_index.count(),
                "ephemeral_body_templates": self.body_gallery.count(),
                "active_unknown_tracks": self.person_id_manager.ephemeral_unknown_count(),
                "stored_events": stored_events,
                "stored_incidents": stored_incidents,
                "stored_evidence_files": stored_evidence,
                "audit_logs": audit_count,
            },
            "retention_worker": {
                "running": self.is_running(),
                "interval_s": self.interval_s,
                "total_sweeps": sweeps,
                "last_sweep_at": last_dict["swept_at"] if last_dict else None,
                "last_sweep_result": last_dict,
            },
        }
