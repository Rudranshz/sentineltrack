"""Thread-safe SQLite WAL database manager and 9-table SentinelTrack schema."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS persons (
    id TEXT PRIMARY KEY,
    org_employee_id TEXT,
    name TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'employee',
    department TEXT NOT NULL DEFAULT '',
    consent_given INTEGER NOT NULL CHECK (consent_given IN (0, 1)),
    consent_version TEXT NOT NULL DEFAULT 'v1',
    consented_at TEXT NOT NULL,
    encrypted_ref_photo_path TEXT,
    deleted_at TEXT
);

CREATE TABLE IF NOT EXISTS person_embeddings (
    id TEXT PRIMARY KEY,
    person_id TEXT NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    face_embedding BLOB NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS assets (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    value REAL NOT NULL DEFAULT 0.0,
    high_value INTEGER NOT NULL DEFAULT 0 CHECK (high_value IN (0, 1)),
    owner_id TEXT REFERENCES persons(id) ON DELETE SET NULL,
    home_camera_id TEXT NOT NULL,
    home_polygon_json TEXT NOT NULL,
    home_crop_embedding BLOB,
    visual_signature BLOB,
    current_state TEXT NOT NULL DEFAULT 'in_place',
    last_camera_id TEXT,
    last_position_json TEXT,
    last_seen_at TEXT
);

CREATE TABLE IF NOT EXISTS asset_authorizations (
    asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    person_id TEXT NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    granted_at TEXT NOT NULL,
    PRIMARY KEY (asset_id, person_id)
);

CREATE TABLE IF NOT EXISTS checkouts (
    id TEXT PRIMARY KEY,
    asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    borrower_id TEXT NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    start_at TEXT NOT NULL,
    due_at TEXT NOT NULL,
    returned_at TEXT,
    approved_by TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    id TEXT PRIMARY KEY,
    asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    person_id TEXT REFERENCES persons(id) ON DELETE SET NULL,
    temp_unknown_label TEXT,
    camera_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    position_bbox_json TEXT,
    identity_confidence REAL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    occurred_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS incidents (
    id TEXT PRIMARY KEY,
    episode_key TEXT NOT NULL,
    asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    camera_id TEXT NOT NULL DEFAULT '',
    primary_person_id TEXT REFERENCES persons(id) ON DELETE SET NULL,
    primary_person_label TEXT,
    severity TEXT NOT NULL,
    threat_score INTEGER NOT NULL,
    top_reasons_json TEXT NOT NULL,
    handover_chain_json TEXT NOT NULL DEFAULT '[]',
    review_status TEXT NOT NULL DEFAULT 'PENDING',
    reviewed_by TEXT,
    reviewed_at TEXT,
    alert_latency_ms REAL,
    evidence_dir TEXT,
    report_pdf_path TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS evidence_files (
    id TEXT PRIMARY KEY,
    incident_id TEXT NOT NULL REFERENCES incidents(id) ON DELETE CASCADE,
    file_type TEXT NOT NULL,
    file_path TEXT NOT NULL,
    sha256_hash TEXT NOT NULL,
    expires_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_logs (
    id TEXT PRIMARY KEY,
    action TEXT NOT NULL,
    actor TEXT NOT NULL,
    target_type TEXT NOT NULL,
    target_id TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_person_emb_person ON person_embeddings(person_id);
CREATE INDEX IF NOT EXISTS idx_checkouts_asset_active ON checkouts(asset_id, returned_at);
CREATE INDEX IF NOT EXISTS idx_events_asset_time ON events(asset_id, occurred_at);
CREATE INDEX IF NOT EXISTS idx_incidents_asset_time ON incidents(asset_id, created_at);
CREATE INDEX IF NOT EXISTS idx_evidence_incident ON evidence_files(incident_id);
CREATE INDEX IF NOT EXISTS idx_audit_time ON audit_logs(created_at);
"""


class DatabaseManager:
    """Thread-safe SQLite manager configured with WAL mode and busy_timeout=5000.

    Serializes writes under an RLock while allowing concurrent WAL reads across
    camera threads, FastAPI request handlers, and background evidence workers.
    """

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.RLock()
        self._local = threading.local()
        self._conns_lock = threading.Lock()
        self._all_conns: list[sqlite3.Connection] = []
        self._write_conn = self._open_connection()

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=5.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        with self._conns_lock:
            self._all_conns.append(conn)
        return conn

    def _get_read_connection(self) -> sqlite3.Connection:
        conn: sqlite3.Connection | None = getattr(self._local, "read_conn", None)
        if conn is None:
            conn = self._open_connection()
            self._local.read_conn = conn
        return conn

    def initialize_schema(self) -> None:
        """Create all tables and indexes idempotently."""
        with self._write_lock:
            self._write_conn.executescript(SCHEMA_DDL)
            cols = {
                str(r[1])
                for r in self._write_conn.execute("PRAGMA table_info(events);").fetchall()
            }
            if "metadata_json" not in cols:
                self._write_conn.execute(
                    "ALTER TABLE events ADD COLUMN metadata_json TEXT NOT NULL DEFAULT '{}';"
                )
            inc_cols = {
                str(r[1])
                for r in self._write_conn.execute("PRAGMA table_info(incidents);").fetchall()
            }
            for col_name, col_ddl in (
                ("camera_id", "TEXT NOT NULL DEFAULT ''"),
                ("primary_person_label", "TEXT"),
                ("reviewed_by", "TEXT"),
                ("reviewed_at", "TEXT"),
                ("alert_latency_ms", "REAL"),
                ("updated_at", "TEXT"),
            ):
                if col_name not in inc_cols:
                    self._write_conn.execute(
                        f"ALTER TABLE incidents ADD COLUMN {col_name} {col_ddl};"
                    )

    @contextmanager
    def write_transaction(self) -> Iterator[sqlite3.Connection]:
        """Acquire serialized write lock and execute an atomic IMMEDIATE transaction."""
        with self._write_lock:
            self._write_conn.execute("BEGIN IMMEDIATE;")
            try:
                yield self._write_conn
            except Exception:
                self._write_conn.execute("ROLLBACK;")
                raise
            else:
                self._write_conn.execute("COMMIT;")

    @contextmanager
    def read_connection(self) -> Iterator[sqlite3.Connection]:
        """Provide a thread-local WAL read connection with busy_timeout=5000."""
        yield self._get_read_connection()

    def pragma_status(self) -> dict[str, str | int]:
        """Inspect active SQLite journal_mode and busy_timeout pragmas."""
        with self.read_connection() as conn:
            journal_row = conn.execute("PRAGMA journal_mode;").fetchone()
            busy_row = conn.execute("PRAGMA busy_timeout;").fetchone()
            fk_row = conn.execute("PRAGMA foreign_keys;").fetchone()
        return {
            "journal_mode": str(journal_row[0]) if journal_row else "unknown",
            "busy_timeout_ms": int(busy_row[0]) if busy_row else 0,
            "foreign_keys": int(fk_row[0]) if fk_row else 0,
        }

    def close(self) -> None:
        """Close all tracked SQLite connections (prevents lingering file handles on Windows)."""
        with self._conns_lock:
            for conn in self._all_conns:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
            self._all_conns.clear()
        self._local = threading.local()
