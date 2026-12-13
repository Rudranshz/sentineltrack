"""Typed SQLite repositories and unified authorization lookup for SentinelTrack."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import Any

import numpy as np

from sentineltrack.storage.db import DatabaseManager
from sentineltrack.vision.interfaces import DEFAULT_EMBEDDING_DIM, normalize_embedding


class ConsentRequiredError(ValueError):
    """Raised when attempting biometric enrollment without explicit consent."""


class RecordNotFoundError(LookupError):
    """Raised when a requested record does not exist or was deleted."""


def vector_to_blob(vector: np.ndarray, dim: int = DEFAULT_EMBEDDING_DIM) -> bytes:
    """Validate, L2-normalize, and serialize a 512-d float32 embedding to bytes."""
    normed = normalize_embedding(vector, dim=dim)
    return normed.astype(np.float32, copy=False).tobytes()


def blob_to_vector(blob: bytes, dim: int = DEFAULT_EMBEDDING_DIM) -> np.ndarray:
    """Deserialize a float32 embedding BLOB and verify exact expected dimension."""
    arr = np.frombuffer(blob, dtype=np.float32).copy()
    if arr.shape != (dim,):
        raise ValueError(f"Corrupt embedding BLOB: expected ({dim},), got {arr.shape}")
    return arr


@dataclass(frozen=True)
class AuthorizationResult:
    """Result from the single unified authorization lookup."""

    authorized: bool
    reason: str
    checkout_id: str | None = None
    is_verified_checkout_borrower: bool = False


class AuditRepository:
    """Append-only immutable audit log repository."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def log(
        self,
        *,
        action: str,
        actor: str,
        target_type: str,
        target_id: str,
        created_at: str,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Append an immutable audit log entry and return its UUID."""
        entry_id = str(uuid.uuid4())
        meta_json = json.dumps(metadata or {}, separators=(",", ":"), sort_keys=True)
        with self.db.write_transaction() as conn:
            conn.execute(
                """
                INSERT INTO audit_logs (
                    id, action, actor, target_type, target_id, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (entry_id, action, actor, target_type, target_id, meta_json, created_at),
            )
        return entry_id

    def list_logs(
        self,
        *,
        limit: int = 100,
        action: str | None = None,
        target_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return recent audit entries newest-first with optional filters."""
        clauses: list[str] = []
        params: list[Any] = []
        if action is not None:
            clauses.append("action = ?")
            params.append(action)
        if target_id is not None:
            clauses.append("target_id = ?")
            params.append(target_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self.db.read_connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM audit_logs {where_sql} ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchall()
        results: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["metadata"] = json.loads(item.pop("metadata_json") or "{}")
            results.append(item)
        return results


class PersonRepository:
    """CRUD and GDPR-style biometric erasure for consented persons."""

    def __init__(self, db: DatabaseManager, dim: int = DEFAULT_EMBEDDING_DIM) -> None:
        self.db = db
        self.dim = dim

    def create_person(
        self,
        *,
        name: str,
        role: str,
        department: str,
        consent_given: bool,
        consented_at: str,
        consent_version: str = "v1",
        org_employee_id: str | None = None,
        encrypted_ref_photo_path: str | None = None,
        person_id: str | None = None,
    ) -> str:
        """Enroll a consented person record. Rejects enrollment if consent_given is False."""
        if not consent_given:
            raise ConsentRequiredError("Explicit consent_given=True is required for enrollment")
        pid = person_id or str(uuid.uuid4())
        with self.db.write_transaction() as conn:
            conn.execute(
                """
                INSERT INTO persons (
                    id, org_employee_id, name, role, department,
                    consent_given, consent_version, consented_at,
                    encrypted_ref_photo_path, deleted_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
                """,
                (
                    pid,
                    org_employee_id,
                    name,
                    role,
                    department,
                    1,
                    consent_version,
                    consented_at,
                    encrypted_ref_photo_path,
                ),
            )
        return pid

    def add_embedding(
        self,
        *,
        person_id: str,
        embedding: np.ndarray,
        created_at: str,
        embedding_id: str | None = None,
    ) -> str:
        """Persist a 512-d face embedding for an active consented person."""
        eid = embedding_id or str(uuid.uuid4())
        blob = vector_to_blob(embedding, dim=self.dim)
        with self.db.write_transaction() as conn:
            person_row = conn.execute(
                "SELECT id, deleted_at FROM persons WHERE id = ?",
                (person_id,),
            ).fetchone()
            if person_row is None or person_row["deleted_at"] is not None:
                raise RecordNotFoundError(f"Active person '{person_id}' not found")
            conn.execute(
                """
                INSERT INTO person_embeddings (id, person_id, face_embedding, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (eid, person_id, blob, created_at),
            )
        return eid

    def get_person(
        self, person_id: str, *, include_deleted: bool = False
    ) -> dict[str, Any] | None:
        """Fetch a person record by UUID."""
        query = "SELECT * FROM persons WHERE id = ?"
        if not include_deleted:
            query += " AND deleted_at IS NULL"
        with self.db.read_connection() as conn:
            row = conn.execute(query, (person_id,)).fetchone()
        return dict(row) if row is not None else None

    def list_persons(self) -> list[dict[str, Any]]:
        """Return non-deleted person metadata (never returns raw biometric vectors)."""
        with self.db.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT p.id, p.org_employee_id, p.name, p.role, p.department,
                       p.consent_given, p.consent_version, p.consented_at,
                       (p.encrypted_ref_photo_path IS NOT NULL) AS has_vault_photo,
                       COUNT(pe.id) AS embedding_count
                FROM persons p
                LEFT JOIN person_embeddings pe ON pe.person_id = p.id
                WHERE p.deleted_at IS NULL
                GROUP BY p.id
                ORDER BY p.consented_at DESC
                """
            ).fetchall()
        results: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["consent_given"] = bool(item["consent_given"])
            item["has_vault_photo"] = bool(item["has_vault_photo"])
            results.append(item)
        return results

    def list_active_face_embeddings(self) -> list[tuple[str, str, np.ndarray]]:
        """Load (embedding_id, person_id, vector) for all non-deleted persons."""
        with self.db.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT pe.id AS embedding_id, pe.person_id, pe.face_embedding
                FROM person_embeddings pe
                JOIN persons p ON p.id = pe.person_id
                WHERE p.deleted_at IS NULL
                """
            ).fetchall()
        return [
            (r["embedding_id"], r["person_id"], blob_to_vector(r["face_embedding"], self.dim))
            for r in rows
        ]

    def erase_person(self, person_id: str, *, deleted_at: str) -> str | None:
        """Erase biometric embeddings & PII for person_id. Returns old vault path if any."""
        with self.db.write_transaction() as conn:
            row = conn.execute(
                "SELECT id, encrypted_ref_photo_path, deleted_at FROM persons WHERE id = ?",
                (person_id,),
            ).fetchone()
            if row is None or row["deleted_at"] is not None:
                raise RecordNotFoundError(f"Active person '{person_id}' not found")

            vault_path: str | None = row["encrypted_ref_photo_path"]
            conn.execute("DELETE FROM person_embeddings WHERE person_id = ?", (person_id,))
            conn.execute("DELETE FROM asset_authorizations WHERE person_id = ?", (person_id,))
            conn.execute(
                "UPDATE assets SET owner_id = NULL WHERE owner_id = ?",
                (person_id,),
            )
            conn.execute(
                """
                UPDATE events
                SET person_id = NULL, temp_unknown_label = 'REDACTED'
                WHERE person_id = ?
                """,
                (person_id,),
            )
            conn.execute(
                """
                UPDATE persons
                SET org_employee_id = NULL,
                    name = '[DELETED]',
                    department = '',
                    consent_given = 0,
                    encrypted_ref_photo_path = NULL,
                    deleted_at = ?
                WHERE id = ?
                """,
                (deleted_at, person_id),
            )
        return vault_path


class AssetRepository:
    """Asset registry, authorization join table, checkouts, and unified auth lookup."""

    def __init__(self, db: DatabaseManager, dim: int = DEFAULT_EMBEDDING_DIM) -> None:
        self.db = db
        self.dim = dim

    def register_asset(
        self,
        *,
        asset_id: str,
        name: str,
        category: str,
        value: float,
        high_value: bool,
        owner_id: str | None,
        home_camera_id: str,
        home_polygon: list[list[float]] | dict[str, Any],
        home_crop_embedding: np.ndarray | None = None,
        visual_signature: np.ndarray | None = None,
        last_seen_at: str | None = None,
    ) -> str:
        """Create or update a registered asset and its baseline embeddings."""
        poly_json = json.dumps(home_polygon)
        crop_blob = (
            vector_to_blob(home_crop_embedding, self.dim)
            if home_crop_embedding is not None
            else None
        )
        sig_blob = (
            vector_to_blob(visual_signature, self.dim)
            if visual_signature is not None
            else None
        )
        with self.db.write_transaction() as conn:
            conn.execute(
                """
                INSERT INTO assets (
                    id, name, category, value, high_value, owner_id,
                    home_camera_id, home_polygon_json, home_crop_embedding,
                    visual_signature, current_state, last_camera_id,
                    last_position_json, last_seen_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'in_place', ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    category = excluded.category,
                    value = excluded.value,
                    high_value = excluded.high_value,
                    owner_id = excluded.owner_id,
                    home_camera_id = excluded.home_camera_id,
                    home_polygon_json = excluded.home_polygon_json,
                    home_crop_embedding = COALESCE(excluded.home_crop_embedding, assets.home_crop_embedding),
                    visual_signature = COALESCE(excluded.visual_signature, assets.visual_signature)
                """,
                (
                    asset_id,
                    name,
                    category,
                    float(value),
                    1 if high_value else 0,
                    owner_id,
                    home_camera_id,
                    poly_json,
                    crop_blob,
                    sig_blob,
                    home_camera_id,
                    poly_json,
                    last_seen_at,
                ),
            )
        return asset_id

    def get_asset(self, asset_id: str) -> dict[str, Any] | None:
        """Fetch an asset record with parsed polygon/position JSON."""
        with self.db.read_connection() as conn:
            row = conn.execute("SELECT * FROM assets WHERE id = ?", (asset_id,)).fetchone()
        if row is None:
            return None
        item = dict(row)
        item["high_value"] = bool(item["high_value"])
        item["home_polygon"] = json.loads(item.pop("home_polygon_json"))
        last_pos = item.pop("last_position_json")
        item["last_position"] = json.loads(last_pos) if last_pos else None
        return item

    def list_assets(self) -> list[dict[str, Any]]:
        """List all registered assets without raw embedding BLOBs."""
        with self.db.read_connection() as conn:
            rows = conn.execute("SELECT * FROM assets ORDER BY id ASC").fetchall()
        results: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["high_value"] = bool(item["high_value"])
            item["home_polygon"] = json.loads(item.pop("home_polygon_json"))
            last_pos = item.pop("last_position_json")
            item["last_position"] = json.loads(last_pos) if last_pos else None
            item["has_visual_signature"] = item.pop("visual_signature") is not None
            item["has_home_crop_embedding"] = item.pop("home_crop_embedding") is not None
            results.append(item)
        return results

    def load_asset_signatures(self) -> list[tuple[str, np.ndarray]]:
        """Load (asset_id, visual_signature) vectors for startup index hydration."""
        with self.db.read_connection() as conn:
            rows = conn.execute(
                "SELECT id, visual_signature FROM assets WHERE visual_signature IS NOT NULL"
            ).fetchall()
        return [
            (r["id"], blob_to_vector(r["visual_signature"], self.dim))
            for r in rows
        ]

    def grant_authorization(self, asset_id: str, person_id: str, *, granted_at: str) -> None:
        """Explicitly authorize a person for an asset via asset_authorizations."""
        with self.db.write_transaction() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO asset_authorizations (asset_id, person_id, granted_at)
                VALUES (?, ?, ?)
                """,
                (asset_id, person_id, granted_at),
            )

    def create_checkout(
        self,
        *,
        asset_id: str,
        borrower_id: str,
        start_at: str,
        due_at: str,
        approved_by: str,
        checkout_id: str | None = None,
    ) -> str:
        """Record an approved asset check-out."""
        cid = checkout_id or str(uuid.uuid4())
        with self.db.write_transaction() as conn:
            conn.execute(
                """
                INSERT INTO checkouts (
                    id, asset_id, borrower_id, start_at, due_at, returned_at, approved_by
                ) VALUES (?, ?, ?, ?, ?, NULL, ?)
                """,
                (cid, asset_id, borrower_id, start_at, due_at, approved_by),
            )
        return cid

    def return_checkout(self, checkout_id: str, *, returned_at: str) -> None:
        """Mark an active checkout as returned."""
        with self.db.write_transaction() as conn:
            cur = conn.execute(
                "UPDATE checkouts SET returned_at = ? WHERE id = ? AND returned_at IS NULL",
                (returned_at, checkout_id),
            )
            if cur.rowcount == 0:
                raise RecordNotFoundError(f"Active checkout '{checkout_id}' not found")

    def get_checkout(self, checkout_id: str) -> dict[str, Any] | None:
        """Fetch a checkout record by UUID."""
        with self.db.read_connection() as conn:
            row = conn.execute("SELECT * FROM checkouts WHERE id = ?", (checkout_id,)).fetchone()
        return dict(row) if row is not None else None

    def list_checkouts(self, *, active_only: bool = False) -> list[dict[str, Any]]:
        """List checkouts newest-first (optionally filtering to unreturned ones)."""
        where = "WHERE c.returned_at IS NULL" if active_only else ""
        with self.db.read_connection() as conn:
            rows = conn.execute(
                f"""
                SELECT c.*, p.name AS borrower_name, a.name AS asset_name
                FROM checkouts c
                LEFT JOIN persons p ON p.id = c.borrower_id
                LEFT JOIN assets a ON a.id = c.asset_id
                {where}
                ORDER BY c.start_at DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def get_active_checkout(self, asset_id: str, *, at_iso: str) -> dict[str, Any] | None:
        """Return currently unreturned, non-expired checkout for asset_id at at_iso."""
        with self.db.read_connection() as conn:
            row = conn.execute(
                """
                SELECT * FROM checkouts
                WHERE asset_id = ?
                  AND returned_at IS NULL
                  AND start_at <= ?
                  AND due_at >= ?
                ORDER BY start_at DESC
                LIMIT 1
                """,
                (asset_id, at_iso, at_iso),
            ).fetchone()
        return dict(row) if row is not None else None

    def is_authorized(
        self,
        person_id: str | None,
        asset_id: str,
        *,
        at_iso: str,
    ) -> AuthorizationResult:
        """Single authoritative check combining owner, authorizations, and borrower checkout."""
        if person_id is None:
            return AuthorizationResult(authorized=False, reason="unidentified_person")

        with self.db.read_connection() as conn:
            asset_row = conn.execute(
                "SELECT owner_id FROM assets WHERE id = ?",
                (asset_id,),
            ).fetchone()
            if asset_row is None:
                raise RecordNotFoundError(f"Asset '{asset_id}' not found")

            checkout_row = conn.execute(
                """
                SELECT id, borrower_id FROM checkouts
                WHERE asset_id = ?
                  AND returned_at IS NULL
                  AND start_at <= ?
                  AND due_at >= ?
                ORDER BY start_at DESC
                LIMIT 1
                """,
                (asset_id, at_iso, at_iso),
            ).fetchone()
            if checkout_row is not None and checkout_row["borrower_id"] == person_id:
                return AuthorizationResult(
                    authorized=True,
                    reason="verified_borrower_checkout",
                    checkout_id=checkout_row["id"],
                    is_verified_checkout_borrower=True,
                )

            if asset_row["owner_id"] == person_id:
                return AuthorizationResult(authorized=True, reason="asset_owner")

            auth_row = conn.execute(
                """
                SELECT 1 FROM asset_authorizations
                WHERE asset_id = ? AND person_id = ?
                """,
                (asset_id, person_id),
            ).fetchone()
            if auth_row is not None:
                return AuthorizationResult(authorized=True, reason="explicit_authorization")

        return AuthorizationResult(authorized=False, reason="not_authorised")

    def update_state_and_location(
        self,
        *,
        asset_id: str,
        current_state: str,
        last_camera_id: str,
        last_position: list[float] | list[list[float]] | None,
        last_seen_at: str,
    ) -> None:
        """Persist current asset state and last-known camera/position."""
        pos_json = json.dumps(last_position) if last_position is not None else None
        with self.db.write_transaction() as conn:
            conn.execute(
                """
                UPDATE assets
                SET current_state = ?,
                    last_camera_id = ?,
                    last_position_json = COALESCE(?, last_position_json),
                    last_seen_at = ?
                WHERE id = ?
                """,
                (current_state, last_camera_id, pos_json, last_seen_at, asset_id),
            )


HOI_EVENT_TYPES: tuple[str, ...] = (
    "PICKED_UP",
    "PUT_DOWN",
    "PLACED_IN_BAG",
    "HANDED_OVER",
    "CARRIED_OUT_OF_ZONE",
)


class EventRepository:
    """Persistent event stream and chronological asset trail queries."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def append_event(
        self,
        *,
        asset_id: str,
        camera_id: str,
        event_type: str,
        occurred_at: str,
        person_id: str | None = None,
        temp_unknown_label: str | None = None,
        position_bbox: list[float] | tuple[float, ...] | None = None,
        identity_confidence: float | None = None,
        metadata: dict[str, Any] | None = None,
        event_id: str | None = None,
    ) -> str:
        """Append a single interaction or trail event."""
        eid = event_id or str(uuid.uuid4())
        pos_json = json.dumps(list(position_bbox)) if position_bbox is not None else None
        meta_json = json.dumps(metadata or {}, separators=(",", ":"), sort_keys=True)
        with self.db.write_transaction() as conn:
            conn.execute(
                """
                INSERT INTO events (
                    id, asset_id, person_id, temp_unknown_label, camera_id,
                    event_type, position_bbox_json, identity_confidence,
                    metadata_json, occurred_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    eid,
                    asset_id,
                    person_id,
                    temp_unknown_label,
                    camera_id,
                    event_type,
                    pos_json,
                    identity_confidence,
                    meta_json,
                    occurred_at,
                ),
            )
        return eid

    def _hydrate_event_row(self, row: Any) -> dict[str, Any]:
        item = dict(row)
        pos_raw = item.pop("position_bbox_json", None)
        item["position_bbox"] = json.loads(pos_raw) if pos_raw else None
        meta_raw = item.pop("metadata_json", None)
        item["metadata"] = json.loads(meta_raw) if meta_raw else {}
        if item.get("person_name"):
            item["person_label"] = item["person_name"]
        elif item.get("temp_unknown_label"):
            item["person_label"] = item["temp_unknown_label"]
        else:
            item["person_label"] = None
        return item

    def get_asset_history(
        self,
        asset_id: str,
        *,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        """Return chronological initial-to-current trail events for asset_id."""
        with self.db.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT e.*, p.name AS person_name
                FROM events e
                LEFT JOIN persons p ON p.id = e.person_id AND p.deleted_at IS NULL
                WHERE e.asset_id = ?
                ORDER BY e.occurred_at ASC, e.rowid ASC
                LIMIT ?
                """,
                (asset_id, limit),
            ).fetchall()
        return [self._hydrate_event_row(r) for r in rows]

    def who_touched(
        self,
        asset_id: str,
        *,
        since_iso: str | None = None,
        until_iso: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        """Return chronological interaction events for asset_id within optional time bounds."""
        placeholders = ",".join("?" for _ in HOI_EVENT_TYPES)
        clauses = [f"e.asset_id = ? AND e.event_type IN ({placeholders})"]
        params: list[Any] = [asset_id, *HOI_EVENT_TYPES]
        if since_iso is not None:
            clauses.append("e.occurred_at >= ?")
            params.append(since_iso)
        if until_iso is not None:
            clauses.append("e.occurred_at <= ?")
            params.append(until_iso)
        params.append(limit)
        where_sql = " AND ".join(clauses)
        with self.db.read_connection() as conn:
            rows = conn.execute(
                f"""
                SELECT e.*, p.name AS person_name
                FROM events e
                LEFT JOIN persons p ON p.id = e.person_id AND p.deleted_at IS NULL
                WHERE {where_sql}
                ORDER BY e.occurred_at ASC, e.rowid ASC
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [self._hydrate_event_row(r) for r in rows]

    def latest_holder_event(self, asset_id: str) -> dict[str, Any] | None:
        """Return the most recent interaction event identifying a handler for asset_id."""
        with self.db.read_connection() as conn:
            row = conn.execute(
                """
                SELECT e.*, p.name AS person_name
                FROM events e
                LEFT JOIN persons p ON p.id = e.person_id AND p.deleted_at IS NULL
                WHERE e.asset_id = ?
                  AND (e.person_id IS NOT NULL OR e.temp_unknown_label IS NOT NULL)
                ORDER BY e.occurred_at DESC, e.rowid DESC
                LIMIT 1
                """,
                (asset_id,),
            ).fetchone()
        return self._hydrate_event_row(row) if row is not None else None


def normalize_posix_path(raw_path: str) -> str:
    """Normalize filesystem separators to POSIX forward slashes for cross-OS storage."""
    return raw_path.replace("\\", "/")


class IncidentRepository:
    """Persistence for deduplicated incidents, reviews, and SHA-256 evidence manifests."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def create_incident(
        self,
        *,
        episode_key: str,
        asset_id: str,
        camera_id: str,
        primary_person_id: str | None,
        primary_person_label: str | None,
        severity: str,
        threat_score: int,
        top_reasons: list[dict[str, Any]],
        handover_chain: list[dict[str, Any]],
        alert_latency_ms: float | None,
        created_at: str,
        incident_id: str | None = None,
    ) -> str:
        """Insert a new incident row for an episode."""
        iid = incident_id or f"INC-{uuid.uuid4().hex[:10].upper()}"
        reasons_json = json.dumps(top_reasons, separators=(",", ":"))
        chain_json = json.dumps(handover_chain, separators=(",", ":"))
        with self.db.write_transaction() as conn:
            conn.execute(
                """
                INSERT INTO incidents (
                    id, episode_key, asset_id, camera_id, primary_person_id,
                    primary_person_label, severity, threat_score, top_reasons_json,
                    handover_chain_json, review_status, alert_latency_ms,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?, ?)
                """,
                (
                    iid,
                    episode_key,
                    asset_id,
                    camera_id,
                    primary_person_id,
                    primary_person_label,
                    severity,
                    int(threat_score),
                    reasons_json,
                    chain_json,
                    alert_latency_ms,
                    created_at,
                    created_at,
                ),
            )
        return iid

    def update_incident_escalation(
        self,
        *,
        incident_id: str,
        severity: str,
        threat_score: int,
        top_reasons: list[dict[str, Any]],
        handover_chain: list[dict[str, Any]],
        primary_person_id: str | None,
        primary_person_label: str | None,
        alert_latency_ms: float | None,
        updated_at: str,
    ) -> None:
        """Update an existing incident in place on severity escalation or score update."""
        with self.db.write_transaction() as conn:
            cur = conn.execute(
                """
                UPDATE incidents
                SET severity = ?,
                    threat_score = ?,
                    top_reasons_json = ?,
                    handover_chain_json = ?,
                    primary_person_id = COALESCE(?, primary_person_id),
                    primary_person_label = COALESCE(?, primary_person_label),
                    alert_latency_ms = COALESCE(?, alert_latency_ms),
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    severity,
                    int(threat_score),
                    json.dumps(top_reasons, separators=(",", ":")),
                    json.dumps(handover_chain, separators=(",", ":")),
                    primary_person_id,
                    primary_person_label,
                    alert_latency_ms,
                    updated_at,
                    incident_id,
                ),
            )
            if cur.rowcount == 0:
                raise RecordNotFoundError(f"Incident '{incident_id}' not found")

    def set_evidence_paths(
        self,
        *,
        incident_id: str,
        evidence_dir: str,
        report_pdf_path: str | None,
        updated_at: str,
    ) -> None:
        """Attach evidence folder and report.pdf path after async evidence assembly."""
        norm_dir = normalize_posix_path(evidence_dir)
        norm_pdf = normalize_posix_path(report_pdf_path) if report_pdf_path is not None else None
        with self.db.write_transaction() as conn:
            conn.execute(
                """
                UPDATE incidents
                SET evidence_dir = ?, report_pdf_path = ?, updated_at = ?
                WHERE id = ?
                """,
                (norm_dir, norm_pdf, updated_at, incident_id),
            )

    def replace_evidence_files(
        self,
        incident_id: str,
        files: list[dict[str, str]],
    ) -> None:
        """Atomically persist all SHA-256 evidence artifact records for incident_id."""
        with self.db.write_transaction() as conn:
            conn.execute("DELETE FROM evidence_files WHERE incident_id = ?", (incident_id,))
            for f in files:
                conn.execute(
                    """
                    INSERT INTO evidence_files (
                        id, incident_id, file_type, file_path, sha256_hash, expires_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(uuid.uuid4()),
                        incident_id,
                        f["file_type"],
                        normalize_posix_path(f["file_path"]),
                        f["sha256_hash"],
                        f["expires_at"],
                    ),
                )

    def list_evidence_files(self, incident_id: str) -> list[dict[str, Any]]:
        """List all persisted evidence file records for incident_id."""
        with self.db.read_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM evidence_files WHERE incident_id = ? ORDER BY file_type ASC, file_path ASC",
                (incident_id,),
            ).fetchall()
        items: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            if item.get("file_path"):
                item["file_path"] = normalize_posix_path(str(item["file_path"]))
            items.append(item)
        return items

    def _hydrate_incident(self, row: Any) -> dict[str, Any]:
        item = dict(row)
        item["top_reasons"] = json.loads(item.pop("top_reasons_json") or "[]")
        item["handover_chain"] = json.loads(item.pop("handover_chain_json") or "[]")
        if item.get("evidence_dir"):
            item["evidence_dir"] = normalize_posix_path(str(item["evidence_dir"]))
        if item.get("report_pdf_path"):
            item["report_pdf_path"] = normalize_posix_path(str(item["report_pdf_path"]))
        return item

    def get_incident(self, incident_id: str) -> dict[str, Any] | None:
        """Fetch an incident and its SHA-256 evidence files."""
        with self.db.read_connection() as conn:
            row = conn.execute("SELECT * FROM incidents WHERE id = ?", (incident_id,)).fetchone()
        if row is None:
            return None
        item = self._hydrate_incident(row)
        item["evidence_files"] = self.list_evidence_files(incident_id)
        return item

    def list_incidents(
        self,
        *,
        severity: str | None = None,
        asset_id: str | None = None,
        review_status: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[int, list[dict[str, Any]]]:
        """Return (total_matching, paginated_incidents) sorted newest-first."""
        clauses: list[str] = []
        params: list[Any] = []
        if severity:
            clauses.append("severity = ?")
            params.append(severity.upper())
        if asset_id:
            clauses.append("asset_id = ?")
            params.append(asset_id)
        if review_status:
            clauses.append("review_status = ?")
            params.append(review_status.upper())
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.db.read_connection() as conn:
            total_row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM incidents {where_sql}",
                params,
            ).fetchone()
            total = int(total_row["cnt"]) if total_row else 0
            rows = conn.execute(
                f"""
                SELECT * FROM incidents {where_sql}
                ORDER BY created_at DESC, rowid DESC
                LIMIT ? OFFSET ?
                """,
                [*params, limit, offset],
            ).fetchall()
        return total, [self._hydrate_incident(r) for r in rows]

    def review_incident(
        self,
        incident_id: str,
        *,
        review_status: str,
        reviewed_by: str,
        reviewed_at: str,
    ) -> dict[str, Any]:
        """Update analyst review status (TRUE_ALARM | FALSE_ALARM | PENDING)."""
        normalized = review_status.upper()
        if normalized not in {"TRUE_ALARM", "FALSE_ALARM", "PENDING"}:
            raise ValueError(f"Invalid review_status '{review_status}'")
        with self.db.write_transaction() as conn:
            cur = conn.execute(
                """
                UPDATE incidents
                SET review_status = ?, reviewed_by = ?, reviewed_at = ?, updated_at = ?
                WHERE id = ?
                """,
                (normalized, reviewed_by, reviewed_at, reviewed_at, incident_id),
            )
            if cur.rowcount == 0:
                raise RecordNotFoundError(f"Incident '{incident_id}' not found")
        updated = self.get_incident(incident_id)
        assert updated is not None
        return updated

    def past_incidents_for_person(
        self,
        person_id: str,
        *,
        exclude_incident_id: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Query past Warning/Critical incidents involving person_id from org DB."""
        with self.db.read_connection() as conn:
            if exclude_incident_id:
                rows = conn.execute(
                    """
                    SELECT id, asset_id, severity, threat_score, review_status, created_at
                    FROM incidents
                    WHERE primary_person_id = ? AND id != ?
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (person_id, exclude_incident_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, asset_id, severity, threat_score, review_status, created_at
                    FROM incidents
                    WHERE primary_person_id = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (person_id, limit),
                ).fetchall()
        return [dict(r) for r in rows]

    def get_authorized_assets_for_person(self, person_id: str) -> list[str]:
        """Return sorted asset IDs this person owns, has authorization for, or checked out."""
        with self.db.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT id AS asset_id FROM assets WHERE owner_id = ?
                UNION
                SELECT asset_id FROM asset_authorizations WHERE person_id = ?
                UNION
                SELECT asset_id FROM checkouts WHERE borrower_id = ? AND returned_at IS NULL
                ORDER BY asset_id ASC
                """,
                (person_id, person_id, person_id),
            ).fetchall()
        return [str(r["asset_id"]) for r in rows]
