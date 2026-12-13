"""High-level privacy orchestration: consent, atomic erasure, audited access."""

from __future__ import annotations

import uuid
from typing import Any

import numpy as np

from sentineltrack.clock import Clock
from sentineltrack.privacy.vault import PhotoVault
from sentineltrack.storage.repositories import (
    AuditRepository,
    ConsentRequiredError,
    PersonRepository,
)
from sentineltrack.storage.vector_index import ErasureCoordinator, VectorIndex


class PrivacyService:
    """Enforces consent, AES-vaulted reference photos, atomic erasure, and audit trails."""

    def __init__(
        self,
        *,
        person_repo: PersonRepository,
        audit_repo: AuditRepository,
        vault: PhotoVault,
        erasure_coordinator: ErasureCoordinator,
        face_index: VectorIndex,
        clock: Clock,
    ) -> None:
        self.person_repo = person_repo
        self.audit_repo = audit_repo
        self.vault = vault
        self.erasure_coordinator = erasure_coordinator
        self.face_index = face_index
        self.clock = clock

    def hydrate_face_index(self) -> int:
        """Load active consented face embeddings from SQLite into the live NumPy index."""
        self.face_index.clear()
        loaded = 0
        for emb_id, person_id, vector in self.person_repo.list_active_face_embeddings():
            self.face_index.upsert(owner_id=person_id, vector=vector, record_id=emb_id)
            loaded += 1
        return loaded

    def enroll_person(
        self,
        *,
        name: str,
        role: str = "employee",
        department: str = "",
        consent_given: bool,
        consent_version: str = "v1",
        org_employee_id: str | None = None,
        face_embedding: np.ndarray | None = None,
        face_embeddings: list[np.ndarray] | None = None,
        ref_photo_bytes: bytes | None = None,
        actor: str = "api",
    ) -> str:
        """Enroll a person with explicit consent, vaulted photo, and live index update."""
        now_iso = self.clock.iso_now()
        if not consent_given:
            self.audit_repo.log(
                action="PERSON_ENROLL_REJECTED",
                actor=actor,
                target_type="person",
                target_id=org_employee_id or name,
                created_at=now_iso,
                metadata={"reason": "consent_not_given"},
            )
            raise ConsentRequiredError("Explicit consent_given=True is required for enrollment")

        all_embeddings: list[np.ndarray] = list(face_embeddings or [])
        if face_embedding is not None:
            all_embeddings.insert(0, face_embedding)

        person_id = str(uuid.uuid4())
        vault_path: str | None = None
        if ref_photo_bytes is not None:
            vault_path = self.vault.encrypt_photo(person_id, ref_photo_bytes)

        try:
            self.person_repo.create_person(
                person_id=person_id,
                org_employee_id=org_employee_id,
                name=name,
                role=role,
                department=department,
                consent_given=True,
                consented_at=now_iso,
                consent_version=consent_version,
                encrypted_ref_photo_path=vault_path,
            )
            for emb in all_embeddings:
                embedding_id = self.person_repo.add_embedding(
                    person_id=person_id,
                    embedding=emb,
                    created_at=now_iso,
                )
                self.face_index.upsert(
                    owner_id=person_id,
                    vector=emb,
                    record_id=embedding_id,
                )
        except Exception:
            if vault_path is not None:
                self.vault.secure_delete(vault_path)
            raise

        self.audit_repo.log(
            action="PERSON_ENROLLED",
            actor=actor,
            target_type="person",
            target_id=person_id,
            created_at=now_iso,
            metadata={
                "role": role,
                "consent_version": consent_version,
                "has_vault_photo": vault_path is not None,
                "embedding_count": len(all_embeddings),
            },
        )
        return person_id

    def delete_person(self, person_id: str, *, actor: str = "api") -> dict[str, Any]:
        """Atomically erase person from SQLite, AES photo vault, and all live RAM caches."""
        now_iso = self.clock.iso_now()
        vault_path = self.person_repo.erase_person(person_id, deleted_at=now_iso)
        shredded = self.vault.secure_delete(vault_path)
        evicted = self.erasure_coordinator.evict_person(person_id)

        self.audit_repo.log(
            action="PERSON_DELETED",
            actor=actor,
            target_type="person",
            target_id=person_id,
            created_at=now_iso,
            metadata={
                "vault_photo_shredded": shredded,
                "memory_evictions": evicted,
            },
        )
        return {
            "person_id": person_id,
            "deleted_at": now_iso,
            "vault_photo_shredded": shredded,
            "memory_evictions": evicted,
        }

    def read_vault_photo_for_incident(
        self,
        *,
        person_id: str,
        incident_id: str,
        actor: str = "evidence_builder",
    ) -> bytes | None:
        """Audited decryption of reference photo exclusively for incident Identity Cards."""
        person = self.person_repo.get_person(person_id)
        if person is None or not person.get("encrypted_ref_photo_path"):
            return None
        photo_bytes = self.vault.decrypt_photo(person_id, person["encrypted_ref_photo_path"])
        self.audit_repo.log(
            action="IDENTITY_CARD_PHOTO_ACCESSED",
            actor=actor,
            target_type="person",
            target_id=person_id,
            created_at=self.clock.iso_now(),
            metadata={"incident_id": incident_id},
        )
        return photo_bytes
