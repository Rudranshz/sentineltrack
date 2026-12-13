"""Tests for consent gating, AES-GCM photo vault, audit logs, and atomic erasure."""

from __future__ import annotations

from pathlib import Path

import pytest
from conftest import make_unit_vector

from sentineltrack.storage.repositories import ConsentRequiredError, RecordNotFoundError


def test_enroll_requires_explicit_consent(runtime) -> None:
    with pytest.raises(ConsentRequiredError):
        runtime.privacy_service.enroll_person(
            name="Alice Unconsented",
            consent_given=False,
            face_embedding=make_unit_vector(1),
        )

    logs = runtime.audit_repo.list_logs(action="PERSON_ENROLL_REJECTED")
    assert len(logs) == 1
    assert logs[0]["metadata"]["reason"] == "consent_not_given"


def test_enroll_vaults_encrypted_photo_and_audits_access(runtime) -> None:
    raw_photo = b"\xff\xd8\xff\xe0FAKE_JPEG_HEADER_AND_PIXELS"
    emb = make_unit_vector(42)

    pid = runtime.privacy_service.enroll_person(
        name="Alice Doe",
        role="engineer",
        department="R&D",
        consent_given=True,
        org_employee_id="EMP-042",
        face_embedding=emb,
        ref_photo_bytes=raw_photo,
    )

    person = runtime.person_repo.get_person(pid)
    assert person is not None
    vault_path = Path(person["encrypted_ref_photo_path"])
    assert vault_path.exists()
    # Raw JPEG bytes must never sit unencrypted on disk
    assert raw_photo not in vault_path.read_bytes()

    # Audited incident photo retrieval succeeds and records audit trail
    decrypted = runtime.privacy_service.read_vault_photo_for_incident(
        person_id=pid, incident_id="INC-001"
    )
    assert decrypted == raw_photo
    access_logs = runtime.audit_repo.list_logs(action="IDENTITY_CARD_PHOTO_ACCESSED")
    assert len(access_logs) == 1
    assert access_logs[0]["target_id"] == pid
    assert access_logs[0]["metadata"]["incident_id"] == "INC-001"


def test_delete_person_atomically_erases_sqlite_vault_and_all_ram_caches(runtime) -> None:
    emb = make_unit_vector(7)
    body_vec = make_unit_vector(77)
    raw_photo = b"SECRET_ENROLMENT_THUMBNAIL"

    pid = runtime.privacy_service.enroll_person(
        name="Bob Smith",
        role="analyst",
        consent_given=True,
        face_embedding=emb,
        ref_photo_bytes=raw_photo,
    )
    person = runtime.person_repo.get_person(pid)
    assert person is not None
    vault_path = Path(person["encrypted_ref_photo_path"])

    # Populate ephemeral OSNet session gallery & a live track cache hook
    runtime.body_gallery.add(pid, body_vec, ts=runtime.clock.now_ts())
    active_track_cache = {101: pid, 102: "other-person"}

    def evict_track_cache(target_pid: str) -> int:
        keys = [tid for tid, owner in active_track_cache.items() if owner == target_pid]
        for k in keys:
            del active_track_cache[k]
        return len(keys)

    runtime.erasure_coordinator.register_hook("active_track_cache", evict_track_cache)

    assert runtime.face_index.count() == 1
    assert runtime.body_gallery.count() == 1

    # Perform atomic deletion
    summary = runtime.privacy_service.delete_person(pid, actor="admin-test")

    assert summary["vault_photo_shredded"] is True
    assert summary["memory_evictions"] == {
        "face_index": 1,
        "session_body_gallery": 1,
        "person_id_manager": 0,
        "active_track_cache": 1,
    }
    assert not vault_path.exists()
    assert runtime.face_index.count() == 0
    assert runtime.body_gallery.count() == 0
    assert 101 not in active_track_cache
    assert active_track_cache[102] == "other-person"
    assert runtime.person_repo.get_person(pid) is None
    assert runtime.person_repo.list_active_face_embeddings() == []

    # Deleting again raises RecordNotFoundError
    with pytest.raises(RecordNotFoundError):
        runtime.privacy_service.delete_person(pid)

    del_logs = runtime.audit_repo.list_logs(action="PERSON_DELETED", target_id=pid)
    assert len(del_logs) == 1
