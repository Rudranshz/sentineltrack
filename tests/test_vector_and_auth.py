"""Tests for 512-d VectorIndex, SessionBodyGallery decay, and unified authorization."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import make_unit_vector

from sentineltrack.storage.vector_index import SessionBodyGallery, VectorIndex


def test_vector_index_normalizes_searches_and_validates_dim() -> None:
    index = VectorIndex(dim=512)
    v1 = make_unit_vector(1) * 5.0  # Unnormalized
    v2 = make_unit_vector(2)
    index.upsert("person-a", v1)
    index.upsert("person-b", v2)

    matches = index.search(make_unit_vector(1), top_k=2)
    assert matches[0].owner_id == "person-a"
    assert matches[0].score == pytest.approx(1.0, abs=1e-5)

    filtered = index.search(make_unit_vector(1), top_k=2, allowed_owners={"person-b"})
    assert len(filtered) == 1
    assert filtered[0].owner_id == "person-b"

    with pytest.raises(ValueError):
        index.upsert("bad", np.ones(384, dtype=np.float32))


def test_session_body_gallery_decay_and_ttl() -> None:
    gallery = SessionBodyGallery(dim=512)
    body_vec = make_unit_vector(9)
    gallery.add("person-a", body_vec, ts=1000.0)

    m_fresh = gallery.match(body_vec, ts=1000.0, tau_decay_s=1800.0, ttl_s=14400.0)
    assert len(m_fresh) == 1
    assert m_fresh[0].effective_confidence == pytest.approx(1.0, abs=1e-5)

    # Half-tau decay reduces confidence smoothly
    m_decayed = gallery.match(body_vec, ts=2800.0, tau_decay_s=1800.0, ttl_s=14400.0)
    assert m_decayed[0].effective_confidence == pytest.approx(0.36788, abs=1e-3)

    # Past 4h TTL -> pruned automatically
    m_expired = gallery.match(body_vec, ts=1000.0 + 14401.0, tau_decay_s=1800.0, ttl_s=14400.0)
    assert m_expired == []


def test_unified_authorization_and_checkout_borrower_verification(runtime) -> None:
    owner_id = runtime.privacy_service.enroll_person(
        name="Owner", consent_given=True, face_embedding=make_unit_vector(10)
    )
    borrower_id = runtime.privacy_service.enroll_person(
        name="Borrower", consent_given=True, face_embedding=make_unit_vector(11)
    )
    other_emp_id = runtime.privacy_service.enroll_person(
        name="Other Employee", consent_given=True, face_embedding=make_unit_vector(12)
    )

    runtime.asset_repo.register_asset(
        asset_id="LAP-014",
        name="MacBook Pro 14",
        category="laptop",
        value=2400.0,
        high_value=True,
        owner_id=owner_id,
        home_camera_id="cam-01",
        home_polygon=[[100, 100], [300, 100], [300, 260], [100, 260]],
        home_crop_embedding=make_unit_vector(20),
        visual_signature=make_unit_vector(21),
        last_seen_at=runtime.clock.iso_now(),
    )

    now_iso = runtime.clock.iso_now()
    assert runtime.asset_repo.is_authorized(owner_id, "LAP-014", at_iso=now_iso).authorized is True
    assert runtime.asset_repo.is_authorized(None, "LAP-014", at_iso=now_iso).authorized is False
    assert (
        runtime.asset_repo.is_authorized(other_emp_id, "LAP-014", at_iso=now_iso).authorized
        is False
    )

    # Create active check-out for borrower_id
    runtime.clock.advance(60.0)
    due_ts = runtime.clock.now_dt().replace(hour=18).isoformat()
    checkout_id = runtime.asset_repo.create_checkout(
        asset_id="LAP-014",
        borrower_id=borrower_id,
        start_at=runtime.clock.iso_now(),
        due_at=due_ts,
        approved_by=owner_id,
    )

    check_at = runtime.clock.iso_now()
    borrower_auth = runtime.asset_repo.is_authorized(borrower_id, "LAP-014", at_iso=check_at)
    assert borrower_auth.authorized is True
    assert borrower_auth.is_verified_checkout_borrower is True

    # Crucial security invariant: active checkout does NOT authorize another employee or stranger
    other_auth = runtime.asset_repo.is_authorized(other_emp_id, "LAP-014", at_iso=check_at)
    assert other_auth.authorized is False
    assert other_auth.is_verified_checkout_borrower is False

    stranger_auth = runtime.asset_repo.is_authorized(None, "LAP-014", at_iso=check_at)
    assert stranger_auth.authorized is False

    # Return checkout revokes borrower authorization
    runtime.clock.advance(30.0)
    runtime.asset_repo.return_checkout(checkout_id, returned_at=runtime.clock.iso_now())
    post_return = runtime.asset_repo.is_authorized(
        borrower_id, "LAP-014", at_iso=runtime.clock.iso_now()
    )
    assert post_return.authorized is False
