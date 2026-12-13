"""Async person identification, lookalike rejection gate, and 4h body Re-ID fallback."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from sentineltrack.config import RetentionConfig, ThresholdsConfig
from sentineltrack.storage.vector_index import SessionBodyGallery, VectorIndex
from sentineltrack.tracking.bytetrack import Track
from sentineltrack.vision.async_worker import EmbeddingExecutor
from sentineltrack.vision.interfaces import BodyReIDEmbedder, FaceEmbedder


@dataclass
class PersonIdentityState:
    """Live identity binding for an active person ByteTrack track_id."""

    track_id: int
    unknown_num: int
    person_id: str | None = None
    label: str = ""
    confidence: float = 0.0
    auth_method: str = "unknown"  # unknown | face | body_reid | ambiguous_lookalike
    last_face_ts: float | None = None
    base_body_sim: float = 0.0
    last_emb_attempt_frame: int = -100
    last_body_refresh_frame: int = -100
    last_seen_ts: float | None = None
    ambiguous_candidates: list[tuple[str, float]] = field(default_factory=list)


def _clip_crop(
    frame_bgr: np.ndarray, bbox_xyxy: tuple[float, float, float, float]
) -> np.ndarray | None:
    h, w = frame_bgr.shape[:2]
    x1 = max(0, min(w - 1, int(bbox_xyxy[0])))
    y1 = max(0, min(h - 1, int(bbox_xyxy[1])))
    x2 = max(x1 + 1, min(w, int(bbox_xyxy[2])))
    y2 = max(y1 + 1, min(h, int(bbox_xyxy[3])))
    crop = frame_bgr[y1:y2, x1:x2]
    return crop if crop.size > 0 and min(crop.shape[:2]) >= 8 else None


class PersonIdentityManager:
    """Manages face matching, lookalike rejection, body Re-ID decay, and live erasure."""

    def __init__(
        self,
        *,
        face_index: VectorIndex,
        body_gallery: SessionBodyGallery,
        face_embedder: FaceEmbedder,
        body_embedder: BodyReIDEmbedder,
        executor: EmbeddingExecutor,
        thresholds: ThresholdsConfig,
        retention: RetentionConfig,
        name_resolver: Callable[[str], str] | None = None,
    ) -> None:
        self.face_index = face_index
        self.body_gallery = body_gallery
        self.face_embedder = face_embedder
        self.body_embedder = body_embedder
        self.executor = executor
        self.thresholds = thresholds
        self.retention = retention
        self.name_resolver = name_resolver or (lambda pid: pid)

        self._lock = threading.RLock()
        self._states: dict[int, PersonIdentityState] = {}
        self._next_unknown = 1

    def _allocate_unknown_locked(
        self, track_id: int, ts: float | None = None
    ) -> PersonIdentityState:
        if track_id in self._states:
            st = self._states[track_id]
            if ts is not None:
                st.last_seen_ts = ts
            return st
        n = self._next_unknown
        self._next_unknown += 1
        state = PersonIdentityState(
            track_id=track_id,
            unknown_num=n,
            person_id=None,
            label=f"Unknown #{n}",
            confidence=0.0,
            auth_method="unknown",
            last_seen_ts=ts,
        )
        self._states[track_id] = state
        return state

    def get_identity(self, track_id: int) -> PersonIdentityState | None:
        with self._lock:
            st = self._states.get(track_id)
            if st is None:
                return None
            return PersonIdentityState(
                track_id=st.track_id,
                unknown_num=st.unknown_num,
                person_id=st.person_id,
                label=st.label,
                confidence=st.confidence,
                auth_method=st.auth_method,
                last_face_ts=st.last_face_ts,
                base_body_sim=st.base_body_sim,
                last_emb_attempt_frame=st.last_emb_attempt_frame,
                last_body_refresh_frame=st.last_body_refresh_frame,
                last_seen_ts=st.last_seen_ts,
                ambiguous_candidates=list(st.ambiguous_candidates),
            )

    def match_face_vector(
        self,
        *,
        track_id: int,
        face_vec: np.ndarray,
        ts: float,
    ) -> PersonIdentityState:
        """Apply face threshold and lookalike margin gate (s1 >= 0.48 and s1 - s2 >= 0.06)."""
        matches = self.face_index.search(face_vec, top_k=10)
        per_person: dict[str, float] = {}
        for m in matches:
            prev = per_person.get(m.owner_id)
            if prev is None or m.score > prev:
                per_person[m.owner_id] = m.score
        ranked = sorted(per_person.items(), key=lambda item: item[1], reverse=True)

        with self._lock:
            st = self._allocate_unknown_locked(track_id, ts=ts)
            if not ranked or ranked[0][1] < self.thresholds.face_match_threshold:
                best_s = ranked[0][1] if ranked else 0.0
                if st.auth_method != "body_reid":
                    st.person_id = None
                    st.label = f"Unknown #{st.unknown_num}"
                    st.confidence = max(0.0, float(best_s))
                    st.auth_method = "unknown"
                    st.ambiguous_candidates = []
                return st

            p1, s1 = ranked[0]
            if len(ranked) >= 2:
                p2, s2 = ranked[1]
                if (s1 - s2) < self.thresholds.face_margin_delta:
                    # Lookalike protection: never guess between close candidates
                    st.person_id = None
                    st.label = f"Unknown #{st.unknown_num} (Ambiguous)"
                    st.confidence = float(max(0.0, s1 - s2))
                    st.auth_method = "ambiguous_lookalike"
                    st.ambiguous_candidates = [(p1, float(s1)), (p2, float(s2))]
                    return st

            st.person_id = p1
            st.label = self.name_resolver(p1)
            st.confidence = float(s1)
            st.auth_method = "face"
            st.last_face_ts = ts
            st.ambiguous_candidates = []
            return st

    def match_body_vector(
        self,
        *,
        track_id: int,
        body_vec: np.ndarray,
        ts: float,
    ) -> PersonIdentityState:
        """Fallback to ephemeral 4h OSNet session gallery when face is obscured."""
        ttl_s = float(self.retention.ephemeral_session_hours) * 3600.0
        matches = self.body_gallery.match(
            body_vec,
            ts=ts,
            tau_decay_s=self.thresholds.body_decay_tau_s,
            ttl_s=ttl_s,
        )
        with self._lock:
            st = self._allocate_unknown_locked(track_id, ts=ts)
            if not matches:
                return st
            best = matches[0]
            if (
                best.raw_similarity < self.thresholds.body_reid_threshold
                or best.effective_confidence < self.thresholds.body_confidence_floor
            ):
                return st
            if (
                len(matches) >= 2
                and matches[1].raw_similarity >= self.thresholds.body_reid_threshold
                and (best.raw_similarity - matches[1].raw_similarity) < 0.04
            ):
                return st

            st.person_id = best.person_id
            st.label = self.name_resolver(best.person_id)
            st.confidence = float(best.effective_confidence)
            st.auth_method = "body_reid"
            st.last_face_ts = best.last_face_ts
            st.base_body_sim = float(best.raw_similarity)
            st.ambiguous_candidates = []
            return st

    def refresh_decay(self, ts: float) -> None:
        """Decay body-ReID confidence exponentially and revert to Unknown #N below floor (0.45)."""
        ttl_s = float(self.retention.ephemeral_session_hours) * 3600.0
        tau = self.thresholds.body_decay_tau_s
        floor = self.thresholds.body_confidence_floor

        with self._lock:
            for st in self._states.values():
                if st.auth_method != "body_reid" or st.last_face_ts is None:
                    continue
                age_s = max(0.0, ts - st.last_face_ts)
                if age_s > ttl_s:
                    c_eff = 0.0
                else:
                    decay = math.exp(-age_s / tau) if tau > 0 else 1.0
                    c_eff = st.base_body_sim * decay
                if c_eff < floor:
                    st.person_id = None
                    st.label = f"Unknown #{st.unknown_num}"
                    st.confidence = float(max(0.0, c_eff))
                    st.auth_method = "unknown"
                    st.base_body_sim = 0.0
                else:
                    st.confidence = float(c_eff)

    def evict_person(self, person_id: str) -> int:
        """Atomically purge person_id from live track caches on DELETE /persons/{id}."""
        evicted = 0
        with self._lock:
            for st in self._states.values():
                had_candidate = any(cid == person_id for cid, _ in st.ambiguous_candidates)
                if st.person_id == person_id or had_candidate:
                    st.person_id = None
                    st.label = f"Unknown #{st.unknown_num}"
                    st.confidence = 0.0
                    st.auth_method = "unknown"
                    st.last_face_ts = None
                    st.base_body_sim = 0.0
                    st.ambiguous_candidates = []
                    evicted += 1
        return evicted

    def prune_ephemeral(self, *, ts: float, ttl_s: float) -> int:
        """Purge expired ephemeral Unknown #N track templates & decayed body bindings."""
        self.refresh_decay(ts)
        removed = 0
        with self._lock:
            expired_tids = [
                tid
                for tid, st in self._states.items()
                if st.person_id is None
                and st.last_seen_ts is not None
                and (ts - st.last_seen_ts) > ttl_s
            ]
            for tid in expired_tids:
                del self._states[tid]
                removed += 1
        return removed

    def ephemeral_unknown_count(self) -> int:
        """Return count of active unidentified Unknown #N track templates."""
        with self._lock:
            return sum(1 for st in self._states.values() if st.person_id is None)

    def process_tracks(
        self,
        frame_bgr: np.ndarray,
        person_tracks: list[Track],
        *,
        frame_idx: int,
        ts: float,
    ) -> dict[int, PersonIdentityState]:
        """Update decay and schedule non-blocking (or sync) face + body Re-ID identification."""
        self.refresh_decay(ts)
        active_ids: dict[int, PersonIdentityState] = {}

        for trk in person_tracks:
            with self._lock:
                st = self._allocate_unknown_locked(trk.track_id, ts=ts)
                needs_id = (
                    st.person_id is None
                    and (frame_idx - st.last_emb_attempt_frame) >= 15
                )
                needs_body_refresh = (
                    st.auth_method == "face"
                    and (frame_idx - st.last_body_refresh_frame) >= 20
                )
                if needs_id:
                    st.last_emb_attempt_frame = frame_idx
                if needs_body_refresh:
                    st.last_body_refresh_frame = frame_idx

            if needs_id or needs_body_refresh:
                body_crop = _clip_crop(frame_bgr, trk.bbox_xyxy)
                if body_crop is not None:
                    h_c = body_crop.shape[0]
                    head_crop = body_crop[: max(16, int(h_c * 0.5)), :]
                    crop_copy = body_crop.copy()
                    head_copy = head_crop.copy()
                    tid = trk.track_id
                    run_id = needs_id
                    run_refresh = needs_body_refresh

                    def _job(
                        track_id: int = tid,
                        b_img: np.ndarray = crop_copy,
                        h_img: np.ndarray = head_copy,
                        do_id: bool = run_id,
                        do_refresh: bool = run_refresh,
                        event_ts: float = ts,
                    ) -> None:
                        self._identify_crop(
                            track_id=track_id,
                            body_crop=b_img,
                            head_crop=h_img,
                            do_id=do_id,
                            do_refresh=do_refresh,
                            ts=event_ts,
                        )

                    self.executor.submit(_job)

            snapshot = self.get_identity(trk.track_id)
            if snapshot is not None:
                active_ids[trk.track_id] = snapshot
        return active_ids

    def _identify_crop(
        self,
        *,
        track_id: int,
        body_crop: np.ndarray,
        head_crop: np.ndarray,
        do_id: bool,
        do_refresh: bool,
        ts: float,
    ) -> None:
        if do_id:
            face_res = self.face_embedder.embed_face(head_crop)
            if face_res is None:
                face_res = self.face_embedder.embed_face(body_crop)
            if face_res is not None:
                face_vec, _score = face_res
                st = self.match_face_vector(track_id=track_id, face_vec=face_vec, ts=ts)
                if st.auth_method == "face" and st.person_id is not None and st.confidence >= 0.55:
                    body_vec = self.body_embedder.embed_body(body_crop)
                    self.body_gallery.add(st.person_id, body_vec, ts=ts)
                return

            # Face not visible -> fall back to session body Re-ID
            body_vec = self.body_embedder.embed_body(body_crop)
            self.match_body_vector(track_id=track_id, body_vec=body_vec, ts=ts)
            return

        if do_refresh:
            st_cur = self.get_identity(track_id)
            if st_cur is not None and st_cur.person_id is not None:
                body_vec = self.body_embedder.embed_body(body_crop)
                self.body_gallery.add(st_cur.person_id, body_vec, ts=ts)
