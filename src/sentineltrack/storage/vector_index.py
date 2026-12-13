"""Thread-safe 512-d NumPy vector index, ephemeral session gallery, and atomic erasure."""

from __future__ import annotations

import math
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from sentineltrack.vision.interfaces import DEFAULT_EMBEDDING_DIM, normalize_embedding


@dataclass(frozen=True)
class VectorMatch:
    """Single cosine similarity match from an in-memory VectorIndex."""

    owner_id: str
    record_id: str
    score: float


@dataclass(frozen=True)
class SessionBodyMatch:
    """Time-decayed body Re-ID match from the ephemeral session gallery."""

    person_id: str
    raw_similarity: float
    effective_confidence: float
    last_face_ts: float


class VectorIndex:
    """Thread-safe in-memory 512-d L2-normalized vector index backed by NumPy."""

    def __init__(self, dim: int = DEFAULT_EMBEDDING_DIM) -> None:
        self.dim = dim
        self._lock = threading.RLock()
        self._record_ids: list[str] = []
        self._owner_ids: list[str] = []
        self._matrix: np.ndarray = np.empty((0, dim), dtype=np.float32)

    def upsert(
        self,
        owner_id: str,
        vector: np.ndarray,
        record_id: str | None = None,
    ) -> str:
        """Insert or update an embedding vector for owner_id."""
        normed = normalize_embedding(vector, dim=self.dim)
        rec_id = record_id or str(uuid.uuid4())
        with self._lock:
            if rec_id in self._record_ids:
                idx = self._record_ids.index(rec_id)
                self._owner_ids[idx] = owner_id
                self._matrix[idx] = normed
            else:
                self._record_ids.append(rec_id)
                self._owner_ids.append(owner_id)
                row = normed.reshape(1, self.dim)
                self._matrix = (
                    row if self._matrix.shape[0] == 0 else np.vstack([self._matrix, row])
                )
        return rec_id

    def remove_owner(self, owner_id: str) -> int:
        """Atomically evict all vectors belonging to owner_id. Returns evicted count."""
        with self._lock:
            keep_indices = [i for i, oid in enumerate(self._owner_ids) if oid != owner_id]
            removed = len(self._owner_ids) - len(keep_indices)
            if removed == 0:
                return 0
            self._record_ids = [self._record_ids[i] for i in keep_indices]
            self._owner_ids = [self._owner_ids[i] for i in keep_indices]
            if keep_indices:
                self._matrix = self._matrix[keep_indices]
            else:
                self._matrix = np.empty((0, self.dim), dtype=np.float32)
            return removed

    def search(
        self,
        query: np.ndarray,
        *,
        top_k: int = 5,
        allowed_owners: set[str] | None = None,
    ) -> list[VectorMatch]:
        """Return top-k cosine matches sorted descending by score."""
        if top_k <= 0:
            return []
        q = normalize_embedding(query, dim=self.dim)
        with self._lock:
            if self._matrix.shape[0] == 0:
                return []
            if allowed_owners is not None:
                indices = [i for i, oid in enumerate(self._owner_ids) if oid in allowed_owners]
                if not indices:
                    return []
                sub_matrix = self._matrix[indices]
                sims = sub_matrix @ q
                order = np.argsort(-sims)[:top_k]
                return [
                    VectorMatch(
                        owner_id=self._owner_ids[indices[int(idx)]],
                        record_id=self._record_ids[indices[int(idx)]],
                        score=float(sims[int(idx)]),
                    )
                    for idx in order
                ]

            sims = self._matrix @ q
            order = np.argsort(-sims)[:top_k]
            return [
                VectorMatch(
                    owner_id=self._owner_ids[int(idx)],
                    record_id=self._record_ids[int(idx)],
                    score=float(sims[int(idx)]),
                )
                for idx in order
            ]

    def count(self) -> int:
        """Total number of stored vectors."""
        with self._lock:
            return len(self._record_ids)

    def owner_count(self) -> int:
        """Number of unique owners currently indexed."""
        with self._lock:
            return len(set(self._owner_ids))

    def clear(self) -> None:
        """Remove all vectors from memory."""
        with self._lock:
            self._record_ids.clear()
            self._owner_ids.clear()
            self._matrix = np.empty((0, self.dim), dtype=np.float32)


@dataclass
class _BodyGalleryEntry:
    person_id: str
    embedding: np.ndarray
    last_face_ts: float


class SessionBodyGallery:
    """Ephemeral in-memory OSNet 512-d body Re-ID gallery with TTL and time decay."""

    def __init__(self, dim: int = DEFAULT_EMBEDDING_DIM, max_per_person: int = 5) -> None:
        self.dim = dim
        self.max_per_person = max_per_person
        self._lock = threading.RLock()
        self._entries: dict[str, list[_BodyGalleryEntry]] = {}

    def add(self, person_id: str, embedding: np.ndarray, ts: float) -> None:
        """Record a body embedding observed alongside a face-verified identity."""
        normed = normalize_embedding(embedding, dim=self.dim)
        with self._lock:
            bucket = self._entries.setdefault(person_id, [])
            bucket.append(_BodyGalleryEntry(person_id=person_id, embedding=normed, last_face_ts=ts))
            if len(bucket) > self.max_per_person:
                del bucket[: len(bucket) - self.max_per_person]

    def match(
        self,
        embedding: np.ndarray,
        *,
        ts: float,
        tau_decay_s: float = 1800.0,
        ttl_s: float = 14400.0,
    ) -> list[SessionBodyMatch]:
        """Match against non-expired session body embeddings with exponential confidence decay."""
        q = normalize_embedding(embedding, dim=self.dim)
        results: list[SessionBodyMatch] = []
        with self._lock:
            self.prune_expired(ts=ts, ttl_s=ttl_s)
            for person_id, bucket in self._entries.items():
                best_match: SessionBodyMatch | None = None
                for entry in bucket:
                    sim = float(np.dot(entry.embedding, q))
                    age_s = max(0.0, ts - entry.last_face_ts)
                    decay = math.exp(-age_s / tau_decay_s) if tau_decay_s > 0 else 1.0
                    eff = sim * decay
                    if best_match is None or eff > best_match.effective_confidence:
                        best_match = SessionBodyMatch(
                            person_id=person_id,
                            raw_similarity=sim,
                            effective_confidence=eff,
                            last_face_ts=entry.last_face_ts,
                        )
                if best_match is not None:
                    results.append(best_match)
        results.sort(key=lambda m: m.effective_confidence, reverse=True)
        return results

    def evict_person(self, person_id: str) -> int:
        """Immediately remove all session body embeddings for person_id."""
        with self._lock:
            removed = len(self._entries.pop(person_id, []))
            return removed

    def prune_expired(self, *, ts: float, ttl_s: float) -> int:
        """Remove entries older than ttl_s relative to ts."""
        removed = 0
        with self._lock:
            for person_id in list(self._entries.keys()):
                kept = [e for e in self._entries[person_id] if (ts - e.last_face_ts) <= ttl_s]
                removed += len(self._entries[person_id]) - len(kept)
                if kept:
                    self._entries[person_id] = kept
                else:
                    del self._entries[person_id]
        return removed

    def count(self) -> int:
        """Total stored ephemeral body templates."""
        with self._lock:
            return sum(len(bucket) for bucket in self._entries.values())


class ErasureCoordinator:
    """Atomically evicts a deleted person across all live in-memory indexes & caches."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._hooks: dict[str, Callable[[str], int]] = {}

    def register_hook(self, name: str, callback: Callable[[str], int]) -> None:
        """Register an in-memory cache eviction callback taking person_id -> evicted count."""
        with self._lock:
            self._hooks[name] = callback

    def register_vector_index(self, name: str, index: VectorIndex) -> None:
        """Register a VectorIndex for automatic owner eviction on DELETE /persons/{id}."""
        self.register_hook(name, index.remove_owner)

    def register_body_gallery(self, name: str, gallery: SessionBodyGallery) -> None:
        """Register a SessionBodyGallery for automatic eviction on DELETE /persons/{id}."""
        self.register_hook(name, gallery.evict_person)

    def evict_person(self, person_id: str) -> dict[str, int]:
        """Synchronously evict person_id from all registered live memory structures."""
        with self._lock:
            return {name: cb(person_id) for name, cb in self._hooks.items()}
