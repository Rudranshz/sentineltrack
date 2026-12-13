"""Vision model interfaces and embedding normalization utilities."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

DEFAULT_EMBEDDING_DIM = 512


class ModelLoadError(RuntimeError):
    """Raised when required ONNX model files are missing or fail to initialize."""


def normalize_embedding(vector: np.ndarray, dim: int = DEFAULT_EMBEDDING_DIM) -> np.ndarray:
    """Validate embedding dimension and return an L2-normalized float32 vector."""
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    if arr.shape != (dim,):
        raise ValueError(f"Expected embedding shape ({dim},), got {arr.shape}")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValueError("Cannot L2-normalize a zero-norm embedding vector")
    return arr / norm


@runtime_checkable
class ImageEmbedder(Protocol):
    """Abstract interface for 512-d asset visual signature & zone crop embedders.

    Allows swapping MobileCLIP-S0 ONNX with a lightweight ONNX CNN fallback
    without touching tracking, matching, or home-zone occupancy logic.
    """

    @property
    def dim(self) -> int: ...

    @property
    def backend_name(self) -> str: ...

    def embed_image(self, image_bgr: np.ndarray) -> np.ndarray:
        """Compute an L2-normalized 512-d float32 vector for a BGR image crop."""
        ...

    def embed_text(self, query: str) -> np.ndarray | None:
        """Compute a 512-d text vector when supported (e.g., MobileCLIP), else None."""
        ...


@runtime_checkable
class FaceEmbedder(Protocol):
    """Abstract interface for 512-d face detection & embedding."""

    @property
    def dim(self) -> int: ...

    def embed_face(self, image_bgr: np.ndarray) -> tuple[np.ndarray, float] | None:
        """Return (512-d L2-normalized embedding, detection_score) or None if no face."""
        ...


@runtime_checkable
class BodyReIDEmbedder(Protocol):
    """Abstract interface for 512-d person body Re-ID fallback."""

    @property
    def dim(self) -> int: ...

    def embed_body(self, person_crop_bgr: np.ndarray) -> np.ndarray:
        """Compute an L2-normalized 512-d body appearance vector."""
        ...
