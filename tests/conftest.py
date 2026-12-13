"""Shared pytest fixtures for Phase 0 tests."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from sentineltrack.clock import VideoPTSClock
from sentineltrack.config import SentinelSettings, load_settings
from sentineltrack.main import AppRuntime, build_runtime


@pytest.fixture()
def tmp_settings(tmp_path: Path) -> SentinelSettings:
    """Isolated settings pointing storage and logs at pytest tmp_path."""
    settings = load_settings(
        config_dir=Path("configs"),
        data_dir_override=tmp_path / "data",
        models_dir_override=tmp_path / "no_models",
        require_real_models=False,
        sync_embeddings=True,
        accelerated=True,
    )
    settings.app.log_dir = tmp_path / "logs"
    settings.app.mock_smtp_dir = tmp_path / "logs" / "mock_smtp"
    settings.app.mailhog_enabled = False
    settings.ensure_directories()
    return settings


@pytest.fixture()
def pts_clock() -> VideoPTSClock:
    """Deterministic video-PTS clock starting at a fixed UTC timestamp."""
    return VideoPTSClock(base_dt=datetime(2026, 12, 12, 10, 0, 0, tzinfo=UTC))


@pytest.fixture()
def runtime(tmp_settings: SentinelSettings, pts_clock: VideoPTSClock) -> Iterator[AppRuntime]:
    """Initialized AppRuntime using isolated temporary storage."""
    rt = build_runtime(settings=tmp_settings, clock=pts_clock)
    try:
        yield rt
    finally:
        rt.db.close()


def make_unit_vector(seed: int, dim: int = 512) -> np.ndarray:
    """Generate a reproducible L2-normalized float32 vector."""
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=(dim,)).astype(np.float32)
    return vec / np.linalg.norm(vec)
