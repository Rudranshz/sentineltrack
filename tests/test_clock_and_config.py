"""Tests for configuration loading and WallClock / VideoPTSClock determinism."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from sentineltrack.clock import VideoPTSClock, WallClock, create_clock
from sentineltrack.config import load_settings


def test_load_yaml_configs_and_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAILHOG_ENABLED", "true")
    monkeypatch.setenv("SENTINEL_SYNC_EMBEDDINGS", "true")
    settings = load_settings(
        config_dir="configs",
        data_dir_override=tmp_path / "custom_data",
    )
    assert settings.app.mailhog_enabled is True
    assert settings.pipeline.sync_embeddings is True
    assert settings.pipeline.embedding_dim == 512
    assert settings.threat.missing_floor == 75
    assert settings.threat.severity_thresholds["critical_min"] == 71
    assert settings.app.db_path == tmp_path / "custom_data" / "sentineltrack.db"
    assert len(settings.cameras) >= 1


def test_video_pts_clock_advances_deterministically() -> None:
    base = datetime(2026, 12, 12, 20, 59, 45, tzinfo=UTC)
    clock = create_clock(accelerated=True, base_dt=base)
    assert isinstance(clock, VideoPTSClock)
    assert clock.mode == "video_pts"

    start_ts = clock.now_ts()
    clock.set_frame(frame_idx=300, source_fps=10.0)
    assert clock.now_ts() - start_ts == pytest.approx(30.0)
    assert clock.now_dt().hour == 21

    clock.advance(5.5)
    assert clock.now_ts() - start_ts == pytest.approx(35.5)


def test_video_pts_clock_rejects_negative_values() -> None:
    clock = VideoPTSClock()
    with pytest.raises(ValueError):
        clock.set_pts(-1.0)
    with pytest.raises(ValueError):
        clock.set_frame(-1, 10.0)
    with pytest.raises(ValueError):
        clock.set_frame(10, 0.0)
    with pytest.raises(ValueError):
        clock.advance(-0.5)


def test_wall_clock_mode() -> None:
    clock = create_clock(accelerated=False)
    assert isinstance(clock, WallClock)
    assert clock.mode == "wall"
    assert clock.now_ts() > 0
