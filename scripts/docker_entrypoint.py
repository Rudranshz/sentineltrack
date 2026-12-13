"""Container startup entrypoint that auto-bootstraps missing ONNX models on fresh clones."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.setup_models import main as setup_models_main

REQUIRED_MODELS: tuple[str, ...] = (
    "det_500m.onnx",
    "w600k_mbf.onnx",
    "yolo11n.onnx",
    "yolo11n-pose.onnx",
    "osnet_x0_25.onnx",
    "mobileclip_s0_image.onnx",
)


def _parse_bool_env(raw: str | None, *, default: bool = True) -> bool:
    if raw is None:
        return default
    norm = raw.strip().lower()
    if norm in {"1", "true", "yes", "on"}:
        return True
    if norm in {"0", "false", "no", "off"}:
        return False
    return default


def missing_required_models(models_dir: Path) -> list[str]:
    """Return required ONNX filenames absent or empty inside models_dir."""
    missing: list[str] = []
    for fname in REQUIRED_MODELS:
        fpath = models_dir / fname
        if not fpath.exists() or fpath.stat().st_size == 0:
            missing.append(fname)
    return missing


def ensure_models_bootstrapped(
    models_dir: Path | None = None,
    *,
    require_real_models: bool | None = None,
    setup_runner: Callable[[list[str]], int] | None = None,
) -> list[str]:
    """Verify required ONNX models exist; download via setup_models.py if missing."""
    resolved_dir = Path(
        models_dir if models_dir is not None else (os.getenv("SENTINEL_MODELS_DIR") or "models")
    )
    enforce_real = (
        require_real_models
        if require_real_models is not None
        else _parse_bool_env(os.getenv("SENTINEL_REQUIRE_REAL_MODELS"), default=True)
    )
    missing = missing_required_models(resolved_dir)
    if not missing or not enforce_real:
        return []

    print(
        f"Missing required ONNX models in '{resolved_dir}': {missing}. "
        "Bootstrapping via scripts/setup_models.py..."
    )
    resolved_dir.mkdir(parents=True, exist_ok=True)
    runner = setup_runner or setup_models_main
    exit_code = runner(["--models-dir", str(resolved_dir)])
    if exit_code != 0:
        raise RuntimeError(f"Model setup failed with exit code {exit_code}")

    still_missing = missing_required_models(resolved_dir)
    if still_missing:
        raise RuntimeError(
            f"Required ONNX models still missing after setup_models: {still_missing}"
        )
    return missing


def main(argv: list[str] | None = None) -> int:
    """Bootstrap models if missing and launch python -m sentineltrack.main."""
    args = sys.argv[1:] if argv is None else argv
    ensure_models_bootstrapped()

    cmd = [sys.executable, "-m", "sentineltrack.main", *args]
    if os.name == "nt":
        return subprocess.run(cmd, check=False).returncode
    os.execvp(sys.executable, cmd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
