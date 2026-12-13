"""Download and verify SentinelTrack ONNX models into models/ via direct HTTPS.

No PyTorch, Ultralytics, or InsightFace packages are required at runtime.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import onnxruntime as ort

DEFAULT_MODELS_DIR = Path("models")
USER_AGENT = "SentinelTrack-ModelSetup/0.1"


@dataclass(frozen=True)
class ModelSpec:
    filename: str
    urls: tuple[str, ...]
    description: str


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        filename="yolo11n.onnx",
        urls=(
            "https://huggingface.co/unileon-robotics/YOLO11-ONNX/resolve/main/dynamic/yolo11n.onnx",
            "https://huggingface.co/aaurelions/yolo11n.onnx/resolve/main/yolo11n.onnx",
            "https://huggingface.co/unileon-robotics/YOLO11-ONNX/resolve/main/yolo11n.onnx",
            "https://huggingface.co/booknerd/yolov11/resolve/main/yolo11n.onnx",
        ),
        description="YOLO11n COCO object detector",
    ),
    ModelSpec(
        filename="yolo11n-pose.onnx",
        urls=(
            "https://huggingface.co/unileon-robotics/YOLO11-ONNX/resolve/main/dynamic/yolo11n-pose.onnx",
            "https://huggingface.co/MikeLud/ObjectDetectionYOLO11-ONNX/resolve/main/yolo11n-pose.onnx",
            "https://huggingface.co/unileon-robotics/YOLO11-ONNX/resolve/main/yolo11n-pose.onnx",
        ),
        description="YOLO11n-pose 17-keypoint pose estimator",
    ),
    ModelSpec(
        filename="osnet_x0_25.onnx",
        urls=(
            "https://huggingface.co/anriha/osnet_x0_25_msmt17/resolve/main/osnet_x0_25_msmt17.onnx",
            "https://huggingface.co/kornia/osnet/resolve/main/osnet_x0_25_msmt17.onnx",
        ),
        description="OSNet x0.25 512-d body Re-ID model",
    ),
    ModelSpec(
        filename="mobileclip_s0_image.onnx",
        urls=(
            "https://huggingface.co/Xenova/mobileclip_s0/resolve/main/onnx/vision_model.onnx",
            "https://huggingface.co/Xenova/mobileclip_s0/resolve/main/onnx/vision_model_int8.onnx",
            "https://huggingface.co/felixhrdyn/mobileclip2-s0-onnx/resolve/main/vision_model.onnx",
        ),
        description="MobileCLIP-S0 512-d image encoder",
    ),
)

BUFFALO_SC_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip"


def _download_bytes(url: str, *, timeout_s: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.read()


def _download_to_file(url: str, dest: Path, *, timeout_s: int = 180) -> None:
    tmp_path = dest.with_suffix(".tmp")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp, tmp_path.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            out.write(chunk)
    tmp_path.replace(dest)


def _inspect_onnx(path: Path) -> dict[str, object]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    return {
        "file": path.name,
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "inputs": [{"name": i.name, "shape": i.shape, "type": i.type} for i in sess.get_inputs()],
        "outputs": [{"name": o.name, "shape": o.shape, "type": o.type} for o in sess.get_outputs()],
    }


def setup_buffalo_sc(models_dir: Path, *, force: bool = False) -> list[dict[str, object]]:
    det_path = models_dir / "det_500m.onnx"
    rec_path = models_dir / "w600k_mbf.onnx"
    if not force and det_path.exists() and rec_path.exists():
        return [_inspect_onnx(det_path), _inspect_onnx(rec_path)]

    print(f"Downloading buffalo_sc.zip from {BUFFALO_SC_URL} ...")
    zip_bytes = _download_bytes(BUFFALO_SC_URL)
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = zf.namelist()
        for target_name in ("det_500m.onnx", "w600k_mbf.onnx"):
            matched = [n for n in names if n.endswith(target_name)]
            if not matched:
                raise RuntimeError(f"Expected '{target_name}' inside buffalo_sc.zip, found {names}")
            out_path = models_dir / target_name
            out_path.write_bytes(zf.read(matched[0]))
            print(f"Extracted {out_path}")
    return [_inspect_onnx(det_path), _inspect_onnx(rec_path)]


def setup_single_model(spec: ModelSpec, models_dir: Path, *, force: bool = False) -> dict[str, object]:
    dest = models_dir / spec.filename
    if not force and dest.exists():
        try:
            return _inspect_onnx(dest)
        except (OSError, RuntimeError, ValueError):
            dest.unlink(missing_ok=True)

    last_err: Exception | None = None
    for url in spec.urls:
        try:
            print(f"Downloading {spec.filename} from {url} ...")
            _download_to_file(url, dest)
            info = _inspect_onnx(dest)
            print(f"Verified {spec.filename} ({info['size_mb']} MB)")
            return info
        except (urllib.error.URLError, TimeoutError, OSError, RuntimeError) as exc:
            last_err = exc
            dest.unlink(missing_ok=True)
            print(f"  Candidate failed ({url}): {exc}", file=sys.stderr)

    raise RuntimeError(f"Failed to download and verify {spec.filename}: {last_err}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download and verify SentinelTrack ONNX models")
    parser.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR), help="Target models folder")
    parser.add_argument("--force", action="store_true", help="Re-download existing ONNX files")
    args = parser.parse_args(argv)

    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    manifest: list[dict[str, object]] = []
    manifest.extend(setup_buffalo_sc(models_dir, force=args.force))
    for spec in MODEL_SPECS:
        manifest.append(setup_single_model(spec, models_dir, force=args.force))

    manifest_path = models_dir / "models_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Fetch MobileCLIP preprocessor_config.json if available for exact mean/std
    prep_path = models_dir / "mobileclip_preprocess.json"
    if args.force or not prep_path.exists():
        try:
            prep_bytes = _download_bytes(
                "https://huggingface.co/Xenova/mobileclip_s0/resolve/main/preprocessor_config.json",
                timeout_s=30,
            )
            prep_path.write_bytes(prep_bytes)
        except (urllib.error.URLError, TimeoutError, OSError):
            pass

    print("\nAll ONNX models verified:")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
