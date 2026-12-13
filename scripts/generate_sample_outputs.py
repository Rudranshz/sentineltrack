"""Replay 2 theft clips end-to-end and export verified evidence packs into sample_outputs/."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eval.evaluate import FixtureBoxDetector, FixturePoseEstimator, _register_manifest_entities
from eval.schema import EvalDatasetManifest
from sentineltrack.clock import VideoPTSClock
from sentineltrack.config import load_settings
from sentineltrack.evidence.builder import sha256_file
from sentineltrack.main import build_runtime


def _verify_pack_dir(ev_dir: Path) -> dict[str, Any]:
    manifest_path = ev_dir / "manifest.sha256"
    if not manifest_path.exists():
        return {"verified": False, "reason": "manifest.sha256 missing"}
    checked = 0
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", maxsplit=1)
        target = ev_dir / rel
        if not target.exists() or sha256_file(target) != digest:
            return {"verified": False, "failed_file": rel}
        checked += 1
    return {
        "verified": True,
        "checked_files": checked,
        "has_clip": (ev_dir / "clip.mp4").exists(),
        "has_pdf": (ev_dir / "report.pdf").exists(),
        "has_html": (ev_dir / "report.html").exists(),
    }


def generate_sample_outputs(
    *,
    dataset_dir: Path = Path("eval/dataset"),
    out_dir: Path = Path("sample_outputs"),
    models_dir: Path = Path("models"),
) -> dict[str, Any]:
    """Replay bag concealment and handover carry-out clips end-to-end with verified packs."""
    manifest = EvalDatasetManifest.load(dataset_dir / "manifest.json")
    scenarios = [
        (
            "clip_bag_concealment_01",
            "incident_01_bag_concealment",
            datetime(2026, 12, 12, 15, 0, 0, tzinfo=UTC),
        ),
        (
            "clip_carry_out_handover_01",
            "incident_02_carry_out_handover",
            # After-hours (22:15) demonstrates ROLE_OR_TIME_RULE (+15) elevating handover to CRITICAL
            datetime(2026, 12, 12, 22, 15, 0, tzinfo=UTC),
        ),
    ]

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    alerts_out = out_dir / "alerts"
    alerts_out.mkdir(parents=True, exist_ok=True)

    summary_packs: list[dict[str, Any]] = []
    smtp_files_copied: list[str] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for clip_id, folder_name, start_dt in scenarios:
            clip = next(c for c in manifest.clips if c.clip_id == clip_id)
            run_tmp = tmp_dir / folder_name
            cfg = load_settings(
                config_dir=ROOT_DIR / "configs",
                data_dir_override=run_tmp / "data",
                models_dir_override=models_dir,
                require_real_models=True,
                sync_embeddings=True,
                accelerated=True,
            )
            cfg.app.log_dir = run_tmp / "logs"
            cfg.app.mock_smtp_dir = run_tmp / "logs" / "mock_smtp"
            cfg.app.webhook_log_dir = run_tmp / "logs" / "webhooks"
            cfg.app.mailhog_enabled = False

            clock = VideoPTSClock(base_dt=start_dt)
            frames_by_idx = {f.frame_idx: f for f in clip.frames}
            det = FixtureBoxDetector(frames_by_idx) if clip.synthetic_fixture else None
            pose = FixturePoseEstimator(frames_by_idx) if clip.synthetic_fixture else None
            rt = build_runtime(settings=cfg, clock=clock, detector=det, pose_estimator=pose)

            try:
                _register_manifest_entities(rt, manifest, dataset_dir)
                pipeline = rt.build_camera_pipeline(clip.camera_id)
                cap = cv2.VideoCapture(str(dataset_dir / clip.video_path))
                if not cap.isOpened():
                    raise RuntimeError(f"Could not open {clip.video_path}")
                f_idx = 0
                try:
                    while True:
                        ok, frm = cap.read()
                        if not ok or frm is None:
                            break
                        clock.set_frame(f_idx, clip.fps)
                        if det is not None:
                            det.set_frame_idx(f_idx)
                        if pose is not None:
                            pose.set_frame_idx(f_idx)
                        pipeline.process_frame(frm, frame_idx=f_idx, ts=clock.now_ts())
                        f_idx += 1
                finally:
                    cap.release()

                built_dirs = rt.evidence_builder.flush_pending(wait=True)
                if not built_dirs:
                    raise RuntimeError(f"No evidence pack produced for {clip_id}")
                src_ev_dir = built_dirs[0]
                dest_dir = out_dir / folder_name
                shutil.copytree(src_ev_dir, dest_dir)
                verify_info = _verify_pack_dir(dest_dir)
                if not verify_info.get("verified"):
                    raise RuntimeError(f"Sample pack failed SHA-256 verification: {verify_info}")

                # Copy mock-SMTP .eml / .json outputs into sample_outputs/alerts/
                for mail_file in sorted(cfg.app.mock_smtp_dir.glob("*")):
                    dest_mail = alerts_out / f"{folder_name}_{mail_file.name}"
                    shutil.copy2(mail_file, dest_mail)
                    smtp_files_copied.append(dest_mail.as_posix())

                inc_meta = json.loads((dest_dir / "incident.json").read_text(encoding="utf-8"))
                summary_packs.append(
                    {
                        "folder": dest_dir.as_posix(),
                        "clip_id": clip_id,
                        "incident_id": inc_meta["id"],
                        "severity": inc_meta["severity"],
                        "threat_score": inc_meta["threat_score"],
                        "primary_actor": inc_meta["identity_card"]["display_name"],
                        "handover_chain": inc_meta.get("handover_chain", []),
                        "verification": verify_info,
                    }
                )
            finally:
                rt.evidence_builder.shutdown()
                rt.webhook_dispatcher.stop()
                rt.embedding_executor.stop()
                rt.db.close()

    summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "packs": summary_packs,
        "mock_smtp_outputs": smtp_files_copied,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    summary = generate_sample_outputs()
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
