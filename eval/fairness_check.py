"""Stratified privacy & face-recognition fairness audit using real SCRFD + ArcFace ONNX."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eval.schema import EvalDatasetManifest
from sentineltrack.config import load_settings
from sentineltrack.storage.vector_index import VectorIndex
from sentineltrack.vision.embedders import ScrfdArcFaceEmbedder


def _aggregate_slice_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {
            "count": 0,
            "face_detected_rate": 0.0,
            "tmr": 0.0,
            "fmr": 0.0,
            "pct_unknown": 0.0,
            "lookalike_margin_rejection_rate": 0.0,
        }

    genuine = [r for r in records if not r["is_impostor"]]
    impostors = [r for r in records if r["is_impostor"]]

    det_ok = sum(1 for r in records if r["face_detected"]) / n
    tmr = (
        sum(1 for r in genuine if r["accepted_person"] == r["expected_person"]) / len(genuine)
        if genuine
        else 1.0
    )
    impostor_false_accepts = sum(
        1 for r in impostors if r["accepted_person"] is not None
    )
    false_accepts = sum(
        1 for r in records if r["accepted_person"] is not None and r["accepted_person"] != r["expected_person"]
    )
    non_match_trials = len(impostors) + max(0, sum(int(r["non_match_comparisons"]) for r in genuine))
    pairwise_false_matches = sum(int(r["false_above_count"]) for r in records)
    fmr = (
        pairwise_false_matches / non_match_trials
        if non_match_trials > 0
        else 0.0
    )
    impostor_fmr = impostor_false_accepts / len(impostors) if impostors else 0.0
    sample_false_id_rate = false_accepts / n
    pct_unknown = sum(1 for r in records if r["accepted_person"] is None) / n
    above_thresh = [r for r in records if r["s1"] >= r["face_threshold"]]
    lookalike_rej = (
        sum(1 for r in above_thresh if r["margin_rejected"]) / len(above_thresh)
        if above_thresh
        else 0.0
    )
    return {
        "count": n,
        "genuine_count": len(genuine),
        "impostor_count": len(impostors),
        "face_detected_rate": round(det_ok, 4),
        "tmr": round(tmr, 4),
        "fmr": round(fmr, 4),
        "impostor_fmr": round(impostor_fmr, 4),
        "closed_set_misid_rate": round(sample_false_id_rate, 4),
        "pct_unknown": round(pct_unknown, 4),
        "lookalike_margin_rejection_rate": round(lookalike_rej, 4),
    }


def run_fairness_audit(
    *,
    dataset_dir: Path = Path("eval/dataset"),
    models_dir: Path = Path("models"),
    out_json: Path = Path("eval/fairness_report.json"),
    face_threshold: float | None = None,
    margin_delta: float | None = None,
) -> dict[str, Any]:
    """Run real det_500m.onnx + w600k_mbf.onnx across stratified lighting/angle/subgroup slices."""
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Fairness manifest not found: {manifest_path}")
    manifest = EvalDatasetManifest.load(manifest_path)

    det_path = models_dir / "det_500m.onnx"
    rec_path = models_dir / "w600k_mbf.onnx"
    if not det_path.exists() or not rec_path.exists():
        raise FileNotFoundError(
            f"Real face ONNX models required at {det_path} and {rec_path}"
        )

    cfg = load_settings(config_dir=ROOT_DIR / "configs")
    tau = face_threshold if face_threshold is not None else cfg.thresholds.face_match_threshold
    delta = margin_delta if margin_delta is not None else cfg.thresholds.face_margin_delta

    embedder = ScrfdArcFaceEmbedder(
        det_onnx_path=det_path,
        rec_onnx_path=rec_path,
        dim=cfg.pipeline.embedding_dim,
        intra_threads=cfg.pipeline.embedder_intra_threads,
    )

    std_index = VectorIndex(dim=cfg.pipeline.embedding_dim)
    lookalike_index = VectorIndex(dim=cfg.pipeline.embedding_dim)
    enrolled_keys: set[str] = set()

    for p in manifest.enrolled_persons:
        for rel in p.photo_paths:
            img = cv2.imread(str(dataset_dir / rel))
            if img is None:
                continue
            ext = embedder.embed_face(img)
            if ext is None:
                continue
            vec, _score = ext
            lookalike_index.upsert(owner_id=p.person_key, vector=vec)
            if not p.person_key.endswith("_lookalike"):
                std_index.upsert(owner_id=p.person_key, vector=vec)
                enrolled_keys.add(p.person_key)

    eval_records: list[dict[str, Any]] = []
    lookalike_trials: list[dict[str, Any]] = []

    for sample in manifest.face_slices:
        img = cv2.imread(str(dataset_dir / sample.image_path))
        if img is None:
            continue
        ext = embedder.embed_face(img)
        active_index = lookalike_index if sample.is_lookalike_pair else std_index

        if ext is None:
            rec = {
                "sample_id": sample.sample_id,
                "expected_person": None if sample.is_impostor else sample.person_key,
                "is_impostor": sample.is_impostor,
                "is_lookalike_pair": sample.is_lookalike_pair,
                "lighting": sample.lighting,
                "angle_occlusion": sample.angle_occlusion,
                "subgroup": sample.subgroup,
                "face_detected": False,
                "s1": 0.0,
                "s2": 0.0,
                "margin": 0.0,
                "margin_rejected": False,
                "accepted_person": None,
                "face_threshold": tau,
                "non_match_comparisons": 0,
                "false_above_count": 0,
            }
        else:
            vec, det_score = ext
            matches = active_index.search(vec, top_k=10)
            per_owner: dict[str, float] = {}
            for m in matches:
                per_owner[m.owner_id] = max(per_owner.get(m.owner_id, -1.0), float(m.score))
            ranked = sorted(per_owner.items(), key=lambda kv: kv[1], reverse=True)
            s1_id, s1 = ranked[0] if ranked else (None, 0.0)
            s2 = ranked[1][1] if len(ranked) >= 2 else 0.0
            margin = float(s1 - s2)
            passes_thresh = s1_id is not None and s1 >= tau
            margin_rej = bool(passes_thresh and margin < delta)
            accepted = s1_id if (passes_thresh and not margin_rej) else None

            expected = None if sample.is_impostor else sample.person_key
            other_scores = [sc for pid, sc in per_owner.items() if pid != expected]
            false_above = sum(1 for sc in other_scores if sc >= tau)
            rec = {
                "sample_id": sample.sample_id,
                "expected_person": expected,
                "is_impostor": sample.is_impostor,
                "is_lookalike_pair": sample.is_lookalike_pair,
                "lighting": sample.lighting,
                "angle_occlusion": sample.angle_occlusion,
                "subgroup": sample.subgroup,
                "face_detected": True,
                "det_score": round(float(det_score), 4),
                "s1_candidate": s1_id,
                "s1": round(float(s1), 4),
                "s2": round(float(s2), 4),
                "margin": round(margin, 4),
                "margin_rejected": margin_rej,
                "accepted_person": accepted,
                "face_threshold": tau,
                "non_match_comparisons": len(other_scores),
                "false_above_count": false_above,
            }

        if sample.is_lookalike_pair:
            lookalike_trials.append(rec)
        else:
            eval_records.append(rec)

    by_lighting_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_occ_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_subgroup_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for r in eval_records:
        by_lighting_groups[r["lighting"]].append(r)
        by_occ_groups[r["angle_occlusion"]].append(r)
        if not r["is_impostor"]:
            by_subgroup_groups[r["subgroup"]].append(r)

    by_lighting = {k: _aggregate_slice_stats(v) for k, v in sorted(by_lighting_groups.items())}
    by_occ = {k: _aggregate_slice_stats(v) for k, v in sorted(by_occ_groups.items())}
    by_sub = {k: _aggregate_slice_stats(v) for k, v in sorted(by_subgroup_groups.items())}

    sub_tmrs = [s["tmr"] for s in by_sub.values() if s["genuine_count"] > 0]
    tmr_gap = round(max(sub_tmrs) - min(sub_tmrs), 4) if len(sub_tmrs) >= 2 else 0.0

    # Also evaluate explicit lookalike ambiguity pairs (same + closely similar enrolled pair)
    lookalike_stats = {
        "trials": len(lookalike_trials),
        "candidates_passing_s1_gate": sum(1 for r in lookalike_trials if r["s1"] >= tau),
        "margin_rejected_as_ambiguous": sum(1 for r in lookalike_trials if r["margin_rejected"]),
        "lookalike_margin_rejection_rate": (
            round(
                sum(1 for r in lookalike_trials if r["margin_rejected"])
                / max(1, sum(1 for r in lookalike_trials if r["s1"] >= tau)),
                4,
            )
            if lookalike_trials
            else 0.0
        ),
        "details": lookalike_trials,
    }

    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "models": {
            "face_detector": str(det_path),
            "face_embedder": str(rec_path),
        },
        "gate_thresholds": {
            "face_match_threshold_s1": tau,
            "lookalike_margin_delta": delta,
        },
        "overall": _aggregate_slice_stats(eval_records),
        "by_lighting": by_lighting,
        "by_angle_occlusion": by_occ,
        "by_subgroup": by_sub,
        "max_subgroup_tmr_gap": tmr_gap,
        "lookalike_gate_audit": lookalike_stats,
        "samples": eval_records,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run stratified SCRFD+ArcFace fairness check")
    parser.add_argument("--dataset-dir", default="eval/dataset")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--out-json", default="eval/fairness_report.json")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rep = run_fairness_audit(
        dataset_dir=Path(args.dataset_dir),
        models_dir=Path(args.models_dir),
        out_json=Path(args.out_json),
    )
    print(json.dumps(
        {
            "overall": rep["overall"],
            "by_lighting": rep["by_lighting"],
            "by_angle_occlusion": rep["by_angle_occlusion"],
            "by_subgroup": rep["by_subgroup"],
            "lookalike_gate_audit": {
                k: v for k, v in rep["lookalike_gate_audit"].items() if k != "details"
            },
        },
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
