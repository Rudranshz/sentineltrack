"""Metric calculators for all 6 SentinelTrack evaluation rubric dimensions."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any


def bbox_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Compute 2D Intersection-over-Union for two xyxy bounding boxes."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1e-6, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return float(inter / max(1e-6, area_a + area_b - inter))


@dataclass(frozen=True)
class BoxSample:
    frame_idx: int
    label_id: str  # asset_id or class_name
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float = 1.0


@dataclass(frozen=True)
class DetectionMetricsResult:
    map_50: float
    precision: float
    recall: float
    tp: int
    fp: int
    fn: int
    per_asset: dict[str, dict[str, float]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_average_precision(recalls: list[float], precisions: list[float]) -> float:
    """Compute COCO/VOC all-point interpolated Average Precision from ordered P-R pairs."""
    if not recalls or not precisions:
        return 0.0
    mrec = [0.0, *recalls, 1.0]
    mpre = [0.0, *precisions, 0.0]
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    ap = 0.0
    for i in range(len(mrec) - 1):
        if mrec[i + 1] != mrec[i]:
            ap += (mrec[i + 1] - mrec[i]) * mpre[i + 1]
    return float(ap)


def compute_detection_metrics(
    gt_boxes: list[BoxSample],
    pred_boxes: list[BoxSample],
    *,
    iou_thresh: float = 0.5,
) -> DetectionMetricsResult:
    """Compute mAP@0.5 plus overall and per-asset Precision & Recall."""
    labels = sorted({b.label_id for b in gt_boxes} | {b.label_id for b in pred_boxes})
    per_asset: dict[str, dict[str, float]] = {}
    aps: list[float] = []
    tot_tp = 0
    tot_fp = 0
    tot_fn = 0

    for lbl in labels:
        gt_lbl = [g for g in gt_boxes if g.label_id == lbl]
        pred_lbl = sorted(
            [p for p in pred_boxes if p.label_id == lbl],
            key=lambda p: p.confidence,
            reverse=True,
        )
        gt_by_frame: dict[int, list[BoxSample]] = {}
        for g in gt_lbl:
            gt_by_frame.setdefault(g.frame_idx, []).append(g)

        matched_gt: set[tuple[int, int]] = set()
        tps_flags: list[int] = []
        fps_flags: list[int] = []

        for pred in pred_lbl:
            cands = gt_by_frame.get(pred.frame_idx, [])
            best_j = -1
            best_iou = iou_thresh - 1e-9
            for j, gt in enumerate(cands):
                if (pred.frame_idx, j) in matched_gt:
                    continue
                iou = bbox_iou(pred.bbox_xyxy, gt.bbox_xyxy)
                if iou >= iou_thresh and iou > best_iou:
                    best_iou = iou
                    best_j = j
            if best_j >= 0:
                matched_gt.add((pred.frame_idx, best_j))
                tps_flags.append(1)
                fps_flags.append(0)
            else:
                tps_flags.append(0)
                fps_flags.append(1)

        tp = sum(tps_flags)
        fp = sum(fps_flags)
        fn = len(gt_lbl) - tp
        tot_tp += tp
        tot_fp += fp
        tot_fn += fn

        prec_curve: list[float] = []
        rec_curve: list[float] = []
        cum_tp = 0
        cum_fp = 0
        denom_gt = max(1, len(gt_lbl))
        for t_f, f_f in zip(tps_flags, fps_flags, strict=True):
            cum_tp += t_f
            cum_fp += f_f
            prec_curve.append(cum_tp / max(1, cum_tp + cum_fp))
            rec_curve.append(cum_tp / denom_gt)

        ap = compute_average_precision(rec_curve, prec_curve) if gt_lbl else 0.0
        if gt_lbl:
            aps.append(ap)
        per_asset[lbl] = {
            "ap_50": round(ap, 4),
            "precision": round(tp / max(1, tp + fp), 4) if (tp + fp) > 0 else 0.0,
            "recall": round(tp / max(1, tp + fn), 4) if (tp + fn) > 0 else 0.0,
            "tp": float(tp),
            "fp": float(fp),
            "fn": float(fn),
        }

    overall_p = tot_tp / max(1, tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
    overall_r = tot_tp / max(1, tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0.0
    map_50 = sum(aps) / len(aps) if aps else 0.0
    return DetectionMetricsResult(
        map_50=round(map_50, 4),
        precision=round(overall_p, 4),
        recall=round(overall_r, 4),
        tp=tot_tp,
        fp=tot_fp,
        fn=tot_fn,
        per_asset=per_asset,
    )


@dataclass(frozen=True)
class TrackObs:
    frame_idx: int
    track_id: int
    bbox_xyxy: tuple[float, float, float, float]


@dataclass(frozen=True)
class TrackingMetricsResult:
    idf1: float
    idp: float
    idr: float
    id_switches: int
    idsw_per_min: float
    evaluated_minutes: float
    idsw_events: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_tracking_metrics(
    gt_tracks: list[TrackObs],
    pred_tracks: list[TrackObs],
    *,
    duration_s: float,
    iou_thresh: float = 0.5,
) -> TrackingMetricsResult:
    """Compute MOT IDF1 and ID switches / minute across multi-frame object/person tracks."""
    gt_by_frame: dict[int, list[TrackObs]] = {}
    pred_by_frame: dict[int, list[TrackObs]] = {}
    for g in gt_tracks:
        gt_by_frame.setdefault(g.frame_idx, []).append(g)
    for p in pred_tracks:
        pred_by_frame.setdefault(p.frame_idx, []).append(p)

    all_frames = sorted(set(gt_by_frame.keys()) | set(pred_by_frame.keys()))
    pair_overlap: dict[tuple[int, int], int] = {}
    prev_pred_for_gt: dict[int, int] = {}
    id_switches = 0
    idsw_events: list[dict[str, Any]] = []

    for f_idx in all_frames:
        gts = gt_by_frame.get(f_idx, [])
        preds = pred_by_frame.get(f_idx, [])
        if not gts or not preds:
            continue

        pairs: list[tuple[float, int, int]] = []
        for gi, g in enumerate(gts):
            for pi, p in enumerate(preds):
                iou = bbox_iou(g.bbox_xyxy, p.bbox_xyxy)
                if iou >= iou_thresh:
                    pairs.append((iou, gi, pi))
        pairs.sort(key=lambda item: item[0], reverse=True)

        used_g: set[int] = set()
        used_p: set[int] = set()
        for iou, gi, pi in pairs:
            if gi in used_g or pi in used_p:
                continue
            used_g.add(gi)
            used_p.add(pi)
            g_id = gts[gi].track_id
            p_id = preds[pi].track_id
            pair_overlap[(g_id, p_id)] = pair_overlap.get((g_id, p_id), 0) + 1
            if g_id in prev_pred_for_gt and prev_pred_for_gt[g_id] != p_id:
                id_switches += 1
                idsw_events.append(
                    {
                        "frame_idx": f_idx,
                        "gt_track_id": g_id,
                        "prev_pred_track_id": prev_pred_for_gt[g_id],
                        "new_pred_track_id": p_id,
                        "iou": round(iou, 3),
                    }
                )
            prev_pred_for_gt[g_id] = p_id

    # Global 1-to-1 GT <-> Pred ID mapping maximizing IDTP
    sorted_pairs = sorted(pair_overlap.items(), key=lambda kv: kv[1], reverse=True)
    assigned_g: set[int] = set()
    assigned_p: set[int] = set()
    idtp = 0
    for (g_id, p_id), cnt in sorted_pairs:
        if g_id not in assigned_g and p_id not in assigned_p:
            assigned_g.add(g_id)
            assigned_p.add(p_id)
            idtp += cnt

    total_gt = len(gt_tracks)
    total_pred = len(pred_tracks)
    idp = idtp / total_pred if total_pred > 0 else (1.0 if total_gt == 0 else 0.0)
    idr = idtp / total_gt if total_gt > 0 else (1.0 if total_pred == 0 else 0.0)
    idf1 = (2 * idtp) / (total_gt + total_pred) if (total_gt + total_pred) > 0 else 1.0
    mins = max(1e-6, duration_s / 60.0)
    return TrackingMetricsResult(
        idf1=round(idf1, 4),
        idp=round(idp, 4),
        idr=round(idr, 4),
        id_switches=id_switches,
        idsw_per_min=round(id_switches / mins, 3),
        evaluated_minutes=round(duration_s / 60.0, 4),
        idsw_events=idsw_events,
    )


@dataclass(frozen=True)
class FaceMetricsResult:
    target_fmr: float
    calibrated_threshold: float
    tmr_at_target_fmr: float
    operating_threshold: float
    operating_tmr: float
    operating_fmr_pairwise: float
    impostor_fmr: float
    closed_set_misid_rate: float
    pct_correct_unknown: float
    genuine_count: int
    impostor_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_face_verification_metrics(
    genuine_scores: list[float],
    impostor_scores: list[float],
    unknown_correctly_rejected: list[bool],
    *,
    target_fmr: float = 0.01,
    operating_threshold: float = 0.48,
    impostor_false_accepts: int = 0,
    impostor_total: int = 0,
    closed_set_misids: int = 0,
    closed_set_total: int = 0,
) -> FaceMetricsResult:
    """Compute TMR @ target FMR, raw pairwise FMR vs gated pipeline FMR/mis-ID rates, and % Unknown."""
    n_gen = len(genuine_scores)
    n_imp = len(impostor_scores)

    if n_imp > 0:
        sorted_imp = sorted(impostor_scores, reverse=True)
        allowed_fa = math.floor(target_fmr * n_imp)
        if allowed_fa == 0:
            tau_cal = min(1.0, sorted_imp[0] + 1e-4)
        else:
            tau_cal = sorted_imp[min(allowed_fa, n_imp - 1)]
    else:
        tau_cal = operating_threshold

    tmr_cal = (
        sum(1 for s in genuine_scores if s >= tau_cal) / n_gen if n_gen > 0 else 0.0
    )
    op_tmr = (
        sum(1 for s in genuine_scores if s >= operating_threshold) / n_gen
        if n_gen > 0
        else 0.0
    )
    op_fmr_pairwise = (
        sum(1 for s in impostor_scores if s >= operating_threshold) / n_imp
        if n_imp > 0
        else 0.0
    )
    imp_fmr = (impostor_false_accepts / impostor_total) if impostor_total > 0 else 0.0
    misid_rate = (closed_set_misids / closed_set_total) if closed_set_total > 0 else 0.0
    pct_unk = (
        sum(1 for ok in unknown_correctly_rejected if ok) / len(unknown_correctly_rejected)
        if unknown_correctly_rejected
        else 1.0
    )
    return FaceMetricsResult(
        target_fmr=target_fmr,
        calibrated_threshold=round(float(tau_cal), 4),
        tmr_at_target_fmr=round(float(tmr_cal), 4),
        operating_threshold=operating_threshold,
        operating_tmr=round(float(op_tmr), 4),
        operating_fmr_pairwise=round(float(op_fmr_pairwise), 4),
        impostor_fmr=round(float(imp_fmr), 4),
        closed_set_misid_rate=round(float(misid_rate), 4),
        pct_correct_unknown=round(float(pct_unk), 4),
        genuine_count=n_gen,
        impostor_count=n_imp,
    )


@dataclass(frozen=True)
class EventSample:
    event_type: str
    asset_id: str
    ts_s: float


@dataclass(frozen=True)
class EventMetricsResult:
    tolerance_s: float
    overall_precision: float
    overall_recall: float
    overall_f1: float
    per_event: dict[str, dict[str, float]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_event_f1_metrics(
    gt_events: list[EventSample],
    pred_events: list[EventSample],
    *,
    tolerance_s: float = 2.0,
    event_types: tuple[str, ...] = (
        "PICKED_UP",
        "PLACED_IN_BAG",
        "CARRIED_OUT_OF_ZONE",
    ),
) -> EventMetricsResult:
    """Compute Precision, Recall, and F1 per HOI event type within +/- tolerance_s."""
    per_event: dict[str, dict[str, float]] = {}
    tot_tp = 0
    tot_fp = 0
    tot_fn = 0

    for etype in event_types:
        gts = sorted([g for g in gt_events if g.event_type == etype], key=lambda x: x.ts_s)
        preds = sorted([p for p in pred_events if p.event_type == etype], key=lambda x: x.ts_s)

        pairs: list[tuple[float, int, int]] = []
        for gi, g in enumerate(gts):
            for pi, p in enumerate(preds):
                if g.asset_id != p.asset_id:
                    continue
                diff = abs(p.ts_s - g.ts_s)
                if diff <= tolerance_s:
                    pairs.append((diff, gi, pi))
        pairs.sort(key=lambda item: item[0])

        matched_g: set[int] = set()
        matched_p: set[int] = set()
        for _diff, gi, pi in pairs:
            if gi not in matched_g and pi not in matched_p:
                matched_g.add(gi)
                matched_p.add(pi)

        tp = len(matched_g)
        fp = len(preds) - tp
        fn = len(gts) - tp
        tot_tp += tp
        tot_fp += fp
        tot_fn += fn

        prec = tp / max(1, tp + fp) if (tp + fp) > 0 else (1.0 if not gts else 0.0)
        rec = tp / max(1, tp + fn) if (tp + fn) > 0 else (1.0 if not preds else 0.0)
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        per_event[etype] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "tp": float(tp),
            "fp": float(fp),
            "fn": float(fn),
        }

    overall_p = tot_tp / max(1, tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
    overall_r = tot_tp / max(1, tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0.0
    overall_f1 = (
        (2 * overall_p * overall_r) / (overall_p + overall_r)
        if (overall_p + overall_r) > 0
        else 0.0
    )
    return EventMetricsResult(
        tolerance_s=tolerance_s,
        overall_precision=round(overall_p, 4),
        overall_recall=round(overall_r, 4),
        overall_f1=round(overall_f1, 4),
        per_event=per_event,
    )


@dataclass(frozen=True)
class TheftAlertMetricsResult:
    true_alerts: int
    missed_thefts: int
    false_alerts_observed: int
    raw_normal_duration_s: float
    evaluated_normal_hours: float
    false_alerts_per_hour: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_theft_alert_metrics(
    *,
    true_alerts: int,
    missed_thefts: int,
    false_alerts_observed: int,
    raw_normal_duration_s: float,
) -> TheftAlertMetricsResult:
    """Compute theft detection recall counts and unscaled false alerts per hour."""
    raw_h = raw_normal_duration_s / 3600.0
    false_rate = false_alerts_observed / raw_h if raw_h > 0.0 else 0.0
    return TheftAlertMetricsResult(
        true_alerts=true_alerts,
        missed_thefts=missed_thefts,
        false_alerts_observed=false_alerts_observed,
        raw_normal_duration_s=round(raw_normal_duration_s, 3),
        evaluated_normal_hours=round(raw_h, 6),
        false_alerts_per_hour=round(false_rate, 4),
    )
