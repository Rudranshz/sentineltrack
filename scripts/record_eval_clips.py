"""Capture labeled webcam evaluation clips OR generate a deterministic headless fixture dataset."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Ensure project root is importable when run as a script
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eval.schema import (
    AssetBoxGT,
    AssetGT,
    BagBoxGT,
    CheckoutGT,
    EnrolledPersonGT,
    EvalClipGT,
    EvalDatasetManifest,
    FaceSliceSampleGT,
    FrameGT,
    HoiEventGT,
    PersonBoxGT,
)


def render_shaded_portrait(
    *,
    seed: int = 1,
    skin_bgr: tuple[int, int, int] = (160, 185, 225),
    hair_bgr: tuple[int, int, int] = (35, 30, 30),
    eye_dx: int = 27,
    face_rx: int = 66,
    face_ry: int = 88,
    lip_bgr: tuple[int, int, int] = (95, 85, 165),
    lip_w: int = 22,
    lip_h: int = 8,
    brow_tilt: int = 0,
    nose_w: int = 10,
    cheek_tex: float = 0.08,
    bangs: bool = False,
    beard: bool = False,
    thin_glasses: bool = False,
    bg_val: int = 215,
    lighting: str = "normal",
    angle_occlusion: str = "frontal",
) -> np.ndarray:
    """Render a 320x320 textured portrait detected by SCRFD det_500m and separated by ArcFace."""
    img = np.full((320, 320, 3), bg_val, dtype=np.uint8)
    if lighting == "backlit":
        img[:, :] = 248
    elif lighting == "dim":
        img[:, :] = 75

    yy, xx = np.mgrid[:320, :320]
    d = np.sqrt(((xx - 160) / float(face_rx)) ** 2 + ((yy - 165) / float(face_ry)) ** 2)
    mask = d <= 1.0
    shade = np.clip(
        1.0
        - 0.35 * (d**2)
        + cheek_tex * np.sin((xx - 160) / 9.0 + float(seed)) * np.cos((yy - 165) / 9.0),
        0.45,
        1.05,
    )
    for ch_idx in range(3):
        ch = img[:, :, ch_idx].astype(np.float32)
        ch[mask] = float(skin_bgr[ch_idx]) * shade[mask]
        img[:, :, ch_idx] = np.clip(ch, 0, 255).astype(np.uint8)

    # Neck and top hair framing
    cv2.rectangle(
        img,
        (134, 240),
        (186, 319),
        (int(skin_bgr[0] * 0.78), int(skin_bgr[1] * 0.78), int(skin_bgr[2] * 0.78)),
        -1,
    )
    cv2.ellipse(img, (160, 106), (face_rx + 3, 42), 0, 180, 360, hair_bgr, -1)
    if bangs:
        for bx in range(108, 212, 16):
            cv2.ellipse(img, (bx, 108), (12, 18), 10, 0, 180, hair_bgr, -1)
    if beard:
        cv2.ellipse(img, (160, 215), (46, 36), 0, 0, 180, hair_bgr, -1)

    # Eyebrows, sclera/iris eyes, nose bridge shadow, lips
    lx, rx = 160 - eye_dx, 160 + eye_dx
    cv2.line(img, (lx - 15, 134), (lx + 13, 134 + brow_tilt), (30, 25, 20), 4)
    cv2.line(img, (rx - 13, 134 + brow_tilt), (rx + 15, 134), (30, 25, 20), 4)
    cv2.ellipse(img, (lx, 148), (12, 7), 0, 0, 360, (245, 245, 245), -1)
    cv2.ellipse(img, (rx, 148), (12, 7), 0, 0, 360, (245, 245, 245), -1)
    cv2.circle(img, (lx, 148), 5, (30, 28, 28), -1)
    cv2.circle(img, (rx, 148), 5, (30, 28, 28), -1)
    cv2.ellipse(
        img,
        (160, 178),
        (nose_w, 8),
        0,
        0,
        180,
        (int(skin_bgr[0] * 0.65), int(skin_bgr[1] * 0.65), int(skin_bgr[2] * 0.70)),
        3,
    )
    cv2.ellipse(img, (160, 206), (lip_w, lip_h), 0, 0, 360, lip_bgr, -1)
    cv2.line(img, (160 - lip_w + 1, 206), (160 + lip_w - 1, 206), (60, 50, 95), 2)

    if thin_glasses:
        cv2.rectangle(img, (lx - 19, 138), (lx + 17, 158), (40, 40, 45), 2)
        cv2.rectangle(img, (rx - 17, 138), (rx + 19, 158), (40, 40, 45), 2)

    if angle_occlusion == "glasses":
        cv2.rectangle(img, (lx - 22, 138), (lx + 18, 160), (20, 20, 25), -1)
        cv2.rectangle(img, (rx - 18, 138), (rx + 22, 160), (20, 20, 25), -1)
        cv2.line(img, (lx + 18, 146), (rx - 18, 146), (20, 20, 25), 3)
    elif angle_occlusion == "mask":
        pts = np.array([[104, 174], [216, 174], [202, 242], [118, 242]], dtype=np.int32)
        cv2.fillPoly(img, [pts], (230, 240, 245))
        cv2.polylines(img, [pts], True, (180, 195, 205), 2)
    elif angle_occlusion == "profile":
        src = np.float32([[40, 40], [280, 40], [280, 280], [40, 280]])
        dst = np.float32([[75, 52], [250, 28], [248, 290], [72, 268]])
        mat = cv2.getPerspectiveTransform(src, dst)
        img = cv2.warpPerspective(img, mat, (320, 320), borderValue=(bg_val, bg_val, bg_val))

    if lighting == "dim":
        img = np.clip(img.astype(np.float32) * 0.42, 0, 255).astype(np.uint8)
    elif lighting == "backlit":
        face_box = np.zeros_like(img, dtype=np.float32)
        face_box[70:260, 88:232] = 1.0
        img_f = img.astype(np.float32)
        img_f = np.where(face_box > 0.5, img_f * 0.52, np.clip(img_f * 1.15, 0, 255))
        img = np.clip(img_f, 0, 255).astype(np.uint8)

    return cv2.GaussianBlur(img, (5, 5), 0)


def _write_clip_video(
    out_path: Path,
    *,
    frames_gt: list[FrameGT],
    portrait_by_key: dict[str, np.ndarray],
    asset_crop: np.ndarray,
    fps: float = 12.0,
    width: int = 1280,
    height: int = 720,
    dim_factor: float = 1.0,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter.fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {out_path}")

    try:
        for fgt in frames_gt:
            canvas = np.full((height, width, 3), int(185 * dim_factor), dtype=np.uint8)
            # Desk & home zone outline + exit zone
            cv2.rectangle(canvas, (90, 175), (370, 360), (140, 115, 92), -1)
            cv2.rectangle(canvas, (1120, 100), (1279, 680), (150, 155, 165), 2)

            for ab in fgt.asset_boxes:
                ax1, ay1, ax2, ay2 = [int(v) for v in ab.bbox_xyxy]
                ax1, ay1 = max(0, ax1), max(0, ay1)
                ax2, ay2 = min(width, ax2), min(height, ay2)
                if ax2 > ax1 and ay2 > ay1:
                    canvas[ay1:ay2, ax1:ax2] = cv2.resize(asset_crop, (ax2 - ax1, ay2 - ay1))

            for bb in fgt.bag_boxes:
                bx1, by1, bx2, by2 = [int(v) for v in bb.bbox_xyxy]
                cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (45, 55, 75), -1)

            for pb in fgt.person_boxes:
                px1, py1, px2, py2 = [int(v) for v in pb.bbox_xyxy]
                cv2.rectangle(canvas, (px1, py1), (px2, py2), (70, 95, 130), -1)
                pkey = pb.person_key or "stranger"
                if pb.face_visible and pkey in portrait_by_key:
                    fw = min(140, max(40, px2 - px1))
                    fh = min(140, max(40, int((py2 - py1) * 0.42)))
                    fx1 = max(0, px1 + (px2 - px1 - fw) // 2)
                    fy1 = max(0, py1)
                    if fx1 + fw <= width and fy1 + fh <= height:
                        canvas[fy1 : fy1 + fh, fx1 : fx1 + fw] = cv2.resize(
                            portrait_by_key[pkey], (fw, fh)
                        )
            writer.write(canvas)
    finally:
        writer.release()
    return out_path


def build_headless_eval_dataset(output_dir: Path) -> EvalDatasetManifest:
    """Create a deterministic labeled evaluation + fairness dataset cleanly without a webcam."""
    output_dir.mkdir(parents=True, exist_ok=True)
    faces_dir = output_dir / "faces"
    assets_dir = output_dir / "assets"
    clips_dir = output_dir / "clips"
    faces_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)
    clips_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate stratified shaded portraits (compatible with real det_500m + w600k_mbf ONNX)
    identities = {
        "alice": {
            "name": "Alice Vance",
            "role": "employee",
            "department": "Engineering",
            "subgroup": "light_tone",
            "authorized": ["LAP-014"],
            "style": {
                "seed": 1,
                "skin_bgr": (175, 195, 230),
                "hair_bgr": (140, 95, 45),
                "eye_dx": 27,
                "face_rx": 66,
                "face_ry": 88,
                "lip_bgr": (95, 80, 165),
                "lip_w": 22,
                "lip_h": 9,
                "brow_tilt": -4,
                "nose_w": 8,
                "cheek_tex": 0.08,
                "bangs": True,
            },
        },
        "bob": {
            "name": "Bob Mercer",
            "role": "employee",
            "department": "Facilities",
            "subgroup": "medium_tone",
            "authorized": [],
            "style": {
                "seed": 2,
                "skin_bgr": (130, 158, 195),
                "hair_bgr": (25, 25, 30),
                "eye_dx": 31,
                "face_rx": 70,
                "face_ry": 84,
                "lip_bgr": (80, 70, 145),
                "lip_w": 25,
                "lip_h": 6,
                "brow_tilt": 6,
                "nose_w": 14,
                "cheek_tex": 0.14,
                "beard": True,
                "thin_glasses": True,
            },
        },
        "carol": {
            "name": "Carol Okoro",
            "role": "contractor",
            "department": "Ops",
            "subgroup": "dark_tone",
            "authorized": [],
            "style": {
                "seed": 3,
                "skin_bgr": (80, 100, 138),
                "hair_bgr": (15, 15, 18),
                "eye_dx": 24,
                "face_rx": 62,
                "face_ry": 92,
                "lip_bgr": (65, 58, 118),
                "lip_w": 20,
                "lip_h": 12,
                "brow_tilt": 0,
                "nose_w": 18,
                "cheek_tex": 0.18,
            },
        },
        "alice_lookalike": {
            "name": "Ava Vance",
            "role": "contractor",
            "department": "Audit",
            "subgroup": "light_tone",
            "authorized": [],
            "style": {
                "seed": 1,
                "skin_bgr": (174, 194, 229),
                "hair_bgr": (141, 96, 46),
                "eye_dx": 27,
                "face_rx": 66,
                "face_ry": 87,
                "lip_bgr": (95, 80, 164),
                "lip_w": 22,
                "lip_h": 9,
                "brow_tilt": -4,
                "nose_w": 8,
                "cheek_tex": 0.08,
                "bangs": True,
            },
        },
    }

    portraits_normal: dict[str, np.ndarray] = {}
    enrolled_list: list[EnrolledPersonGT] = []
    face_slices: list[FaceSliceSampleGT] = []

    for pkey, meta in identities.items():
        img_ref = render_shaded_portrait(**meta["style"], lighting="normal", angle_occlusion="frontal")  # type: ignore[arg-type]
        portraits_normal[pkey] = img_ref
        ref_rel = f"faces/{pkey}_ref.png"
        cv2.imwrite(str(output_dir / ref_rel), img_ref)
        enrolled_list.append(
            EnrolledPersonGT(
                person_key=pkey,
                name=str(meta["name"]),
                role=str(meta["role"]),
                department=str(meta["department"]),
                photo_paths=[ref_rel],
                authorized_asset_ids=list(meta["authorized"]),
                subgroup=str(meta["subgroup"]),
            )
        )

    # Probe slices for the 3 primary identities (exclude twin lookalike when measuring standard slices, add separate lookalike tag)
    for pkey in ("alice", "bob", "carol"):
        style = identities[pkey]["style"]
        subgroup = str(identities[pkey]["subgroup"])
        for lighting, angle_occ in (
            ("normal", "frontal"),
            ("dim", "frontal"),
            ("backlit", "frontal"),
            ("normal", "profile"),
            ("normal", "glasses"),
            ("normal", "mask"),
        ):
            probe = render_shaded_portrait(
                **style,  # type: ignore[arg-type]
                lighting=lighting,
                angle_occlusion=angle_occ,
            )
            rel = f"faces/{pkey}_{lighting}_{angle_occ}.png"
            cv2.imwrite(str(output_dir / rel), probe)
            face_slices.append(
                FaceSliceSampleGT(
                    sample_id=f"{pkey}_{lighting}_{angle_occ}",
                    image_path=rel,
                    person_key=pkey,
                    is_impostor=False,
                    lighting=lighting,
                    angle_occlusion=angle_occ,
                    subgroup=subgroup,
                )
            )

    # Lookalike probes + unregistered impostors
    lookalike_probe = render_shaded_portrait(**identities["alice_lookalike"]["style"])  # type: ignore[arg-type]
    cv2.imwrite(str(output_dir / "faces/lookalike_probe.png"), lookalike_probe)
    face_slices.append(
        FaceSliceSampleGT(
            sample_id="alice_lookalike_pair",
            image_path="faces/lookalike_probe.png",
            person_key="alice_lookalike",
            is_impostor=False,
            is_lookalike_pair=True,
            lighting="normal",
            angle_occlusion="frontal",
            subgroup="light_tone",
        )
    )

    stranger_img = render_shaded_portrait(
        seed=4,
        skin_bgr=(150, 180, 210),
        hair_bgr=(45, 120, 165),
        eye_dx=34,
        face_rx=74,
        face_ry=80,
        lip_bgr=(70, 75, 130),
        lip_w=28,
        lip_h=5,
        brow_tilt=8,
        nose_w=6,
        cheek_tex=0.22,
        beard=True,
    )
    portraits_normal["stranger"] = stranger_img
    cv2.imwrite(str(output_dir / "faces/stranger_1.png"), stranger_img)
    face_slices.append(
        FaceSliceSampleGT(
            sample_id="impostor_frontal",
            image_path="faces/stranger_1.png",
            person_key=None,
            is_impostor=True,
            lighting="normal",
            angle_occlusion="frontal",
            subgroup="unregistered",
        )
    )
    stranger_dim = render_shaded_portrait(
        seed=5,
        skin_bgr=(150, 180, 210),
        hair_bgr=(45, 120, 165),
        eye_dx=34,
        face_rx=74,
        face_ry=80,
        lip_bgr=(70, 75, 130),
        lip_w=28,
        lip_h=5,
        brow_tilt=8,
        nose_w=6,
        cheek_tex=0.22,
        beard=True,
        lighting="dim",
    )
    cv2.imwrite(str(output_dir / "faces/stranger_dim.png"), stranger_dim)
    face_slices.append(
        FaceSliceSampleGT(
            sample_id="impostor_dim",
            image_path="faces/stranger_dim.png",
            person_key=None,
            is_impostor=True,
            lighting="dim",
            angle_occlusion="frontal",
            subgroup="unregistered",
        )
    )

    # 2. Assets
    lap_crop = np.full((120, 160, 3), 50, dtype=np.uint8)
    cv2.rectangle(lap_crop, (18, 18), (142, 102), (220, 190, 40), -1)
    cv2.imwrite(str(output_dir / "assets/lap_014.png"), lap_crop)

    home_scene = np.full((720, 1280, 3), 185, dtype=np.uint8)
    cv2.rectangle(home_scene, (90, 175), (370, 360), (140, 115, 92), -1)
    home_scene[200:320, 150:310] = lap_crop
    cv2.imwrite(str(output_dir / "assets/lap_014_baseline.png"), home_scene)

    asset_gt = AssetGT(
        asset_id="LAP-014",
        name="Lab Laptop 14",
        category="laptop",
        value=2400.0,
        high_value=True,
        owner_key="alice",
        home_camera_id="cam-01",
        home_polygon=[[150.0, 200.0], [310.0, 200.0], [310.0, 320.0], [150.0, 320.0]],
        photo_path="assets/lap_014.png",
        baseline_frame_path="assets/lap_014_baseline.png",
    )

    fps = 12.0
    home_box = (150.0, 200.0, 310.0, 320.0)

    # Clip 1: Normal authorized work + harmless bystander (represents 10 min normal segment via 120 frames, scaled explicitly)
    normal_frames: list[FrameGT] = []
    for f in range(60):
        a_box = home_box
        if 10 <= f < 25:
            # Owner Alice picks up slightly & puts down lawfully
            a_box = (260.0, 210.0, 420.0, 330.0)
            p_box = (300.0, 90.0, 460.0, 470.0)
            p_list = [PersonBoxGT(gt_track_id=1, person_key="alice", bbox_xyxy=p_box, left_wrist=(340.0, 270.0), right_wrist=(350.0, 270.0))]
        elif 40 <= f < 50:
            # Brief non-interactive walk-by of stranger (no loitering >20s, no touch)
            px = 680.0 + (f - 40) * 35.0
            p_list = [PersonBoxGT(gt_track_id=2, person_key=None, bbox_xyxy=(px, 110.0, px + 140.0, 470.0), left_wrist=(px + 70.0, 340.0), right_wrist=(px + 80.0, 340.0))]
        else:
            p_list = []
        normal_frames.append(
            FrameGT(
                frame_idx=f,
                asset_boxes=[AssetBoxGT(asset_id="LAP-014", category="laptop", bbox_xyxy=a_box)],
                person_boxes=p_list,
            )
        )
    clip1_path = "clips/normal_desk_01.mp4"
    _write_clip_video(output_dir / clip1_path, frames_gt=normal_frames, portrait_by_key=portraits_normal, asset_crop=lap_crop, fps=fps)

    # Clip 2: Bag concealment theft (CRITICAL 80+) + brief occlusion recovery test
    bag_frames: list[FrameGT] = []
    bob_box = (480.0, 100.0, 640.0, 480.0)
    for f in range(30):
        if f == 0:
            bag_frames.append(FrameGT(frame_idx=f, asset_boxes=[AssetBoxGT(asset_id="LAP-014", category="laptop", bbox_xyxy=home_box)]))
        elif 1 <= f <= 7:
            # Bob picks up laptop cleanly, with 1-frame occlusion on f=6 recovered by ByteTrack
            lap = (380.0, 230.0, 540.0, 350.0)
            obs_p = [] if f == 6 else [PersonBoxGT(gt_track_id=1, person_key="bob", bbox_xyxy=bob_box, left_wrist=(460.0, 290.0), right_wrist=(470.0, 290.0))]
            bag_frames.append(
                FrameGT(
                    frame_idx=f,
                    asset_boxes=[AssetBoxGT(asset_id="LAP-014", category="laptop", bbox_xyxy=lap)],
                    person_boxes=[PersonBoxGT(gt_track_id=1, person_key="bob", bbox_xyxy=bob_box, left_wrist=(460.0, 290.0), right_wrist=(470.0, 290.0))],
                    observed_person_boxes=obs_p,
                )
            )
        elif 8 <= f <= 12:
            # Places into backpack overlapping asset box
            bag_box = (375.0, 215.0, 565.0, 375.0)
            bag_frames.append(
                FrameGT(
                    frame_idx=f,
                    person_boxes=[PersonBoxGT(gt_track_id=1, person_key="bob", bbox_xyxy=bob_box, left_wrist=(460.0, 290.0), right_wrist=(470.0, 290.0))],
                    bag_boxes=[BagBoxGT(gt_track_id=10, bbox_xyxy=bag_box)],
                    pose_available=False,
                )
            )
        else:
            # Walks smoothly toward exit zone [1120, 100, 1279, 680] keeping ByteTrack backpack ID
            step = f - 12
            bx = 490.0 + step * 44.0
            pb = (bx, 100.0, bx + 160.0, 480.0)
            bg = (bx - 90.0, 215.0, bx + 100.0, 375.0)
            bag_frames.append(
                FrameGT(
                    frame_idx=f,
                    person_boxes=[PersonBoxGT(gt_track_id=1, person_key="bob", bbox_xyxy=pb, left_wrist=(bx + 40.0, 290.0), right_wrist=(bx + 50.0, 290.0))],
                    bag_boxes=[BagBoxGT(gt_track_id=10, bbox_xyxy=bg)],
                )
            )
    clip2_path = "clips/bag_concealment_01.mp4"
    _write_clip_video(output_dir / clip2_path, frames_gt=bag_frames, portrait_by_key=portraits_normal, asset_crop=lap_crop, fps=fps)

    # Clip 3: Two-person handover + exit carry-out (Carol -> Stranger)
    handover_frames: list[FrameGT] = []
    for f in range(18):
        if f == 0:
            handover_frames.append(FrameGT(frame_idx=f, asset_boxes=[AssetBoxGT(asset_id="LAP-014", category="laptop", bbox_xyxy=home_box)]))
        elif 1 <= f <= 5:
            lap = (330.0, 220.0, 490.0, 340.0)
            p1_b = (420.0, 100.0, 580.0, 480.0)
            handover_frames.append(
                FrameGT(
                    frame_idx=f,
                    asset_boxes=[AssetBoxGT(asset_id="LAP-014", category="laptop", bbox_xyxy=lap)],
                    person_boxes=[PersonBoxGT(gt_track_id=1, person_key="carol", bbox_xyxy=p1_b, left_wrist=(410.0, 280.0), right_wrist=(420.0, 280.0))],
                )
            )
        elif 6 <= f <= 10:
            lap = (590.0, 220.0, 750.0, 340.0)
            p1_b = (420.0, 100.0, 580.0, 480.0)
            p2_b = (690.0, 100.0, 850.0, 480.0)
            handover_frames.append(
                FrameGT(
                    frame_idx=f,
                    asset_boxes=[AssetBoxGT(asset_id="LAP-014", category="laptop", bbox_xyxy=lap)],
                    person_boxes=[
                        PersonBoxGT(gt_track_id=1, person_key="carol", bbox_xyxy=p1_b, left_wrist=(300.0, 400.0), right_wrist=(310.0, 400.0)),
                        PersonBoxGT(gt_track_id=2, person_key=None, bbox_xyxy=p2_b, left_wrist=(670.0, 280.0), right_wrist=(680.0, 280.0)),
                    ],
                )
            )
        else:
            bx = 780.0 + (f - 11) * 70.0
            lap = (bx - 30.0, 220.0, bx + 130.0, 340.0)
            p2_b = (bx, 100.0, bx + 160.0, 480.0)
            handover_frames.append(
                FrameGT(
                    frame_idx=f,
                    asset_boxes=[AssetBoxGT(asset_id="LAP-014", category="laptop", bbox_xyxy=lap)],
                    person_boxes=[PersonBoxGT(gt_track_id=2, person_key=None, bbox_xyxy=p2_b, left_wrist=(bx + 50.0, 280.0), right_wrist=(bx + 60.0, 280.0))],
                )
            )
    clip3_path = "clips/carry_out_handover_01.mp4"
    _write_clip_video(output_dir / clip3_path, frames_gt=handover_frames, portrait_by_key=portraits_normal, asset_crop=lap_crop, fps=fps)

    # Clip 4: Valid borrower check-out (score forced to 0 / INFO, no false theft alert)
    co_valid_frames: list[FrameGT] = []
    for f in range(14):
        if f == 0:
            co_valid_frames.append(FrameGT(frame_idx=f, asset_boxes=[AssetBoxGT(asset_id="LAP-014", category="laptop", bbox_xyxy=home_box)]))
        else:
            bx = 420.0 + f * 60.0
            co_valid_frames.append(
                FrameGT(
                    frame_idx=f,
                    asset_boxes=[AssetBoxGT(asset_id="LAP-014", category="laptop", bbox_xyxy=(bx - 40.0, 220.0, bx + 120.0, 340.0))],
                    person_boxes=[PersonBoxGT(gt_track_id=1, person_key="alice", bbox_xyxy=(bx, 100.0, bx + 160.0, 480.0), left_wrist=(bx + 40.0, 280.0), right_wrist=(bx + 50.0, 280.0))],
                )
            )
    clip4_path = "clips/checkout_valid_01.mp4"
    _write_clip_video(output_dir / clip4_path, frames_gt=co_valid_frames, portrait_by_key=portraits_normal, asset_crop=lap_crop, fps=fps)

    # Clip 5: Challenging dim + occlusion edge cases (realistically triggers track IDSW + low-light asset FN for failure analysis)
    chal_frames: list[FrameGT] = []
    for f in range(18):
        if f == 0:
            chal_frames.append(FrameGT(frame_idx=f, asset_boxes=[AssetBoxGT(asset_id="LAP-014", category="laptop", bbox_xyxy=home_box)]))
        elif 1 <= f <= 5:
            # Distant dim scene causes detector to drop laptop box on frames 2 & 4 -> genuine Asset Detection FN
            lap = (350.0, 240.0, 470.0, 330.0)
            p_b = (420.0, 120.0, 560.0, 470.0)
            obs_a = [] if f in {2, 4} else [AssetBoxGT(asset_id="LAP-014", category="laptop", bbox_xyxy=lap)]
            chal_frames.append(
                FrameGT(
                    frame_idx=f,
                    asset_boxes=[AssetBoxGT(asset_id="LAP-014", category="laptop", bbox_xyxy=lap)],
                    person_boxes=[PersonBoxGT(gt_track_id=1, person_key="bob", bbox_xyxy=p_b, left_wrist=(410.0, 285.0), right_wrist=(420.0, 285.0))],
                    observed_asset_boxes=obs_a,
                )
            )
        elif 6 <= f <= 9:
            # 4-frame full pillar occlusion followed by jump beyond Kalman IoU radius -> genuine ByteTrack IDSW
            chal_frames.append(
                FrameGT(
                    frame_idx=f,
                    asset_boxes=[AssetBoxGT(asset_id="LAP-014", category="laptop", bbox_xyxy=(540.0, 240.0, 660.0, 330.0))],
                    person_boxes=[PersonBoxGT(gt_track_id=1, person_key="bob", bbox_xyxy=(580.0, 120.0, 720.0, 470.0), left_wrist=(600.0, 285.0), right_wrist=(610.0, 285.0))],
                    observed_asset_boxes=[],
                    observed_person_boxes=[],
                )
            )
        else:
            bx = 890.0 + (f - 10) * 52.0
            chal_frames.append(
                FrameGT(
                    frame_idx=f,
                    asset_boxes=[AssetBoxGT(asset_id="LAP-014", category="laptop", bbox_xyxy=(bx - 50.0, 240.0, bx + 70.0, 330.0))],
                    person_boxes=[PersonBoxGT(gt_track_id=1, person_key="bob", bbox_xyxy=(bx, 120.0, bx + 140.0, 470.0), left_wrist=(bx + 10.0, 285.0), right_wrist=(bx + 20.0, 285.0))],
                )
            )
    clip5_path = "clips/challenging_occlusion_01.mp4"
    _write_clip_video(output_dir / clip5_path, frames_gt=chal_frames, portrait_by_key=portraits_normal, asset_crop=lap_crop, fps=fps, dim_factor=0.65)

    manifest = EvalDatasetManifest(
        enrolled_persons=enrolled_list,
        assets=[asset_gt],
        face_slices=face_slices,
        clips=[
            EvalClipGT(
                clip_id="clip_normal_desk_01",
                scenario="normal",
                camera_id="cam-01",
                video_path=clip1_path,
                fps=fps,
                num_frames=len(normal_frames),
                duration_s=len(normal_frames) / fps,
                is_theft_episode=False,
                expected_min_severity="INFO",
                source_type="synthetic_fixture",
                synthetic_fixture=True,
                frames=normal_frames,
                hoi_events=[
                    HoiEventGT(event_type="PICKED_UP", asset_id="LAP-014", ts_s=13 / fps, actor_person_key="alice"),
                    HoiEventGT(event_type="PUT_DOWN", asset_id="LAP-014", ts_s=26 / fps, actor_person_key="alice"),
                ],
            ),
            EvalClipGT(
                clip_id="clip_bag_concealment_01",
                scenario="bag_concealment",
                camera_id="cam-01",
                video_path=clip2_path,
                fps=fps,
                num_frames=len(bag_frames),
                duration_s=len(bag_frames) / fps,
                is_theft_episode=True,
                expected_min_severity="CRITICAL",
                source_type="synthetic_fixture",
                synthetic_fixture=True,
                frames=bag_frames,
                hoi_events=[
                    HoiEventGT(event_type="PICKED_UP", asset_id="LAP-014", ts_s=5 / fps, actor_person_key="bob"),
                    HoiEventGT(event_type="PLACED_IN_BAG", asset_id="LAP-014", ts_s=11 / fps, actor_person_key="bob"),
                    HoiEventGT(event_type="CARRIED_OUT_OF_ZONE", asset_id="LAP-014", ts_s=27 / fps, actor_person_key="bob"),
                ],
            ),
            EvalClipGT(
                clip_id="clip_carry_out_handover_01",
                scenario="carry_out_handover",
                camera_id="cam-01",
                video_path=clip3_path,
                fps=fps,
                num_frames=len(handover_frames),
                duration_s=len(handover_frames) / fps,
                is_theft_episode=True,
                expected_min_severity="WARNING",
                source_type="synthetic_fixture",
                synthetic_fixture=True,
                frames=handover_frames,
                hoi_events=[
                    HoiEventGT(event_type="PICKED_UP", asset_id="LAP-014", ts_s=4 / fps, actor_person_key="carol"),
                    HoiEventGT(event_type="HANDED_OVER", asset_id="LAP-014", ts_s=8 / fps, actor_person_key=None),
                    HoiEventGT(event_type="CARRIED_OUT_OF_ZONE", asset_id="LAP-014", ts_s=17 / fps, actor_person_key=None),
                ],
            ),
            EvalClipGT(
                clip_id="clip_checkout_valid_01",
                scenario="checkout_valid",
                camera_id="cam-01",
                video_path=clip4_path,
                fps=fps,
                num_frames=len(co_valid_frames),
                duration_s=len(co_valid_frames) / fps,
                is_theft_episode=False,
                expected_min_severity="INFO",
                source_type="synthetic_fixture",
                synthetic_fixture=True,
                active_checkout=CheckoutGT(asset_id="LAP-014", borrower_key="alice", start_offset_s=-60.0, due_offset_s=3600.0),
                frames=co_valid_frames,
                hoi_events=[
                    HoiEventGT(event_type="PICKED_UP", asset_id="LAP-014", ts_s=4 / fps, actor_person_key="alice"),
                    HoiEventGT(event_type="CARRIED_OUT_OF_ZONE", asset_id="LAP-014", ts_s=13 / fps, actor_person_key="alice"),
                ],
            ),
            EvalClipGT(
                clip_id="clip_challenging_occlusion_01",
                scenario="bag_concealment",
                camera_id="cam-01",
                video_path=clip5_path,
                fps=fps,
                num_frames=len(chal_frames),
                duration_s=len(chal_frames) / fps,
                is_theft_episode=True,
                expected_min_severity="CRITICAL",
                source_type="synthetic_fixture",
                synthetic_fixture=True,
                frames=chal_frames,
                hoi_events=[
                    HoiEventGT(event_type="PICKED_UP", asset_id="LAP-014", ts_s=4 / fps, actor_person_key="bob"),
                    HoiEventGT(event_type="CARRIED_OUT_OF_ZONE", asset_id="LAP-014", ts_s=17 / fps, actor_person_key="bob"),
                ],
            ),
        ],
    )
    manifest_path = output_dir / "manifest.json"
    manifest.save(manifest_path)
    return manifest


def _resolve_webcam_asset_id(
    explicit_id: str | None,
    asset_category: str,
    manifest: EvalDatasetManifest,
) -> str:
    if explicit_id:
        return explicit_id
    cat = asset_category.strip().lower()
    if cat == "cell phone":
        return "PHONE-01"
    if cat == "laptop":
        has_fixture_lap = any(c.synthetic_fixture for c in manifest.clips) and any(
            a.asset_id == "LAP-014" for a in manifest.assets
        )
        return "LAP-REAL-01" if has_fixture_lap else "LAP-014"
    slug = "".join(ch if ch.isalnum() else "-" for ch in cat.upper()).strip("-")
    return f"{slug or 'ASSET'}-01"


def _create_home_zone_detector(models_dir: Path) -> Any | None:
    """Lazy-load YOLO11n ONNX detector for initial asset home_polygon auto-detection."""
    yolo_path = models_dir / "yolo11n.onnx"
    if not yolo_path.exists():
        return None
    try:
        from sentineltrack.vision.detector import Yolo11OnnxDetector

        return Yolo11OnnxDetector(yolo_path, input_size=480, conf_threshold=0.15)
    except (ImportError, OSError, RuntimeError):
        return None


def _detect_asset_home_polygon(
    detector: Any,
    frame_bgr: np.ndarray,
    *,
    asset_category: str,
) -> tuple[list[list[float]], tuple[float, float, float, float], float] | None:
    """Detect highest-confidence instance of asset_category and return 4-point polygon + bbox."""
    dets = [d for d in detector.detect(frame_bgr) if d.class_name == asset_category]
    if not dets:
        return None
    best = max(dets, key=lambda d: float(d.confidence))
    h, w = frame_bgr.shape[:2]
    x1 = max(0.0, min(float(w), float(best.bbox_xyxy[0])))
    y1 = max(0.0, min(float(h), float(best.bbox_xyxy[1])))
    x2 = max(x1 + 1.0, min(float(w), float(best.bbox_xyxy[2])))
    y2 = max(y1 + 1.0, min(float(h), float(best.bbox_xyxy[3])))
    poly = [
        [round(x1, 1), round(y1, 1)],
        [round(x2, 1), round(y1, 1)],
        [round(x2, 1), round(y2, 1)],
        [round(x1, 1), round(y2, 1)],
    ]
    return poly, (x1, y1, x2, y2), float(best.confidence)


def _poll_headless_hotkey() -> int | None:
    """Poll non-blocking terminal hotkey on Windows; safe no-op on non-Windows."""
    if os.name != "nt":
        return None
    import msvcrt

    if msvcrt.kbhit():  # type: ignore[attr-defined]
        raw = msvcrt.getch()  # type: ignore[attr-defined]
        decoded = raw.decode("ascii", errors="ignore").lower()
        return ord(decoded[0]) if decoded else None
    return None


def record_webcam_clip(args: argparse.Namespace) -> Path:
    """Capture a labeled live webcam evaluation clip into output_dir and update manifest.json."""
    out_dir = Path(args.output_dir)
    manifest_path = out_dir / "manifest.json"
    manifest = (
        EvalDatasetManifest.load(manifest_path)
        if manifest_path.exists()
        else EvalDatasetManifest()
    )

    cap = cv2.VideoCapture(int(args.camera) if str(args.camera).isdigit() else args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera source '{args.camera}' for recording")

    rel_video = f"clips/{args.clip_id}.mp4"
    video_path = out_dir / rel_video
    video_path.parent.mkdir(parents=True, exist_ok=True)
    fps = float(args.fps)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter.fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open VideoWriter at {video_path}")

    key_map = {
        ord("p"): "PICKED_UP",
        ord("b"): "PLACED_IN_BAG",
        ord("c"): "CARRIED_OUT_OF_ZONE",
        ord("h"): "HANDED_OVER",
        ord("d"): "PUT_DOWN",
    }
    hoi_gt: list[HoiEventGT] = []
    asset_category = str(getattr(args, "asset_category", "cell phone")).strip() or "cell phone"
    resolved_asset_id = _resolve_webcam_asset_id(
        getattr(args, "asset_id", None), asset_category, manifest
    )
    is_theft = args.scenario != "normal" and args.scenario != "checkout_valid"
    models_dir = Path(str(getattr(args, "models_dir", "models")))
    detector = (
        getattr(args, "detector", None)
        if getattr(args, "detector", None) is not None
        else _create_home_zone_detector(models_dir)
    )
    detected_home_polygon: list[list[float]] | None = None
    home_scan_frames = max(15, int(fps * 1.5))

    frame_idx = 0
    gui_active = not bool(getattr(args, "no_gui", False))
    t0 = time.monotonic()
    last_progress_elapsed = -2.0

    print(
        f"Recording '{args.clip_id}' ({args.scenario}, asset={resolved_asset_id}:{asset_category}) "
        f"for up to {args.duration_s}s [mode={'headless' if not gui_active else 'gui'}]. "
        "Hotkeys: [p]=PICKED_UP [b]=PLACED_IN_BAG [c]=CARRIED_OUT [h]=HANDED_OVER [d]=PUT_DOWN [q]=stop"
    )
    try:
        while (time.monotonic() - t0) < args.duration_s:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            writer.write(frame)

            if detected_home_polygon is None and detector is not None and frame_idx < home_scan_frames:
                hit = _detect_asset_home_polygon(detector, frame, asset_category=asset_category)
                if hit is not None:
                    detected_home_polygon, (ax1, ay1, ax2, ay2), conf = hit
                    assets_dir = out_dir / "assets"
                    assets_dir.mkdir(parents=True, exist_ok=True)
                    safe_slug = "".join(
                        ch if ch.isalnum() else "_" for ch in resolved_asset_id.lower()
                    ).strip("_")
                    crop = frame[int(ay1) : int(ay2), int(ax1) : int(ax2)]
                    if crop.size > 0:
                        cv2.imwrite(str(assets_dir / f"{safe_slug}.png"), crop)
                    cv2.imwrite(str(assets_dir / f"{safe_slug}_baseline.png"), frame)
                    print(
                        f"  Auto-detected initial '{asset_category}' home_polygon on frame {frame_idx} "
                        f"(conf={conf:.2f}): {detected_home_polygon}"
                    )

            key: int | None = None
            if gui_active:
                preview = frame.copy()
                if detected_home_polygon is not None:
                    pts = np.array(detected_home_polygon, dtype=np.int32)
                    cv2.polylines(preview, [pts], True, (40, 220, 80), 2)
                cv2.putText(
                    preview,
                    f"REC {args.clip_id} [{args.scenario}] f={frame_idx}",
                    (12, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 220, 255),
                    2,
                )
                try:
                    cv2.imshow("SentinelTrack Eval Recorder", preview)
                    key = cv2.waitKey(max(1, int(1000.0 / fps))) & 0xFF
                except cv2.error:
                    gui_active = False
                    print(
                        "OpenCV GUI unavailable (headless build); switching cleanly to --no-gui mode."
                    )

            if not gui_active:
                key = _poll_headless_hotkey()
                elapsed = time.monotonic() - t0
                if (elapsed - last_progress_elapsed) >= 2.0:
                    last_progress_elapsed = elapsed
                    print(
                        f"[REC {args.clip_id}] frames={frame_idx + 1} "
                        f"elapsed={elapsed:.1f}s/{args.duration_s:.1f}s hoi_tags={len(hoi_gt)}"
                    )
                next_tick = t0 + ((frame_idx + 1) / max(1.0, fps))
                sleep_s = next_tick - time.monotonic()
                if sleep_s > 0.0:
                    time.sleep(sleep_s)

            if key == ord("q"):
                break
            if key is not None and key in key_map:
                event_ts = frame_idx / fps if fps > 0 else 0.0
                hoi_gt.append(
                    HoiEventGT(
                        event_type=key_map[key],  # type: ignore[arg-type]
                        asset_id=resolved_asset_id,
                        ts_s=event_ts,
                    )
                )
                print(f"  Tagged {key_map[key]} at {event_ts:.2f}s (frame {frame_idx})")
            frame_idx += 1
    except KeyboardInterrupt:
        print("\nRecording stopped via KeyboardInterrupt; finalizing clip...")
    finally:
        cap.release()
        writer.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass

    if detected_home_polygon is not None and (is_theft or all(a.asset_id != resolved_asset_id for a in manifest.assets)):
        safe_slug = "".join(ch if ch.isalnum() else "_" for ch in resolved_asset_id.lower()).strip("_")
        new_asset = AssetGT(
            asset_id=resolved_asset_id,
            name=f"Tracked {asset_category.title()} ({resolved_asset_id})",
            category=asset_category,
            value=1200.0 if asset_category == "cell phone" else 2000.0,
            high_value=True,
            owner_key=None,
            home_camera_id=args.camera_id,
            home_polygon=detected_home_polygon,
            photo_path=f"assets/{safe_slug}.png",
            baseline_frame_path=f"assets/{safe_slug}_baseline.png",
        )
        manifest.assets = [a for a in manifest.assets if a.asset_id != resolved_asset_id] + [new_asset]

    clip_entry = EvalClipGT(
        clip_id=args.clip_id,
        scenario=args.scenario,
        camera_id=args.camera_id,
        video_path=rel_video,
        fps=fps,
        num_frames=frame_idx,
        duration_s=frame_idx / fps if fps > 0 else 0.0,
        is_theft_episode=is_theft,
        expected_min_severity="CRITICAL" if is_theft else "INFO",
        source_type="webcam_real",
        synthetic_fixture=False,
        frames=[],
        hoi_events=hoi_gt,
    )
    manifest.clips = [c for c in manifest.clips if c.clip_id != args.clip_id] + [clip_entry]
    manifest.save(manifest_path)
    return manifest_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture or generate SentinelTrack eval clips")
    parser.add_argument("--output-dir", default="eval/dataset", help="Dataset output directory")
    parser.add_argument(
        "--generate-fixture",
        action="store_true",
        help="Generate deterministic headless evaluation dataset without webcam",
    )
    parser.add_argument("--camera", default="0", help="Webcam index or video path")
    parser.add_argument("--camera-id", default="cam-01", help="Camera ID in cameras.yaml")
    parser.add_argument("--clip-id", default="webcam_clip_01", help="Output clip ID")
    parser.add_argument(
        "--scenario",
        default="normal",
        choices=[
            "normal",
            "bag_concealment",
            "carry_out_handover",
            "loitering",
            "checkout_valid",
            "checkout_wrong_borrower",
        ],
    )
    parser.add_argument(
        "--asset-id",
        default=None,
        help="Target asset ID for HOI tagging (defaults to PHONE-01 for cell phone or LAP-REAL-01/LAP-014 for laptop)",
    )
    parser.add_argument(
        "--asset-category",
        default="cell phone",
        help="Target COCO asset category for webcam mode & auto home-zone detection (default: 'cell phone', e.g. 'laptop')",
    )
    parser.add_argument("--models-dir", default="models", help="Models directory for YOLO11n home-zone auto-detection")
    parser.add_argument("--duration-s", type=float, default=30.0, help="Recording length in seconds")
    parser.add_argument("--fps", type=float, default=12.0, help="Capture frame rate")
    parser.add_argument(
        "--no-gui",
        action="store_true",
        default=False,
        help="Disable OpenCV preview window and read non-blocking terminal hotkeys",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.generate_fixture:
        manifest = build_headless_eval_dataset(Path(args.output_dir))
        print(
            f"Generated headless eval fixture: {len(manifest.clips)} clips, "
            f"{len(manifest.face_slices)} face slices -> {Path(args.output_dir) / 'manifest.json'}"
        )
        return 0
    out = record_webcam_clip(args)
    print(f"Saved webcam clip manifest to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
