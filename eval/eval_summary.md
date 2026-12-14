# SentinelTrack Offline Evaluation Summary

- **Dataset Provenance:** `synthetic_fixture=5, webcam_real=1` (6 clips, 1580 total frames, 131.667 s total, deterministic `--accelerated --sync-embeddings`)
- **Speed Mode:** Live async (`sync_embeddings=false`, `require_real_models=True`, detector `yolo11_onnx_480`)

## 6-Row Metric Table

| Metric Category | Metric | Measured Result | Notes / Scope |
| :--- | :--- | :--- | :--- |
| **1. Asset Detection** | mAP@0.5 / Precision / Recall | `mAP@0.5=0.949`, `P=1.000`, `R=0.949` | TP=112, FP=0, FN=6 |
| **2. Tracking** | IDF1 & ID Switches / min | `IDF1=0.927`, `IDSW/min=5.14` | 1 switches over 0.19 min |
| **3. Face Identification** | TMR @ FMR=0.01, Gated FMR & % Unknown | `TMR@FMR=0.889`, `Op TMR=0.944`, `Impostor FMR=0.000`, `Unknown=100.0%` | Calibrated tau=0.527; pairwise 1:1 cosine FMR=0.361, gated mis-ID=0.000 |
| **4. Event Detection (±2.0s)** | PICKED_UP / PLACED_IN_BAG / CARRIED_OUT F1 | `PICKED_UP F1=1.000`, `BAG F1=1.000`, `CARRIED_OUT F1=1.000` | Overall P=1.000, R=1.000, F1=1.000 |
| **5. Theft Alerts** | True / False alerts per hr / Missed | `True=2`, `Missed=1`, `False/hr=0.00` | Unscaled evaluated normal footage: 126.167s (0.035046 h); 0 false alerts |
| **6. Speed & Latency** | Sustained CPU FPS & Alert Delay | `8.17 FPS`, `Alert=0.030 s (29.78 ms)` | Mean frame=115.31ms (Det=75.02ms, source=clip_real_normal_01) |

## Exported Failure Cases (4 exported to `eval/failures/`)

- **ASSET_FALSE_NEGATIVE** (`clip_challenging_occlusion_01` frame `2`): `eval/failures/01_asset_false_negative_clip_challenging_occlusion_01.png` — Asset 'LAP-014' missed at IoU>=0.5 under low-light/partial occlusion; Home-Zone MobileCLIP+EMA maintains empty tracking.
- **TRACK_ID_SWITCH** (`clip_challenging_occlusion_01` frame `10`): `eval/failures/02_track_id_switch_clip_challenging_occlusion_01.png` — ByteTrack switched GT #1 from pred #1 to #2 after >4-frame occlusion + rapid horizontal displacement.
- **MISSED_THEFT** (`clip_challenging_occlusion_01` frame `17`): `eval/failures/03_missed_theft_clip_challenging_occlusion_01.png` — Episode did not reach expected severity CRITICAL (max_rank=1).
- **FACE_ID_MISS** (`face_slice:alice_normal_mask` frame `0`): `eval/failures/04_face_id_miss_face_slice_alice_normal_mask.png` — SCRFD face detector failed on normal/mask slice (alice_normal_mask); triggers OSNet 4h body Re-ID fallback.
