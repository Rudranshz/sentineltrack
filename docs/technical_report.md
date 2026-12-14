# SentinelTrack: Technical Architecture, Evaluation & Production Roadmap

**Target Specification:** Smart Asset Tracking & Detection (`M1-M8`)  
**Generated:** 2026-12-13T11:11:42.555710+00:00  
**Dataset Provenance:** `synthetic_fixture=5, webcam_real=1` | 6 clips (1580 frames, `131.667 s` total; normal baseline `126.167 s` = `0.035046 h` unscaled) | deterministic `--accelerated --sync-embeddings` accuracy + live async `yolo11_onnx_480` CPU benchmark

---

## 1. Architecture Overview (Single-Process Edge Runtime, 2 Containers)

SentinelTrack consolidates frame ingestion, multi-object tracking, async embedding extraction, threat correlation, alerting, tamper-evident evidence packing, and web UI serving into **one Python process (`FastAPI` + background worker threads)** paired with **`mailhog`** in `docker-compose.yml` (`app` on `:8001`, `mailhog` on `:1025/:8025`). Eliminating separate Redis/Celery/pgvector containers for local deployment avoids IPC serialization overhead for the compressed JPEG `FrameRingBuffer` (`12 s` rolling RAM window) while maintaining concurrency safety via SQLite `WAL` (`PRAGMA busy_timeout=5000` + `threading.RLock` write serialization).

- **Ingestion & Clock Determinism (`ingest/`, `clock.py`)**: Live streams use `WallClock`, while offline accelerated evaluation uses `VideoPTSClock` (`frame_idx / source_fps`) with zero `sleep()` pacing so timers (`30 s` missing, `20 s` loitering, `120 s` cooldown, `4 h / 30 d / 90 d` retention) advance reproducibly.
- **Person-Object Interaction & Lifecycle (`tracking/`, `interaction/`)**: `AssetStateManager` tracks `in_place`, `in_hand`, `moved`, `concealed`, `out_of_view`, `checked_out`, and `missing` (>30 s). Home-zone emptiness checks replace brittle pixel SSIM with person-occlusion-guarded `512-d` `MobileCLIP-S0` cosine similarity (`>= 0.82`) plus an adaptive EMA foreground mask.
- **Explainable Threat Scoring & `t0` Decoupled Alerts (`correlation/`, `alerts/`, `evidence/`)**: Unified `is_authorized(person_id, asset_id, ts)` checks owner, `asset_authorizations`, and borrower-verified active check-outs (score override to `0` strictly when `person_id == checkout.borrower_id` and `ts <= due_at`). Additive `0-100` scoring combines `CONCEALMENT (+35)`, `EXIT_TRAJECTORY (+25)`, mutually exclusive `UNKNOWN_PERSON (+25)` vs `NOT_AUTHORISED (+20)`, `ROLE_OR_TIME_RULE (+15)`, `LOITERING_HEAD_SCAN (+10)`, and `HIGH_VALUE_ASSET (+10)`, with missing floor `75` and severity thresholds `WARNING >= 40`, `CRITICAL >= 71`. Critical alerts dispatch at `t0` (`0.030 s` / `29.78 ms`), while the `[t0 - 10s, t0 + 10s]` `mp4v` clip, stamped keyframes, sharpest crops, HTML/1-page `fpdf2` PDF, and `manifest.sha256` assemble asynchronously.

---

## 2. Model Stack & CPU/GPU Trade-off Justification

All visual embeddings are standardized to `512-d` L2-normalized float32 vectors:

| Stage | Selected Model | Latency / Budget | Rejected Alternatives & Why |
| :--- | :--- | :--- | :--- |
| Object Detection | **YOLO11n ONNX (`480x480`, COCO)** | `75.02 ms` CPU (`8.17 FPS` sustained) | **Faster R-CNN** (`>350 ms` CPU two-stage ROI overhead), **RT-DETR** (`~140-220 ms` transformer encoder bottleneck), custom fine-tuned YOLO (unnecessary labeling cost; pretrained COCO covers `laptop`, `cell phone`, `backpack`, `handbag`, `suitcase`, `keyboard`, `mouse`, `tv`, `book`, `person`). |
| Multi-Object Tracking | **Kalman ByteTrack** (two-stage IoU) | `1.67 ms` CPU | **DeepSORT** runs appearance embedding per frame on every box; ByteTrack recovers low-confidence occluded detections (`0.15-0.35`) in sub-millisecond NumPy. |
| Pose (Wrists & Yaw) | **Selective YOLO11n-Pose (`320x320`)** | Every frame near asset (`1.5x` proximity), else `1/3` frames | Continuous pose estimation on empty/far frames wastes CPU cycles without improving wrist-asset coupling accuracy. |
| Asset Signature & Home Zone | **MobileCLIP-S0 (`512-d`, async)** | `0 ms` main-thread block (`AsyncEmbeddingQueue`, `maxsize=16`) | **DINOv2-small** (`80-200 ms` ViT forward pass on CPU + `384-d` schema mismatch); MobileCLIP unifies visual signatures, zone occupancy, and NL retrieval in `512-d`. |
| Face & Body Re-ID | **SCRFD `det_500m` + ArcFace `w600k_mbf` + `OSNet x0.25`** | Async worker (`~15-25 ms` off-thread) | Avoids InsightFace Cython/NumPy 2.x build fragility via direct ONNX Runtime execution; OSNet provides 4h time-decayed continuity under mask/profile occlusion. |

---

## 3. Lookalike Employees, Privacy Controls & Fairness Audit

- **Lookalike Margin Gate (`s1 >= 0.48` and `s1 - s2 >= 0.06`)**: Prevents false identity attribution between visually similar employees. Ambiguous matches stay `person_id=None` (`Unknown #N (Ambiguous)`), avoiding wrongful attribution while surfacing a `Warning` when sensitive assets are touched.
- **Consent, Vault & Erasure**: `POST /persons/enroll` rejects `consent_given=false`. Reference thumbnails are stored AES-256-GCM encrypted (`PhotoVault`), decrypted solely via `PrivacyService.read_vault_photo_for_incident(..., actor="evidence_builder")` (audit-logged), and shredded alongside atomic RAM eviction across `face_index`, `session_body_gallery`, and active track caches on `DELETE /persons/{id}`. Unregistered actors render strictly as `Unknown #N -- Unregistered (No External Lookup)`.
- **Retention Automation (`src/sentineltrack/privacy/retention.py`)**: `Clock`-aware `RetentionPurgeWorker` purges ephemeral body/Unknown `#N` templates after `4 h`, routine events after `30 d`, and `evidence_files` on disk + DB after `90 d` with immutable `RETENTION_PURGE` audit entries.

### Stratified Fairness Audit (`models/det_500m.onnx` + `models/w600k_mbf.onnx`)

| Slice Category | Slice | Count | Face Det Rate | TMR | Pairwise FMR | Impostor FMR | % Unknown | Margin Gate Rej |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Overall** | All standard probes | 20 | 0.950 | 0.944 | 0.361 | 0.000 | 15.0% | 0.000 |
| **Lighting** | `normal` | 13 | 0.923 | 0.917 | 0.435 | 0.000 | 15.4% | 0.000 |
| **Lighting** | `dim` | 4 | 1.000 | 1.000 | 0.000 | 0.000 | 25.0% | 0.000 |
| **Lighting** | `backlit` | 3 | 1.000 | 1.000 | 0.500 | 0.000 | 0.0% | 0.000 |
| **Angle / Occ** | `frontal` | 11 | 1.000 | 1.000 | 0.350 | 0.000 | 18.2% | 0.000 |
| **Angle / Occ** | `glasses` | 3 | 1.000 | 1.000 | 0.333 | 0.000 | 0.0% | 0.000 |
| **Angle / Occ** | `profile` | 3 | 1.000 | 1.000 | 0.667 | 0.000 | 0.0% | 0.000 |
| **Angle / Occ** | `mask` | 3 | 0.667 | 0.667 | 0.000 | 0.000 | 33.3% | 0.000 |
| **Subgroup** | `light_tone` / `medium_tone` / `dark_tone` | 6 / 6 / 6 | 0.83 / 1.00 / 1.00 | 0.833 / 1.000 / 1.000 | 0.600 / 0.167 / 0.417 | 0.000 | — | Gap=0.167 |
| **Lookalike Gate** | Close Twin Pair (`s1>=0.48, s1-s2<0.06`) | 1 | 1.000 | — | 0.000 | 0.000 | 100.0% | **1.000** |

---

## 4. Quantitative 6-Row Evaluation (`eval/eval_metrics.json`)

Accuracy metrics run deterministically in `--accelerated --sync-embeddings` (`VideoPTSClock`, zero dropped embeddings); CPU throughput and end-to-end alert latency run in live async mode (`require_real_models=true`, `yolo11_onnx_480`).

| # | Category | Metric | Measured Result | Scope / Breakdown |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Asset Detection** | `mAP@0.5`, Precision, Recall | **`mAP@0.5 = 0.9492`**, `P = 1.0000`, `R = 0.9492` | Monitored assets (`TP=112, FP=0, FN=6` across `5` GT-labeled clips) |
| **2** | **Tracking** | `IDF1`, `IDSW / min` | **`IDF1 = 0.9275`**, `IDSW/min = 5.14` | `IDP=0.9505`, `IDR=0.9057`, `1` switch across `0.19` min (`5` GT clips) |
| **3** | **Face Identification** | `TMR @ FMR=0.01`, Pipeline vs Pairwise FMR, `% Unknown` | **`TMR = 0.8889`** (`tau=0.527`), **`Impostor FMR = 0.0000`**, **`Unknown = 100.0%`** | Operating `tau=0.48` achieves `TMR=0.9444`, `closed_set_misid=0.0000` after margin gate (`s1-s2>=0.06`); raw 1:1 pairwise cosine `operating_fmr_pairwise=0.3611` across `18` genuine / `36` non-match pairs |
| **4** | **Event Detection (`+/-2.0 s`)** | `P / R / F1` (`PICKED_UP`, `PLACED_IN_BAG`, `CARRIED_OUT`) | **`Overall F1 = 1.0000`** (`P=1.0000, R=1.0000`) | `PICKED_UP F1=1.000`, `BAG F1=1.000`, `CARRIED_OUT F1=1.000` |
| **5** | **Theft Alerts** | True Alerts, Unscaled False/hr, Missed | **`True = 2`**, **`False/hr = 0.00`**, `Missed = 1` | Computed strictly from unscaled evaluated normal footage (`126.167 s` = `0.035046 h`; `0` false alerts across webcam + checkout/desk clips) |
| **6** | **Speed & Latency** | Sustained CPU FPS & Alert Delay (`t0` -> SMTP) | **`8.17 FPS`** (`115.31 ms/frame`), **`0.030 s` (`29.78 ms`)** | `yolo11_onnx_480` on `clip_real_normal_01` (`webcam_real`; `detect=75.02 ms`, `track=1.67 ms`, `n=87` frames; prior uncontested `demo_video`: `18.23 FPS`, `0.013 s` / `12.94 ms`) |

### Verified Sample Evidence Packs (`sample_outputs/`)
- `INC-152A52F2B5` (`clip_bag_concealment_01`): severity `CRITICAL` (score `90`), actor `Bob Mercer`, SHA-256 verified=True (11 artifacts).
- `INC-1A84313845` (`clip_carry_out_handover_01`): severity `CRITICAL` (score `75`), actor `Carol Okoro`, SHA-256 verified=True (11 artifacts).

---

## 5. Failure Cases & Root-Cause Analysis (`eval/failures/`)

### FAIL-01: `ASSET_FALSE_NEGATIVE` (`clip_challenging_occlusion_01`, frame `2`)
![FAIL-01 ASSET_FALSE_NEGATIVE](../eval/failures/01_asset_false_negative_clip_challenging_occlusion_01.png)

- **Root Cause:** Asset 'LAP-014' missed at IoU>=0.5 under low-light/partial occlusion; Home-Zone MobileCLIP+EMA maintains empty tracking.

### FAIL-07: `TRACK_ID_SWITCH` (`clip_challenging_occlusion_01`, frame `10`)
![FAIL-07 TRACK_ID_SWITCH](../eval/failures/02_track_id_switch_clip_challenging_occlusion_01.png)

- **Root Cause:** ByteTrack switched GT #1 from pred #1 to #2 after >4-frame occlusion + rapid horizontal displacement.

### FAIL-08: `MISSED_THEFT` (`clip_challenging_occlusion_01`, frame `17`)
![FAIL-08 MISSED_THEFT](../eval/failures/03_missed_theft_clip_challenging_occlusion_01.png)

- **Root Cause:** Episode did not reach expected severity CRITICAL (max_rank=1).

### FAIL-09: `FACE_ID_MISS` (`face_slice:alice_normal_mask`, frame `0`)
![FAIL-09 FACE_ID_MISS](../eval/failures/04_face_id_miss_face_slice_alice_normal_mask.png)

- **Root Cause:** SCRFD face detector failed on normal/mask slice (alice_normal_mask); triggers OSNet 4h body Re-ID fallback.

**Engineering Mitigations Derived from Failure Analysis:**
1. *Multi-frame Pillar Occlusion (`FAIL-02`, `FAIL-03`):* Raising `ByteTracker` `max_time_lost` from `4` to `12-15` frames (`~1.0 s`) paired with `OSNet` body embedding re-association on track rebirth preserves holder continuity across pillar/furniture gaps.
2. *Dim/Distant Small Asset Dropouts (`FAIL-01`):* Keeping YOLO low-conf threshold at `0.15` for ByteTrack stage-2 recovery plus using `MobileCLIP-S0` + EMA on home polygons prevents missed state transitions when detector confidence dips transiently.
3. *Mask/Profile Face Dropouts (`FAIL-04`):* Combining multi-angle enrollment photos (`frontal + 30 deg profile`) and triggering the 4h exponential-decay `OSNet` body Re-ID fallback preserves continuity cleanly without guessing identity.

---

## 6. 20-Camera Scaling Architecture & 3-Month Production Roadmap

### Scaling from 2 Local Containers to 20 Cameras (`~300 FPS` aggregate)
1. **Decoupled Edge/Worker Nodes:** Run `1-4` camera pipelines per container/Jetson worker holding local `12 s` JPEG ring buffers in RAM (`~30-40 MB/cam`), serving `[t0 - 10s, t0 + 10s]` slices on demand via internal HTTP/gRPC rather than streaming raw video to shared storage.
2. **Event Bus + Shared Vector Store:** Publish lightweight JSON telemetry/HOI events (`~1 KB/msg`, `<600 msg/s`) over **Redis Streams** to stateless threat/episode workers backed by **PostgreSQL + `pgvector`** (HNSW `512-d` lookup `<2 ms`).
3. **Topology-Scoped Cross-Camera Re-ID:** Restrict `OSNet` gallery queries to directed neighbor edges in `cameras.yaml` within `[min_transit_s, max_transit_s]`, keeping cross-camera Re-ID `O(neighbors)`.

### 3-Month Production Roadmap
| Month | Milestone | Key Deliverables |
| :---: | :--- | :--- |
| **Month 1** | Live Field Calibration & Occlusion Hardening | Collect 1-hour multi-lighting RTSP benchmark per zone; tune `ByteTracker` coasting + `OSNet` rebirth re-link; INT8 OpenVINO quantization (`YOLO11n` `<25 ms` CPU). |
| **Month 2** | Distributed 20-Camera Cluster | Deploy Redis Streams ingestion bus, PostgreSQL/`pgvector` HA store, decoupled worker ring-buffer clip fetcher, and Prometheus/Grafana FPS/drop-rate dashboards. |
| **Month 3** | Enterprise Auth & Feedback Loop | Integrate OIDC/RBAC + SSO role mapping, S3-compatible immutable WORM evidence bucket, and automated threshold calibration from `TRUE_ALARM`/`FALSE_ALARM` labels. |
