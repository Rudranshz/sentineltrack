# SentinelTrack — Revised Technical Blueprint
**Target Specification:** [AI ML Asset Tracking Detection.pdf](file:///c:/Users/Rudransh%20Tiwari/Documents/task2/AI%20ML%20Asset%20Tracking%20Detection.pdf)  
**Status:** Design Specification (pre-implementation; revised for single-command local reliability, CPU speed, and schema consistency)

> [!IMPORTANT]
> **Key Architecture & Design Guarantees**
> - **Native `.venv` First, 2-Container Docker in Phase 5 (`app` + `mailhog`)**: Phases 0–4 run natively via `python -m sentineltrack.main` / `pytest` inside a local `.venv` (with local mock SMTP fallback when `MAILHOG_ENABLED=false`). Single Python process (`FastAPI` + camera threads + in-process ring buffer + `SQLite WAL` with `busy_timeout=5000` + NumPy vector search + bundled static dashboard) compiles cleanly into a 2-container `docker-compose.yml` in Phase 5.
> - **Consistent `512-d` Embedding Stack + `ImageEmbedder` Abstraction**: `MobileCLIP-S0` (`512-d` asset/zone/NL search behind a clean `512-d` `ImageEmbedder` interface with fast ONNX fallback) + `ArcFace` (`512-d` face) + `OSNet` (`512-d` body Re-ID), executed on a non-blocking async worker thread (or `--sync-embeddings` during `--accelerated` evaluation) so `YOLO11n` + `ByteTrack` stays `≥ 10 FPS` on CPU.
> - **Privacy Pass-Gate Ready**: Explicit consent, atomic `DELETE /persons/{id}` erasure across SQLite + live NumPy index + track caches + OSNet session gallery, AES-256-GCM vaulted thumbnails (never open raw faces), retention TTLs, immutable audit logs, and stratified fairness evaluation.

---

## 1. Local Deployment Architecture (2 Containers: `app` + `mailhog`)

All 6 real-time stages and 3 shared stores live inside a single `app` Python process so camera ingest threads share the JPEG frame ring buffer directly with the async Evidence Builder via in-process memory (`collections.deque` + `queue.Queue`), backed by **SQLite in WAL mode** and vectorized **NumPy** cosine similarity. (The multi-node `pgvector + Redis` topology is reserved for the **20-camera production scaling architecture** in Section 7.)

```mermaid
flowchart LR
    subgraph AppContainer["Container 1: app (Single Python Process)"]
        subgraph CamThreads["Per-Camera Threads (1..N)"]
            S1["1. Ingest (Webcam / RTSP / Video)\nWallClock or VideoPTSClock"]
            RB["In-Process Ring Buffer\n(Last 10s+ JPEG frames in RAM)"]
            S2["2. Detect & Track\nYOLO11n + ByteTrack + Zone Emb"]
            S4["4. Person-Object Link\nYOLO11n-Pose Wrists + HOI Rules"]
            S1 --> RB
            S1 --> S2 --> S4
        end

        subgraph AsyncEmb["Dedicated Async Embedding Thread"]
            Q["Bounded Embedding Queue"]
            S3["3. Identify & Signatures\nMobileCLIP-S0 / SCRFD+ArcFace / OSNet"]
            Q --> S3
        end

        subgraph CoreEngine["Core Control Plane (FastAPI + asyncio)"]
            S5["5. Threat Scorer (0-100)\nAdditive + Missing Floor + Auth Gate"]
            S6["6. Incident Manager\nEpisode Cooldown & Severity"]
            EV["Async Evidence Builder\nClip +-10s, Crops, PDF, SHA-256"]
            API["REST API + WebSocket + Static UI"]
        end

        subgraph SQLiteStores["3 Shared Stores (SQLite WAL + NumPy)"]
            DB_A["Asset Registry\n(UUID, 512-d Sig, Home Polygon, Crop Emb)"]
            DB_P["Person Registry (Consented)\n(512-d Face Emb, AES Vault Ref, Auth)"]
            DB_E["Event & Location Store\n(Trails, Incidents, Evidence Hashes, Audit)"]
        end

        S2 -- "track birth / state change" --> Q
        S3 -- "async ID patch" --> S2
        S4 --> S5 --> S6
        S6 --> EV
        RB -- "direct RAM slice [t0-10s, t0+10s]" --> EV
        S2 -. reads .-> DB_A
        S3 -. matches .-> DB_P
        S4 -. writes .-> DB_E
        EV -. writes .-> DB_E
        API <--> DB_A
        API <--> DB_P
        API <--> DB_E
    end

    MailHog["Container 2: mailhog\n(Mock SMTP :1025 / UI :8025)"]
    S6 -- "Critical Alert Email" --> MailHog
```

### Container & Local Runtime Services (`native .venv` + Phase 5 `docker-compose.yml`)
1. **`app`**: Python 3.11 + `FastAPI` / `Uvicorn` + `ONNX Runtime` (or OpenVINO/TensorRT) + thread-safe `SQLite` (`PRAGMA journal_mode=WAL`, `PRAGMA busy_timeout=5000`) + `ReportLab`/HTML report renderer, running natively on port `8001` via `python -m sentineltrack.main` in Phases 0–4 and packaged as container 1 in Phase 5 (`8001:8001` in `docker-compose.yml` so port `8000` stays free) serving the static web dashboard from `/`.
2. **`mailhog` (`mailhog/mailhog`) / Local Mock SMTP**: When `MAILHOG_ENABLED=false` during native `.venv` dev, alerts write structured `.eml`/JSON payloads to a local mock SMTP spool (`logs/mock_smtp/` or `aiosmtpd`); when `MAILHOG_ENABLED=true`, alerts deliver to MailHog (`:1025` SMTP / `:8025` UI).

### Repository Layout
```text
sentineltrack/
├── docker-compose.yml           # 2 containers: app + mailhog
├── pyproject.toml               # Typed, modular package config (ruff, mypy, pytest)
├── README.md                    # Setup, enrollment, webcam/video CLI, limitations
├── configs/
│   ├── system.yaml              # FPS targets, cooldowns, thresholds, retention days
│   ├── threat_weights.yaml      # Tunable 0-100 weights, after-hours & role policies
│   └── cameras.yaml             # Camera topology, home polygons, exits, floorplan coords
├── src/sentineltrack/
│   ├── main.py                  # FastAPI entrypoint + thread/queue lifecycle manager
│   ├── clock.py                 # WallClock (live) vs VideoPTSClock (offline accelerated eval)
│   ├── api/                     # REST endpoints, WebSocket streams, static UI mount
│   ├── ingest/                  # Camera reader + in-memory compressed JPEG ring buffer
│   ├── vision/                  # Detector, Pose, Async Embedding Worker (CLIP/ArcFace/OSNet)
│   ├── tracking/                # ByteTrack + zone crop-embedding/EMA baseline + state machine
│   ├── interaction/             # Wrist-keypoint HOI detector + handover chain builder
│   ├── correlation/             # Cross-camera handoff + episode manager + threat scorer
│   ├── evidence/                # Clip writer (+-10s), keyframe picker, HTML/PDF report, SHA-256
│   ├── alerts/                  # MailHog SMTP sender, webhook dispatcher, cooldown deduplicator
│   ├── privacy/                 # Consent validation, AES-GCM photo vault, deletion, retention, fairness
│   └── storage/                 # SQLite WAL repositories, NumPy vector index, audit log
├── dashboard/                   # Static / pre-built web UI (live feeds, trails, incidents, review)
├── eval/                        # Accelerated offline evaluation script + fairness slice check
├── sample_outputs/              # 2+ complete theft evidence packs + MailHog screenshots
├── docs/                        # 4-6 page Technical Report + 20-camera scaling architecture
└── tests/                       # Unit & integration tests (scorer, state machine, privacy, API)
```

---

## 2. AI/ML Model Stack & Realistic CPU/GPU Latency Budget

### Model Selection Matrix (All Embeddings Standardized to `512-d`)

| Task | Model / Algorithm | Runtime | Output | Why This Choice |
| :--- | :--- | :--- | :--- | :--- |
| **Object & Asset Detection** | **YOLO11n** (CPU default) / **YOLO11s** (GPU option), **pretrained COCO weights** | ONNX (INT8/FP16) / OpenVINO / TensorRT | BBox + COCO class (`laptop`, `cell phone`, `keyboard`, `mouse`, `tv`, `backpack`, `handbag`, `suitcase`, `book`, `person`) | Pretrained COCO avoids custom dataset collection overhead while covering standard office items and carry bags. `YOLO11n` keeps CPU inference predictable inside Windows Docker/WSL2; `YOLO11s` improves small-object recall on GPU. |
| **Non-COCO Stationary Asset Fallback** | **Home-Zone Embedding + EMA Foreground Mask** | OpenCV + MobileCLIP | Occupancy & departure signal | Covers non-COCO registered items mentioned in the spec (e.g. `server`, `projector`) inside their calibrated `home_polygon` without needing custom YOLO fine-tuning. |
| **Multi-Object Tracking** | **ByteTrack** | NumPy / C++ | Persistent `track_id` | Recovers low-confidence occluded detections when assets are partially covered by hands, with `< 0.5 ms/frame` CPU cost. |
| **Pose Estimation (Wrists & Head)** | **YOLO11n-pose** (COCO 17 keypoints) | ONNX / TensorRT | Wrists (`9,10`), Nose/Eyes/Ears (`0..4`) | Runs selectively when a person is near an asset or every 2nd–3rd frame; supplies both wrist coordinates (HOI) and yaw orientation proxy (head-scan loitering). |
| **Asset Visual Signature & Zone Check** | **`ImageEmbedder` (`512-d`)**: **MobileCLIP-S0** default + fast ONNX CNN fallback | ONNX (Async Thread / `--sync-embeddings`) | **512-d** L2-normalized vector | Behind a clean `ImageEmbedder` interface so a lightweight ONNX fallback works seamlessly if MobileCLIP export fails. Distills similar laptops, validates home-zone occupancy under lighting changes, and powers Section 9 NL search. |
| **Face Detection & Embedding** | **InsightFace `buffalo_sc`** (`SCRFD-500M` + `MobileFaceNet/ArcFace`) | ONNX (Async Thread) | 5-pt landmarks + **512-d** vector | Fast CPU face crop extraction (`~10–15 ms` on async thread) with calibrated cosine distance for TMR@FMR evaluation. |
| **Body Re-ID Fallback** | **OSNet (`osnet_x0_25_msmt17`)** | ONNX (Async Thread) | **512-d** L2-normalized vector | Lightweight Re-ID (`~0.6M` params) for clothing/build continuity when face is obscured (back turned, mask, cap) or moving across cameras. |

### Non-Blocking CPU Inference Architecture (`≥ 10 FPS` CPU / `≥ 25 FPS` GPU)
Heavy embedding extraction never runs synchronously inside the frame tracking loop. When a new track spawns or changes state, a crop reference is pushed to a **bounded non-blocking `AsyncEmbeddingQueue`** (`maxsize=16`, drop-oldest-stale if saturated):

| Loop Component | Execution Thread & Cadence | Realistic Laptop CPU Latency (Docker/WSL2) | GPU Latency (TensorRT) |
| :--- | :--- | :---: | :---: |
| **YOLO11n + ByteTrack** | Main camera thread, every frame (`640×640` or `480×480` CPU config) | `25–45 ms` (`~22–35 FPS` raw) | `3–5 ms` |
| **YOLO11n-Pose** | Main thread, every frame *only when person-asset distance `< 1.5 m`*, else every 3rd frame | `15–22 ms` (amortized `~6–10 ms`) | `2 ms` |
| **MobileCLIP-S0 / ArcFace / OSNet** | **Separate Async Embedding Thread** (on track birth, every `15–20` frames if unverified, or state transition) | `0 ms` blocking on main loop (`15–35 ms` out-of-band) | `0 ms` blocking (`2–4 ms` out-of-band) |
| **Total Main Loop Budget** | **Per Camera Stream** | **`~35–55 ms` → `18–28 FPS` steady (safely `≥ 10 FPS`)** | **`~6–8 ms` → `100+ FPS`** |

---

## 3. State Machines & Person-Object Interaction Logic

### A. Asset Lifecycle State Machine (Including Checked-Out Suppression)

```mermaid
stateDiagram-v2
    [*] --> in_place: Registered & home zone occupied
    in_place --> in_hand: Wrist coupling + displacement > d_move
    in_place --> moved: Outside home polygon, no wrist attached
    in_hand --> in_place: Put down inside home polygon
    in_hand --> moved: Put down outside home polygon
    in_hand --> concealed: Overlaps bag/torso & disappears
    concealed --> in_hand: Reappears near carrier wrists
    concealed --> out_of_view: Carrier exits FOV
    in_hand --> out_of_view: Carrier + asset exit FOV
    in_hand --> checked_out: Verified borrower exits with active checkout
    out_of_view --> checked_out: Active checkout matches last holder (ts <= due_at)
    moved --> in_hand: Wrist coupling by person
    out_of_view --> in_place: Re-detected at home polygon
    out_of_view --> moved: Re-detected on same/adjacent camera
    out_of_view --> missing: Clock elapsed > T_missing (30s) & home empty & unseen
    concealed --> missing: Carrier exits & asset unseen > T_missing (30s)
    checked_out --> missing: Checkout overdue (ts > due_at) & still absent
    missing --> moved: Re-identified via 512-d visual signature
    missing --> in_place: Returned to home polygon
```

#### Home-Zone Baseline Check (Replacing Raw Pixel SSIM)
Raw SSIM triggers false empties on lighting flicker and shadows. Instead, every `N` frames when **no person bbox overlaps** the asset's `home_polygon`:
1. Crop `home_polygon` from the current frame and compare its `512-d` **`MobileCLIP-S0`** embedding against the registered baseline crop embedding (cosine similarity `τ_zone_occ = 0.82`), combined with an **adaptive EMA foreground mask** ratio.
2. If similarity drops below `0.82` AND foreground mask indicates departure (and no matching COCO box remains inside `home_polygon`), mark home spot empty and start the `T_missing` (`30 s`) timer on the active `Clock`.

#### Identical Asset Disambiguation
For a detected COCO item (e.g. `laptop`) outside a home zone:
$$\text{Score}(B, a) = 0.75 \cdot \cos(e_B, e_a) + 0.25 \cdot \exp\left(-\frac{\|c_B - c_{a,t-1}\|_2}{\sigma_{\text{dist}}}\right)$$
matched only across unregistered/currently displaced (`in_hand` / `moved` / `out_of_view`) candidates of compatible category (`≥ 0.62` cosine/spatial threshold).

### B. Person Identification & Lookalike Safety
1. **Face Match + Margin Gate**: Match `512-d` ArcFace embedding against `PERSON_EMBEDDINGS`. Accept identity $p_1$ only if:
   $$s_1 \ge \tau_{\text{face}} \; (0.48) \quad \text{AND} \quad (s_1 - s_2) \ge \Delta_{\text{margin}} \; (0.06)$$
   * If $s_1 \ge 0.48$ but $s_1 - s_2 < 0.06$ (lookalike employees), do **not** guess—tag as `Unknown #N (Ambiguous)` with candidate scores in metadata and route to human verification (`Warning`) if handling sensitive assets.
2. **Ephemeral Session Body Re-ID**: Upon verified face match ($s_1 \ge 0.55$), push OSNet `512-d` embedding into an in-memory session gallery (TTL `4 hours`, purged daily). When face is hidden (mask, cap, back turned), match body Re-ID (`τ_body = 0.72`) with exponential confidence decay over time since last face verification:
   $$c_{\text{eff}}(t) = c_{\text{body}} \cdot \exp\left(-\frac{t - t_{\text{last\_face}}}{\tau_{\text{decay}}}\right)$$
   Revert to `Unknown #N` if $c_{\text{eff}}(t) < 0.45$.

### C. Person-Object Interaction (HOI) Events
All distances are normalized by person bbox height $H_p$ and debounced over consecutive frames using the active `Clock`:
* **`PICKED_UP`**: Wrist distance to asset center `≤ 0.18 * H_p` for `≥ 4` frames + displacement from home polygon `> 0.08 * diag(home)`.
* **`PUT_DOWN`**: Wrist distance `> 0.25 * H_p` and asset velocity `< 3 px/frame` for `≥ 6` frames.
* **`PLACED_IN_BAG`**: Asset in `in_hand` achieves overlap `IoA(asset, bag) ≥ 0.55` (with carried `backpack`/`handbag`/`suitcase` or person torso) and disappears for `≥ 5` frames while bag stays tracked.
* **`HANDED_OVER`**: $P_2$ wrist couples (`≤ 0.18 * H_{p2}`) within `Δt ≤ 2.5 s` of $P_1$ releasing (`> 0.25 * H_{p1}`). Appends `(P_1, P_2, ts, camera_id)` to `episode.handover_chain`.
* **`CARRIED_OUT_OF_ZONE`**: Person carrying `in_hand` or `concealed` asset crosses a zone boundary polygon or exit corridor.

---

## 4. Explainable Threat Scoring (`0–100`) & Incident Deduplication

### Formula (Corrected: Mutually Exclusive Identity Penalties, Missing Floor, & Borrower-Verified Check-Out)

Let `person_id` be the resolved UUID (`None` if `Unknown #N`), and let `is_authorized(person_id, asset_id, ts)` be the single unified authorization check (returning `True` if `person_id == asset.owner_id`, `(asset_id, person_id)` exists in `ASSET_AUTHORIZATIONS`, or an active `CHECKOUT` exists where `borrower_id == person_id` and `ts <= due_at`).

1. **Verified Check-Out Override**:
   If an active check-out exists **AND** `person_id is not None` **AND** `person_id == active_checkout.borrower_id` **AND** `ts <= active_checkout.due_at`:
   $$S_{\text{threat}} = 0 \quad (\text{Severity: } \texttt{INFO}, \text{ Reason: "verified borrower check-out (0)"}) $$
   *(Note: If a stranger or different employee touches a checked-out asset, this override does **not** apply and full threat scoring runs.)*

2. **Standard Episode Threat Score**:
   $$\text{raw\_sum} = \sum_{i} w_i \cdot \mathbb{I}(\text{signal}_i)$$
   $$S_{\text{threat}} = \text{clip}\Big(\max\big(\text{raw\_sum}, \; 75 \cdot \mathbb{I}(\texttt{ASSET\_MISSING\_TIMEOUT})\big), \; 0, \; 100\Big)$$

| Signal ID | Strict Activation Condition | Points | Explainable Reason Label |
| :--- | :--- | :---: | :--- |
| **`CONCEALMENT`** | `PLACED_IN_BAG` or under-clothes/torso occlusion while held | **`+35`** | `"concealed in bag (+35)"` |
| **`EXIT_TRAJECTORY`** | Carrying/concealing person moves toward exit (`cos(v, exit_vec) > 0.6`) or triggers `CARRIED_OUT_OF_ZONE` | **`+25`** | `"moving to exit (+25)"` |
| **`UNKNOWN_PERSON`** | **`person_id is None`** (`Unknown #N`) handling or loitering near asset *(mutually exclusive with `NOT_AUTHORISED`)* | **`+25`** | `"unidentified person Unknown #3 (+25)"` |
| **`NOT_AUTHORISED`** | **`person_id is not None`** AND `not is_authorized(person_id, asset_id, ts)` *(mutually exclusive with `UNKNOWN_PERSON`)* | **`+20`** | `"not authorised (+20)"` |
| **`ROLE_OR_TIME_RULE`** | `role == 'visitor'` handling restricted/server asset, OR unauthorized handling between `21:00–06:00` | **`+15`** | `"after-hours access 21:42 (+15)"` |
| **`LOITERING_HEAD_SCAN`** | Near asset `> 20 s` without authorization AND `≥ 3` head-yaw turns (`> 30°`) in `10 s` | **`+10`** | `"loitering & looking around (+10)"` |
| **`HIGH_VALUE_ASSET`** | `asset.high_value == true` AND (`UNKNOWN_PERSON` OR `NOT_AUTHORISED`) is active during **loitering OR movement** | **`+10`** | `"high-value asset (+10)"` |
| **`ASSET_MISSING_TIMEOUT`** | Asset state reaches `missing` (home empty `> 30 s`, unseen globally, no active valid check-out) | **Floor `75`** | `"asset missing >30s (floor 75)"` |

### Boundary Policy Check (Verified in Unit Tests)
* **Unknown person loitering near high-value asset (before touching):** `UNKNOWN_PERSON (+25) + LOITERING_HEAD_SCAN (+10) + HIGH_VALUE_ASSET (+10) = 45` → **`WARNING`** (`40–70`). Matches the specification table.
* **Unknown person loitering near standard asset (before touching):** `25 + 10 = 35` → **`INFO`** (`0–39`).
* **Concealed + moving to exit + not authorized employee:** `35 + 25 + 20 = 80` → **`CRITICAL`** (`> 70`).
* **Incident Deduplication**: One incident per `(asset_id, episode_id)` with `120 s` cooldown; re-notifies within cooldown **only** if severity escalates (`INFO → WARNING → CRITICAL`).

---

## 5. Unified SQLite WAL Schema & REST API Contract

### Database ER Diagram (All IDs `UUID TEXT`, All Vectors `512-d float32 BLOB`)

```mermaid
erDiagram
    PERSONS {
        text id PK "UUID"
        text org_employee_id
        text name
        text role
        text department
        boolean consent_given
        text consent_version
        text consented_at
        text encrypted_ref_photo_path
        text deleted_at
    }
    PERSON_EMBEDDINGS {
        text id PK "UUID"
        text person_id FK "UUID -> PERSONS.id"
        blob face_embedding "512-d float32 (2048 bytes)"
        text created_at
    }
    ASSETS {
        text id PK "e.g. LAP-014"
        text name
        text category
        real value
        boolean high_value
        text owner_id FK "Nullable UUID -> PERSONS.id"
        text home_camera_id
        text home_polygon_json
        blob home_crop_embedding "512-d float32"
        blob visual_signature "512-d float32"
        text current_state
        text last_camera_id
        text last_position_json
        text last_seen_at
    }
    ASSET_AUTHORIZATIONS {
        text asset_id FK "PK part"
        text person_id FK "PK part (UUID -> PERSONS.id)"
        text granted_at
    }
    CHECKOUTS {
        text id PK "UUID"
        text asset_id FK
        text borrower_id FK "UUID -> PERSONS.id"
        text start_at
        text due_at
        text returned_at
        text approved_by
    }
    EVENTS {
        text id PK "UUID"
        text asset_id FK
        text person_id FK "Nullable UUID"
        text temp_unknown_label
        text camera_id
        text event_type
        text position_bbox_json
        real identity_confidence
        text occurred_at
    }
    INCIDENTS {
        text id PK "UUID"
        text episode_key
        text asset_id FK
        text primary_person_id FK "Nullable UUID"
        text severity
        integer threat_score
        text top_reasons_json
        text handover_chain_json
        text review_status
        text evidence_dir
        text report_pdf_path
        text created_at
    }
    EVIDENCE_FILES {
        text id PK "UUID"
        text incident_id FK
        text file_type
        text file_path
        text sha256_hash
        text expires_at
    }
    AUDIT_LOGS {
        text id PK "UUID"
        text action
        text actor
        text target_type
        text target_id
        text metadata_json
        text created_at
    }

    PERSONS ||--o{ PERSON_EMBEDDINGS : has
    PERSONS ||--o{ ASSETS : owns
    ASSETS ||--o{ ASSET_AUTHORIZATIONS : authorizes
    PERSONS ||--o{ ASSET_AUTHORIZATIONS : permitted_for
    ASSETS ||--o{ CHECKOUTS : loaned_in
    PERSONS ||--o{ CHECKOUTS : borrows
    ASSETS ||--o{ EVENTS : generates
    ASSETS ||--o{ INCIDENTS : triggers
    INCIDENTS ||--o{ EVIDENCE_FILES : contains
```

### Mandatory & Operational REST Endpoints
* `POST /assets` — Register asset (`id`, `name`, `category`, `value`, `owner_id`, `home_camera_id`, `home_polygon`, `photo(s)`), extract `512-d` `MobileCLIP-S0` signature + baseline home-crop embedding.
* `POST /persons/enroll` — Requires `consent_given=true`; computes `512-d` ArcFace embedding; encrypts reference thumbnail via AES-256-GCM; writes `AUDIT_LOGS`.
* `DELETE /persons/{id}` — Atomically purges `PERSON_EMBEDDINGS` in SQLite AND evicts the person's vectors from the live in-memory NumPy index, active track caches, and OSNet session gallery; wipes AES-vault photo, unlinks non-incident event references, marks `deleted_at`, and records deletion in `AUDIT_LOGS`.
* `GET /assets/{id}/location` — Returns current state, home position, last seen camera/coordinates, and current handler/confidence.
* `GET /assets/{id}/history` — Returns chronological initial-to-current trail for floorplan/camera rendering.
* `GET /incidents` & `GET /incidents/{id}` — Incident list & full evidence detail (identity card pulled strictly from org registry, threat reasons, handover chain, SHA-256 manifest, report link).
* Supporting endpoints: `GET /query?q=...` (asset status / who-touched / NL CLIP search), `PATCH /incidents/{id}/review`, `POST /checkouts`, `POST /checkouts/{id}/return`, `GET /incidents/{id}/verify`, `GET /audit-logs`.

---

## 6. Privacy, Responsible Design & Evidence Pipeline

1. **Consent & Minimization**: `POST /persons/enroll` blocks enrollment without explicit consent metadata. Inference workers see only `512-d` embeddings, never raw enrollment images.
2. **AES-256-GCM Encrypted Photo Vault**: Reference thumbnails for the M8 Incident Identity Card are encrypted on disk at rest, decrypted *only* when assembling an authorized Warning/Critical report, and destroyed on `DELETE /persons/{id}` or retention expiry.
3. **Retention & Auto-Purge**: `Unknown #N` and session body Re-ID templates expire after `4 h`; routine `EVENTS` purge after `30 d` (configurable); `EVIDENCE_FILES` expire after `90 d` via background retention sweep logged to `AUDIT_LOGS`.
4. **Immutable Audit Trail**: Append-only logging of enrollments, deletions, identity card renders, evidence downloads, and analyst reviews.
5. **Fairness Evaluation (`eval/fairness_check.py`)**: Reports stratified Face ID TMR & FMR across lighting/angle/occlusion and demographic test slices, enforcing strict `"Unknown #N"` fallback without guessing.
6. **Decoupled Alerting & Tamper-Evident Evidence Pack**: On Warning/Critical trigger at $t_0$, the Alert Manager dispatches email/webhook notifications **immediately** (sub-second alert latency) with key context and trigger snapshot. In parallel, the async Evidence Builder waits for $t_0 + 10\text{ s}$ of post-event frames, slices `[t0 - 10s, t0 + 10s]` from the camera thread's RAM ring buffer into an annotated `clip.mp4`, extracts stamped keyframes (`approach`, `pick_up`, `concealment`, `exit`), selects sharpest face/body crops, renders JSON + 1-page HTML/PDF report, and hashes every file with **SHA-256** (`manifest.sha256` + DB `EVIDENCE_FILES`).

---

## 7. Scaling to 20 Cameras & Interview Defense (Production Blueprint)

While the local deliverable uses **2 containers (`app` + `mailhog`)** with SQLite WAL, scaling to **20+ cameras (`20 × 15 FPS = 300 FPS`)** transitions to the distributed multi-container topology:

1. **Stateless Edge/Worker Sharding**: Split `CamThreads` into dedicated horizontal worker containers (or edge Jetson/Pi ONNX/TensorRT nodes), each holding its local `10 s` JPEG ring buffer (`~25–40 MB` per camera) and exposing an internal HTTP/gRPC clip-export endpoint triggered only when an incident fires. Zero raw video streams to the database.
2. **Central Event Bus & State Stores**: Workers publish lightweight JSON track/HOI events (`~1 KB/msg`, `< 600 msg/s` total across 20 cameras) over **Redis Streams** to a stateless **Correlation & Threat Scorer** backed by **PostgreSQL + `pgvector`** (HNSW index `< 2 ms` for `512-d` lookups) and debounced location writes.
3. **Topology-Scoped Cross-Camera Re-ID**: `cameras.yaml` defines a directed room adjacency graph with min/max transit times `[min_s, max_s]`. Camera hand-off queries only adjacent cameras inside the transit window, bounding Re-ID matching to $O(\text{neighbors})$ rather than scanning all 20 feeds.
4. **Lookalike Employees**: Margin check (`s1 - s2 >= 0.06`) prevents guessing between lookalikes; session clothing Re-ID and context disambiguate when possible, otherwise labeling `Unknown #N (Ambiguous)` with a `Warning` for analyst review instead of a false `Critical` theft accusation.

---

## 8. Accelerated Offline Evaluation Protocol

To iterate quickly without waiting 1 real-time hour per tuning run:
* **`VideoPTSClock` + `--sync-embeddings` Determinism**: During offline evaluation (`--accelerated --sync-embeddings`), frame processing runs as fast as CPU allows with zero `time.sleep` pacing, and embedding extraction runs synchronously so the async queue never drops embeddings during accuracy scoring; all stateful timers (`30 s` missing, `20 s` loitering, `120 s` cooldown, `5 min` out-of-place) advance strictly from video presentation timestamps (`frame_idx / source_fps`).
* **Normal-Footage FPR Protocol**: Evaluate on `10–15 minutes` of continuous normal office activity (`9,000–13,500` frames at `15 FPS`, completing in ~`5–8 min` on CPU) and compute **extrapolated false alerts per hour** (`false_alerts / evaluated_hours`), explicitly stating the clip duration and extrapolation in the 4–6 page Technical Report alongside all 6 required metric tables (`mAP@0.5`, `IDF1`/`IDSW/min`, `TMR@FMR` + `Unknown` accuracy, event `P/R/F1`, theft alert rates, and end-to-end `FPS` + `event-to-MailHog latency`).
