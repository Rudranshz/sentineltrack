# SentinelTrack — Smart Asset Tracking & Privacy-Preserving Detection

Real-time camera-based office asset tracking, multi-object tracking (`ByteTrack`), pose-driven person-object interaction (`HOI`), explainable threat scoring (`0–100`), immediate `t0` alerting, SHA-256 tamper-evident evidence packing, and a zero-build static operations dashboard packaged in a **2-container stack (`app` + `mailhog`)** with full native `.venv` support.

See [docs/technical_report.md](docs/technical_report.md) ([PDF](docs/technical_report.pdf)) and [technical_blueprint.md](technical_blueprint.md) for the full design, benchmark methodology, stratified privacy/fairness audit, and 20-camera scaling plan.

---

## Quickstart 1: Single-Command Docker (`app` + `mailhog`)

Start the full 2-container stack with a single command (on a fresh clone with an empty `./models/` directory, `scripts/docker_entrypoint.py` automatically downloads and verifies the required `.onnx` models into `./models/` before starting `sentineltrack.main`):

```bash
docker compose up --build
```

- **Dashboard Web UI:** <http://localhost:8001/> (auto-seeds `DEMO-LAPTOP-01`, `Alice Vance`, and loops `demo/sample_office_clip.mp4` on `cam-01` via `DEMO_AUTOSTART=true`)
- **MailHog Web Mailbox:** <http://localhost:8025/> (receives immediate `t0` `CRITICAL` alert emails over SMTP `:1025`)
- **OpenAPI Docs:** <http://localhost:8001/docs>

---

## Quickstart 2: Native Local `.venv` (Without Docker)

> **Windows Note:** Always invoke Python tools via `.\.venv\Scripts\python.exe -m ...` rather than `.venv\Scripts\*.exe` shims if Windows Application Control is enabled.

### 1. Create Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[vision,dev]"
```

### 2. Populate Real ONNX Models (`models/`)
```powershell
.\.venv\Scripts\python.exe -m scripts.setup_models
```
Populates `models/yolo11n.onnx`, `models/yolo11n-pose.onnx`, `models/det_500m.onnx`, `models/w600k_mbf.onnx`, `models/osnet_x0_25.onnx`, and `models/mobileclip_s0_image.onnx`.

### 3. Run the Server
```powershell
# With demo sample video & seeded workstation asset:
.\.venv\Scripts\python.exe -m sentineltrack.main --demo

# Or standard server mode (reads configs/cameras.yaml; writes alerts to logs/mock_smtp/ when MAILHOG_ENABLED=false):
.\.venv\Scripts\python.exe -m sentineltrack.main
```
Open <http://127.0.0.1:8001/>.

---

## Verification, Evaluation & Report Generation Commands

```powershell
# 1. Lint, typecheck, and full pytest suite
.\.venv\Scripts\python.exe -m ruff check src tests scripts eval
.\.venv\Scripts\python.exe -m mypy src
.\.venv\Scripts\python.exe -m pytest -v

# 2. Generate/refresh headless evaluation fixture, or record labeled webcam clips (supports --no-gui headless terminal hotkeys)
.\.venv\Scripts\python.exe -m scripts.record_eval_clips --generate-fixture
.\.venv\Scripts\python.exe -m scripts.record_eval_clips --camera 0 --clip-id desk_theft_01 --scenario bag_concealment --no-gui

# 3. Run 6-row deterministic evaluation + live ONNX speed benchmark + failures export
.\.venv\Scripts\python.exe -m eval.evaluate

# 4. Run stratified privacy & face recognition fairness audit (real SCRFD + ArcFace ONNX)
.\.venv\Scripts\python.exe -m eval.fairness_check

# 5. Replay 2 end-to-end theft episodes into verified sample_outputs/ packs
.\.venv\Scripts\python.exe -m scripts.generate_sample_outputs

# 6. Build 4-page docs/technical_report.pdf (fpdf2) + docs/technical_report.md
.\.venv\Scripts\python.exe -m scripts.build_technical_report_pdf
```

---

## REST & Streaming API Summary

| Endpoint | Purpose |
| :--- | :--- |
| `GET /`, `GET /health`, `GET /favicon.ico` | Static SPA UI, SQLite WAL / ONNX backend health, favicon suppression |
| `GET /cameras`, `GET /cameras/{id}/latest.jpg`, `GET /cameras/{id}/stream` | Camera inventory, latest raw/annotated frame, live `multipart/x-mixed-replace` MJPEG stream |
| `POST /assets`, `GET /assets`, `GET /assets/{id}/location`, `GET /assets/{id}/history`, `GET /query?q=...` | Asset registration (`512-d` signature + home baseline), real-time state, movement trail, structured queries |
| `POST /persons/enroll`, `GET /persons`, `DELETE /persons/{id}` | Explicit-consent enrollment (`AES-256-GCM` vault) & atomic SQLite/vault/RAM erasure |
| `POST /checkouts`, `GET /checkouts`, `POST /checkouts/{id}/return` | Borrower-verified authorized check-out ledger & return workflow |
| `GET /alerts`, `GET /incidents`, `GET /incidents/{id}`, `PATCH /incidents/{id}/review` | Live alert feed, incident details + registry Identity Card, analyst `TRUE_ALARM`/`FALSE_ALARM` review |
| `GET /incidents/{id}/verify`, `GET /incidents/{id}/report`, `GET /incidents/{id}/clip`, `GET /incidents/{id}/artifacts/{path}` | Live SHA-256 tamper verification, HTML/1-page PDF download, `clip.mp4` download, keyframes/crops |
| `GET /privacy/status`, `POST /privacy/retention/run`, `GET /audit-logs` | Compliance metrics, `Clock`-aware TTL purge (`4 h` / `30 d` / `90 d`), immutable audit logs |

---

## Known Limitations

- **Pretrained COCO Scope vs Custom Hardware:** Default `yolo11n` detects standard COCO categories (`laptop`, `cell phone`, `backpack`, `handbag`, `suitcase`, `keyboard`, `mouse`, `tv`, `book`). Unregistered/arbitrary shapes inside registered `home_polygon` regions rely on the `MobileCLIP-S0` cosine (`>= 0.82`) + EMA foreground emptiness check rather than generic class labels.
- **Browser `mp4v` Codec Support:** `EvidencePackBuilder` writes annotated `clip.mp4` using OpenCV `mp4v` (MPEG-4 Part 2) for universal zero-GPL dependency safety. Some browsers omit inline `mp4v` playback, so the Dashboard provides a direct **`Download clip.mp4`** endpoint (`/incidents/{id}/clip`) alongside HTML/PDF reports and chronological JPEG keyframes.
- **Single-Host Concurrency Ceiling:** Local packaging targets 1–4 cameras inside a single Python process with SQLite WAL. Scaling to 20+ cameras requires switching to distributed worker nodes, Redis Streams, and PostgreSQL/`pgvector` (detailed in [docs/technical_report.md](docs/technical_report.md)).
- **Evaluation Lighting & Occlusion:** Real `SCRFD det_500m` degrades under surgical masks covering the nose/mouth (`face_detected_rate=0.667` in `eval/fairness_report.json`), falling back cleanly to `OSNet` body Re-ID and `Unknown #N` rather than guessing identity. Extended multi-frame pillar occlusions (`>4` frames) with sudden spatial jumps can trigger ByteTrack ID switches (`eval/failures/02_track_id_switch_...png`).
