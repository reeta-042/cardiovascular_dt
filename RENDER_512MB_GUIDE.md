# Running CardioTwin Backend on Render 512 MB RAM (Free / Starter)

This guide is for the backend/DevOps teammate deploying the **CardioTwin FastAPI API** onto **Render's 512 MB RAM tier** (Free or Starter).

---

## 1. Why the Current Stack Exceeds 512 MB

Out of the box, the backend uses ~1.0–1.7 GB peak RAM even with `--workers 1`. Almost all of that memory comes from **two heavy ML frameworks**, not from our models or business logic:

| Component | Current Estimated RAM Impact | Why It Uses So Much |
| :--- | :---: | :--- |
| **Base API** (FastAPI, Uvicorn, SQLAlchemy, NumPy, SciPy, Pandas, Scikit-Learn) | **~150–250 MB** | Core HTTP/WS server, DB ORM, ODE solver, and signal processing |
| **MindSpore 2.9 Runtime** (`twin/sensor_observation.py`) | **+300–500 MB** | Imports full MindSpore framework just to run two tiny 3-layer MLPs (`backbone_features_best.ckpt` is 21 KB; `cardiosynx.ckpt` is 47 KB) |
| **EasyOCR + PyTorch CPU** (`ehr/ocr/easyocr_engine.py`) | **+500 MB – 1.0 GB** | Lazily loads PyTorch CPU + ~95 MB English OCR weights on the first PDF/photo EHR upload and caches `_READER` forever |
| **Tesseract + PyMuPDF + Pillow** | **~50–120 MB peak** | Runs briefly during document page decoding |
| **Current Total (All Loaded)** | **~1.0 – 1.7 GB** | **Exceeds 512 MB -> OOM (`exit 137`)** |

---

## 2. Target RAM Budget After Optimization

| Optimization Step | RAM Saved | Remaining Peak RSS | Fits 512 MB? |
| :--- | :---: | :---: | :---: |
| **Baseline (Current `Dockerfile` + `requirements.lock`)** | 0 MB | ~1.0–1.7 GB | No (OOMs) |
| **1. Remove `easyocr` (PyTorch) + `matplotlib`** | **~500 MB – 1.0 GB** | ~450–750 MB | Borderline (still risky under spikes) |
| **2. Replace runtime `mindspore` inference with NumPy** | **~300–500 MB** | **~150–250 MB** | **Yes (comfortable headroom)** |
| **3. Keep `--workers 1` + external Postgres + no Ollama** | Prevents duplication | **~150–250 MB** | **Yes (production-safe on 512 MB)** |

Total memory freed across Steps 1 + 2: **~800 MB – 1.5 GB**.

---

## 3. Exact Step-by-Step Changes Required

### Step 1: Remove `easyocr` (PyTorch) and `matplotlib` from the Runtime Image

**Why it's safe:**
- `ehr/pipeline.py` (lines 136–154) already checks `easy_engine.available()` and **automatically falls back to `tesseract` single-engine OCR** if `easyocr` is not installed.
- Even better, the React Native app will primarily send structured JSON (`structured_static`) or on-device OCR text (`tesseract_text`), which bypasses server-side `EasyOcrEngine` completely.
- `matplotlib` is listed in `requirements.lock` (line 26), but is **not imported anywhere** in `app/`, `twin/`, `ehr/`, `sensor/`, `physiology/`, or `fusion/`.

**What to change:**
1. Create a slim `requirements-render.txt` (or trim `requirements.txt`) excluding `easyocr` and `matplotlib`.
2. In `Dockerfile`:
   - Set `ARG PRELOAD_EASYOCR=0` (or remove the `easyocr` preload block on lines 72–83) so the container image doesn't bake in PyTorch/EasyOCR weights.
   - Keep `tesseract-ocr` and `tesseract-ocr-eng` installed via `apt-get` if server-side PDF/image OCR is still desired.
3. **Important — Update `deployment/health.py`:**
   - Currently `_REQUIRED` (line 13) includes `"easyocr"` and `readiness_status()` marks the service **not ready (`503`)** if `"easyocr"` cannot be imported.
   - Remove `"easyocr"` from `_REQUIRED` (and update `components["easyocr_reader"]` to report `required: False` or optional) so `/health/ready` returns `200 OK`.

---

### Step 2: Replace Runtime `mindspore` with Pure-NumPy Inference

**Why it works with zero accuracy loss:**
Look at `training/models.py`:
- `FeatureBackbone` (`backbone_features_best.ckpt`, 21 KB):
  - Input: `12` features -> `Dense(12, 64, tanh)` -> `Dense(64, 64, tanh)` -> `Dense(64, 4)` -> `Sigmoid` -> linear scale to `[R, C, HR, SV]` bounds.
- `PriorAwareFeatureBackbone` (`cardiosynx.ckpt`, 47 KB):
  - Input: `21` values -> `Dense(21, 96, tanh)` -> `Dense(96, 96, tanh)` -> `Dense(96, 4)` -> `Sigmoid` -> linear scale to `[R, C, HR, SV]` bounds.

We do **not** need the 300–500 MB MindSpore runtime in production just to evaluate two 3-layer MLPs.

**What to change:**
1. **One-time offline export script** (run locally where `mindspore` is installed):
   - Load `backbone_features_best.ckpt` and `cardiosynx.ckpt` via `ms.load_checkpoint(...)`.
   - Save the weight matrices (`W0, b0, W1, b1, W2, b2`) into `.npz` files (e.g., `backbone_weights.npz` and `cardiosynx_weights.npz`).
   - Verify with a unit test that `np.max(np.abs(numpy_out - mindspore_out)) < 1e-5` across random/validation inputs.
2. **Update `twin/sensor_observation.py`**:
   - Implement a 15-line pure-NumPy forward pass (`tanh` -> `tanh` -> linear -> `1 / (1 + exp(-z))` -> bound scaling) inside `features_to_theta()` (lines 182–215) and `features_and_prior_to_theta()` (lines 232–277) using the `.npz` weights when `mindspore` is not installed (or as the default fast path).
3. **Remove `mindspore` from `requirements-render.txt`** (keep `mindspore` in `requirements.txt` / `requirements-dev.txt` for training).
4. **Update `deployment/health.py`**:
   - Remove `"mindspore"` from `_REQUIRED` (line 13) and update `_artifact_load_status()` (lines 56–61) to validate the `.npz` weight files when running in NumPy-serving mode so `/health/ready` stays green (`200 OK`).

---

### Step 3: Fix `Dockerfile` Build & Render Port Binding

1. **Fix `COPY --from=wheelhouse` in `Dockerfile` (line 24):**
   - `Dockerfile` currently uses `COPY --from=wheelhouse . /wheelhouse/`, which relies on a Docker Compose named build context (`docker-compose.yml`). Render's single-Dockerfile builder does not pass a `wheelhouse` named context and will fail on that line.
   - Use a separate `Dockerfile.render` (or remove the `wheelhouse` stage copy and run `pip install -r requirements-render.txt` directly).
2. **Bind Render's dynamic `$PORT`:**
   - Render injects `$PORT` (usually `10000`), while `Dockerfile` hardcodes `--port 8000` (line 118).
   - Set Render's Docker Start Command (or `CMD`) to:
     ```sh
     sh -c "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --proxy-headers --forwarded-allow-ips=*"
     ```
3. **Keep `--workers 1`:**
   - Saves RAM (no duplicated Python processes) and is **required** because live WebSocket rooms (`TelemetryConnectionManager` in `app/services/telemetry.py`) are stored in-memory per process.

---

### Step 4: Render Environment & Service Configuration

Configure these in the Render Dashboard:

| Setting | Value | Reason |
| :--- | :--- | :--- |
| **PostgreSQL** | Render Managed Postgres (or Neon/Supabase) | Required so data persists across restarts and doesn't use the in-memory store (`max_store_patients = 500`) |
| `DATABASE_URL` | `postgresql+psycopg://user:pass@host:5432/db` | Enables durable persistence |
| `CARDIOTWIN_RUN_MIGRATIONS` | `1` | Runs `alembic upgrade head` automatically via `docker/entrypoint.sh` |
| `CARDIOTWIN_AUTH_REQUIRED` | `true` | Enforces JWT auth in production |
| `CARDIOTWIN_JWT_SECRET` | `<random-48+-char-secret>` | Prevents ephemeral secrets on restart |
| `CARDIOTWIN_MODEL_DIR` | `/models` | Points to staged model artifacts |
| `OLLAMA_ENABLED` | `false` | Keeps deterministic fallback active (Ollama needs 2.5–4 GB RAM separately) |
| `CARDIOTWIN_MAX_UPLOAD_MB` | `10` (optional, down from `20`) | Prevents huge multipart uploads from spiking memory |
| **Health Check Path** | `/health/live` (or `/health/ready` after Step 1 & 2 updates) | Fast liveness check |

*(Optional: Leave `OBJECT_STORE_*` unset if patients use the default `derived_only` retention policy; raw `.bin` retention requires an external S3/R2/MinIO bucket + `CARDIOTWIN_RAW_PACKET_ENCRYPTION_KEY`.)*

---

## 4. Render Free vs. Starter (512 MB) Warning

Even after getting RAM down to ~150–250 MB:
- **Render Free (512 MB)** **spins down after 15 minutes of inactivity**, causing a **30–60 second cold start** on the first request. That can time out mobile BLE uploads and drop WebSocket connections unless the mobile app implements retry + reconnect backoff. Render Free Postgres also expires after 30 days.
- **Render Starter (\$7/mo, 512 MB)** stays awake 24/7 with no cold starts, making it the minimum practical tier for live BLE + WebSocket demos.

---

## 5. Structural Deficits & Architectural Trade-Offs

Shrinking the backend to fit inside 512 MB on Render introduces several **structural limitations** you and the mobile app must account for:

### 5.1 Loss of Dual-Engine OCR & Automatic Twin Seeding (`ehr/quality.py`, `app/main.py`)
- **What breaks when `easyocr` is removed:**
  - When a user uploads a PDF or photo to `POST /ehr/records`, `ehr/pipeline.py` falls back to `tesseract` alone (`ocr_mode = "single_engine"`).
  - In `ehr/quality.py` (`assess_status()`, lines 51–54), **`single_engine` records are hardcoded to return `status = "needs_review"`**—they can *never* automatically become `"validated"`.
  - In `app/main.py` (`_record_event()`, lines 75–78), **only `"validated"` records automatically seed `TwinEngine`**. So a photo/PDF EHR upload without EasyOCR will save the record, but **will NOT automatically initialize the patient's digital twin**.
- **Accuracy deficit:** Tesseract alone is significantly less accurate than EasyOCR on skewed, shadowed, or low-contrast mobile phone photos of lab reports, and cross-engine conflict detection (`field_conflicts`) is lost.
- **How to work around it:**
  - In React Native, default to **manual structured JSON entry** (`structured_static`, which sets `ocr_mode = "structured"` -> `validated`), OR run on-device OCR (ML Kit) and submit `POST /ehr/priors` explicitly after reviewing extracted fields.

### 5.2 Model Weight Synchronization & Test Parity (`twin/sensor_observation.py`, `deployment/artifact_loader.py`)
- **Checkpoint drift risk:** Production serving will read exported `.npz` weight files while training scripts (`training/`) continue producing MindSpore `.ckpt` files (`backbone_features_best.ckpt`, `cardiosynx.ckpt`). Every time a model is retrained, you must re-run the `.ckpt -> .npz` export and parity test; otherwise production silently serves stale weights.
- **Surrogate & test coupling:** `deployment/artifact_loader.py` (`load_phi_surrogate()`) and training/container tests import `mindspore`, so the slim Render image can run the serving API + API tests (with updated `deployment/health.py`), **not** the MindSpore parity/training test suites.

### 5.3 Single-Process Ceiling (`--workers 1`) & No Horizontal Scaling
- Because `TelemetryConnectionManager` (`app/services/telemetry.py`) stores WebSocket connections in Python memory, you **cannot** run multiple Uvicorn workers or autoscale to 2+ Render instances behind a load balancer.
- If you ever scale beyond one 512 MB instance, a patient publishing on Instance A will not reach a doctor subscribed on Instance B unless WebSocket pub/sub is moved to **Redis**.

### 5.4 Disabled Local SLM (`OLLAMA_ENABLED=false`)
- Tier 3 specialist narratives (`app/services/dossier.py`) and What-If explanations (`app/services/assistant.py`) stay strictly deterministic template strings rather than natural-language SLM prose. (Clinically safe, just less conversational.)

### 5.5 No Raw Waveform Retention Without External Object Storage
- Without MinIO/S3 (`OBJECT_STORE_*`), patients selecting `raw_30d`, `raw_90d`, or `raw_1y` consent policies will still have `raw_retention.stored = false`—only extracted features, observations, and twin states are persisted in PostgreSQL.

---

## 6. Performance Implications (CPU, Latency & Concurrency)

Render's 512 MB plans come with **heavily throttled, shared CPU (0.1 vCPU on Free, ~0.5 vCPU on Starter)** alongside the 512 MB memory cap.

### 6.1 Positive Impact: Faster Startup & Faster Sensor Inference
- Dropping `mindspore` (`PYNATIVE_MODE`) and `easyocr` **improves** cold-start time and per-window inference latency:
  - A pure-NumPy 3-layer MLP forward pass (`(1, 21) -> 96 -> 96 -> 4`) runs in **< 0.2 ms**, avoiding MindSpore's runtime initialization and Tensor allocation overhead.
  - Docker image size and deploy build time drop dramatically without PyTorch/MindSpore/EasyOCR weights.

### 6.2 Negative Impact: CPU Bottlenecks on Single Worker (`0.1–0.5 vCPU`)
Because all requests share **one Python worker process** on limited CPU:
1. **What-If Solver (`POST /patients/{id}/what-if`) is CPU-heavy:**
   - `physiology/numerical_windkessel.py` integrates the ODE using a Python `for` loop (`N_CYCLES = 18`, `DT = 0.004`, ~3,000–4,500 steps per simulation).
   - `app/services/assistant.py` (`_solve_rc`) runs `scipy.optimize.least_squares` (`max_nfev=100`), which can invoke that Python ODE loop **50–100+ times per request**.
   - On 0.1–0.5 vCPU, a single What-If request can take **several hundred milliseconds to >1.5 seconds** of CPU time, competing with other requests.
2. **WebSocket Live Telemetry Jitter (`WS /ws/telemetry/{patient_id}`):**
   - Heavy synchronous endpoints (`/what-if`, `/predict`, `/hospitals/{id}/triage`, or Tesseract OCR) share the same process and Python GIL with the WebSocket event loop. Concurrent What-If or OCR calls can cause temporary frame delays on live ECG/PPG streams.
3. **Large Triage Boards (`GET /hospitals/{id}/triage`):**
   - `hospital_triage()` queries and evaluates all non-deleted patients in the hospital in Python on each request; as patient count grows (hundreds+), response latency will scale linearly on a single throttled CPU.
4. **Memory Spikes During Concurrent Packet/Document Uploads:**
   - Default `CARDIOTWIN_MAX_UPLOAD_MB=20` allows multiple 20 MB requests to sit in memory simultaneously during multipart parsing (`await upload.read()`), which could push a 200 MB process past 512 MB if 5–10 large uploads arrive at once.
   - **Mitigation:** Set `CARDIOTWIN_MAX_UPLOAD_MB=5` (a 30s 125 Hz dual-channel `CTB1` `int16` packet is only **~15 KB**!), and have the React Native offline sync queue upload batches sequentially (`3–5` packets per request) rather than firing parallel uploads.
5. **Cold-Start Spikes (Free Tier Only):**
   - After 15 minutes idle, Render Free suspends the container; waking up FastAPI + Alembic migrations + Postgres pool takes **~30–60s** (vs. **< 50 ms** warm).

