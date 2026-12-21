# CardioSynx

**A community-first, physics-guided cardiovascular digital twin built for low-resource primary care—turning routine clinic checkups into continuous heart-health tracking without expensive wearables or constant internet.**


> **The Idea in One Sentence:**   CardioSynx is built around a core insight—preventing silent heart crises in low-resource communities requires a community-first system that tracks how each patient's heart evolves over time and delivers intelligent insights, empowering frontline health workers to manage routine care locally while properly distributing specialist attention across patients and doctors.

---

## Table of Contents

1. [Why CardioSynx Exists (The Problem)](#1-why-cardiosynx-exists-the-problem)
2. [How It Works (From Clinic Visit to Cardiologist)](#2-how-it-works-from-clinic-visit-to-cardiologist)
3. [The Portable Hardware & Signal Pipeline](#3-the-portable-hardware--signal-pipeline)
4. [The Science Under the Hood (Plain English)](#4-the-science-under-the-hood-plain-english)
5. [Where We Stand Today: Multi-Hospital Benchmark Results](#5-where-we-stand-today-multi-hospital-benchmark-results)
6. [Built for Real-World Constraints](#6-built-for-real-world-constraints)
7. [What Is Inside This Repository](#7-what-is-inside-this-repository)
8. [Quick Start, Testing & Benchmarking](#8-quick-start-testing--benchmarking)

---

## 1. Why CardioSynx Exists (The Problem)

In Nigeria, a [systematic review by Adeloye and colleagues](https://pubmed.ncbi.nlm.nih.gov/33600078/) estimated that only 29% of adults with hypertension knew they had it in 2020. A clinic needs a way to connect an initial BP check with the next visit, even when the network goes down or the patient has no smartphone.

CardioSynx combines a shared recording kit, a clinic gateway that can queue recordings offline and a patient history for clinical review.

<p align="center">
  <img src="assets/fig1_care_gap_vs_cardiosynx.png" alt="Closing Nigeria's Hypertension and Specialist Care Gap" width="94%">
</p>

---

## 2. How It Works (From Clinic Visit to Cardiologist)

The intended clinic workflow has four stages. The repository implements the Python gateway, API and research model. Device firmware and the native Android companion remain integration work.

1. **Shared sensor kit**. The proposed device captures synchronized ECG and PPG. The gateway accepts checksummed CTB1 packets and checks signal quality locally.
2. **Local capture and deferred sync**. The [offline gateway](sensor/offline.py) encrypts queued recordings, resumes after interruption and fetches the matching capture report. Health workers can collect cuff and EHR information separately.
3. **Longitudinal research state**. An accepted recording can start the twin. Subsequent events update a filtered state. The visit estimate and the filter can disagree. R, C and SV remain unverified model parameters.
4. **Primary care follow-up**. A separate [care plan](twin/care.py) supports goal review, food and activity counselling, and follow-up dates. The clinical team confirms measurements and decides on referrals. The specialist dossier can include the care plan and recorded scenarios.

<p align="center">
  <img src="assets/fig2_implementation_pipeline.png" alt="CardioSynx Implementation Plan: Community Clinic to Specialist" width="94%">
</p>

<p align="center">
  <img src="assets/fig3_end_to_end_workflow.png" alt="End-to-End CardioSynx Digital Twin Workflow" width="94%">
</p>

---

## 3. The Portable Hardware & Signal Pipeline

The hardware enclosure is engineered around inexpensive, widely available components with a target bill of materials under `$60`:

| Component | Role in the Box | Bus / Link |
| :--- | :--- | :--- |
| **ESP32 38-Pin DevKit** | Main microcontroller, on-board digital signal processing (DSP), and BLE framing | Core MCU |
| **ADS1292R** | 24-bit analog front end for ECG + respiration and **master timing clock** | SPI |
| **MAX30102** | Optical red/IR PPG sensor for peripheral pulse wave, heart rate, and $\text{SpO}_2$ | $\text{I}^2\text{C}$ |
| **ST7735 TFT Display** | Real-time waveform preview so workers check electrode & finger placement live | SPI |
| **Li-ion Battery + Regulator** | Portable power for clinics with unstable electricity | Power |

Embedded C/C++ firmware (`Arduino-ESP32`) applies digital Butterworth and biquad filtering on-chip, locks the ECG R-peak to the optical PPG wave for **pulse arrival time** extraction (legacy feature key `PTT_ms`), and packs the 30-second recording into our fixed binary wire format (`CTB1`, defined in [`sensor/binary_packet_schema.py`](sensor/binary_packet_schema.py)) with **CRC-32 + SHA-256** integrity checks—cutting payload size by **3–5×** compared to JSON/Base64.

<p align="center">
  <img src="assets/fig4_hardware_dsp_pipeline.png" alt="Portable ECG and PPG Hardware Interconnect and 8-Stage Signal Processing Pipeline" width="94%">
</p>

---

## 4. The Science Under the Hood

CardioSynx avoids black-box guessing by combining compact neural models with classical cardiovascular physics, Bayesian uncertainty, and strict AI safety checks.

### A. Modeling Blood Flow Like an Electrical Circuit (2-Element Windkessel)

Every beat of the heart pushes blood into elastic arteries, which then drain through smaller resistance vessels. We model arterial blood pressure $P(t)$ using the classic **2-element Windkessel differential equation**:

$$
C \frac{dP(t)}{dt} + \frac{P(t)}{R} = Q(t)
$$

Think of it like a simple circuit:
- **$Q(t)$ (Blood Flow from the Heart)** acts like electrical current, shaped by **Heart Rate ($\text{HR}$, bpm)** and **Stroke Volume ($\text{SV}$, mL)**.
- **$C$ (Arterial Compliance, $\text{mL}/\text{mmHg}$)** acts like a capacitor—elastic, healthy arteries cushion each heartbeat, while stiffer arteries cause wider pressure spikes.
- **$R$ (Systemic Vascular Resistance, $\text{mmHg}\cdot\text{s}/\text{mL}$)** acts like a resistor—narrowed small vessels make the heart push harder.
- **$P(t)$ (Arterial Pressure, mmHg)** corresponds to voltage; solving this equation deterministically gives modeled **SBP**, **DBP**, **MAP**, and **Pulse Pressure ($\text{PP} = \text{SBP} - \text{DBP}$)**.

### B. How the Dual Models & Bayesian Fusion Work Together

In real clinics, not every patient arrives with the same paperwork. CardioSynx routes each visit automatically using **two lightweight pure-NumPy models** plus **analytical Bayesian covariance**:

| What the Clinic Has | Active Pipeline | Plain-English Role |
| :--- | :--- | :--- |
| **Intake Cuff / EHR + ECG/PPG** *(Normal clinic flow)* | `ehr-prior-v2` (exact Windkessel inverse) + `bayesian_fusion` (uncertainty) + **`cardiosynx_weights.npz` (v2b)** | An earlier BP anchors the prior. The learned model replaces the Bayesian mean. The retained covariance has no established clinical coverage. |
| **ECG/PPG Sensor Only**  | **`cardiosynx_sensor_weights.npz` (v2)** *(with $\pm 5\sigma$ cross-device clamping)* | Experimental cuff-free estimate with a separate longitudinal filter. Confirm BP independently. |
| **Intake EHR / Cuff Only** *(Before first scan)* | **`ehr-prior-v2-windkessel-calibrated`** | Seeds the state from a recorded measurement and assumptions. Reconstructing that pressure is a mathematical check. |

Mathematically, quality-weighted Gaussian fusion scales each source's inverse covariance by its data-quality score $q_p, q_s \in [0, 1]$:

$$
\Sigma_{\text{post}}^{-1} = q_p \Sigma_p^{-1} + q_s \Sigma_s^{-1}, \qquad
\mu_{\text{post}} = \Sigma_{\text{post}}\!\left(q_p \Sigma_p^{-1}\mu_p + q_s \Sigma_s^{-1}\mu_s\right)
$$

### C. Simulations, check-ins and specialist review

The [assistant](app/services/assistant.py) and [interview policy](agents/dialogue.py) cover the boundaries between conversation, the numerical solver, the offline gateway and clinical review. A forward simulation varies selected parameters and computes BP. An inverse simulation fits R and C to supplied pressure targets. Neither estimates a treatment effect.

Check-ins use predefined questions and safety rules. The optional language parser proposes structured changes for confirmation. The specialist PDF uses recorded evidence and separately labelled scenarios. An assigned clinician can acknowledge a specific PDF through the portal.

---

## 5. Where We Stand Today: Multi-Hospital Benchmark Results

The [paired audit](benchmark/cardiosynx_audit.py) compared all methods on the same windows after reserving the first stored arterial reference for each person as a calibration proxy. Values below are combined systolic and diastolic **per-window RMSE in mmHg**. Lower is better.

| Held-out windows | Sensors alone | Bayesian fusion with benchmark quality | Sensors and prior (v2b) | Linear intake BP and heart rate |
| --- | ---: | ---: | ---: | ---: |
| MIMIC-BP, 230 people, 6,668 windows | 14.52 | 14.14 | 13.15 | **12.93** |
| VitalDB, 30 people, 242 windows | 25.46 | 21.91 | **16.11** | 17.93 |

Recomputing MIMIC-BP signal quality from the waveforms raised Bayesian error to 16.89 mmHg. Other VitalDB patients contributed to v2b training. These data cannot establish accuracy in a local clinic or the ability to track changes across visits.

### Historical benchmark results

The following table and figure predate the mixed BP category correction. Patient averages and separately selected segments answer different questions from the paired comparison above.

| Real-Human Benchmark Cohort | Population Baseline | Sensor-Only (`v2` CalFree) | Bayesian Fusion | **CardioSynx `v2b` (Promoted)** | Gain vs. Baseline |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **MIMIC-BP** *(230 unseen ICU)* — Pat. Combined BP RMSE | `11.08 mmHg` | `10.33 mmHg` | `9.67 mmHg` | **`8.39 mmHg`** | **−24.3% RMSE** *(−30.4 mmHg vs. v1)* |
| **MIMIC-BP** — Segment SBP / DBP MAE | `13.95 / 9.38` | `13.44 / 8.97` | `13.68 / 8.00` | **`12.59 / 7.42 mmHg`** | **BHS Grade C on DBP** (`+0.73` DBP bias) |
| **VitalDB** *(30 held-out patients with EHR)* — Pat. BP RMSE | `17.46 mmHg` | `19.90 mmHg` | `16.28 mmHg` | **`11.29 mmHg`** *(100% zero-shot `v2a`: `11.97`)* | **−35.3% vs. baseline**; **−43.3% vs. sensor-only** |
| **VitalDB** — Segment SBP / DBP MAE | `21.19 / 11.89` | `22.85 / 12.75` | `17.21 / 10.44` | **`14.99 / 8.58 mmHg`** | **−29.3% SBP MAE / −27.8% DBP MAE** |
| **Heart Rate Tracking** *(Pearson $r$)* | — | `0.980` (M) / `0.987` (V) | `0.974` (M) / `0.707` (V) | **`0.980` (MIMIC) / `0.991` (VitalDB)** | Correlation with recorded HR |

<p align="center">
  <img src="assets/fig5_v2_benchmark_results.png" alt="Promoted CardioSynx v2 Multi-Hospital Benchmark Results on MIMIC-BP and External VitalDB" width="94%">
</p>

**Additional verified quality gates:**
- **Cross-Device Portability:** Input $\pm 5\sigma$ clamping + raw-gain invariance eliminated `+46.8σ` PPG amplitude saturation across monitors (`111.22 → 20.99 mmHg` zero-shot on VitalDB).
- **Synthetic parameter checks**. Stroke volume recovery is weak (`R r = 0.702`, `C r = 0.949`, `HR r = 0.968`, `SV r = +0.018`) and Level-1 Kalman filter Gate 4 (`+0.038 mmHg` vs. `+0.25 mmHg` cap).
- **Exact NumPy Serving Parity:** MindSpore 2.10 `.ckpt` ↔ pure-NumPy `.npz` max relative difference $\le 2.00 \times 10^{-5}$.

> **Research use only.** This prototype requires prospective validation on the intended devices and patients. A benchmark error grade does not demonstrate clinical accuracy. Compare repeat visits against independent cuff readings before using estimated changes in care.

---

## 6. Built for Real-World Constraints

| Constraint | Prototype approach | What remains to verify |
| :--- | :--- | :--- |
| Equipment cost | Shared sensor kit with a parts target below US$60 | Document local assembly, consumables and cost per completed follow-up. |
| Server resources | Exported NumPy weights plus feature statistics total about 72 kB | Measure full service memory and cost under clinic traffic. |
| Limited connectivity | Queue encrypted 30-second packets and match returned reports to captures | Test interruptions, battery loss and shared devices in clinics. |
| Patient access | Staff can review the chart and configure reminders by SMS or push | Confirm delivery, consent and language preferences locally. |
| Hosting | Render configuration today with a proposed Huawei Cloud deployment | Test PostgreSQL migrations, recovery and access controls on the target service. |

---

## 7. What Is Inside This Repository

| Folder / File | Purpose |
| :--- | :--- |
| [`app/`](app/) | FastAPI backend, routers (`auth`, `hospitals`, `patients`, `devices`, `edge`, `assistant`, `notifications`, `telemetry`), SQLAlchemy models, RBAC, PDF dossier generator, and numeric claim verifier |
| [`sensor/`](sensor/) | Binary `CTB1` packet codec (`binary_packet_schema.py`), waveform validation, synthetic ECG/PPG generator, and 12-feature morphological/PTT extractor |
| [`ehr/`](ehr/) | Structured clinical vitals/lab compiler, ACC/AHA & CKD-EPI clinical scores, data-quality checks, and Windkessel-calibrated EHR prior (`ehr/prior_model.py`) |
| [`fusion/`](fusion/) | Quality-weighted 4D Gaussian precision fusion (`bayesian_fusion.py`) |
| [`physiology/`](physiology/) | Exact 2-element numerical Windkessel ODE solver (`numerical_windkessel.py`) shared across training, live serving, and counterfactual simulation |
| [`twin/`](twin/) | Event-sourced longitudinal Digital Twin engine, pure-NumPy / MindSpore inference entry point (`sensor_observation.py`), Kalman state filter, and Level-1 evaluation |
| [`agents/`](agents/) | Structured interview policy and optional language parsing clients. Simulation and review logic live in [app/services](app/services/) |
| [`training/`](training/) | MindSpore 2.10 training pipelines for sensor-only (`train_sensor_model.py`) and multi-hospital prior-aware (`train_prior_aware_real.py`) models |
| [`benchmark/`](benchmark/) | Zero-leakage multi-hospital benchmark suite (`MIMIC-BP`, `VitalDB`, `PulseDB`, `synthetic`, and `--suite hardware` `.ctb1` pilot harness) with IEEE 1708, AAMI/ISO 81060-2, and BHS metrics |
| [`deployment/`](deployment/) | Runtime config, SHA-256 [`artifact_manifest.json`](deployment/artifact_manifest.json), OBS/S3 raw-packet store, and `/health/live` + `/health/ready` checks |
| [`migrations/`](migrations/) | Alembic PostgreSQL schema migrations (`0001_initial` through `0007_dossier_and_notifications`) |
| [`scripts/`](scripts/) | Pure-NumPy weight exporter (`export_numpy_weights.py`), live smoke tests (`docker_smoke_test.py`), and gitignore/security audits |
| [`tests/`](tests/) | Automated tests covering physiology, recovery, Level-1 Gate 4, EHR priors, Bayesian fusion, benchmarks, API, auth, and database flows |
| [`assets/`](assets/) | Diagrams and benchmark visuals displayed in this README |

---

## 8. Quick Start, Testing & Benchmarking

### Run Locally in Slim 512 MB Mode (No Docker or MindSpore Needed)

```powershell
pip install -r requirements-render.txt

$env:CARDIOTWIN_SLIM_MODE="true"
$env:CARDIOTWIN_INFERENCE_BACKEND="numpy"
$env:CARDIOTWIN_MODEL_DIR="."
$env:CARDIOTWIN_AUTH_REQUIRED="true"
$env:CARDIOTWIN_JWT_SECRET="local-dev-secret"

uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Open **`http://127.0.0.1:8000/docs`** for the interactive OpenAPI Swagger UI (or visit the live deployment at **[https://cardiovascular-dt.onrender.com/docs](https://cardiovascular-dt.onrender.com/docs)**).

### One-wearable demo with patient pairing

Keep authentication on and leave `CARDIOTWIN_UNPAIRED_TEST_HOSPITALS` empty.
The hospital registers the kit once. A linked patient can then select it and
connect without asking a clinician to assign each reading.

1. A clinician or hospital admin sends `POST /hospitals/{hospital_id}/devices`
   with the wearable's UUID as `device_id` and a short label. Omit `patient_id`.
   Replace the example UUID with the value observed on the kit.

   ```json
   {
     "device_id": "8ec90001-f315-4f60-9fb8-838830daea50",
     "label": "Demo kit 01"
   }
   ```

   The API returns 201 with the same UUID in lowercase and status `unpaired`.
   Model, firmware and serial metadata are optional. For older clients that
   omit `device_id`, the server still generates a UUID once at registration.
   A duplicate UUID returns 409 and leaves the original record intact.
   Keep the one-time credential private. Only direct edge clients need it.
   Phone uploads use the signed-in user's token.

2. The patient joins the hospital through `POST /users/link-hospital` once.
   Use the returned chart's `patient_id`. Check `GET /patients/{patient_id}/devices`
   for an existing active assignment. Show free kits from
   `GET /patients/{patient_id}/devices/available` under **Available devices**.
   This is the hospital inventory available to that patient. Bluetooth discovery
   on the phone determines which kits are nearby.
3. On **Connect**, enable Bluetooth, connect to the selected kit and check the
   discovered UUID against the selected `device_id`. On a match, send
   `POST /patients/{patient_id}/devices/{device_id}/pair` with the patient's
   token and no body. Wait for 200 and status `active` before recording.
   Repeating this request for the same pairing is safe. On 409, refresh both
   lists. Another patient may have taken the kit. On a UUID mismatch, disconnect.
4. Live view uses `/ws/telemetry/{patient_id}`. Saving a reading requires
   `POST /sensor/uploads` with the same `device_id` and `patient_id` in the
   CTB1 packet and multipart fields. Check for `device_pairing: "paired"`
   and `status: "processed"`. The doctor can open
   `GET /sensor/uploads/{upload_id}/report` and refresh triage.
5. A Bluetooth disconnect leaves the chart assignment intact. To change
   patients, stop the stream, finish syncing and send
   `POST /patients/{patient_id}/devices/{device_id}/unpair` with no body.
   The kit becomes available again. The previous patient's history stays with
   their chart. Staff can still manage assignments through
   `POST /devices/{device_id}/pair` and `POST /devices/{device_id}/unpair`.

**Scope of the demo.** A [Bluetooth service UUID](https://www.bluetooth.com/wp-content/uploads/Files/Specification/HTML/Core-60/out/en/host/generic-attribute-profile--gatt-.html)
identifies a service. Using it as the device ID works for a single demo unit.
Two units advertising the same service UUID cannot be distinguished this way.
Use a unique, stable UUID per physical unit before adding a second kit.
The backend verifies the account and chart assignment. Only the phone can
check the Bluetooth connection. A public UUID alone cannot prove possession.

### Optional unpaired synthetic testing and clinician triage

For synthetic test clinics, set `CARDIOTWIN_UNPAIRED_TEST_HOSPITALS` to a
comma-separated list of hospital UUIDs in the **API environment**. Restart
the API after changing it. Leave it empty for production. Local Compose
reads this setting from `.env`. Hosted services need their own environment
setting. Keep authentication enabled.

1. Sign in and open the linked chart with `GET /patients/{patient_id}`.
   When `device_pairing_required` is explicitly `false`, skip device
   registration, the paired-device list and pairing prompts on both the
   scanner and dashboard. Enable recording on Bluetooth connection. If
   the field is absent or true, keep the standard pairing flow.
2. Live view uses `/ws/telemetry/{patient_id}` with the patient's user token
   as publisher and the clinician's as subscriber. This preview does not
   save a reading. Check for incoming sensor samples before showing that
   the signal is live. Surface Bluetooth write and notification failures.
3. Keep the CTB1 patient and device UUIDs. If the test sensor has no UUID,
   generate a UUID for that test peripheral, persist it locally and use it
   in the packet and any multipart metadata. Preserve the original bytes
   and IDs on retry. Use the signed-in session for `POST /sensor/uploads`,
   `/sensor/observe`, `/sensor/uploads/sync` or `/patients/{patient_id}/edge-sync`.
   Unpaired test uploads return `device_pairing: "unpaired_test"` on the
   upload receipt. Device-only `/edge/*` calls still need a paired credential.
4. Refresh `GET /hospitals/{hospital_id}/triage` when the clinician returns
   to the board and periodically while it is visible. Check that the saved
   capture has `status: "processed"`. The board shows the newest eligible
   reading by capture time, in epoch seconds. A late sync cannot replace
   the current reading. Label `reading_source: "research_estimate"` clearly.
   `latest_clinic_cuff` carries the measurement used for `risk_category`,
   which stays `Unknown` without a validated clinic cuff reading.
5. For measured BP, submit the actual measurement source in
   `care_context.bp_source` on JSON `POST /ehr/records` with the measurement
   timestamp and structured vitals. Use `clinic_cuff` for clinic measurements
   and `home_cuff` for home readings. Do not label wearable estimates as cuff
   measurements. For `assigned_to_me=true`, the clinician must be assigned to
   the chart. The filters accept both `Stage 2` and `Hypertension Stage 2`,
   and similarly for Stage 1 and Crisis.

The exception applies only to signed-in users with chart write access and
active patient consent.
Revoked, inactive, maintenance, cross-clinic and differently assigned
devices remain blocked. Finish syncing test captures before removing the
test clinic from the setting.

### Confirming the chart and handover

* Refresh `/patients/{patient_id}/analysis` and `/reports` after an EHR save.
  Read `care_plan.latest_recorded_bp` independently of the estimate. Triage
  returns the same field. A missing source cannot establish a clinic cuff
  category. A later recording can use the new prior. Original capture
  reports retain the information available at acquisition.
* Show `report.patient_summary.text` or `report.clinician_summary.text`.
  Keep `safety_advice` separate from active `red_flags`. Use each summary's
  `source` and optional `model` to credit the writer. For the consult, read
  the same fields on `specialist_consult_narrative`.
* Use `GET /patients/{patient_id}/charts/baseline` and its `metadata.baseline`
  to initialize simulations. Plot both returned series on the same
  `metadata.shared_domain.x` and `.y` axes. An explicit SBP or DBP is a
  fitted target. To demonstrate forward simulation, change heart rate only.
* Preview `GET /patients/{patient_id}/cardiologist-dossier/pdf` or request an
  attachment with `?download=true`. The mobile client must save and open the
  authenticated PDF bytes. Acknowledge the exact displayed file using
  `POST /patients/{patient_id}/cardiologist-dossier/pdf/{digest}/acknowledge`
  with the digest from `X-Content-SHA256`. The receipt records an acknowledgement.
  No specialist delivery occurs.

Run `python scripts/clinic_demo.py --demo-pdf demo.pdf` to exercise the
workflow on an isolated synthetic database and save a clinician handover
with two example selections. Choose a new filename for each run.

### Hosted narrative generation

The fusion model, longitudinal filter, Windkessel simulation and care rules
determine the values, comparisons, warnings and actions. The language model
arranges approved clauses into paragraphs. It sees placeholders and the
allowed phrasing, including the direction of changes for hypothetical scenarios.
Patient IDs, notes, raw readings and actual numbers stay out of writer requests.
The server verifies every clause before inserting values. Only anonymous layouts
are reused for up to five minutes. This follows the MoBayes separation of
reasoning and language. The interview remains a fixed safety-first sequence.

Set `LLM_API_ENABLED=true`, `CARDIOSYNX_AI_NARRATIVES=true` and `LLM_PROVIDER=auto`
on the API service. Set `GEMINI_API_KEY` and `GROQ_API_KEY` as backend secrets.
The default order is Gemini 4 Hydrogen, Qwen on Groq, Gemini 4 Neon with the
same Google key, then local rules. Missing keys skip the corresponding models.
An empty `GEMINI_FALLBACK_MODEL` disables the second Gemini model.
Invalid responses and timeouts trigger failover. A transient primary outage
gives backups priority for 30 seconds.

* `GET /health/ready` shows the configured order under `components.llm_api.route`.
  To check live credentials and structured responses in the deployed environment,
  run `python -m deployment.check_narratives`. It makes potentially billable
  synthetic requests to each configured model without opening a patient chart.
* With active consent, refresh analysis, reports or the specialist dossier and
  PDF. The writer handles eligible summaries and the opening specialist findings.
  The impression, follow-up, red flags and safety advice remain local. A fresh
  reading is unnecessary. A previous saved simulation retains its original wording.
* Use `validation_status.explanation_source` and `explanation_model` for new
  what-if results and assistant explanations. The `deterministic` indicator
  refers to the computation. A source of `deterministic` or `deterministic_rules`
  means the text came from local rules. Display the returned warning text intact.
* Use `?ai=false` on analysis, reports, dossier, PDF or what-if for a local
  response, or set `CARDIOSYNX_AI_NARRATIVES=false` service-wide.
  Parsing ambiguous free-text simulation requests is a separate opt-in.
  Enabling `CARDIOSYNX_ALLOW_LANGUAGE_PARSER` and sending `use_language_parser=true`
  can forward user-supplied text to a provider. Proposed changes require confirmation.

### Run Automated Tests

```bash
pytest tests/ehr/ tests/fusion/ tests/physiology/ tests/sensor/ tests/twin/ tests/benchmark/
pytest tests/api/
```

### Run the multi-hospital research benchmark suite

```bash
# Score active pure-NumPy weights across MIMIC-BP (CalFree + CalBased), VitalDB, and synthetic recovery
python -m benchmark.run_benchmark --suite all --fail-on-leakage

# Score prospective ESP32 / ADS1292R / MAX30102 cuff-paired hardware pilot recordings (.ctb1)
python -m benchmark.run_benchmark --suite hardware --hardware-dir path/to/pilot_recordings
```

### Run Full Docker Compose Stack (API + PostgreSQL + MinIO + Migrations)

```bash
cp .env.example .env
./scripts/stage_models.sh
docker compose up --build -d
```

---

*Built to make proactive cardiovascular care accessible, explainable, and affordable*
