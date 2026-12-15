# CardioSynx

**A community-first, physics-guided cardiovascular digital twin built for low-resource primary care—turning routine clinic checkups into continuous heart-health tracking without expensive wearables or constant internet.**


> **The Idea in One Sentence:** CardioSynx is built around a core insight—preventing silent heart crises in low-resource communities requires a community-first system that tracks how each patient's heart evolves over time and delivers intelligent insights, empowering frontline health workers to manage routine care locally while properly distributing specialist attention across patients and doctors.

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

Cardiovascular diseases (CVDs) are the leading cause of death worldwide, with **over 75% of those deaths occurring in low- and middle-income countries** (WHO). In Nigeria, high blood pressure behaves like a silent crisis:

- **~1 in 3 adults** lives with hypertension, yet **fewer than half** know they have it and far fewer have it under control.
- Routine hospital visits cost money families cannot easily spare, diagnostic equipment is rarely available at local primary healthcare centers (PHCs), and **most people have no idea what is happening inside their bodies until a sudden crisis strikes**—often hitting working-age breadwinners.
- Specialist access is severely bottlenecked at roughly **1 cardiologist per 400,000–550,000 people**, mostly concentrated in major urban hospitals.

Instead of building another `$300–$800` personal smartwatch aimed at wealthy consumers, CardioSynx is designed around **shared community clinics**, **offline resilience**, and **basic mobile phones**.

<p align="center">
  <img src="assets/fig1_care_gap_vs_cardiosynx.png" alt="Closing Nigeria's Hypertension and Specialist Care Gap" width="94%">
</p>

---

## 2. How It Works (From Clinic Visit to Cardiologist)

CardioSynx connects four simple tiers into one closed loop so every visit builds on the last:

1. **A Shared `< $60` Portable Sensor Box :** A small, battery-powered clinic box captures a synchronized **30-second ECG + PPG** recording right at the community desk, previews live waveforms on a built-in screen to confirm clean contact, and transmits compact checksummed packets over Bluetooth.
2. **A Frontline Health-Worker Companion App (Online + Offline):** Receives Bluetooth packets on a shared clinic Android phone, queues readings locally when mobile data drops, and lets nurses enter simple intake vitals (optional cuff blood pressure, heart rate, age, sex, smoking status, plus optional labs)—never blocking screening when lab tests are unavailable.
3. **A Living Cardiovascular Digital Twin:** Instead of overwriting old numbers, each visit appends a physics-grounded snapshot of the patient's heart and blood vessels (`R, C, HR, SV`) plus confidence bounds to an immutable longitudinal timeline.
4. **Right Care for Every Risk Level:**
   - **Low-risk / stable patients** stay safely managed by nurses and community health workers at the local PHC, receiving plain-language guidance and follow-up reminders via **app push notification**—or **automatic SMS** if they only own a basic feature phone.
   - **High-risk or worsening patients** escalate digitally to a remote cardiologist with a **1-page vector referral PDF (`~17–22 KB`)**, a 30-second reviewable ECG/PPG strip, accepted clinical guidance, and saved *"what-if"* simulation scenarios.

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

Embedded C/C++ firmware (`Arduino-ESP32`) applies digital Butterworth and biquad filtering on-chip, locks the ECG R-peak to the optical PPG wave for **Pulse Transit Time (PTT)** extraction, and packs the 30-second recording into our fixed binary wire format (`CTB1`, defined in [`sensor/binary_packet_schema.py`](sensor/binary_packet_schema.py)) with **CRC-32 + SHA-256** integrity checks—cutting payload size by **3–5×** compared to JSON/Base64.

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
- **$P(t)$ (Arterial Pressure, mmHg)** corresponds to voltage; solving this equation deterministically gives exact **SBP**, **DBP**, **MAP**, and **Pulse Pressure ($\text{PP} = \text{SBP} - \text{DBP}$)**.

### B. How the Dual Models & Bayesian Fusion Work Together

In real clinics, not every patient arrives with the same paperwork. CardioSynx routes each visit automatically using **two lightweight pure-NumPy models** plus **analytical Bayesian covariance**:

| What the Clinic Has | Active Pipeline | Plain-English Role |
| :--- | :--- | :--- |
| **Intake Cuff / EHR + ECG/PPG** *(Normal clinic flow)* | `ehr-prior-v2` (exact Windkessel inverse) + `bayesian_fusion` (uncertainty) + **`cardiosynx_weights.npz` (v2b)** | Uses the intake cuff & EHR to anchor the patient's baseline, `cardiosynx` v2b for the sharpest prediction, and Bayesian fusion for honest 90% confidence bounds. Works seamlessly even when optional labs are missing. |
| **ECG/PPG Sensor Only**  | **`cardiosynx_sensor_weights.npz` (v2)** *(with $\pm 5\sigma$ cross-device clamping)* | Safe cuffless fallback so screening never stalls when no cuff or EHR exists; Kalman-filters smoothly across repeat visits. |
| **Intake EHR / Cuff Only** *(Before first scan)* | **`ehr-prior-v2-windkessel-calibrated`** | Solves the closed-form Windkessel inverse (`< 1 mmHg` round-trip error) to seed the patient's initial twin state ready for their first sensor scan. |

Mathematically, quality-weighted Gaussian fusion scales each source's inverse covariance by its data-quality score $q_p, q_s \in [0, 1]$:

$$
\Sigma_{\text{post}}^{-1} = q_p \Sigma_p^{-1} + q_s \Sigma_s^{-1}, \qquad
\mu_{\text{post}} = \Sigma_{\text{post}}\!\left(q_p \Sigma_p^{-1}\mu_p + q_s \Sigma_s^{-1}\mu_s\right)
$$

### C. Why the AI Assistant Cannot Hallucinate Numbers

CardioSynx strictly separates **computation** from **conversation**:
1. **Physics & clinical code compute every number first** (Windkessel solver, CKD-EPI 2021 eGFR, ACC/AHA 10-year ASCVD, and isolated deep-copy *"what-if"* counterfactual optimization).
2. **Pre-LLM guards** block medication prescribing or dosage-change prompts outright.
3. **LLM failover** routes explanations to **Google Gemini 4 (`gemini-4-hydrogen`)** with automatic failover to **Groq (`qwen/qwen3.8-27b`)** (`~2.5 s` typical latency) and deterministic text fallback if both APIs are offline.
4. **Fail-Closed Numeric Claim Verifier (`app/services/claim_verifier.py`)** inspects every numeric digit in an LLM's response against the verified physics fact sheet—if even one number is invented or altered, the response is discarded and replaced with verified deterministic text.

---

## 5. Where We Stand Today: Multi-Hospital Benchmark Results

To avoid inflated in-sample numbers, our promoted **v2 production models** were evaluated with our automated zero-leakage benchmark harness ([`benchmark/`](benchmark/README.md)) under standard **PulseDB / IEEE 1708 / BHS** protocols—**`0` overlapping patients** between training and test sets—across **two completely separate real-world hospitals**:

- **MIMIC-BP (US ICU held-out test set):** `230` unseen patients (`6,898` `CalFree` / `6,668` `CalBased` segments).
- **External VitalDB (Seoul National University Hospital surgical cohort):** `30` completely untouched test patients (`272` segments) with **real clinical EHR records** (age, sex, height, weight, BMI, creatinine/eGFR, hypertension, diabetes) recorded on different clinical monitor hardware.

> **Quick glossary:** **CalFree** (*Calibration-Free*) predicts BP from ECG/PPG sensors alone with zero prior cuff readings. **CalBased** (*Calibration-Based*) mirrors our clinic workflow—anchoring the patient with one intake cuff reading + EHR, then tracking all later visits from ECG/PPG.

| Real-Human Benchmark Cohort | Population Baseline | Sensor-Only (`v2` CalFree) | Bayesian Fusion | **CardioSynx `v2b` (Promoted)** | Gain vs. Baseline |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **MIMIC-BP** *(230 unseen ICU)* — Pat. Combined BP RMSE | `11.08 mmHg` | `10.33 mmHg` | `9.67 mmHg` | **`8.39 mmHg`** | **−24.3% RMSE** *(−30.4 mmHg vs. v1)* |
| **MIMIC-BP** — Segment SBP / DBP MAE | `13.95 / 9.38` | `13.44 / 8.97` | `13.68 / 8.00` | **`12.59 / 7.42 mmHg`** | **BHS Grade C on DBP** (`+0.73` DBP bias) |
| **External VitalDB** *(30 untouched, full EHR)* — Pat. BP RMSE | `17.46 mmHg` | `19.90 mmHg` | `16.28 mmHg` | **`11.29 mmHg`** *(100% zero-shot `v2a`: `11.97`)* | **−35.3% vs. baseline**; **−43.3% vs. sensor-only** |
| **External VitalDB** — Segment SBP / DBP MAE | `21.19 / 11.89` | `22.85 / 12.75` | `17.21 / 10.44` | **`14.99 / 8.58 mmHg`** | **−29.3% SBP MAE / −27.8% DBP MAE** |
| **Heart Rate Tracking** *(Pearson $r$)* | — | `0.980` (M) / `0.987` (V) | `0.974` (M) / `0.707` (V) | **`0.980` (MIMIC) / `0.991` (VitalDB)** | Cross-device clinical beat fidelity |

<p align="center">
  <img src="assets/fig5_v2_benchmark_results.png" alt="Promoted CardioSynx v2 Multi-Hospital Benchmark Results on MIMIC-BP and External VitalDB" width="94%">
</p>

**Additional verified quality gates:**
- **Cross-Device Portability:** Input $\pm 5\sigma$ clamping + raw-gain invariance eliminated `+46.8σ` PPG amplitude saturation across monitors (`111.22 → 20.99 mmHg` zero-shot on VitalDB).
- **Non-Collapsed Physics Recovery:** Passes all 4 latent recovery checks (`R r = 0.702`, `C r = 0.949`, `HR r = 0.968`, `SV r = +0.018`) and Level-1 Kalman filter Gate 4 (`+0.038 mmHg` vs. `+0.25 mmHg` cap).
- **Exact NumPy Serving Parity:** MindSpore 2.10 `.ckpt` ↔ pure-NumPy `.npz` max relative difference $\le 2.00 \times 10^{-5}$.

> **Clinical Validation Disclaimer:** CardioSynx is currently a **research-validated clinical decision-support prototype (`research_only`)**, not yet an FDA- or IEEE-certified standalone medical device. While `cardiosynx` v2b reaches **BHS Grade C on real diastolic BP**, full clinical certification requires a prospective IRB-approved study on the physical ESP32/ADS1292R/MAX30102 enclosure against calibrated reference cuffs across local West African demographics (including Fitzpatrick V–VI skin tones). Our automated hardware benchmark suite (`python -m benchmark.run_benchmark --suite hardware --hardware-dir <dir>`) is already built for that trial.

---

## 6. Built for Real-World Constraints

| Engineering Challenge | How CardioSynx Solves It | Measurable Impact |
| :--- | :--- | :--- |
| **Expensive hardware** | Shared `< $60` ESP32 + ADS1292R + MAX30102 + TFT clinic enclosure | **75%–95%+ hardware cost reduction** vs. `$250–$5,000` alternatives |
| **Heavy ML cloud bills** | Offline MindSpore training exported to **`71.9 KB` pure-NumPy `.npz`** weights pinned by SHA-256 | Runs live inside a **512 MB CPU tier** (`$0–$7/mo`) with **> 85% cloud savings** |
| **Non-smartphone patients** | Automatic channel routing: Expo Push for smartphones, plain-text **SMS** (Termii / Africa's Talking / Twilio / sandbox) for feature phones | **`$0` patient hardware requirement**; reaches rural & elderly households |
| **Slow 2G/3G clinic links** | Binary `CTB1` packets + pure-Python `fpdf2` **1-page vector referral PDF (`~17–22 KB`)** + compacted audit rows (`≤ 227 B`) | Instant referrals & reliable syncing on weak cellular networks |
| **Security & multi-tenancy** | `76` typed FastAPI routes, Neon PostgreSQL + Alembic (`0001–0007`), Argon2id hashing, rotating JWT sessions, 4-role clinic RBAC | Strict tenant isolation across `hospital_admin`, `clinician`, `doctor`, and `patient` |
| **Cloud portability** | Stateless 12-factor config (`render.yaml`, `OBS_ENDPOINT` hooks) ready for **Render + Neon** today and **Huawei Cloud** (`CCE/ECS`, `RDS`, `OBS`, `ModelArts`, `KooMessage`) at scale | Zero vendor lock-in |

---

## 7. What Is Inside This Repository

| Folder / File | Purpose |
| :--- | :--- |
| [`app/`](app/) | FastAPI backend (`76` routes), routers (`auth`, `hospitals`, `patients`, `devices`, `edge`, `assistant`, `notifications`, `telemetry`), SQLAlchemy models, RBAC, PDF dossier generator, and numeric claim verifier |
| [`sensor/`](sensor/) | Binary `CTB1` packet codec (`binary_packet_schema.py`), waveform validation, synthetic ECG/PPG generator, and 12-feature morphological/PTT extractor |
| [`ehr/`](ehr/) | Structured clinical vitals/lab compiler, ACC/AHA & CKD-EPI clinical scores, data-quality checks, and Windkessel-calibrated EHR prior (`ehr/prior_model.py`) |
| [`fusion/`](fusion/) | Quality-weighted 4D Gaussian precision fusion (`bayesian_fusion.py`) |
| [`physiology/`](physiology/) | Exact 2-element numerical Windkessel ODE solver (`numerical_windkessel.py`) shared across training, live serving, and counterfactual simulation |
| [`twin/`](twin/) | Event-sourced longitudinal Digital Twin engine, pure-NumPy / MindSpore inference entry point (`sensor_observation.py`), Kalman state filter, and Level-1 evaluation |
| [`agents/`](agents/) | Intent router, prescription safety guard, Gemini 4 + Groq failover client, isolated what-if sandbox, and patient/clinician explanation layer |
| [`training/`](training/) | MindSpore 2.10 training pipelines for sensor-only (`train_sensor_model.py`) and multi-hospital prior-aware (`train_prior_aware_real.py`) models |
| [`benchmark/`](benchmark/) | Zero-leakage multi-hospital benchmark suite (`MIMIC-BP`, `VitalDB`, `PulseDB`, `synthetic`, and `--suite hardware` `.ctb1` pilot harness) with IEEE 1708, AAMI/ISO 81060-2, and BHS metrics |
| [`deployment/`](deployment/) | Runtime config, SHA-256 [`artifact_manifest.json`](deployment/artifact_manifest.json), OBS/S3 raw-packet store, and `/health/live` + `/health/ready` checks |
| [`migrations/`](migrations/) | Alembic PostgreSQL schema migrations (`0001_initial` through `0007_dossier_and_notifications`) |
| [`scripts/`](scripts/) | Pure-NumPy weight exporter (`export_numpy_weights.py`), live smoke tests (`docker_smoke_test.py`), and gitignore/security audits |
| [`tests/`](tests/) | **488 passing automated tests** covering physiology, recovery, Level-1 Gate 4, EHR priors, Bayesian fusion, benchmarks, API, auth, and database flows |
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

### Run Automated Tests

```bash
pytest tests/ehr/ tests/fusion/ tests/physiology/ tests/sensor/ tests/twin/ tests/benchmark/
pytest tests/api/
```

### Run the Multi-Hospital Zero-Leakage Benchmark Suite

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
