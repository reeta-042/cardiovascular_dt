# CardioSynX

**A community-first, physics-guided cardiovascular digital twin built for low-resource primary care—turning 30-second shared clinic scans into longitudinal heart-health tracking without expensive personal wearables or constant internet.**

> **The Idea in One Sentence:** One shared `< $60` clinic ECG+PPG sensor box and one clinic phone serve hundreds of patients who own no smartphone—while each person builds an individual, event-sourced cardiovascular digital twin that travels across visits, nurses, and remote cardiologists.

---

## Table of Contents

1. [Why CardioSynX Exists](#1-why-cardiosynx-exists)
2. [How CardioSynX Compares to Existing Workflows](#2-how-cardiosynx-compares-to-existing-workflows)
3. [How It Works (Clinic Visit to Cardiologist)](#3-how-it-works-clinic-visit-to-cardiologist)
4. [Portable Hardware and Signal Pipeline](#4-portable-hardware-and-signal-pipeline)
5. [The Science and Guarded AI Under the Hood](#5-the-science-and-guarded-ai-under-the-hood)
6. [Multi-Hospital Benchmark Results](#6-multi-hospital-benchmark-results)
7. [Built for Real-World Constraints and Huawei Cloud](#7-built-for-real-world-constraints-and-huawei-cloud)
8. [What Is Inside This Repository](#8-what-is-inside-this-repository)
9. [Quick Start, Testing and Operational Guides](#9-quick-start-testing-and-operational-guides)

---

## 1. Why CardioSynX Exists

Cardiovascular diseases (CVDs) are the leading cause of death globally, with over **75%** of deaths occurring in low- and middle-income countries ([WHO CVD Fact Sheet](https://www.who.int/news-room/fact-sheets/detail/cardiovascular-diseases-(cvds))). In Nigeria, a [national systematic review (Adeloye et al., 2021)](https://pubmed.ncbi.nlm.nih.gov/33600078/) estimated that roughly **1 in 3 adults** lives with hypertension, only **29%** are aware of it, and approximately **3%** have it under control—while an estimated **400–500 cardiologists** serve a population exceeding 220 million.

When a patient returns to a primary health centre (PHC) and meets a different nurse, paper registers fragment history, personal smartwatches are out of reach, and specialists receive referrals without longitudinal waveform context. **CardioSynX** bridges that gap by combining a shared sub-60 USD sensor kit, an encrypted offline clinic queue, a physics-guided digital twin, and a 1-page vector referral handover—designed to support [WHO HEARTS](https://iris.who.int/bitstream/handle/10665/260424/WHO-NMH-NVI-18.4-eng.pdf?sequence=1) and [Nigeria's NHCI](https://www.afro.who.int/countries/nigeria/news/nigeria-collaborates-who-curb-hypertension-introduces-control-initiative) team-based care.

![Closing Nigeria's Hypertension and Specialist Care Gap](assets/fig1_care_gap_vs_cardiosynx.png)

---

## 2. How CardioSynX Compares to Existing Workflows

| Dimension | Cuff + Paper Register (Current PHC) | Consumer Wearable (USD 250–450+) | Black-Box Cuffless ML Models | **CardioSynX** |
| :--- | :--- | :--- | :--- | :--- |
| **Patient Access & Cost** | Low hardware cost, but records fragment across visits | Requires personal watch & smartphone per citizen | Usually locked to costly personal wearables | **1 shared `< $60` clinic box + phone serves hundreds (`$0` patient outlay)** |
| **Signal & History Depth** | Single spot BP only; no ECG/PPG waveforms | Siloed consumer app; weak clinical handover | Spot score only; no replayable patient history | **30 s synced ECG+PPG + event-sourced twin across visits & nurses** |
| **Physics & What-If Inquiry** | Static number only | Opaque wellness score | Opaque SBP/DBP head; cannot vary assumptions | **Windkessel ODE `[R, C, HR, SV]` enables isolated Forward & Inverse what-if sandbox** |
| **Offline & Basic Phones** | Paper works offline, zero follow-up reminders | Requires smartphone & personal data plan | Fails or drops scans during clinic outages | **AES-GCM encrypted offline queue + SMS reminders for feature phones** |
| **AI Safety & Privacy** | Manual notes only | Canned generic alerts | Free-form LLMs risk hallucinating vitals | **Zero-PHI constrained LLM composer: cloud models never see patient numbers** |

---

## 3. How It Works (Clinic Visit to Cardiologist)

1. **Shared Portable Sensor Kit (`< $60` BOM):** Captures synchronized 30-second ECG and optical PPG waveforms with live on-device waveform preview and credibility-gated BLE streaming.
2. **Offline-Resilient Clinic Intake:** The clinic phone pairs the shared box to the consented patient, collects optional cuff vitals/EHR context, and buffers captures locally via an **AES-GCM encrypted SQLite queue** ([`sensor/offline.py`](sensor/offline.py)) with content-based idempotency keys (`X-Offline-Capture: 1`).
3. **3-Layer Cardiovascular Digital Twin:** Strictly separates (a) the **Visit Snapshot** (21-input calibrated model or 12-input cuffless fallback), (b) the **Event-Sourced Longitudinal Twin** ([`twin/engine.py`](twin/engine.py)) keeping clinic cuffs, home cuffs, and model estimates clearly tagged by date and source, and (c) the **Isolated What-If Sandbox** (deep-copy branching that never mutates live history).
4. **Guarded Care, SMS & Specialist Handover:** A deterministic care engine ([`twin/care.py`](twin/care.py)) runs WHO HEARTS safety-first check-ins, sends basic-phone SMS follow-up reminders, and renders a **~17–22 KB 1-page vector referral PDF** with `X-Content-SHA256` acknowledgement.

![CardioSynX Implementation Plan: Community Clinic to Specialist](assets/fig2_implementation_pipeline.png)

![End-to-End CardioSynX Digital Twin Workflow](assets/fig3_end_to_end_workflow.png)

---

## 4. Portable Hardware and Signal Pipeline

Built with a custom PCB, hand-soldered components, regulated Li-ion battery circuitry, and a compact 3D-printed enclosure (target BOM under **USD 60**):

| Component | Role in the Box | Bus / Link |
| :--- | :--- | :--- |
| **ESP32 38-Pin DevKit** | Main microcontroller, on-chip biquad DSP, timestamp interpolation & Dual-GATT BLE server | Core MCU |
| **ADS1292R** | 24-bit ECG + respiration ADC sampled at **125 Hz** with `DRDY` falling-edge interrupt | SPI |
| **MAX30102** | Optical red/IR PPG sensor sampled at **200 Hz** with `INT` falling-edge interrupt (`HR` & `SpO₂`) | I²C |
| **ST7735 TFT LCD** | Live ECG/respiration waveform preview, real-time `HR`/`SpO₂`, and lead-off alerts | SPI |
| **Li-ion Battery + Regulator** | Portable power for clinics with unstable electricity | Power |

Embedded C/C++ firmware (`Arduino-ESP32`) applies an on-the-fly three-stage biquad cascade (**0.5 Hz high-pass → 50 Hz mains notch → 40 Hz low-pass**) to ECG, runs a 200 Hz-tuned SparkFun HR/SpO₂ pipeline on PPG, and interpolates hardware interrupt timestamps for **ECG-to-PPG pulse arrival delay** (stored under legacy feature key `PTT_ms`, which includes pre-ejection time). Every 25 synchronized samples pack into a **212-byte BLE `BinaryPacket`** (`flag=0` credible, `flag=1` lead-off dropped cleanly) until **150 clean packets (3,750 samples = 30 s)** assemble into a **15,160-byte `CTB1` cloud upload frame** ([`sensor/binary_packet_schema.py`](sensor/binary_packet_schema.py)) protected by **CRC-32 + SHA-256** (~7.6 MB per 500 offline recordings).

![Portable ECG and PPG Hardware Interconnect and Signal Processing Pipeline](assets/fig4_hardware_dsp_pipeline.png)

---

## 5. The Science and Guarded AI Under the Hood

CardioSynX investigates **non-invasive, cuff-calibrated estimation of arterial blood pressure** trained and benchmarked against invasive ICU and surgical arterial-line ground truth ([MIMIC-BP](https://www.nature.com/articles/s41597-024-04041-1), [VitalDB](https://www.nature.com/articles/s41597-022-01411-5)), combining compact neural networks with Windkessel physiology and zero-PHI AI guardrails.

### A. 2-Element Windkessel Electrical-Circuit Analogy

We model arterial blood pressure `P(t)` using the classic **2-element Windkessel differential equation** ([Westerhof et al., 2009](https://pubmed.ncbi.nlm.nih.gov/18543011/); [Choudhury et al., 2014](https://pubmed.ncbi.nlm.nih.gov/25571008/)):

```math
C \frac{dP(t)}{dt} + \frac{P(t)}{R} = Q(t)
```

- **`Q(t)` (Blood Flow from the Heart)** acts like electrical current, governed by **Heart Rate (`HR`, bpm)** and **Stroke Volume (`SV`, mL)**.
- **`C` (Arterial Compliance, `mL/mmHg`)** acts like a capacitor—elastic arteries cushion each heartbeat, while stiffer arteries widen pulse pressure.
- **`R` (Systemic Vascular Resistance, `mmHg·s/mL`)** acts like a resistor—constricted small vessels raise mean pressure.
- **`P(t)` (Arterial Pressure, `mmHg`)** corresponds to voltage; solving this ODE deterministically yields modeled **SBP**, **DBP**, **MAP**, and **Pulse Pressure (`PP = SBP − DBP`)**.

> **Identifiability & Training Design:** Offline MindSpore 2.9 training backpropagates arterial-line BP and HR losses through a frozen neural approximation of the simulator (`phi_M_surrogate.ckpt`), while live inference runs the **exact numerical ODE solver** (`physiology/numerical_windkessel.py`). Because mathematically scaled `(R, C, SV)` combinations can produce identical pressure waves (max trace difference `≤ 1.6e-5 mmHg`), `R`, `C`, and `SV` are transparently labeled as directional model intermediates rather than invasive measurements.

### B. Dual-Path 21-Input / 12-Input Routing & Bayesian Covariance

From every synchronized window, `sensor/feature_extraction.py` extracts **12 timing, heart-rate, and pulse-shape features** clipped to **`±5σ`** to prevent cross-monitor optical gain saturation.

| Clinic Input Available | Active Serving Path | Role & Safety Boundary |
| :--- | :--- | :--- |
| **Earlier Verified EHR/Cuff + ECG/PPG** *(Standard clinic visit)* | `ehr-prior-v2` (28-step Windkessel inverse) + `bayesian_fusion` (covariance proxy) + **`cardiosynx_weights.npz` (`v2b`, 21 inputs: 12 sensor + 4 prior means + 4 stds + 1 quality)** | Calibrated visit estimate; chronology guard (`0 < prior_ts < capture_ts`) blocks future-cuff leakage. |
| **ECG/PPG Waveforms Only** *(No earlier cuff record)* | **`cardiosynx_sensor_weights.npz` (`v2`, 12 inputs)** | Automatic cuff-free research fallback so triage never stalls; confirm clinical BP with a validated cuff. |
| **Poor / Flat Signal** | Quality gate (`< 0.05` or flat channel) | Rejects capture cleanly and prompts a repeat recording without adding corrupt twin events. |

Quality-weighted Gaussian precision fusion scales each source's inverse covariance by its quality score `q_p, q_s ∈ [0, 1]` to supply an explicit uncertainty proxy alongside `v2b`'s point estimate:

```math
\Sigma_{\mathrm{post}}^{-1} = q_p \Sigma_p^{-1} + q_s \Sigma_s^{-1}, \qquad \mu_{\mathrm{post}} = \Sigma_{\mathrm{post}}\left(q_p \Sigma_p^{-1}\mu_p + q_s \Sigma_s^{-1}\mu_s\right)
```

### C. Isolated What-If Sandbox, Safety-First Check-In & Zero-PHI Guarded AI

- **Two-Direction What-If Sandbox (`POST /patients/{id}/what-if`):** Runs on an isolated deep copy so live patient history is never mutated—supporting **Forward Sensitivity** (varying e.g. `+5 bpm` while holding `R, C, SV` fixed) and **Inverse Target Fitting** (fitting compatible `R, C` for a hypothetical target such as `130/85 mmHg`). Neither estimates a causal drug response.
- **MoBayes-Inspired Safety-First Check-In ([`agents/dialogue.py`](agents/dialogue.py), [`twin/care.py`](twin/care.py)):** Separates deterministic care rules from phrasing—screening urgent red-flag symptoms first, offering culturally relevant Nigerian salt/seasoning-cube guidance, and deferring automatically on pregnancy, kidney disease, or activity restrictions.
- **Zero-PHI Constrained LLM Composer ([`agents/narrative.py`](agents/narrative.py), [`app/services/narratives.py`](app/services/narratives.py)):** Cloud LLMs (Gemini 4 primary → Groq Qwen failover → local deterministic rules) **never receive patient IDs, names, or raw numbers**. They arrange only pre-approved clause templates containing `{placeholders}`; `_verify()` parses every exact clause boundary (blocking hallucinations and flipped directions like "rose" vs "fell") before local solver values are injected. Urgent cases bypass cloud LLMs completely.

---

## 6. Multi-Hospital Benchmark Results

To prevent optimistic bias, [`benchmark/cardiosynx_audit.py`](benchmark/cardiosynx_audit.py) audits frozen production weights on **identical held-out recording windows** across two independent arterial-line cohorts (**MIMIC-BP**: 230 held-out US ICU patients, 6,668 scored windows; **VitalDB**: 30 held-out surgical patients with full clinical EHR, 242 scored windows), using each person's first stored arterial reading as an intake proxy (excluded from scoring):

| Method (Identical Scored Windows) | MIMIC-BP Window / Patient RMSE | MIMIC-BP SBP / DBP MAE | VitalDB Window / Patient RMSE | VitalDB Within-Person SBP / DBP *r* |
| :--- | :---: | :---: | :---: | :---: |
| Repeat Initial Intake BP | `15.67 / 12.04 mmHg` | `14.53 / 7.94 mmHg` | `26.37 / 22.21 mmHg` | Constant (0 tracking) |
| Sensor-Only (`v2`, 12 inputs) | `14.52 / 10.33 mmHg` | `13.44 / 8.98 mmHg` | `25.46 / 19.90 mmHg` | `-0.122 / 0.060` |
| Analytic Bayesian Fusion (bench. Q) | `14.14 / 9.67 mmHg` | `13.68 / 8.00 mmHg` | `21.91 / 16.34 mmHg` | `-0.170 / -0.027` |
| Linear Intake BP + HR Baseline | **`12.93 / 8.17 mmHg`** | `12.50 / 7.14 mmHg` | `17.93 / 11.63 mmHg` | Constant (0 tracking) |
| **CardioSynX `v2b` (21-input Paired)** | `13.15 / 8.40 mmHg` | `12.60 / 7.43 mmHg` | **`16.11 / 11.32 mmHg`** | **`0.614 / 0.702` (Tracks Shift)** |

![Promoted CardioSynX v2 Multi-Hospital Benchmark Results on MIMIC-BP and External VitalDB](assets/fig5_v2_benchmark_results.png)

**Verified Engineering & Scientific Takeaways:**
- **Cross-Hospital Gains:** `v2b` lowers combined per-window RMSE by **1.37 mmHg (`−9.4%`)** vs. sensor-only on MIMIC-BP and by **9.35 mmHg (`−36.7%`)** on VitalDB, beats the intake-only linear baseline by **1.82 mmHg** on dynamic VitalDB surgical cases while tracking within-person BP shifts (*r* = `0.614` SBP / `0.702` DBP), and achieves heart-rate correlation ***r* = `0.980`** (MIMIC-BP) / **`0.991`** (VitalDB).
- **Cross-Device Hardening:** External VitalDB testing exposed a `−24.96 mmHg` prior calibration bias and `+46.8σ` optical PPG gain shift—resolved via exact 28-step Windkessel inversion (`< 1 mmHg` cuff fit) and `±5σ` gain-invariant retraining.
- **Tiny CPU Footprint & Parity:** MindSpore 2.9 `.ckpt` ↔ pure-NumPy `.npz` archives total **`71,944 bytes` (`71.9 KB`)** with max relative difference **`≤ 2.00 × 10⁻⁵`**, booting the full FastAPI service at **`166.9 MB` RSS** with zero GPU.
- **Honest Research Boundary:** On MIMIC-BP, the static intake-BP+HR baseline narrowly edges `v2b` by `0.22 mmHg`, and `v2b` reproduces `~31–33%` of within-person SBP standard deviation. Prospective Nigerian primary-care validation paired with independent standardized cuffs ([ESH cuffless recommendations](https://pubmed.ncbi.nlm.nih.gov/37303198/)) is required before clinical decision use.

> **Research Prototype Only:** CardioSynX is not a cleared medical device. Always confirm blood pressure and clinical management decisions with a validated cuff and qualified clinician.

---

## 7. Built for Real-World Constraints and Huawei Cloud

| Constraint | CardioSynX Architecture | Huawei Cloud 1-to-1 Transition Target |
| :--- | :--- | :--- |
| **Equipment Cost** | Shared `< $60` box (`~₦90k` BOM; `~$0.10–$0.20` parts/visit over 300–600 scans, `$0` patient outlay) | Offline MindSpore 2.9 training → **ModelArts + MindSpore Lite** |
| **Compute & RAM** | `71.9 KB` pure-NumPy weights, `166.9 MB` startup RSS on 512 MB CPU host | **Elastic Cloud Server (ECS) / CCE + APIG** |
| **Offline & Idempotency** | AES-GCM encrypted SQLite queue ([`sensor/offline.py`](sensor/offline.py)) + `15.1 KB` `CTB1` frames | **RDS for PostgreSQL + DCS for Redis + OBS (SSE-KMS)** |
| **Non-Smartphone Access** | Automated SMS return-visit reminders + `~17–22 KB` vector referral PDF | **KooMessage (SMS) + FunctionGraph + ModelArts Studio** |
| **DevOps & Quality** | `99/99` slim API tests, `20/20` DBStore tests, SHA-256 artifact manifest | **CodeArts Agent + Build/Pipeline/Deploy + SWR + LTS** |

---

## 8. What Is Inside This Repository

| Folder / File | Purpose |
| :--- | :--- |
| [`app/`](app/) | FastAPI backend, multi-tenant routers (`auth`, `hospitals`, `patients`, `devices`, `sensor`, `edge`, `assistant`, `notifications`, `telemetry`), SQLAlchemy models, RBAC, and `fpdf2` vector PDF dossier builder |
| [`sensor/`](sensor/) | Binary `CTB1` packet codec (`binary_packet_schema.py`), AES-GCM offline capture queue (`offline.py`), waveform validation, and 12-feature morphological/PAT extractor |
| [`ehr/`](ehr/) | Structured clinical vitals compiler, ACC/AHA & CKD-EPI scores, quality checks, and Windkessel-calibrated prior (`prior_model.py`) |
| [`fusion/`](fusion/) | Quality-weighted 4D Gaussian precision fusion (`bayesian_fusion.py`) |
| [`physiology/`](physiology/) | Canonical 2-element numerical Windkessel ODE solver (`numerical_windkessel.py`) shared across training, live inference, and what-if simulation |
| [`twin/`](twin/) | Event-sourced longitudinal Digital Twin (`engine.py`), deterministic WHO HEARTS care engine (`care.py`), pure-NumPy / MindSpore serving entry point (`sensor_observation.py`), and Kalman state filter |
| [`agents/`](agents/) | Zero-PHI constrained narrative composer (`narrative.py`), safety-first interview policy (`dialogue.py`), and Gemini 4 / Groq failover client (`agent_two.py`) |
| [`training/`](training/) | Offline MindSpore 2.9 training pipelines for sensor-only (`train_sensor_model.py`) and multi-hospital prior-aware (`train_prior_aware_real.py`) models |
| [`benchmark/`](benchmark/) | Matched multi-hospital evaluation suite (`cardiosynx_audit.py`, `run_benchmark.py`) across `MIMIC-BP`, `VitalDB`, `PulseDB`, `synthetic`, and `--suite hardware` `.ctb1` pilots |
| [`deployment/`](deployment/) | 12-factor config, SHA-256 [`artifact_manifest.json`](deployment/artifact_manifest.json), hosted LLM router (`hosted.py`), OBS/S3 hooks, and `/health/live` + `/health/ready` checks |
| [`migrations/`](migrations/) | Alembic PostgreSQL schema migrations (`0001_initial` through `0007_dossier_and_notifications`) |
| [`scripts/`](scripts/) | Pure-NumPy weight exporter (`export_numpy_weights.py`), end-to-end synthetic clinic demo (`clinic_demo.py`), and ignore-rule security checks |
| [`tests/`](tests/) | Automated unit, integration, API, RBAC, narrative, offline queue, and benchmark test suites |
| [`assets/`](assets/) | Architecture, hardware, and benchmark figures rendered in this README |

---

## 9. Quick Start, Testing and Operational Guides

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

Open **`http://127.0.0.1:8000/docs`** locally (or view the hosted OpenAPI documentation at **[https://cardiovascular-dt.onrender.com/docs](https://cardiovascular-dt.onrender.com/docs)**).

### Run Automated Tests, Synthetic Clinic Demo & Benchmarks

```bash
# Core unit & slim API test suites
pytest tests/ehr/ tests/fusion/ tests/physiology/ tests/sensor/ tests/twin/ tests/benchmark/
pytest tests/api/

# End-to-end synthetic clinic rehearsal + 1-page referral PDF generation
python scripts/clinic_demo.py --demo-pdf demo.pdf

# Matched multi-hospital audit (reproduces Section 6 table)
python -m benchmark.cardiosynx_audit
python -m benchmark.run_benchmark --suite all --fail-on-leakage
```

<details>
<summary><strong>Mobile Wearable Pairing, Unpaired Testing & Triage Runbook</strong></summary>

#### One-Wearable Demo with Patient Pairing
Keep authentication enabled and leave `CARDIOTWIN_UNPAIRED_TEST_HOSPITALS` empty. The hospital registers the kit once, and a linked patient selects and pairs it before recording:

1. **Register device:** `POST /hospitals/{hospital_id}/devices` with the wearable's UUID as `device_id` and a short `label` (omit `patient_id`). Returns `201` with status `unpaired`. Duplicate UUIDs return `409`.
2. **Link & list inventory:** Patient joins once via `POST /users/link-hospital`, checks active assignments via `GET /patients/{patient_id}/devices`, and lists free clinic kits via `GET /patients/{patient_id}/devices/available`.
3. **Pair before capture:** Verify the BLE UUID matches `device_id`, then call `POST /patients/{patient_id}/devices/{device_id}/pair` with the patient token (wait for `200` and status `active`).
4. **Stream & upload:** Preview live via `/ws/telemetry/{patient_id}` and upload complete CTB1 bytes to `POST /sensor/uploads` with matching `device_id` and `patient_id`. Verify `device_pairing: "paired"` and `status: "processed"`, then fetch `GET /sensor/uploads/{upload_id}/report`.
5. **Switch patients cleanly:** Stop streaming, finish syncing, and call `POST /patients/{patient_id}/devices/{device_id}/unpair` (or staff `POST /devices/{device_id}/unpair`).

> *Scope note:* Using a shared BLE service UUID as `device_id` works only for a single demo unit; assign a unique stable UUID per physical kit before adding additional hardware.

#### Optional Unpaired Synthetic Testing & Triage Board
For isolated synthetic clinics, set `CARDIOTWIN_UNPAIRED_TEST_HOSPITALS` to a comma-separated list of test hospital UUIDs in the API environment (keep empty in production):

- When `GET /patients/{patient_id}` returns `device_pairing_required: false`, clients may skip pairing prompts and upload CTB1 captures directly (`device_pairing: "unpaired_test"`).
- Refresh `GET /hospitals/{hospital_id}/triage` to inspect the newest eligible capture by capture timestamp; label `reading_source: "research_estimate"` separately from `latest_clinic_cuff`.
- Submit measured blood pressures via `POST /ehr/records` with `care_context.bp_source` set to `"clinic_cuff"` or `"home_cuff"`.

#### Confirming Charts, What-If Simulations & Referral PDF Acknowledgement
- Refresh `/patients/{patient_id}/analysis` and `/reports` after an EHR save; display `care_plan.latest_recorded_bp` independently of model estimates.
- Initialize counterfactual plots from `GET /patients/{patient_id}/charts/baseline` using `metadata.shared_domain.x` and `.y`. Changing heart rate alone demonstrates forward simulation; supplying SBP/DBP fits an inverse target.
- Open `GET /patients/{patient_id}/cardiologist-dossier/pdf` (or `?download=true`) and record clinician receipt using `POST /patients/{patient_id}/cardiologist-dossier/pdf/{digest}/acknowledge` with the exact `X-Content-SHA256` header digest.

</details>

<details>
<summary><strong>Hosted Zero-PHI Narrative Generation Configuration</strong></summary>

Set `LLM_API_ENABLED=true`, `CARDIOSYNX_AI_NARRATIVES=true`, and `LLM_PROVIDER=auto` with `GEMINI_API_KEY` and `GROQ_API_KEY` configured as backend secrets:

- **Failover Order:** Gemini 4 Hydrogen → Qwen on Groq → Gemini 4 Neon (via `GEMINI_FALLBACK_MODEL`) → local deterministic rules. Transient primary outages prioritize backups for 30 seconds.
- **Verification:** Inspect `components.llm_api.route` on `GET /health/ready`, or run `python -m deployment.check_narratives` to verify live structured responses with synthetic placeholders (no patient records opened).
- **Opt-Out & Attribution:** Display `source` / `model` (or `validation_status.explanation_source`) from responses; pass `?ai=false` on analysis, reports, dossier, PDF, or what-if requests (or set `CARDIOSYNX_AI_NARRATIVES=false`) to force deterministic local phrasing. Ambiguous free-text simulation parsing requires explicit opt-in (`CARDIOSYNX_ALLOW_LANGUAGE_PARSER=true` + `use_language_parser=true`) and user confirmation.

</details>

<details>
<summary><strong>Full Docker Compose Stack (Local Multi-Service Development)</strong></summary>

```bash
cp .env.example .env
./scripts/stage_models.sh
docker compose up --build -d
```

</details>

---

*Built by Team CardioSynX (University of Nigeria, Nsukka) to make proactive cardiovascular care accessible, explainable, and affordable.*
