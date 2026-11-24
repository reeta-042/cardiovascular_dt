# CardioTwin (CardioSynx)

**CardioTwin** is an advanced, non-invasive cardiovascular digital-twin platform engineered to make patient-specific hemodynamic state estimation continuous, explainable, and clinically actionable between physical hospital visits.

---

## 1. System Architecture & Mathematical Foundations

CardioTwin integrates wearable electrophysiological waveforms (ECG/PPG), electronic health records (EHR), biophysical differential equation solvers, and Bayesian uncertainty estimation to continuously maintain a patient's cardiovascular digital twin.

```
┌────────────────────────────────────────────────────────────────────────┐
│                   HARDWARE & DATA ACQUISITION LAYER                    │
│                                                                        │
│   AD8232 (ECG)          MAX30100/MAX30102 (PPG)      SpO2 & Body Temp  │
│  (Analog Lead-I)           (Red & IR Optical)          (MAX30102 /     │
│         │                          │                   Thermistor)     │
│         └───────────┬──────────────┘                        │          │
│                     ▼                                       │          │
│        ESP32 Edge Microcontroller                           │          │
│      - Hardware Timer Sampling: 125 Hz                      │          │
│      - Synchronous Framing: 30s Chunks                      │          │
│      - Binary Packet Serialization: "CTB1"                  │          │
└─────────────────────┬───────────────────────────────────────┼──────────┘
                      │                                       │
                      ▼                                       │
┌────────────────────────────────────────────────────────┐    │
│                  EDGE / APP TRANSPORT                  │    │
│                                                        │    │
│   Mobile App (Flutter / React Native)                  │    │
│   - Receives BLE packets from ESP32                    │    │
│   - Bridges to Cloud via HTTPS Chunk or WebSocket Stream    │
└─────────────────────┬───────────────────────────────────────┼──────────┘
                      │                                       │
                      ▼                                       ▼
┌────────────────────────────────────────────────────────────────────────┐
│                      HUAWEI CLOUD BACKEND LAYER                        │
│                                                                        │
│  1. Ingestion & Validation (`sensor/binary_packet.py`):                │
│     - Validates Magic `CTB1`, checksums, and 125 Hz sample rates.      │
│     - Extracts synchronized ECG & PPG arrays.                          │
│                                                                        │
│  2. Feature Extraction (`sensor/feature_extraction.py`):               │
│     - Computes Pulse Transit Time (PTT) between R-peak and PPG foot.   │
│     - Extracts 12 morphological features (augmentation index, dicrotic │
│       notch, crest time, pulse width, heart rate variability).         │
│     - Vital signs (SpO2, Temp) stored in Patient Vitals Log.           │
│                                                                        │
│  3. Model Inference (`training/models.py` - `cardiosynx.ckpt`):         │
│     - 21D Input: [12 Waveform Features + 4 EHR Means + 4 EHR Sigmas    │
│                   + 1 EHR Prior Quality]                               │
│     - Predicts 4-parameter latent state: θ = [R, C, HR, SV]            │
│                                                                        │
│  4. 0D Windkessel ODE Solver (`physiology/numerical_windkessel.py`):   │
│     - Solves: C · dP/dt + P/R = Q(t)                                   │
│     - Reconstructs continuous aortic pressure curve.                   │
│     - Exact calculation of SBP, DBP, MAP, PP.                          │
│                                                                        │
│  5. MoBayes Clinical Reasoning & Verbalizer (`twin/analysis_layer.py`): │
│     - Tier 1: Deterministic Physics & Bayesian State Tracking          │
│     - Tier 2: Deterministic Guidelines Engine (AHA/ACC, ESC, Red Flags)│
│     - Tier 3: Audience-Specific Verbalizer (Patient / Clinician / MD)  │
└────────────────────────────────────────────────────────────────────────┘
```

### The 2-Element Windkessel Differential Equation
Continuous aortic pressure $P(t)$ is modeled as a resistive-capacitive circuit coupled to ventricular ejection $Q(t)$:
$$C \frac{dP(t)}{dt} + \frac{P(t)}{R} = Q(t)$$
where:
- $R$: Systemic Vascular Resistance ($\text{mmHg}\cdot\text{s}/\text{mL}$)
- $C$: Total Arterial Compliance ($\text{mL}/\text{mmHg}$)
- $\text{HR}$: Heart Rate ($\text{bpm}$)
- $SV$: Stroke Volume ($\text{mL}$)

Exact numerical integration provides systolic ($P_{\max}$), diastolic ($P_{\min}$), mean arterial pressure ($\text{MAP}$), and pulse pressure ($\text{PP} = \text{SBP} - \text{DBP}$).

---

## 2. Multi-Tier MoBayes Clinical Architecture

CardioTwin strictly adheres to the **MoBayes Separation Principle** (*Kesmen et al., arXiv:2604.20022*): **deterministic mathematical solvers and clinical guideline rules always run first; language models (SLMs/LLMs) act strictly as secondary verbalizers**.

```
                           ┌────────────────────────┐
                           │   Digital Twin State   │
                           │ θ = [R, C, HR, SV]     │
                           └───────────┬────────────┘
                                       │
                                       ▼
                     ┌──────────────────────────────────┐
                     │ Deterministic Biophysical Solver │
                     │ Exact SBP, DBP, MAP, PP          │
                     └──────────┬────────────┬──────────┘
                                │            │
            ┌───────────────────┘            └──────────────────┐
            ▼                                                   ▼
┌───────────────────────┐                           ┌────────────────────────┐
│ Tier 1: Patient Layer │                           │ Tier 2: Clinician      │
│ - 8th-grade reading   │                           │ - Windkessel R, C, SV  │
│ - Non-medical terms   │                           │ - Arterial stiffness   │
│ - DASH Diet & sodium  │                           │ - Model caveats        │
│ - Red flag triggers   │                           │ - What-if simulation   │
└───────────────────────┘                           └───────────┬────────────┘
                                                                │
                                                                ▼
                                                    ┌────────────────────────┐
                                                    │ Tier 3: Cardiologist   │
                                                    │ - 24h Diurnal dipping  │
                                                    │ - PTT wave dynamics    │
                                                    │ - CKD-EPI eGFR & ASCVD │
                                                    │ - Promoted simulations │
                                                    │ - CDS consult note     │
                                                    └────────────────────────┘
```

- **Tier 1 (Patient Summary)**: 8th-grade reading level, non-medical language, DASH dietary targets ($< 1500\text{ mg/day}$ sodium limit), aerobic activity guidance, and calm red-flag escalation warnings.
- **Tier 2 (Clinician Summary & What-If Simulations)**: Technical hemodynamics, vascular compliance alert ($C < 0.8\text{ mL/mmHg}$), inverse Windkessel Levenberg-Marquardt solver, and scenario promotion workflow.
- **Tier 3 (Specialist Cardiologist Dossier)**: End-of-day specialist consultation package (`GET /patients/{id}/cardiologist-dossier`) aggregating 24h circadian blood pressure dipping, PTT pulse wave dynamics, CKD-EPI 2021 race-free eGFR, 10-year ASCVD risk score, and promoted simulations.
- **Numeric Claim Verifier (`app/services/claim_verifier.py`)**: Scans all natural language generated by Ollama/SLM. If even a single number deviates from the true mathematical output, the system discards the LLM text and falls back to deterministic rules.

---

## 3. Real-Time Telemetry & Transport Layer

- **Bi-directional WebSocket Telemetry (`/ws/telemetry/{patient_id}`)**:
  - Connects wearable devices, mobile bridges, and live doctor monitoring dashboards.
  - Supports role-based WebSocket sessions (`publisher` vs `subscriber`).
  - Broadcasts raw synchronized ECG/PPG waveforms and instantaneous vitals.
- **Auto-Decimation Safety Guard**:
  - While hardware handles primary downsampling ($1000\text{ Hz} \to 125\text{ Hz}$), the backend automatically and safely decimates un-downsampled signals with zero CPU overhead for compliant packets.
- **Historical Aggregate Trends (`GET /patients/{patient_id}/vitals/trends`)**:
  - Aggregates multi-day telemetry into statistical buckets ($\text{min}, \text{mean}, \text{max}$) over `24h`, `7d`, and `30d` windows at hourly or daily resolution to feed mobile and web line charts.

---

## 4. Hospital Tenancy, Triage & Doctor Pairing

- **Cryptographic Hospital Link Codes (`/hospitals/{id}/link-codes`)**:
  - Multi-use or single-use secure pairing codes with configurable TTL (e.g. 7 days).
  - Enables patients to claim codes (`POST /users/link-hospital` or `/me/link-hospital`) and automatically assign their attending cardiologist.
- **Real-Time Clinical Triage Engine (`GET /hospitals/{hospital_id}/triage`)**:
  - Automatically sorts all hospital patients by ACC/AHA 2017 risk tiers:
    - `Crisis`: $\text{SBP} \ge 180$ or $\text{DBP} \ge 120\text{ mmHg}$.
    - `Stage 2`: $\text{SBP} \ge 140$ or $\text{DBP} \ge 90\text{ mmHg}$.
    - `Stage 1`: $\text{SBP} \in [130, 140)$ or $\text{DBP} \in [80, 90)\text{ mmHg}$.
    - `Elevated`: $\text{SBP} \in [120, 130)$ and $\text{DBP} < 80\text{ mmHg}$.
    - `Normal`: $\text{SBP} < 120$ and $\text{DBP} < 80\text{ mmHg}$.
  - Real-time arrhythmia threshold alerts (Tachycardia $> 120\text{ bpm}$, Bradycardia $< 45\text{ bpm}$) and stale vitals flags ($> 14\text{ days}$).

---

## 5. Docker Deployment & Operations Guide

### Prerequisites
- Ubuntu 22.04 / 24.04 LTS (or Debian-based Linux)
- Docker Engine $\ge 24.0$ with Docker Compose v2
- Access to Docker Hub (for container image publishing)

### Local Full-Stack Deployment
```bash
# 1. Clone repository and set environment variables
cp .env.example .env

# 2. Stage model artifacts
./scripts/stage_models.sh

# 3. Start PostgreSQL, MinIO, API, and Alembic migrations
docker compose up --build -d
```

### Services Started:
| Service | Container Port | Host Port | Purpose |
| :--- | :---: | :---: | :--- |
| `api` | `8000` | `8000` | CardioTwin FastAPI backend service |
| `db` | `5432` | `5432` | PostgreSQL 16 durable patient store |
| `minio` | `9000` / `9001` | `9000` / `9001` | S3-compatible encrypted object storage |
| `migrate` | — | — | Runs `alembic upgrade head` before API starts |
| `ollama` | `11434` | — | Optional local SLM (profile: `ollama`) |

### Health Check Probes:
- `GET /health/live`: Fast process liveness probe.
- `GET /health/ready`: Validates PostgreSQL, MinIO, and model artifact readiness.
- `GET /health`: Comprehensive JSON diagnostics of all internal components.

### Build and Push to Docker Hub:
```bash
# Log in to Docker Hub
docker login

# Build multi-arch image and push to Docker Hub
DOCKER_IMAGE=your-dockerhub-username/cardiotwin-api ./scripts/docker_push.sh
```

---

## 6. Local Testing & Verification

Run the entire end-to-end test suite:
```bash
# Run all API, triage, assistant, dossier, and telemetry tests
pytest tests/api/

# Run complete physiological digital twin and ODE Windkessel tests
pytest tests/twin/
```

*All 280+ tests run deterministically with zero mock leakage.*

---

## 7. Research Citation & Disclaimer

```bibtex
@article{cardiotwin2026,
  title={CardioTwin: A Continuous Cardiovascular Digital Twin with MoBayes Biophysical Grounding},
  author={CardioTwin Research Team},
  year={2026}
}
```

*Disclaimer: CardioTwin is designed for research and clinical decision support. Final diagnostic and therapeutic discretion rests strictly with the attending physician.*
