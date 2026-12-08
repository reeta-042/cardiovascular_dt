# CardioSynx (CardioTwin)

**Affordable, offline-capable cardiovascular monitoring and risk triage built for everyday clinics and working families—without needing luxury smartwatches or constant internet.**

CardioSynx connects a low-cost (`<$60`) portable ECG/PPG sensor box to an event-based cardiovascular **Digital Twin** backend. It tracks how a patient's heart and blood vessels change over time, helps community clinics manage routine hypertension locally, and automatically prepares detailed consultation dossiers for scarce cardiologists when risk climbs.

---

## 1. The Bigger Picture: Why CardioSynx Exists

Globally, cardiovascular diseases (CVDs) are the leading cause of death, with **over 75% of all CVD deaths occurring in low- and middle-income countries** (WHO) and CVDs driving roughly **38% of non-communicable disease deaths in Africa**. In Nigeria, hypertension acts as a silent crisis:

- Roughly **1 in 3 adults** lives with high blood pressure, yet **fewer than half** know they have it and only around **1 in 10** has it under control.
- Clinic visits cost money families cannot easily spare, diagnostic tools are scarce at local centres, and **nobody really knows what is happening inside their body until a sudden breakdown**—often hitting working-age breadwinners and devastating household income.
- Nigeria has roughly **400–500 cardiologists serving over 220 million people** (about **1 cardiologist per 400,000–500,000 people**), mostly concentrated in urban hospitals.

![Closing Nigeria's Hypertension and Specialist Care Gap](assets/fig1_care_gap_vs_cardiosynx.png)

---

## 2. The Plot of the Solution

Instead of asking everyday citizens to buy `$300–$800` smartwatches or navigate complex apps alone, CardioSynx fits directly into the **community health pipeline**:

1. **A Small `<$60` Portable Sensor Box (Not a Watch):** Built around an `ESP32` microcontroller, `AD8232` Lead-I ECG front end, and `MAX30100/MAX30102` PPG/SpO2 optical sensors (`125 Hz`). It works **both online and offline**, storing captures locally during power or network dropouts and syncing once reconnected.
2. **Community & Primary Care Screening:** Community Health Workers (CHWs) and clinic nurses record a short sensor capture alongside simple vitals/checkup fields—serving both older adults and younger working-age patients right at local Primary Health Care (PHC) centres.
3. **An Event-Based Heart Digital Twin (`CardioTwin`):** Every checkup appends a calibrated cardiovascular state update to the patient's chronological event timeline, helping care teams track changes alongside medications, diet/lifestyle habits, and disease progression.
4. **Risk-Based Task-Sharing:** Stable, low-risk patients stay safely managed at local clinics using standardized protocols, while high-risk or worsening cases automatically generate a **Specialist Cardiologist Consultation Dossier** so specialists can intervene immediately without starting from zero.

![CardioSynx Implementation Plan: Community Clinic to Specialist](assets/fig2_implementation_pipeline.png)

---

## 3. Core Science & Formulas (Kept Simple)

CardioSynx avoids black-box guessing by combining lightweight neural inference with classical arterial physics and probability.

### Arterial Hemodynamics (2-Element Windkessel Model)

Continuous blood pressure $P(t)$ inside the arteries is modeled like a hydraulic circuit driven by ventricular blood flow $Q(t)$:

$$
C \frac{dP(t)}{dt} + \frac{P(t)}{R} = Q(t)
$$

- **$R$ (Systemic Vascular Resistance):** How narrow or constricted the small blood vessels are ($\text{mmHg}\cdot\text{s}/\text{mL}$).
- **$C$ (Arterial Compliance):** How elastic or stiff the major arterial walls are ($\text{mL}/\text{mmHg}$).
- **$\text{HR}$ & $\text{SV}$ (Heart Rate & Stroke Volume):** How fast the heart beats ($\text{bpm}$) and how much blood it pumps per beat ($\text{mL}$), which shape inflow $Q(t)$.

Integrating this equation deterministically produces exact systolic ($\text{SBP}$), diastolic ($\text{DBP}$), mean arterial ($\text{MAP}$), and pulse pressure ($\text{PP} = \text{SBP} - \text{DBP}$).

### Quality-Weighted Bayesian Fusion

Instead of blindly averaging clinical records with wearable waveforms, CardioSynx combines the EHR clinical prior $(\mu_p, \Sigma_p)$ and sensor observation $(\mu_s, \Sigma_s)$ weighted by their recorded signal quality $q_p, q_s \in [0, 1]$:

$$
\Sigma_{\text{post}}^{-1} = q_p \Sigma_p^{-1} + q_s \Sigma_s^{-1}, \qquad
\mu_{\text{post}} = \Sigma_{\text{post}}\!\left(q_p \Sigma_p^{-1}\mu_p + q_s \Sigma_s^{-1}\mu_s\right)
$$

When both sources are trustworthy, uncertainty shrinks cleanly; when a sensor clip slips ($q_s < 0.05$), noisy data is safely ignored rather than corrupting the twin.

### Safety First: The MoBayes Separation Principle

- **Code computes all clinical math:** Neural models, Bayesian fusion, Windkessel ODE integration, and ACC/AHA risk rules always execute first.
- **Language models only translate verified numbers:** Patient summaries, assistant *"what-if"* replies, and cardiologist consult notes pass through a closed **Numeric Claim Verifier** (`app/services/claim_verifier.py`). If an LLM ever invents or alters even a single number—or if the API is unreachable—the system seamlessly falls back to verified deterministic text.

![Inside CardioSynx: Three Core Technical Modules and Safety Contracts](assets/fig4_module_pipeline_mobayes.png)

---

## 4. What Was Done to Make It Practical & Cloud-Ready

A lot of targeted engineering went into turning research scripts into a deployable, low-cost medical backend:

- **Fits Under `512 MB` Cloud Free Tiers (`~178 MB` RAM):** Models are trained in MindSpore (`training/models.py`) and exported to verified pure-NumPy `.npz` weights (`scripts/export_numpy_weights.py`, matching MindSpore within `max_rel_diff` $\le 2.48 \times 10^{-5}$). Enabling `CARDIOTWIN_SLIM_MODE=true` skips loading heavy ML/OCR libraries at runtime, dropping server RSS from `335.5 MB` down to `178.1 MB`.
- **Hosted LLM + Deterministic Fallback (Zero Local GPU Needed):** Added `OpenAICompatibleClient` in `agents/agent_two.py` (tested live with Groq `qwen/qwen3.8-27b`) with automatic schema/reasoning fallback, `<think>` tag stripping, and safe deterministic fallback when `OLLAMA_ENABLED=false`.
- **Clean Structured Clinic Onboarding:** Clinics and mobile apps can submit clean structured vitals/labs JSON directly (`POST /ehr/records`) without requiring heavy server-side OCR (`EasyOCR` / `Tesseract`) in production.
- **Multi-Tenant Clinical Operations:** Includes JWT + RBAC isolation, hospital link codes, ACC/AHA hypertension triage (`GET /hospitals/{id}/triage`), longitudinal `24h`/`7d`/`30d` vitals trends, bidirectional WebSocket telemetry (`/ws/telemetry/{patient_id}`), and AES-256-GCM raw packet encryption hooks (`OBS` / `S3`).
- **Huawei Cloud & Render Portability:** Ready for containerized **Huawei Cloud** deployment (`WAF` $\to$ `APIG` $\to$ `CCE`/`SWR` + `RDS PostgreSQL` + `DCS Redis` + `OBS` + `ModelArts`, detailed in `docs/deployment_plan.md`) as well as lightweight **Render + Neon PostgreSQL** hosting (`render.yaml`, `requirements-render.txt`).

![CardioSynx Technical Architecture and Huawei Cloud Topology](assets/fig3_technical_architecture.png)

---

## 5. Quick Guide to What Is in This Repository

| Folder | What It Contains |
| :--- | :--- |
| `app/` | FastAPI application, routers (`auth`, `hospitals`, `patients`, `devices`, `edge`, `assistant`, `telemetry`), SQLAlchemy models, RBAC, and service layer |
| `sensor/` | Binary `CTB1` packet codec, signal validation/auto-decimation, synthetic ECG/PPG generator, and 12-feature morphological/PTT extractor |
| `ehr/` | Structured EHR compiler, optional OCR engines (lazy-loaded), data-quality rules, and Bayesian prior builder |
| `fusion/` | Quality-weighted Gaussian precision fusion (`bayesian_fusion.py`) and output schemas |
| `physiology/` | Exact 2-element numerical Windkessel ODE solver and differentiable consistency loss |
| `twin/` | Event-sourced longitudinal Digital Twin engine, state schema, state filter, prognostic metrics, and analysis/report builder |
| `agents/` | `AgentTwo` intent router + `DispatchGuard`, `OpenAICompatibleClient` / `OllamaClient`, and `AgentOne` explanation layer |
| `training/` | MindSpore 2.9 training pipelines (`FeatureBackbone`, `PriorAwareFeatureBackbone`, `SurrogateNet`), grouped splits, and conformal calibration |
| `deployment/` | Runtime configuration, SHA-256 artifact manifest/fetcher, OBS/S3 raw-packet encrypted store, and `/health/live` + `/health/ready` checks |
| `migrations/` | Alembic PostgreSQL schema migrations (`postgres://` and `postgresql://` supported) |
| `scripts/` | Weight export (`export_numpy_weights.py`), end-to-end HTTP + WebSocket smoke test (`docker_smoke_test.py`), and ignore/security checks |
| `tests/` | `430+` automated unit, domain, API, database, security, and regression tests |
| `assets/` | Visual architecture, clinical impact, and pipeline explainability diagrams used in this README |

---

## 6. Quick Start & Verification

### Run Locally (Slim 512 MB Mode — No Docker Needed)
```powershell
pip install -r requirements-render.txt

$env:CARDIOTWIN_SLIM_MODE="true"
$env:CARDIOTWIN_INFERENCE_BACKEND="numpy"
$env:CARDIOTWIN_MODEL_DIR="."
$env:CARDIOTWIN_AUTH_REQUIRED="true"
$env:CARDIOTWIN_JWT_SECRET="local-dev-secret"

uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```
Then open `http://127.0.0.1:8000/docs` for the interactive API docs, or run the live smoke test against local or Render:
```powershell
$env:CARDIOTWIN_API_URL="http://127.0.0.1:8000"
python -m scripts.docker_smoke_test
```

### Run Full Docker Compose Stack (API + PostgreSQL + MinIO + Migrations)
```bash
cp .env.example .env
./scripts/stage_models.sh
docker compose up --build -d
```

### Run Automated Tests
```bash
pytest tests/ehr/ tests/fusion/ tests/physiology/ tests/sensor/ tests/twin/
pytest tests/api/
```

---

## 7. Validation Status & Disclaimer

- On the held-out real split (`docs/validation_status.md`), the serving BP/HR bridge achieves **`10.63 mmHg` patient RMSE** (vs `11.08 mmHg` baseline) and **`r = 0.957` heart-rate correlation**.
- On the paired `120`-patient (`359`-visit) synthetic cohort baseline, combining EHR priors with sensor waveforms reduces mean BP RMSE from `39.21 mmHg` (prior-only) and `28.38 mmHg` (retrained sensor-only) down to **`25.30 mmHg`** (Bayesian fusion) and **`17.40 mmHg`** (`PriorAwareFeatureBackbone`).

> *Disclaimer: CardioSynx / CardioTwin is a research and clinical decision-support system. Latent hemodynamic parameters ($R, C, \text{SV}$) remain unvalidated research estimates, and final diagnostic or therapeutic decisions always rest with a licensed physician.*
