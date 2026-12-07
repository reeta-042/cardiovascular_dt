# CardioTwin (CardioSynx) — React Native Mobile App Architecture & Screen Specification

This document defines the complete architecture, navigation structure, screen specifications, BLE hardware integration, binary packet protocol, WebSocket streaming, and backend API contracts for the **CardioTwin React Native mobile application**, serving both **Patients** and **Clinicians / Doctors (Staff)**.

---

## 1. System Ecosystem Overview

CardioTwin operates as a 3-layer connected platform:

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ 1. WEARABLE HARDWARE (ESP32 + Sensors)                                  │
│  • AD8232 (Lead-I ECG) + MAX30100/MAX30102 (Red/IR PPG + SpO2) + Temp   │
│  • 125 Hz synchronous sampling in 30-second windows (3,750 samples/ch)  │
│  • Streams samples or framed CTB1 packets over Bluetooth Low Energy     │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │ BLE (GATT Notifications / Indications)
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 2. REACT NATIVE MOBILE APP (Patient & Doctor Dual-Role Client)          │
│  • Patient Mode: BLE gateway, CTB1 packet framing, offline queue/sync,  │
│    live WebSocket publisher, Digital Twin dashboard, EHR upload,        │
│    What-If simulator, consent/privacy controls                          │
│  • Doctor/Staff Mode: Hospital triage board, live WebSocket subscriber, │
│    Tier 2 hemodynamics, Tier 3 Cardiologist Dossier, What-If promotion, │
│    QR hospital link-code & device management                            │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │ HTTPS (REST) + WSS (WebSocket)
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 3. CARDIOTWIN FASTAPI CLOUD BACKEND (This Repository)                   │
│  • Validates CTB1 packets, extracts 12 ECG/PPG features + PTT           │
│  • Runs MindSpore models (cardiosynx.ckpt / backbone_features_best.ckpt)│
│  • Bayesian Product-of-Gaussians fusion + Event-Sourced TwinEngine      │
│  • 0D 2-Element Windkessel ODE solver (SBP, DBP, MAP, PP, P(t) curves)  │
│  • MoBayes 3-Tier clinical reporting, triage & claim-verified What-Ifs  │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Role & Access Model

The backend enforces role-based access control (`app/security/rbac.py`) using JWT Bearer tokens (`Authorization: Bearer <access_token>`). On login/register, the user receives `user.account_type` (`"patient"` or `"staff"`) and `user.roles` / `user.memberships`.

| Role | Account Type | App Experience | Key Capabilities |
| :--- | :--- | :--- | :--- |
| **`patient`** | `"patient"` | **Patient Mode** | Link to hospital via QR/code, pair/connect BLE wearable, upload ECG/PPG & EHR records, view Tier 1 summary & trends, run What-Ifs, view doctor-promoted scenarios, manage consent & grants |
| **`clinician`** | `"staff"` | **Doctor Mode** | View hospital triage board, inspect all assigned/hospital patients, watch live WebSocket ECG/PPG streams, view Tier 2 hemodynamics & Tier 3 Cardiologist Dossier, run & promote What-Ifs, register/pair devices, create link codes |
| **`hospital_admin`** | `"staff"` | **Doctor Mode + Admin** | All clinician capabilities + hospital settings, invite/manage staff members (`receptionist`, `researcher`, `clinician`, `hospital_admin`) |
| **`receptionist`** | `"staff"` | **Staff Mode (Limited)** | Create/update patient records, generate hospital link codes, view triage |
| **`researcher`** | `"staff"` | **Read-Only Staff Mode** | Read-only access to patient records, observations, triage, and exports |

> **Important Backend Rule ("Layer 1 First"):** A patient's Digital Twin (`TwinEngine`) **must** be seeded with at least one EHR record or cuff reading (`POST /ehr/records` -> `POST /ehr/priors`) before sensor packets can update the twin state. The mobile app must guide new patients to complete/upload an initial EHR intake before expecting full twin predictions.

---

## 3. Recommended React Native Tech Stack & Folder Structure

### Core Libraries
- **Framework**: React Native (Expo Dev Client / Prebuild or bare React Native CLI — *Expo Go alone cannot run native BLE*).
- **Navigation**: `@react-navigation/native` + `@react-navigation/native-stack` + `@react-navigation/bottom-tabs`.
- **State & Networking**: `@tanstack/react-query` (server cache/polling) + `zustand` (auth session, BLE state, active hospital/patient selection).
- **Secure Storage**: `react-native-keychain` or `expo-secure-store` (JWT `access_token`, `refresh_token`).
- **Offline Persistence**: `react-native-mmkv` or `expo-sqlite` / `expo-file-system` (queueing `.bin` `CTB1` packets when offline).
- **BLE**: `react-native-ble-plx` (ESP32 GATT connection & MTU negotiation).
- **Binary & Crypto**: `buffer` (endian-safe `DataView`/`Buffer` `CTB1` packing), `crc-32` + `js-sha256` (or `react-native-quick-crypto`) for payload CRC-32 and SHA-256 trailer.
- **Charts & Waveforms**: `react-native-svg` + `victory-native` or `react-native-gifted-charts` (trends & $P(t)$ curves), and `@shopify/react-native-skia` for high-FPS live 125 Hz ECG/PPG scrolling traces.
- **Camera / Documents**: `react-native-vision-camera` or `expo-camera` (QR link-code scanning) + `expo-document-picker` / `expo-image-picker` (EHR PDF/photo upload).

### Recommended Directory Layout

```text
src/
├── api/
│   ├── client.ts              # HTTP client, JWT refresh interceptor, StageError parser
│   ├── auth.ts              # /auth/*, /users/me, /users/link-hospital
│   ├── patients.ts          # /patients/*, /ehr/*, /predict, /analysis, /trends, /dossier
│   ├── sensor.ts              # /sensor/uploads, /sensor/uploads/sync, /patients/{id}/edge-sync
│   ├── assistant.ts           # /assistant/*, /patients/{id}/what-if*, /charts/*
│   ├── hospitals.ts           # /hospitals/*, /triage, /link-codes, /devices
│   └── telemetryWs.ts         # WebSocket manager for /ws/telemetry/{patient_id}
├── ble/
│   ├── bleManager.ts          # Scan, connect, negotiate MTU, reconnect ESP32
│   ├── ctb1Encoder.ts         # Canonical CTB1 v1 binary encoder (128B header + payload + 32B SHA256)
│   └── offlineQueue.ts        # Local .bin packet store + retry/batch sync worker
├── store/
│   ├── authStore.ts           # Tokens, user profile, active role & hospitalId
│   └── bleStore.ts            # Connected device, live ring buffer, sync queue count
├── navigation/
│   ├── RootNavigator.tsx      # Auth vs PatientTabs vs DoctorTabs
│   ├── PatientTabs.tsx
│   └── DoctorTabs.tsx
├── screens/
│   ├── auth/                  # Login, Register, ForgotPassword, HospitalLinkCode
│   ├── patient/               # HomeTwin, WearableLive, TrendsCharts, EhrIntake, WhatIf, Settings
│   └── doctor/                # TriageBoard, PatientList, PatientDetail, LiveMonitor, Dossier, Admin
├── components/
│   ├── BpCategoryBadge.tsx    # ACC/AHA color-coded risk pill
│   ├── ValidationBadge.tsx    # "Validated" vs "Unvalidated Research Estimate" indicator
│   ├── RedFlagBanner.tsx      # Crisis BP / Tachycardia / Bradycardia alert banner
│   ├── WaveformChart.tsx      # Skia/SVG ECG, PPG, and Windkessel P(t) renderer
│   └── TrendRangeChart.tsx    # Min/Mean/Max 24h/7d/30d charts
└── types/
    └── api.ts                 # TypeScript interfaces matching Pydantic models
```

---

## 4. Navigation Architecture

```text
RootNavigator
├── [Unauthenticated] AuthStack
│   ├── LoginScreen
│   ├── RegisterScreen (Patient or Staff selector)
│   └── PasswordResetScreen
│
├── [Patient & Not Yet Linked to Hospital] OnboardingStack
│   ├── LinkHospitalScreen (QR Scanner for cardiotwin://link?... or manual CT-XXXXXX entry)
│   └── InitialConsentScreen (Consent status + Raw waveform retention policy)
│
├── [account_type === "patient"] PatientTabs
│   ├── Tab 1: HomeStack
│   │   ├── PatientHomeScreen (Latest BP/HR, Tier 1 summary, Red Flags, DASH/Activity cards)
│   │   ├── PromotedScenariosScreen (Scenarios shared by clinician)
│   │   └── ScenarioDetailScreen (Baseline vs Scenario comparison + chart)
│   ├── Tab 2: WearableStack
│   │   ├── WearableDashboardScreen (BLE status, live ECG/PPG, 30s capture, offline queue)
│   │   ├── BleScannerScreen (Discover & connect ESP32)
│   │   └── UploadHistoryScreen (Processed packets & quality scores)
│   ├── Tab 3: TrendsStack
│   │   ├── VitalsTrendsScreen (24h / 7d / 30d min-mean-max BP & HR charts)
│   │   └── AorticWaveformScreen (Windkessel P(t) trace from /charts/baseline)
│   ├── Tab 4: EhrStack
│   │   ├── EhrRecordsListScreen (Past records + validation status)
│   │   ├── EhrUploadDocumentScreen (Camera/PDF upload for server OCR)
│   │   └── EhrManualEntryScreen (Structured vitals & lab form)
│   ├── Tab 5: AssistantStack
│   │   ├── WhatIfAssistantScreen (Chat + SBP/DBP/HR/SV sliders + Baseline vs Scenario chart)
│   └── Header Action: ProfileSettingsScreen
│       ├── Account & Sessions (/users/me, /auth/sessions)
│       ├── Consent & Retention (/patients/{id}/consent)
│       ├── Access Grants (/patients/{id}/access-grants)
│       └── Data Export (/patients/{id}/export)
│
└── [account_type === "staff"] DoctorTabs
    ├── Tab 1: TriageStack
    │   ├── TriageBoardScreen (ACC/AHA Crisis -> Normal sorted queue + filters)
    │   ├── PatientClinicalDetailScreen (Overview, Tier 2 R/C/SV/HR, Live Monitor, Actions)
    │   ├── LiveTelemetryViewerScreen (WS subscriber real-time ECG/PPG stream)
    │   ├── CardiologistDossierScreen (Tier 3 consult package: Diurnal dipping, PTT, eGFR, ASCVD)
    │   ├── ClinicianWhatIfScreen (Run simulations + Promote to Patient / Cardiologist)
    │   └── PatientAuditScreen (Audit trail)
    ├── Tab 2: PatientsStack
    │   ├── HospitalPatientsScreen (Search/browse all hospital patients)
    │   ├── CreatePatientScreen (Onboard patient + assign doctor)
    │   └── EhrIntakeForPatientScreen (Upload PDF/photo or structured labs for patient)
    ├── Tab 3: ClinicToolsStack
    │   ├── LinkCodesScreen (Create/view/revoke CT-XXXXXX codes + display QR code)
    │   ├── DevicesAdminScreen (Register ESP32, view/copy one-time credential, pair/unpair/rotate/revoke)
    │   └── HospitalManagementScreen (Switch hospital, hospital summary/settings, invite staff if admin)
    └── Tab 4: DoctorProfileScreen (Account info, active sessions, logout)
```

---

## 5. Exact Screen Specifications & API Mapping

### 5.1 Authentication & Deep Linking

1. **Login Screen**
   - **Inputs**: `email`, `password`.
   - **Action**: `POST /auth/login` with `device_metadata: { platform, app_version, device_name }`.
   - **Result**: Persist `access_token`, `refresh_token`, and `user`. Route to `PatientTabs` or `DoctorTabs` based on `user.account_type` and `user.memberships`.
2. **Register Screen**
   - **Inputs**: `full_name`, `email`, `password` (must contain >= 1 letter and >= 1 digit), `account_type` (`"patient"` or `"staff"`), `hospital_name` (optional, creates a hospital if `"staff"`).
   - **Action**: `POST /auth/register`.
3. **Password Reset Screen**
   - `POST /auth/password/reset/request` (`{ email }`) -> `POST /auth/password/reset/confirm` (`{ token, new_password }`).
4. **Hospital Link Code Screen (Patient Onboarding)**
   - **Deep Link Support**: Backend generates QR payloads in exact format:
     `cardiotwin://link?code=CT-XXXXXX&hospital_id=<uuid>`
   - **UI**: Camera QR scanner + manual uppercase code input (`CT-XXXXXX`).
   - **Action**: `POST /users/me/link-hospital` with `{ "code": "CT-XXXXXX" }`.
   - **Response**: Returns `{ status: "linked", patient_id, hospital_id, assigned_doctor_id, message }`. Store `patient_id` as the active patient context.

---

### 5.2 Patient Screens

#### Screen P1: Patient Home (Digital Twin Dashboard)
- **API Calls**:
  - `GET /patients/{patient_id}/analysis` (latest `report`, `twin_state`, `prognosis`, `event_count`)
  - `GET /patients/{patient_id}/reports` (includes `promoted_scenarios` shared by clinician)
- **UI Elements**:
  - **Emergency Alert Banner** (only if `report.patient_summary.has_emergency_alert === true`): Red banner displaying `report.patient_summary.red_flags[]`.
  - **BP & HR Hero Card**:
    - `SBP / DBP` (`report.pressure.SBP.value` / `DBP.value` mmHg), `MAP`, `PP`.
    - `HR` (`report.theta.HR.value` bpm).
    - ACC/AHA Category pill (`report.patient_summary.bp_category`: `Normal`, `Elevated`, `Hypertension Stage 1`, `Hypertension Stage 2`, `Hypertensive Crisis`).
    - Last updated timestamp (`report.generated_from_timestamp_iso`).
  - **Empty State (New Patient)**: If `404 report_not_found`, show onboarding checklist: *(1) Add initial EHR/Cuff BP -> (2) Connect wearable & record 30s window -> (3) View your Digital Twin*.
  - **Plain-Language Summary Card**: `report.patient_summary.status_text` (8th-grade reading level).
  - **Daily Action Cards**: Tabbed/collapsible sections for `guidance.diet` (DASH & sodium targets), `guidance.activity`, and `guidance.monitoring`.
  - **Shared Clinician Scenarios Card**: Badge showing count of `promoted_scenarios` (`for_patient=true`) with clinician notes.

#### Screen P2: Wearable BLE & Live Telemetry
- **API Calls**:
  - `GET /patients/{patient_id}/devices` (paired ESP32 device UUIDs & status)
  - `POST /sensor/uploads` (single `CTB1` `.bin` upload, returns `202` + `upload_id`)
  - `POST /patients/{patient_id}/predict` (runs `cardiosynx` or `bayesian` fusion on the uploaded observation and updates the twin report)
  - `POST /sensor/uploads/sync` or `POST /patients/{patient_id}/edge-sync` (multipart batch upload of queued offline `.bin` files under field name `files`)
  - `GET /patients/{patient_id}/edge-snapshot` (downloads compact offline `EdgeState` snapshot)
  - `WS /ws/telemetry/{patient_id}?token=<jwt>&role=publisher` (live streaming to doctor)
- **UI Elements**:
  - **Device Status Header**: Paired device name, BLE signal/battery, "Connect / Scan" button, and "Go Live (Stream to Doctor)" toggle.
  - **Real-Time Dual Waveform Canvas**: Scrolling Lead-I ECG trace (top) + Optical PPG trace (bottom), instantaneous HR & SpO2/Temp readout.
  - **30s Window Capture Button / Auto-Capture**: Progress bar (0–30s @ 125 Hz = 3,750 samples/channel). Upon completion, packages `CTB1` packet -> uploads -> triggers `/predict` -> displays result quality (`quality` in `[0, 1]`, PTT ms, HR).
  - **Offline Sync Queue Badge**: Shows pending `.bin` packets saved locally with "Sync Now" button when connectivity resumes.

#### Screen P3: Trends & Aortic Waveform Charts
- **API Calls**:
  - `GET /patients/{patient_id}/vitals/trends?window=24h|7d|30d&resolution=hourly|daily`
  - `GET /patients/{patient_id}/charts/baseline`
- **UI Elements**:
  - **Segmented Time Selector**: `24h` (hourly resolution), `7d` (daily), `30d` (daily).
  - **Summary Strip**: Period `sbp_mean`, `dbp_mean`, `map_mean`, `hr_mean`, `total_observations`.
  - **SBP / DBP Range Chart**: Plots `sbp_mean` with shaded `sbp_min`–`sbp_max` band and `dbp_mean` with `dbp_min`–`dbp_max` band.
  - **Heart Rate Trend Chart**: Plots `hr_mean` (`hr_min`–`hr_max`).
  - **Simulated Aortic Pressure Curve P(t)**: Plots `series[0].x` (seconds) vs `series[0].y` (mmHg) from `/charts/baseline`.

#### Screen P4: EHR & Lab Records
- **API Calls**:
  - `GET /patients/{patient_id}/records`
  - `POST /ehr/records` (either `multipart/form-data` with `file` + `patient_id`, OR `application/json` with `structured_static`)
  - `POST /ehr/priors` (`{ patient_id, record_id }`)
- **UI Elements**:
  - **Records History List**: Shows date, source (`ehr_upload` vs `ehr_endpoint`), `quality.record_quality`, and status badge (`validated`, `needs_review`, `rejected`) plus any `field_conflicts` or `missing_fields`.
  - **Upload Lab / Clinic Document**: Pick PDF, PNG, JPEG, TIFF, or WebP (max 20 MB by default). Shows OCR extraction summary after upload.
  - **Manual Structured Entry Form**:
    - Required to seed a usable prior: `sbp` (60–260), `dbp` (30–180), `heart_rate` (30–220), `age` (0–120), `sex` (`"M"` / `"F"`).
    - Optional anthropometrics & labs: `height_cm`, `weight_kg`, `creatinine`, `total_chol`, `hdl`, `ldl`, `triglycerides`, `glucose`, `hba1c`, `sodium`, `potassium`, `crp`, `spo2`, plus `context` (`smoker`, `diabetes`).
    - On submit: calls `POST /ehr/records` -> calls `POST /ehr/priors` to seed/update the twin prior.

#### Screen P5: What-If Simulator & Assistant
- **API Calls**:
  - `POST /assistant/messages` (`{ patient_id, text, include_explanation: true }`)
  - `POST /patients/{patient_id}/what-if` (`{ changes: [{ parameter, mode: "set"|"change", value }] }`)
  - `GET /patients/{patient_id}/charts/{scenario_id}`
  - `DELETE /patients/{patient_id}/what-if/{scenario_id}`
- **UI Elements**:
  - **Persistent Disclaimer Banner**: *"Hypothetical simulation only — not a treatment recommendation."*
  - **Interactive Sliders / Presets**: `sbp` (60–260), `dbp` (30–180), `heart_rate` (45–140), `stroke_volume_ml` (30–150).
  - **Natural Language Input**: e.g., *"What if my blood pressure were 120/80?"* or *"Show my current summary"*. If the user asks about medications, diet, exercise, or diagnosis, display the backend's safe `unsupported` response cleanly.
  - **Baseline vs. Scenario Comparison**: Side-by-side SBP/DBP/MAP/PP/R/C deltas + overlaid $P(t)$ waveform chart from `/charts/{scenario_id}`.

#### Screen P6: Profile, Consent & Privacy
- **API Calls**:
  - `GET /users/me`, `PATCH /users/me` (`{ full_name }`)
  - `GET /auth/sessions`, `DELETE /auth/sessions/{session_id}`
  - `POST /patients/{patient_id}/consent` (`{ consent_status, retention_policy, consent_version }`)
  - `GET /patients/{patient_id}/access-grants`, `POST /patients/{patient_id}/access-grants`, `DELETE /patients/{patient_id}/access-grants/{grant_id}`
  - `GET /patients/{patient_id}/export`
- **UI Elements**:
  - Consent status selector (`granted`, `withdrawn`, `expired`, `unknown`) & raw waveform retention selector (`derived_only`, `raw_30d`, `raw_90d`, `raw_1y`).
  - Active sessions list with remote logout/revoke.
  - Caregiver/family/external doctor access grant manager (`email`, `scope: "read"|"write"|"full"`).
  - "Export My Health Data (JSON)" share sheet.

---

### 5.3 Doctor / Clinician / Hospital Staff Screens

#### Screen D1: Hospital Triage Board (Doctor Home Tab)
- **API Call**: `GET /hospitals/{hospital_id}/triage`
  - Query params: `assigned_to_me` (`bool`), `alert_only` (`bool`), `risk_category` (`Crisis`|`Stage 2`|`Stage 1`|`Elevated`|`Normal`|`Unknown`), `limit`, `offset`.
- **UI Elements**:
  - **Hospital Switcher** (if clinician belongs to multiple hospitals via `GET /hospitals`).
  - **KPI Summary Chips** (tappable filters): `Emergency Alerts` (`emergency_alert_count`), `Crisis`, `Stage 2`, `Stage 1`, `Elevated`, `Normal`, `Unknown`.
  - **"My Patients Only" Toggle** (`assigned_to_me=true`).
  - **Priority-Sorted Patient Cards**:
    - Patient name / `external_id`, assigned doctor name.
    - Latest `SBP/DBP`, `MAP`, `HR`, `days_since_last_reading`.
    - Risk category badge + red alert reasons (`Hypertensive Crisis`, `Tachycardia Alert > 120 bpm`, `Severe Bradycardia Alert < 45 bpm`, `Stale Vitals > 14 days`).

#### Screen D2: Patient Clinical Detail (Doctor View)
- **API Calls**:
  - `GET /patients/{patient_id}`
  - `GET /patients/{patient_id}/analysis`
  - `GET /patients/{patient_id}/observations`
  - `GET /patients/{patient_id}/vitals/trends`
  - `PATCH /patients/{patient_id}/assign-doctor` (`{ doctor_id }`)
- **UI Elements**:
  - **Tier 2 Clinician Summary (`report.clinician_summary`)**:
    - Technical narrative (`clinician_summary.text`) + hemodynamic assessment (`vascular_resistance_category`, `arterial_compliance_category`, `model_error_rmse_mmhg: 10.63`).
    - **Windkessel Parameters Grid**:
      - `R` (`mmHg*s/mL`), `C` (`mL/mmHg`), `SV` (`mL`) with 90% CI `[lo, hi]` and explicit **`UNVALIDATED (Research Estimate)`** badge (`validated: false`).
      - `HR` (`bpm`), `SBP`, `DBP`, `MAP`, `PP` with **`Validated (10.6 mmHg patient RMSE)`** badge (`validated: true`).
  - **Prognosis Card (`prognosis`)**: Shows `status` (`"ready"` or `"not_ready"`), `progression_probability` (if ready), `visits_used`, and explicit `history_caveat` / `reason`.
  - **Quick Action Buttons**: *Watch Live Stream*, *Open Cardiologist Dossier*, *Run & Promote What-If*, *Upload EHR*, *View Audit Log*.

#### Screen D3: Live Telemetry Monitor (Doctor WebSocket Subscriber)
- **API Call**: `WS /ws/telemetry/{patient_id}?token=<jwt>&role=subscriber`
- **UI Elements**:
  - Connection status indicator (`publishers` count — shows whether patient's mobile app is actively streaming).
  - Live real-time scrolling ECG and PPG waveform plots + live numeric vitals overlay.

#### Screen D4: Cardiologist Specialist Dossier (Tier 3)
- **API Call**: `GET /patients/{patient_id}/cardiologist-dossier`
- **UI Elements**:
  - **Header**: Patient ID, assigned doctor, `dossier_version`, `generated_at`.
  - **Hemodynamics Card**: `SBP/DBP/MAP/PP`, `bp_category`, `R`, `C`, `HR`, `SV`, Cardiac Output (`cardiac_output_l_per_min` L/min), estimated `TPRI`.
  - **Vascular Aging & Compliance Card**: `c_value_ml_per_mmhg`, `category` (e.g., *Severe Arterial Stiffening* if $C < 0.8$), `stiffening_alert` warning, reference range `1.2 - 2.0 mL/mmHg`.
  - **24h Diurnal BP Dynamics Card**: `daytime_mean_map_mmhg`, `nighttime_mean_map_mmhg`, `dipping_ratio_percent`, `circadian_pattern` (`Normal Dipper`, `Non-Dipper`, `Extreme Dipper`, `Reverse Dipper (Riser)`, or `Indeterminate`), `clinical_significance`.
  - **PTT Wave Dynamics Card**: `mean_ptt_ms`, `ptt_variability_ms`, `stiffness_indicator` (flags `< 160 ms`).
  - **EHR Clinical Correlates Card**:
    - Renal: `creatinine_mg_dl`, `egfr_ckd_epi_2021`, `ckd_stage`, `target_organ_alert` ($< 60$).
    - Metabolic/Lipid: `total_cholesterol_mg_dl`, `hdl_mg_dl`, `ascvd_10yr_risk_percent`.
  - **Promoted What-If Archive**: Lists scenarios flagged `for_cardiologist=true` with `clinician_notes`.
  - **Guideline CDS & Consult Note**: AHA/ACC 2017 & ESC 2023 diagnostic & pharmacological considerations + `specialist_consult_narrative.text` (with verification badge `verified` / `passed` / `fallback`).

#### Screen D5: Clinician What-If & Scenario Promotion
- **API Calls**:
  - `POST /patients/{patient_id}/what-if`
  - `POST /patients/{patient_id}/what-if/{scenario_id}/promote`
    - Payload: `{ share_with_patient: bool, share_with_cardiologist: bool, clinician_notes: string }`
- **UI Elements**:
  - Same inverse-Windkessel simulator as Patient Mode, plus a **"Promote Scenario"** modal to add clinical notes and toggle visibility for the patient's mobile feed and/or the Tier 3 Cardiologist Dossier.

#### Screen D6: Clinic Operations & Admin Screens
- **Patient Directory & Onboarding**:
  - `GET /hospitals/{hospital_id}/patients`, `POST /hospitals/{hospital_id}/patients`.
- **Patient Link Codes (QR Generator)**:
  - `GET /hospitals/{hospital_id}/link-codes`
  - `POST /hospitals/{hospital_id}/link-codes` (`{ doctor_id, max_uses, ttl_days }`) -> displays `code` (`CT-XXXXXX`) and renders `qr_payload` (`cardiotwin://link?code=...&hospital_id=...`) as a scannable QR code on the doctor's phone for the patient to scan.
  - `DELETE /hospitals/{hospital_id}/link-codes/{code_id}` (revoke).
- **Wearable Device Administration**:
  - `GET /hospitals/{hospital_id}/devices`
  - `POST /hospitals/{hospital_id}/devices` (`{ label, model, firmware, patient_id }`) -> displays the **one-time `credential`** so it can be flashed/provisioned onto the ESP32 or stored for edge sync.
  - `POST /devices/{device_id}/pair` (`{ patient_id }`), `POST /devices/{device_id}/unpair`, `POST /devices/{device_id}/rotate-credential`, `POST /devices/{device_id}/revoke`.
- **Hospital Admin (`hospital_admin` role only)**:
  - `GET/PATCH /hospitals/{hospital_id}/settings` (`raw_retention_enabled`, `default_retention_policy`, `consent_required`)
  - `GET /hospitals/{hospital_id}/members`, `POST /hospitals/{hospital_id}/members/invitations`, `PATCH/DELETE /hospitals/{hospital_id}/members/{user_id}`
  - `GET /patients/{patient_id}/audit` (HIPAA/clinical audit log).

---

## 6. Hardware BLE Bridge & `CTB1` Binary Packet Protocol

The backend **rejects** JSON sample arrays (`sensor/binary_packet.py` is the single canonical parser). Every upload to `/sensor/uploads`, `/sensor/observe`, `/sensor/uploads/sync`, or `/patients/{id}/edge-sync` must be a valid **`CTB1` v1 binary packet**.

### 6.1 Wire Format Specification (`sensor/binary_packet_schema.py`)

All multi-byte integers and floats are **little-endian**. Total packet size = `128 + payload_length + 32` bytes (max `64 MB`, minimum window duration `1.0s`; standard is `30.0s @ 125 Hz`).

| Offset | Size (B) | Type | Field | Notes |
| :---: | :---: | :--- | :--- | :--- |
| `0` | `4` | ASCII | `magic` | Must be `"CTB1"` (`0x43 0x54 0x42 0x31`) |
| `4` | `2` | `uint16` | `format_version` | Must be `1` |
| `6` | `2` | `uint16` | `header_length` | Must be `128` |
| `8` | `4` | `uint32` | `flags` | `bit0` (1) = HAS_ECG, `bit1` (2) = HAS_PPG, `bit2` (4) = RAW_RETENTION_REQUESTED |
| `12` | `16` | `bytes` | `packet_id` | RFC 4122 UUID (16 raw bytes) |
| `28` | `16` | `bytes` | `patient_id` | RFC 4122 UUID (must match API `patient_id`) |
| `44` | `16` | `bytes` | `device_id` | RFC 4122 UUID (must be active & paired to patient when `auth_required=true`) |
| `60` | `8` | `uint64` | `capture_start_us` | Positive UTC epoch in microseconds |
| `68` | `4` | `uint32` | `sample_rate_hz` | `1` to `4000` (standard `125`; backend auto-decimates `250`/`1000` -> `125`) |
| `72` | `1` | `uint8` | `channel_layout` | `0`=ECG only, `1`=PPG only, `2`=ECG+PPG (**`2` required for fusion**) |
| `73` | `1` | `uint8` | `endian` | Must be `0` (little-endian) |
| `74` | `1` | `uint8` | `ecg_encoding` | `0`=`int16`, `1`=`float32` |
| `75` | `1` | `uint8` | `ppg_encoding` | `0`=`int16`, `1`=`float32` |
| `76` | `1` | `uint8` | `ecg_unit` | `0`=ADC, `1`=mV, `2`=V, `3`=normalized |
| `77` | `1` | `uint8` | `ppg_unit` | `0`=ADC, `2`=V, `3`=normalized, `4`=arbitrary |
| `78` | `1` | `uint8` | `adc_bits` | `1` to `32` (must be `<= 16` if encoding is `int16`) |
| `79` | `1` | `uint8` | `sync` | Must be `0` (`simultaneous_first_sample`) |
| `80` | `4` | `float32` | `ecg_scale` | Finite, non-zero (`decoded = raw * scale + offset`) |
| `84` | `4` | `float32` | `ecg_offset` | Finite |
| `88` | `4` | `float32` | `ppg_scale` | Finite, non-zero |
| `92` | `4` | `float32` | `ppg_offset` | Finite |
| `96` | `4` | `uint32` | `ecg_count` | Must equal `ppg_count` for simultaneous window |
| `100` | `4` | `uint32` | `ppg_count` | Must equal `ecg_count` |
| `104` | `4` | `uint32` | `ecg_offset_bytes` | Must be `0` |
| `108` | `4` | `uint32` | `ppg_offset_bytes` | `ecg_count * ecg_itemsize` |
| `112` | `4` | `uint32` | `payload_length` | `(ecg_count * ecg_itemsize) + (ppg_count * ppg_itemsize)` |
| `116` | `4` | `uint32` | `payload_crc32` | Unsigned CRC-32 of `payload` bytes |
| `120` | `4` | `uint32` | `reserved_flags` | Must be `0` |
| `124` | `4` | `bytes` | `reserved` | Must be `0x00000000` |
| `128` | `N` | `bytes` | `payload` | Raw ECG samples immediately followed by raw PPG samples |
| `128+N` | `32` | `bytes` | `trailer_sha256` | SHA-256 digest over `header + payload` (bytes `0 .. 128+N`) |

### 6.2 BLE Data Collection & Offline Sync Flow
1. **Option A (ESP32 builds `CTB1`)**: ESP32 streams chunks of a completed `.bin` packet over BLE notifications; React Native reassembles chunks, verifies trailer SHA-256, and uploads.
2. **Option B (ESP32 streams raw samples)**: ESP32 sends `[ecg_i16, ppg_i16]` sample frames over BLE notifications; React Native accumulates a 30-second window (3,750 samples @ 125 Hz), packs the `CTB1` header + CRC-32 + SHA-256 via `ctb1Encoder.ts`, and uploads.
3. **Upload & Idempotency**:
   - Send via `POST /sensor/uploads` (`multipart/form-data` with `file`, `patient_id`, `device_id`, `idempotency_key`, `sequence`, `consent_version`) OR raw `application/octet-stream` with `X-Patient-Id`, `X-Device-Id`, `Idempotency-Key` headers.
   - If the network fails, persist the `.bin` file locally and later upload multiple packets in one call via `POST /sensor/uploads/sync` (`multipart/form-data`, repeated `files` parts).

---

## 7. Real-Time WebSocket Telemetry Contract

Endpoint: `wss://<host>/ws/telemetry/{patient_id}?token=<access_token>&role=<publisher|subscriber>`

- **On Connect**, server sends:
  ```json
  {
    "type": "connected",
    "patient_id": "...",
    "role": "publisher",
    "timestamp": 1733320000.0,
    "subscribers": 1,
    "publishers": 1
  }
  ```
- **Heartbeat**: Client sends `{ "type": "ping" }` -> Server replies `{ "type": "pong", "timestamp": ... }`.
- **Publisher (Patient Mobile App)**: Sends JSON telemetry frames (e.g., downsampled display batches of ECG/PPG + instantaneous HR/SpO2/Temp):
  ```json
  {
    "type": "telemetry",
    "device_id": "...",
    "sample_rate_hz": 125,
    "ecg": [0.12, 0.15],
    "ppg": [1024, 1030],
    "vitals": { "hr_bpm": 72, "spo2": 98, "temp_c": 36.6 }
  }
  ```
  Server stamps `timestamp` and `patient_id`, relays to all connected `subscriber` sockets, and returns `{ "type": "ack", "status": "relayed", "subscribers_reached": 1, "timestamp": ... }`.
- **Subscriber (Doctor Mobile App)**: Receives relayed frames in real time.

---

## 8. API Error Handling & Clinical UI Guardrails

### Structured Error Envelope (`app/errors.py`)
Every non-2xx error returns:
```json
{
  "error": {
    "stage": "ehr | sensor | fusion | twin | analysis | assistant | auth | tenant | device | edge | patient | request",
    "code": "snake_case_error_code",
    "message": "Human-readable explanation",
    "details": {}
  }
}
```
The mobile `api/client.ts` should map `error.stage` + `error.code` to specific UX actions:
- `auth` / `401`: Trigger silent `POST /auth/refresh` once; if refresh fails, clear tokens and navigate to `LoginScreen`.
- `sensor` / `device_not_paired` (`403`): Prompt patient/clinician to pair the ESP32 device UUID to the patient.
- `assistant` / `twin_state_required` (`409`): Route user to EHR intake to seed initial prior.
- `tenant` / `code_expired` or `code_revoked` (`410`): Show inline error on Hospital Link screen.

### Mandatory Clinical UI Rules (MoBayes Contract)
1. **Validation Transparency**: Always display whether a number is clinically validated (`validated: true` for `HR`, `SBP`, `DBP`, `MAP`, `PP`, deterministic definitions) vs. an unvalidated research estimate (`validated: false` for Windkessel `R`, `C`, `SV`, and published risk equations like `egfr`, `ascvd_10yr_risk_pct`).
2. **Hypothetical Isolation**: What-If screens and promoted scenario cards must always render the `hypothetical: true` banner (*"Hypothetical scenario — not a clinical measurement or treatment recommendation"*).
3. **Never Fabricate Missing Data**: If `clinical.available === false` or `prognosis.status === "not_ready"`, show the server's explicit `note`/`reason` instead of hiding or interpolating values.

---

## 9. Deployment & Mobile Environment Checklist

### Backend on Render (from this repository)
- **Service Type**: Docker Web Service (using `Dockerfile`) + Managed **PostgreSQL 16**.
- **Required Env Vars**:
  - `DATABASE_URL`: Render Postgres internal URL (`postgresql+psycopg://...`)
  - `CARDIOTWIN_AUTH_REQUIRED=true`
  - `CARDIOTWIN_JWT_SECRET`: Strong random 48+ char secret
  - `CARDIOTWIN_RUN_MIGRATIONS=1` (runs `alembic upgrade head` via `docker/entrypoint.sh`)
  - `CARDIOTWIN_MODEL_DIR=/models`
- **Start Command Note**: Override `CMD` to bind Render's dynamic port while keeping single-worker WebSocket state:
  `uvicorn app.main:app --host 0.0.0.0 --port $PORT --workers 1 --proxy-headers --forwarded-allow-ips=*`
- **Dockerfile Build Note**: Line 24 of `Dockerfile` uses `COPY --from=wheelhouse . /wheelhouse/`. When building outside `docker compose`, remove/adjust that named context or pre-stage wheels so Render's Docker build succeeds cleanly. Also provision sufficient RAM (>1 GB, ideally 2 GB+) for MindSpore + EasyOCR.

### Mobile App Env Config
- `EXPO_PUBLIC_API_BASE_URL=https://<your-render-service>.onrender.com`
- `EXPO_PUBLIC_WS_BASE_URL=wss://<your-render-service>.onrender.com`
- Deep link scheme registered in `app.json` / `Info.plist` / `AndroidManifest.xml`: `cardiotwin://` (handles `cardiotwin://link?code=...&hospital_id=...`).
