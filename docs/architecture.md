# Architecture

Hypertension-only pipeline. Each stage has a typed contract (see
`data_contracts.md`), a single owning module, and an explicit validation
status. No stage silently performs a later stage's work.

## Data flow

```
                    +---------------------------+
 EHR document  ---> | ehr/ocr: Tesseract+EasyOCR| --\
 OCR text      ---> | reconciliation + validation| --> EhrRecord --+
 structured JSON -> +---------------------------+                  |
                                                                   v
                                                   ehr/prior_builder -> EhrPrior
                                                                   |
 binary .bin -> sensor/binary_packet -> sensor/feature_extraction    |
                                             -> sensor theta + cov    |
                              |                                    |
                              +--------------+---------------------+
                                             v
                              fusion/bayesian_fusion -> FusionResult
                                             |
                                             v
                     twin/state_schema.State (theta, cov, prior)
                                             |
              +------------------------------+---------------------------+
              v                                                          v
   physiology/numerical_windkessel                        twin/analysis_layer.build_report
   (production theta -> SBP/DBP/MAP/PP)                   (validated-boolean field blocks)
              |                                                          |
              +-------------------------------> app/main.py <-----------+
                               (FastAPI -> TwinEngine state/history)
```

## Layers

### EHR (Layer 1) -- `ehr/`
- `ocr/preprocessing.py`: PDF (PyMuPDF) or image -> grayscale/thresholded
  images; `check_image_usable` rejects blank/small inputs.
- `ocr/tesseract_engine.py`, `ocr/easyocr_engine.py`: adapters returning
  `OcrResult`. EasyOCR reader is loaded lazily once (thread-locked).
- `ocr/reconciliation.py`: merges two engines after field validation.
  Agreement -> shared value; disagreement -> **both values kept**, field
  excluded from `static`, conflict recorded; critical conflicts block prior.
- `extraction.py`: regex/unit layer producing `FieldCandidate`s.
- `validation.py`: per-field ranges and tolerances (age 0, BP 2 mmHg, HR
  2 bpm, creatinine 0.1 mg/dL, lipids/glucose 5%, HbA1c 0.2%, weight/height
  1%, Na/K 2 mmol/L, SpO2 1%).
- `quality.py`: record quality and review status (`validated`,
  `needs_review`, `rejected`). Single-engine OCR always `needs_review`;
  no usable BP -> `rejected`.
- `prior_builder.py`: policy layer over the calibrated prior math in
  `twin/prior_model.compute_prior` (severity/mean/cov coefficients live in
  exactly one place). Adds measured-SV narrowing, staleness via `as_of`,
  assumptions, provenance, and blocking rules.

### Sensor (Layer 2) -- `sensor/`
`feature_extraction.py` produces 12 features (`FEATURE_NAMES`) from a
30-second, 125 Hz ECG/PPG window. `twin/sensor_observation.observe` maps
features to `theta` and a calibrated observation covariance plus a PTT
quality score. `sensor/synthetic.py` drives the differentiable/training
experiments and is never used as clinical data.

### Fusion (Layer 3) -- `fusion/`
Product of Gaussians with quality-weighted precisions. Priors and
observations below the quality floor are dropped rather than trusted,
covariances are clipped to the physiological box and projected to PSD, and
the R/C correlation from the prior is preserved. Output is deterministic.

### Twin (Layer 4) -- `twin/`
- `state_schema.py`: canonical `State`, `Prior`, and hypertension events.
  `CuffEvent` flows through the prior path (Layer 1), never the filter, so a
  cuff reading cannot be double-counted.
- `state_filter.py`: Bayesian identity update (canonical fusion for live
  sensor updates).
- `engine.py`: event dispatch for observations, cuff/prior updates,
  transitions, and snapshots.
- `analysis_layer.build_report`: every exposed number is a field block with
  an explicit `validated` boolean and caveat; it never invents a value.

### Physiology -- `physiology/`
- `numerical_windkessel.py`: **production** two-element Windkessel solver and
  the single source of truth for theta ranges/constants.
- `differentiable_windkessel.py`: MindSpore forward-Euler mirror for
  training only. Uses straight-through `floor` for phase, a detached
  ejection mask, and shape-`(1,)` tensors. Value agreement with the
  production solver is ~3e-5 mmHg on the full grid; gradient agreement with
  finite differences is a few percent for R/C/SV, with HR the known loose
  axis because of discrete max/min phase kinks.

### API -- `app/`
FastAPI stages are separate endpoints so a client can tell whether EHR
compilation, prior generation, sensor observation, fusion, or analysis
failed. Errors use a single envelope `{"error": {stage, code, message,
details}}`. `/health*` is public; user routes use short-lived bearer JWTs;
`X-API-Key` is limited to configured service/gateway calls. Hospital routes
enforce tenant membership and roles (`hospital_admin`, `clinician`,
`researcher`, `receptionist`, `patient`), and patient routes additionally
enforce consent, grants, and active patient status (`app/security/rbac.py`).

Sensor input is the versioned binary packet in
`sensor/binary_packet_schema.py`; JSON carries metadata and references only.
`app/services/observations.py` coordinates observation, twin events, and
analysis so routers do not duplicate clinical logic. Raw retention is opt-in,
consent- and policy-gated, AES-256-GCM encrypted, and written to private S3-
compatible storage with only key/hash/expiry in SQL (`app/services/raw_store.py`).

Persistence is PostgreSQL through SQLAlchemy/Alembic when `DATABASE_URL` is
set (identity, tenancy, patients, records, priors, observations, fusion,
reports, twin events, uploads, devices, edge syncs, assistant scenarios,
audit). The in-memory store remains a development fallback only. The
`twin/prognosis.py` adapter remains research-only and returns `not_ready` for
unavailable or incompatible artifacts.

Assistant behavior is server-owned: intent parsing, validation, deterministic
what-if simulation, explanation, and chart data live in
`app/services/assistant.py`. Hypothetical scenarios are deep copies stored in
`assistant_scenarios` and never become EHR, sensor, fusion, or twin events.
An SLM may later rewrite prose, but it cannot choose actions or invent values.

## Deferred / out of scope
- Frontend application: deferred by explicit project decision; Gate D remains
  open and no UI-complete claim is made.
- Stroke risk, stroke events, and stroke UI: archived under
  `archive/stroke_scope_v0/`.
- 1D pulse-wave velocity engine: `tests/test_1d.py` is skipped because
  `oned_scripts/pwv.py` is not present.
- Clinical prior-aware training: no paired EHR + ECG/PPG dataset.
- Huawei Cloud runtime deployment: design only (`docs/deployment_plan.md`).
