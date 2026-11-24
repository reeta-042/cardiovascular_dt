# CardioTwin — Goal vs. Implementation Critique

**Date:** 2026-10-23
**Scope:** the hypertension-only target architecture in `build_plan.md` versus
what the repository currently does, what it plans to do, and what will fail in
Huawei Cloud / low-resource deployment.

**Verdict:** a strong *research scaffold* with unusually good data contracts
and tests, but not yet a hypertension product and not close to deployable
clinical use.

> **Update after implementation (synthetic evidence only).** The missing
> patient-specific-prior ablation now exists: `training/synthetic_cohort.py`
> builds 120 patients / 359 visits with priors from the *real* EHR pipeline,
> and `training/train_prior_aware_cohort.py` shows the learned model at
> 17.40 mmHg mean BP RMSE versus 28.38 (sensor), 39.21 (prior) and 25.30
> (fusion) on a patient-grouped split. Gate G passes all predeclared
> criteria; see `docs/validation_status.md`. This is still `synthetic_only`
> and does not close the real-data, domain-shift, or production-persistence
> gaps below.

Goal alignment is roughly:

- **Structurally ~60%**: all layers exist and connect, but the served path
  bypasses parts of the architecture.
- **Evidentially ~25%**: the core claim — a patient-specific EHR prior
  improves BP/physiology estimation — is not demonstrated. The only real-data
  gate uses a *population* prior, and the prior-aware model is synthetic-only
  and not wired into serving.
- **Operationally ~30%**: no logging, persistence, authz, CI, lockfile, or
  load testing; 6 GB of credentialed data sits in the working tree.

The three goal-level mismatches:

1. **The prior is not proven to add value.** `twin/eval_level1.py:121` uses
   the neutral population prior for arm B. The learned prior-aware model
   (`training/train_prior_aware_model.py`) trains on an oracle-plus-noise
   prior (`training/datasets.py:50`) and is never imported by `app/` or
   `fusion/`. "Retrain models so they can use patient-specific EHR priors" is
   therefore an experiment, not a product capability.
2. **The serving path diverges from the architecture.** `/fuse` and
   `/predict` compute pressures with the frozen `phi_M` surrogate
   (`app/main.py:191`) while the analysis report recomputes them with the
   exact solver (`twin/analysis_layer.py:154`). One response can contain two
   different pressure numbers. The event engine (`twin/engine.py`) is also
   bypassed: `app/main.py` constructs `State` directly, so event
   ordering/replay/transitions exist in tests but not in production.
3. **The target population is the opposite of the training population.**
   Training/test labels come from ICU arterial-line data: 67% of the test set
   is normotensive, only 5.8% has SBP 140-159 and 0.8% >=160; only 7.1% of
   training has SBP >=140. A hypertension product trained on normotensive ICU
   patients will regress toward normal exactly where the product is supposed
   to work.

Scope leak: the active report still exposes `cha2ds2_vasc_score`
(`twin/analysis_layer.py:85`, asserted in `tests/twin/test_analysis_layer.py:145`)
although the goal says stroke functionality must be removed.

Recommended label for the project as it stands: **TRL 3-4 research platform**,
useful for internal experiments, not for clinical or unsupervised consumer
use.

---

## 1. Input audit

| Input | What the code accepts | Evidence | Assessment |
|---|---|---|---|
| EHR JSON | `patient_id`, optional `record_id`, `structured_static`, context | `app/main.py:266`, `ehr/pipeline.py:106` | Good contract, but downstream endpoints accept arbitrary raw `record` dicts, bypassing validation |
| OCR text | Tesseract and/or EasyOCR text + confidence | `app/main.py:266`, `ehr/ocr/*` | Dual-engine reconciliation design is good; **no automated test feeds an actual image/PDF through either engine** |
| Uploaded document | PDF/image bytes, max 20 MB | `app/main.py:271-300`, `ehr/ocr/preprocessing.py` | No page cap, no downscaling, no EXIF orientation, all pages held in memory |
| Sensor window | ECG + PPG arrays + `fs` | `POST /sensor/observe` | Only **1 second** minimum enforced (`twin/state_schema.py:70`), but features assume 30 s (`sensor/feature_extraction.py:154` divides by 30) |
| Training data | 31,979 / 6,839 / 6,898 segments; 1,066 / 228 / 230 patients | `cardiotwin_population_data/*` | Patient split is genuinely leak-free (verified: zero patient overlap) — a real strength |
| Synthetic data | 2,000 uniform-box samples | `sensor/synthetic.py:53-59` | Uniform over the full physiological box; only ~43% yield plausible pressures. No rejection sampling despite the solver docstring claiming it |
| Artifacts | 5 small files, 21-47 KB checkpoints | repo root | No hashes, manifest, or compatibility check; health only checks presence |

**EHR input problems**

- Regex-only extraction (`ehr/extraction.py:26-54`) covers a narrow English
  label set. It will miss Chinese/other-language reports, common abbreviations
  (`K`, `Na`, `Cr`), table layouts, handwritten values, and SI units.
  Creatinine/lipids/glucose ranges assume US units (`ehr/validation.py`), so a
  Chinese lab report in umol/L or mmol/L will be marked invalid or, worse,
  accepted as a different quantity.
- OCR quality is a single mean confidence; there is no per-field confidence
  or layout/table awareness.
- The real Huawei APIG defaults are **12 MB body and an 8 s request-body
  timeout** (see section 8), while the app allows 20 MB. OCR of a multi-page
  scan will routinely exceed 8 s and fail at the gateway before reaching the
  app.
- The most important input risk: **there is no regression test for real
  OCR**. All `tests/ehr` tests inject text directly. The claim "Gate 2
  verified OCR extraction" (`docs/validation_status.md`) is stronger than the
  evidence.

**Sensor input problems**

- `PTT_strength` is computed as `max(dP/dt)/std(dP/dt)`
  (`sensor/feature_extraction.py:118`), which is unbounded. On the real test
  set: min 0.91, mean **6.54**, max **13,256**. Everything clips to 1.0 in
  `twin/sensor_observation.py:238`, so on real data the quality signal is
  always "perfect" and weak-signal weighting is effectively untested. This is
  a feature-definition bug, not just a calibration issue.
- If fewer than 3 R-peaks are found, HR is silently set to **75 bpm** and
  SDNN to 0 (`sensor/feature_extraction.py:137`). If no PTT is found, PTT
  defaults to **0.15 s** with strength 0 (`:106`). These are exactly the
  "silent plausible defaults" the build plan forbids (`build_plan.md:52-56`).
  The quality flag partially protects fusion, but `/sensor/observe` still
  returns a theta with no "fallback used" flag.
- `fs` is accepted at any value; the 30 s constant and peak thresholds are
  not adapted to phone PPG (25-50 Hz), patch ECG (250 Hz), or
  variable-length windows.
- No rhythm-regularity check. Atrial fibrillation or frequent ectopy will
  produce plausible-looking PTT/HR features with no warning.
- No motion/perfusion/skin-tone metadata, so the server cannot distinguish a
  clean resting window from a noisy walking window.

**Data and compliance problems**

- `cardiotwin_population_data/` is 2.0 GB and `dataset/` is 3.9 GB; the
  working tree is 7.3 GB. These are MIMIC-derived data
  (`training/download_population_data.py`). There is **no `.gitignore`** and
  no commits yet, so a single `git add .` would commit credentialed data.
- MIMIC redistribution is governed by a PhysioNet DUA. Raw waveforms and
  possibly derived training artifacts need legal review before any push,
  image build, or cloud upload. This is a P0 deployment blocker independent
  of model quality.
- Labels are ICU intra-arterial pressures, not cuff/ABPM. Even the "real
  held-out" claim is internal: same source cohort, same acquisition, no
  external site.

---

## 2. Processing audit

### 2.1 EHR -> record -> prior

Strengths:

- Clear precedence: `ehr/prior_builder.py` is the single public prior API and
  delegates math to `twin/prior_model.compute_prior`
  (`ehr/prior_builder.py:57`).
- Conflicts are preserved, never averaged (`ehr/ocr/reconciliation.py`).
- Review statuses and blocking rules are explicit (`ehr/quality.py:22-68`).
- Staleness widens covariance; measured SV narrows SV
  (`ehr/prior_builder.py:90-116`).

Weaknesses:

- The prior math is **hand-written placeholder physiology**: fixed severity
  weights, fixed R/C sigma fractions, fixed R/C correlation, fixed staleness
  constant (`twin/prior_model.py:77-118`). There is no calibration against
  outcomes and no learning from the MIMIC cohort. "Patient-specific" is true
  only in the sense that inputs differ; the mapping is not patient-calibrated.
- Prior `quality` is coverage x OCR confidence
  (`twin/prior_model.py:222-229`), not a probability or an error scale.
  Multiplying a Gaussian precision by it (`fusion/bayesian_fusion.py:88-96`)
  is a heuristic, not Bayesian evidence weighting.
- `record_quality` is a hand-tuned subtraction score
  (`ehr/quality.py:29-36`), with a 0.60 validated floor. It is not fit to any
  error data.
- Single-engine OCR always yields `needs_review` (`ehr/quality.py:51`), which
  is conservative and good; but in a low-resource deployment with only
  Tesseract installed, essentially every document needs a human reviewer — a
  workflow dead end unless structured entry is the primary path.

### 2.2 Sensor -> theta

- The 12-feature pipeline is cheap and interpretable, and the model is tiny
  (~10k parameters). This is a genuine low-resource asset.
- `features_to_theta` uses a fixed checkpoint and fixed train-split
  normalization (`twin/sensor_observation.py:169-201`). Good: one canonical
  path for evaluation and serving.
- Calibration (`twin/sensor_observation.py:105-141`) uses real HR residuals
  but **synthetic R/C/SV residuals**. The observation covariance for R/C/SV
  therefore describes the synthetic generator, not human physiology. This is
  documented, but the fused uncertainty is not empirically grounded.
- Thread safety: `_CACHE` is a plain dict with no lock
  (`twin/sensor_observation.py:62,74-102,140-148`), and MindSpore PyNative
  inference is called from FastAPI's threadpool. Concurrent
  `/sensor/observe` calls can race on lazy initialization and framework
  state. EasyOCR's lock only protects reader construction, not `readtext`
  (`ehr/ocr/easyocr_engine.py:17-22,41`).

### 2.3 Fusion

- The product-of-Gaussians is mathematically clean and tested (11 tests).
  Correlation preservation and quality floors are good.
- But there are **two fusion systems**: `fusion/bayesian_fusion.py` used by
  the API, and `twin/state_filter.py` used by event tests/Level-1. They use
  different math (static Gaussian product vs. state filter with a surrogate
  observation function). They can drift; the served system does not exercise
  the validated event filter.
- `quality` after fusion is an arbitrary formula
  (`fusion/bayesian_fusion.py:103-108`), not an information measure or
  calibrated confidence.
- Clipping the posterior mean to the box (`fusion/bayesian_fusion.py:98`)
  without adjusting covariance makes uncertainty inconsistent at the
  boundary.
- Prior and sensor are treated as independent. They are not fully independent
  (both are driven by the same patient state), so fusion can double-count
  evidence.

### 2.4 Twin / events

- The event model is thoughtful: cuff readings go through the prior, not the
  filter, avoiding double counting (`twin/state_schema.py:575-593`).
- But the API never dispatches an event: `_fusion` constructs `State`
  directly (`app/main.py:147-224`). Event ordering, replay determinism,
  transitions, and the edge snapshot are not part of the product path. The
  "event twin" is a library feature, not an API capability.
- Medication dynamics are placeholders but are still exposed in the report
  (`twin/analysis_layer.py:140-151`), and Level-1 has no medication data.
  This is correctly labelled unvalidated, but it should arguably not be in
  the default report at all.
- Stroke residue: `cha2ds2_vasc_score` is still a supported report field
  (`twin/analysis_layer.py:85`), directly contradicting the hypertension-only
  scope and the docs' claim that stroke was removed.

### 2.5 Physiology / simulation

- Numerical solver: fast (~9 ms per call measured), deterministic, and the
  right production choice.
- Differentiable solver: Gate 7 value agreement is excellent (~3e-5 mmHg on
  the full grid); gradients are finite; HR is the known loose axis. This is
  genuine, useful work.
- **Invalid theta is not rejected** by `simulate`
  (`physiology/numerical_windkessel.py:98`). Negative R/C/SV or zero HR will
  produce nonsense or NaN. The build plan explicitly requires invalid value
  rejection (Gate 7).
- `simulate` returns float32; small but avoidable precision loss when it
  feeds report math.
- The serving path uses `phi_M` for `/fuse` pressures even though `phi_M` is
  slower than the exact solver (measured 12.7 ms vs 9.0 ms) and is documented
  as training-only. This is both an architectural inconsistency and a
  pessimization.

### 2.6 Analysis / API

- The analysis report is the best part of the project: every field has
  `validated`, a caveat, and provenance (`twin/analysis_layer.py:113-215`).
- But the response layer is not typed: all routes return plain dicts despite
  the build-plan requirement that response models be typed and versioned
  (`app/main.py:224-390`). Only request bodies are Pydantic models.
- `/predict` and `/fuse` accept a raw `record` dict (`app/main.py:148`,
  `:314`). A caller can mark a fabricated record as `"validated"` and bypass
  OCR, reconciliation, and the review contract entirely. This is a safety and
  security hole.
- There is no per-patient authorization. Any valid API key can read any
  patient's report (`GET /patients/{id}/analysis`). The single global
  `CARDIOTWIN_API_KEY` (`deployment/config.py:28`) is unsuitable for
  multi-tenant or clinic use.
- The catch-all handler returns internal exception text
  (`app/main.py:257-260`), which can leak paths or data.
- No logging at all in `app/` or `deployment/`, despite the deployment plan
  promising LTS structured logs and audit.
- `/health` marks `status: ok` based only on Python module imports; missing
  model artifacts are reported but **do not degrade status**
  (`deployment/health.py:42-45`). It also never verifies that checkpoints
  actually load.
- In-memory `PatientStore` (`app/store.py`) is single-process, caps
  observations at 50, and loses everything on restart.
- No request size limits for ECG/PPG JSON arrays, no request IDs, no rate
  limiting, no CORS, no idempotency keys.
- `_observe_patient` extracts features twice: once inside `observe`, once
  again for the response (`app/main.py:130-145`). Minor, but symptomatic of
  the lack of a single result object.

---

## 3. Output and structure audit

**What is good**

- Versioned contracts: `ehr-record-v1`, `ehr-prior-v1`, `bayesian-fusion-v1`,
  `cardiotwin-api-v1`.
- Explicit research/synthetic/deterministic vocabulary.
- Provenance, assumptions, inputs-used, and review statuses travel with the
  data.
- R/C/SV are always `validated=false`; the report does not pretend they are
  measurements.
- The package layout is clear and responsibility-based; compatibility shims
  are separated.

**What is inconsistent or misleading**

- Two pressure outputs in one response: `fusion.pressures` from the surrogate
  vs `report.pressure` from the exact solver (`app/main.py:191,224`;
  `twin/analysis_layer.py:154`). On plausible theta the difference is small;
  outside the surrogate's training range it grows (a synthetic check showed
  ~15 mmHg SBP difference for an extreme theta). A client cannot tell which
  number is authoritative.
- The "validated" pressure flag uses one global patient-level RMSE
  (10.63 mmHg) for every patient and every reading
  (`twin/analysis_layer.py:159-167`). That is not a per-estimate uncertainty
  and hides heteroscedasticity. A patient with a poor sensor window gets the
  same validation claim as a clean one.
- The Level-1 gate's 0.25 mmHg tolerance was chosen after inspecting the same
  test split (`twin/eval_level1.py:66-75`). This is test-set-informed gate
  design; there is no independent confirmation set. It is defensible as an
  engineering acceptance criterion, but it is not evidence of
  generalization.
- The docs say Gates 1-10 are "addressed" (`docs/deployment_plan.md:5-7`), but
  Gate 2 has no real OCR test, Gate 6 lacks the required
  stratified/calibration analysis, Gate 7 lacks invalid-input rejection, and
  Gate 8 still exposes a stroke field. The doc should say "partially
  addressed" with the gaps listed.
- The prior-aware metrics JSON is honest about being synthetic, but its
  baseline framing can still mislead: the "prior-only" arm uses an oracle
  prior derived from the true theta, so it is an upper bound, not a realistic
  EHR prior. Its 44.7 mmHg SBP RMSE is not a clinical prior result.
- The API returns `validation_status` blocks in some endpoints but not
  consistently (`/sensor/observe` returns none; `/ehr/records` relies on
  `status` only).

---

## 4. Gate audit — claimed vs. evidenced

| Gate | Doc claim | Evidence in repo | Verdict |
|---|---|---|---|
| 1 Baseline | Preserved | 312 tests pass, 1 skip; patient-level split clean; A reproduces 10.63 | **Pass**, but internal-only and surrogate-based |
| 2 EHR extraction | Verified | Text-injection tests only; no image/PDF through Tesseract/EasyOCR; no upload e2e | **Partial / overclaimed** |
| 3 Record contract | Verified | Good schema/provenance/no-prediction tests | **Pass** |
| 4 Prior | Verified | Structural, bounds, staleness, measured SV tests | **Pass structurally**, no calibration |
| 5 Fusion | Verified | 11 solid math tests | **Pass** |
| 6 Retraining | Addressed | Synthetic split; aggregate arms; no coverage, quality-stratified, missing-field, or conflict-stratified results; not integrated | **Partial** |
| 7 Physiology | Verified | Value/gradient tests good; no invalid-theta rejection in numerical solver | **Partial** |
| 8 Events | Verified | Event tests exist; API bypasses engine; stroke field still active | **Partial** |
| 9 API | Verified | 11 tests; no upload, concurrency, authz, typed responses | **Partial** |
| 10 Status | Verified | Mostly consistent, with gaps above | **Mostly pass** |
| 11 Deployment | Design only | Doc only, explicitly | **Correctly not claimed** |

---

## 5. What will fail in the real world

| Failure | Why it will happen here | Early detection | Workaround |
|---|---|---|---|
| **Hypertension-range regression to the mean** | 67% normotensive training; <7% >=140; model optimized on ICU ABP | Evaluate stratified by SBP bands; inspect residuals at >=140/>=160 | Collect target-population data; oversample hypertensive range; calibrate; abstain outside validated range |
| **Cuff vs. arterial-line mismatch** | Labels are invasive ABP; deployment uses cuff or cuffless | Compare against cuff/ABPM in a prospective pilot | Use cuff/ABPM reference for target; re-fit; report both |
| **PTT quality always "perfect"** | `PTT_strength` unbounded and clipped to 1; real mean 6.5 | Log raw strength distribution in production | Redefine as bounded SNR/coherence; fit quality-to-error calibration; test on real noisy windows |
| **Arrhythmia / ectopy** | No rhythm regularity gate; PTT/HR features assume regular beats | Flag RR CV / irregularity; reject windows | Add AF/ectopy detector; abstain or lower quality |
| **Motion / poor perfusion / skin tone** | No PPG perfusion or motion features; single-site PPG | Signal-quality index, saturation, motion sensors | Multi-wavelength/perfusion index; guided acquisition; fairness evaluation |
| **Short/odd windows** | 1 s minimum; features assume 30 s | Enforce exact window duration/fs contract | Reject or resample; return explicit "window too short" |
| **OCR garbage accepted or rejected wrongly** | Regex/unit assumptions; no layout analysis; no real OCR tests | Add end-to-end fixtures; monitor field-level error | Tesseract-first cascade, layout-aware parsing, SI unit conversion, multilingual packs, confidence gating |
| **Gateway rejects uploads** | APIG 12 MB/8 s defaults vs app 20 MB and slow EasyOCR | Load test with realistic scans | Raise only after moving OCR async; use OBS presigned upload + queue |
| **Cold-start timeouts** | MindSpore init ~3.8 s; EasyOCR reader load; first request pays it | Startup/readiness probes with real requests | Warm-up job; separate OCR worker; preloaded image; readiness gate |
| **Memory OOM** | MindSpore ~395 MB + EasyOCR/PyTorch + all PDF pages at 300 DPI | RSS alerts; per-request memory caps | Page cap, 200 DPI, Tesseract-only mode, 4 GB pods, streaming pages |
| **Concurrency corruption** | Unlocked global MindSpore/EasyOCR caches; threadpool calls | Stress test with parallel requests | Process-per-pod, explicit lock, or ONNX Runtime |
| **PHI leak / compliance** | No logging now, but future logs likely; catch-all errors; 6 GB MIMIC data; no .gitignore | DLP scan, secret scan, data inventory | .gitignore, external data store, redacted structured logs, retention/audit, DUA review |
| **Unsafe clinical use** | Users may treat "validated" pressures as measurements | UI labels, API status, clinician review | Abstention-first UX; "research use only" gate; do not expose R/C/SV as measurements |

---

## 6. Measured bottlenecks and performance

| Path | Measured | Problem | Fix |
|---|---|---|---|
| Feature extraction | 7.9 ms | Fine | — |
| `/sensor/observe` cold | ~3.8 s | MindSpore load on first request | Warm-up at startup; keep process alive |
| `/sensor/observe` warm | ~41.6 ms | Includes feature extraction twice | Reuse one result object |
| Exact solver | 9.0 ms | Fine | Use it everywhere |
| `phi_M` surrogate | 12.7 ms | Slower than exact solver; extra framework dependency; inconsistent with report | Remove from serving |
| MindSpore import | ~395 MB RSS | Large for 1 GB/2 GB pods | ONNX Runtime / tiny TFLite model; keep MindSpore for training only |
| EasyOCR | 95 MB models + PyTorch runtime, seconds/page CPU | Cold start, memory, serialization | Cascade: Tesseract first; EasyOCR only on low confidence |
| PDF preprocessing | All pages at 300 DPI in RAM | OOM on long scans | Page cap (e.g. 10), stream, 200 DPI |
| APIG | 12 MB body, 8 s request-body timeout, 60 s backend | Document uploads and OCR exceed limits | Async upload via OBS + queue; or raise limits deliberately |
| Store | In-memory | Lost on restart; no multi-pod | PostgreSQL/Redis; idempotency keys |
| Repo | 7.3 GB including 6 GB data | Slow CI, accidental commit, legal risk | Externalize data; `.gitignore`; artifacts only |
| Runtime | Python 3.9 EOL, NumPy 1.26 pin | Security patches and wheel availability | Move to Python 3.11 + compatible NumPy, or document pinned risk and isolate |

The biggest architectural bottleneck is not compute — the model is tiny. It is
**I/O and framework footprint**: MindSpore + EasyOCR on the request path,
synchronous OCR, no queue, no persistence, single worker.

---

## 7. Current innovation landscape

The project is entering a crowded but still immature field:

- The 2026 ESH scientific statement on cuffless BP concludes that, despite
  progress, cuffless devices are **not recommended for clinical decisions**
  because validation is insufficient
  (<https://doi.org/10.1093/eurjpc/zwag058>).
- Continuous cuffless devices are assessed under ISO 81060-3:2022 with
  intra-arterial reference; intermittent devices under the ESH 2023 six-test
  protocol and the new IEEE 1708-2025 / developing ISO 81060-7
  (<https://standards.ieee.org/ieee/1708/7031/>,
  <https://www.nature.com/articles/s41440-026-02852-w>).
- Leading work uses PPG/PTT with per-user cuff calibration, large cohorts, and
  deep models; even validated devices pass only specific tests, and few
  studies use the correct standards (<2% according to one 2026 review).
- The strongest current direction is **calibration + uncertainty + domain
  adaptation**, not raw beat-to-beat regression. Wearables that pass ESH tests
  still rely on cuff calibration and are evaluated on narrow cohorts (often
  normotensive, few treated patients) — the same weakness this project has.

Where CardioTwin actually differs:

- **EHR-anchored prior** instead of a one-off cuff calibration. If proven,
  this is a meaningful product idea: the prior is longitudinal and free at the
  point of care.
- **Traceable, uncertainty-aware reporting** with validated booleans and
  provenance. Most cuffless prototypes do not expose this; it is a
  safety/regulatory asset.
- **Event-based temporal twin** (records, cuffs, sensor windows, medication)
  rather than a stateless regressor. Also a differentiator if it reaches the
  API.
- **Differentiable physiology** with a numerical reference. Physics-informed
  modeling is a current research theme; the implementation is credible at
  this scale.

Where it is not novel or competitive:

- The 12 handcrafted features and 10k-parameter MLP are far below current
  representation learning, but that is acceptable for low-resource if
  validated.
- The prior mapping is placeholder severity arithmetic, not a learned or
  clinically calibrated model.
- The evaluation is internal ICU data with patient-level RMSE, not the
  per-reading ISO/ESH endpoints used by the field.

**Positioning recommendation:** do not compete as "another cuffless BP model."
Compete as **"EHR-anchored, uncertainty-aware hypertension triage/tracking for
low-resource settings"**, with abstention and clinician review, and validate
against cuff/ABPM in the target population. That is defensible and aligns with
the current evidence gap.

---

## 8. Huawei Cloud and low-resource constraints

**Huawei-specific**

- **APIG defaults matter:** 12 MB body, 8 s request-body timeout, 60 s backend
  timeout (<https://support.huaweicloud.com/intl/en-us/apig_faq/apig-faq-180606013.html>).
  The app's 20 MB upload limit is unusable through a default shared gateway.
  Either raise the gateway limits deliberately (dedicated gateway) or move
  document upload to OBS + an async worker.
- **Auth:** APIG supports app-key/secret, HMAC, JWT, and custom headers; a
  single `X-API-Key` is weaker than APIG app authentication and provides no
  per-tenant identity. Use APIG app credentials + app-level scopes.
- **Architecture choice:** CCE is better than FunctionGraph here because OCR
  and model cold starts are seconds. OBS for artifacts, RDS for state, DMS or
  Redis for OCR jobs, LTS/CES/AOM for logs/metrics, DEW/KMS for secrets.
- **Instruction set:** x86 ECS/CCE is the safe path for EasyOCR/PyTorch and
  MindSpore wheels. Kunpeng/Ascend is attractive politically but needs a
  verified wheel matrix; on ARM, drop EasyOCR (Tesseract-only) and export the
  model to ONNX/TFLite.
- **Data localization:** if deployed in mainland China, PHI falls under
  PIPL/CSL and medical device software under NMPA. Cross-border transfer of
  MIMIC-derived data is a non-starter. Run validation and inference in-region;
  keep training data out of the serving region unless the DUA and local law
  permit it.
- **Cost:** 2 vCPU/4 GB x 2 replicas is likely the minimum once
  EasyOCR/PyTorch is loaded; a Tesseract-only ONNX service can run in
  1 vCPU/1 GB. That is the single biggest cost lever for low-resource
  deployments.

**Low-resource product design**

- **Edge-first:** the 10k-parameter theta model + 9 ms numerical solver can
  run on a phone or Raspberry-class device. Export to ONNX (or TFLite),
  quantize INT8, keep the exact solver in numpy/C. This removes cloud
  dependency and PHI transit.
- **Three service tiers:** (1) structured/manual entry + prior-only triage (no
  sensor, no OCR); (2) Tesseract + PPG-only; (3) full dual-OCR + ECG/PPG for
  clinics. This lets one codebase serve a health post and a hospital.
- **PPG-only fallback:** requiring synchronized ECG + PPG is a hardware
  burden. Add a PPG-morphology-only mode (lower confidence, explicit
  validation status), or a cuff-assisted calibration mode.
- **Offline queue:** mobile stores records/windows locally, syncs when
  connected; conflict resolution by timestamp/record id.
- **Abstention as a feature:** when quality is low or the estimate is outside
  the validated BP range, return "no reliable estimate — take a cuff
  measurement" rather than a number. This is safer and cheaper than chasing
  accuracy everywhere.

---

## 9. What would make the project stand out

1. **Prove the prior effect, not the filter effect.** Run a real ablation:
   population prior vs. EHR-derived prior vs. oracle prior on the same
   patients, with and without sensor. Report delta SBP/DBP, calibration, and
   abstention rate. This is the core scientific claim and nobody in the repo
   has measured it.
2. **Calibrated uncertainty + conformal intervals.** Replace the single global
   10.63 mmHg caveat with per-estimate intervals and a coverage guarantee on
   held-out patients. This is both a research contribution and a
   clinical-safety feature.
3. **Temporal event twin in the API.** Persist events, replay deterministically,
   and show hypertension trajectories with medication/cuff context. This is
   the "digital twin" differentiator that the current API does not deliver.
4. **EHR-native, multilingual intake.** FHIR/LOINC mapping, SI unit conversion,
   Chinese/English Tesseract packs, table-aware parsing. Huawei Cloud's market
   makes multilingual intake a real advantage.
5. **Fairness and acquisition guidance.** Skin-tone/perfusion/motion
   stratification, guided capture (finger placement, rest, 30 s), and quality
   feedback before upload. Most low-cost cuffless prototypes fail here.
6. **A reproducible validation harness.** Open, scripted ISO/ESH-style
   reporting (per-reading mean +/- SD, stratified by BP band, medication
   status, skin tone, arrhythmia). Even a negative result would be valuable
   and credible.
7. **Tiny edge deployment.** ONNX/TFLite model + exact solver in <1 MB,
   offline, with a clear "research use only" gate. This is a credible
   low-resource story.

---

## 10. Prioritized remediation plan

### P0 — correctness, safety, compliance (1-2 weeks)

1. **One pressure source:** replace `theta_to_pressures` in `app/main.py:191`
   with `physiology.numerical_windkessel.simulate`; remove `phi_M` from the
   serving path and artifact health. Add a test asserting `/fuse` pressures
   equal `/predict` report pressures.
2. **Remove stroke scope for real:** delete `cha2ds2_vasc_score` from
   `twin/analysis_layer.py:85` and update
   `tests/twin/test_analysis_layer.py:145`. Add a test that no stroke field
   can appear.
3. **Close the record bypass:** `/fuse`, `/predict`, `/ehr/priors` must accept
   only `record_id` or a validated `EhrRecord` schema; re-run
   `assess_status`/prior blocking on any supplied record. Never trust a
   client-provided `status`.
4. **Repo and PHI hygiene:** add `.gitignore` for
   `cardiotwin_population_data/`, `dataset/`, `*.npz`, `*.ckpt`,
   `__pycache__`, `.env`; move data out of the repo; document the MIMIC DUA
   and do not ship data in images. Verify no PHI in logs.
5. **Request limits and timeouts:** cap ECG/PPG samples, PDF pages, JSON body
   size, OCR duration; align app limits with APIG 12 MB/8 s or move uploads
   to OBS.
6. **Concurrency safety:** serialize MindSpore/EasyOCR calls with a lock or
   run one process per pod; add a concurrent-request test.
7. **Health semantics:** degrade `status` when required artifacts are missing
   or fail a load check (`deployment/health.py:42-45`).
8. **Invalid-theta rejection:** validate bounds/finiteness in
   `numerical_windkessel.simulate`; add tests for negative R/C/SV, zero HR,
   NaN.
9. **Sensor contract:** enforce window duration and `fs`; return explicit
   fallback flags for HR/PTT defaults; fix or rename `PTT_strength` and
   recalibrate `weak_signal_scale`.
10. **Observability and typed responses:** JSON logs with request id/stage/
    latency (redacted), response Pydantic models for every route, `/metrics`
    or at least counters; stop returning internal exception text.
11. **Supply chain:** add `requirements.lock`, Dockerfile, and CI (tests +
    lint + image scan). Note Python 3.9 EOL and plan an upgrade.

### P1 — evidence and product coherence (4-8 weeks)

12. **Target-population validation:** collect or obtain outpatient cuff/ABPM
    data; evaluate per-reading and per-patient, stratified by SBP band
    (normal/elevated/stage 1/stage 2), age, sex, medication, arrhythmia, and
    signal quality. Report ISO/ESH-style mean +/- SD, not only RMSE.
13. **Prior ablation:** population vs. EHR prior vs. oracle prior, sensor
    on/off; calibrate prior weights or replace the placeholder mapping with a
    fitted model; publish the negative result if the prior does not help.
14. **Calibration/coverage:** fit quality-to-error models
    (isotonic/quantile), add conformal prediction intervals, and test coverage
    on held-out patients. Gate on coverage and abstention rate.
15. **Unify fusion:** either route the API through `twin/engine.py`/
    `state_filter` or explicitly retire the event path from the product. One
    production path, one test suite.
16. **Integrate or retire the prior-aware model:** if it cannot beat Bayesian
    fusion on a proper ablation, keep it as an experiment only. If it does,
    gate it, version it, and expose its synthetic-only label in every
    response.
17. **OCR end-to-end fixtures:** real PNG/PDF scans (clean, rotated, noisy, SI
    units, Chinese) through both engines; test upload -> record -> prior over
    HTTP; add a page-cap/OOM test.
18. **Persistence and multi-tenancy:** RDS schema, per-tenant API credentials,
    patient-scoped authz, audit table, idempotency keys.
19. **ONNX export parity:** export the backbone (and prior-aware model) to
    ONNX; assert numerical parity and thread-safe serving; measure
    memory/latency.
20. **Load and failure testing:** p95/p99 for upload/observe/predict; 5xx
    injection; artifact-missing behavior; gateway limits.

### P2 — differentiation and scale (a quarter)

21. Mobile/edge app with offline queue, guided acquisition, and on-device
    ONNX inference.
22. FHIR/LOINC connector and multilingual OCR packs.
23. Fairness evaluation (skin tone, perfusion, arm position) and drift
    monitoring.
24. Clinical/regulatory pathway: intended-use statement, risk analysis, QMS,
    trial design, NMPA/FDA/CE strategy.
25. Cost-optimized Tesseract-only tier for low-resource clinics.

---

## 11. Concrete experiments and acceptance criteria

| Experiment | Design | Pass criterion |
|---|---|---|
| E1 Domain shift | Evaluate shipped model on outpatient cuff/ABPM cohort | Report per-band SBP/DBP; no claim beyond measured range |
| E2 Prior ablation | EHR prior vs. population vs. oracle, same patients | EHR prior improves SBP/DBP or is honestly reported as no gain |
| E3 Quality calibration | Fit/validate `PTT_strength`-to-error mapping; conformal intervals | 90% interval coverage 85-95% on held-out patients |
| E4 Event twin vs. one-shot | Replay same patients through engine vs. static fusion | No accuracy regression; deterministic replay; audit complete |
| E5 ONNX parity | Backbone ONNX vs. MindSpore | Max abs theta diff < 1e-4; p95 latency and RSS improve |
| E6 OCR e2e | 50+ real documents, 2 languages, rotated/noisy | Field recall/precision reported; no silent critical errors |
| E7 Load test | 50 concurrent observe/predict on 2 vCPU/4 GB | p95 < 1 s for warm sensor; no OOM; no race failures |
| E8 Safety | Low-quality/arrhythmia/out-of-range inputs | System abstains or flags; never returns a confident normal |

---

## 12. Pointer appendix

| Area | File:line |
|---|---|
| Mission / scope | `build_plan.md:1-30`, `:703-836` |
| Gate requirements | `build_plan.md:876-1000` |
| Record contract | `ehr/schemas.py:107-132` |
| Regex extraction | `ehr/extraction.py:26-54` |
| Reconciliation | `ehr/ocr/reconciliation.py` |
| Quality/status | `ehr/quality.py:22-68` |
| Prior policy + math | `ehr/prior_builder.py:57-140`; `twin/prior_model.py:77-118,222-338` |
| Fusion | `fusion/bayesian_fusion.py:57-118` |
| Sensor features | `sensor/feature_extraction.py:94-164` |
| Sensor observation/cache | `twin/sensor_observation.py:62-148,169-238` |
| Event schema | `twin/state_schema.py:515-758` |
| Cuff policy | `twin/state_schema.py:575-593` |
| Analysis report | `twin/analysis_layer.py:104-220` |
| Stroke residue | `twin/analysis_layer.py:85`; `tests/twin/test_analysis_layer.py:145` |
| Numerical solver | `physiology/numerical_windkessel.py:98-110` |
| Differentiable solver | `physiology/differentiable_windkessel.py:77-107` |
| Level-1 gate | `twin/eval_level1.py:26,121,144-180`; `tests/twin/test_level1_real_data.py` |
| Prior-aware training | `training/train_prior_aware_model.py:190-196`; `training/datasets.py:50-85` |
| Synthetic sampling | `sensor/synthetic.py:53-59` |
| API fusion/pressure | `app/main.py:147-224` |
| API record bypass | `app/main.py:148,314` |
| API catch-all | `app/main.py:257-260` |
| In-memory store | `app/store.py` |
| Health | `deployment/health.py:42-45` |
| Config/auth | `deployment/config.py:28-50` |
| EasyOCR lock | `ehr/ocr/easyocr_engine.py:17-41` |
| PDF pages | `ehr/ocr/preprocessing.py:24-52` |
| Data files | `cardiotwin_population_data/`, `dataset/` (2.0 GB + 3.9 GB) |
| Docs claims | `docs/validation_status.md`, `docs/deployment_plan.md:5-7` |

---

**Bottom line:** keep the contracts, the numerical solver, the
uncertainty-aware report, and the tiny model. Fix the serving path, prove the
prior, validate on the target population, and make the system abstain safely.
The project can stand out as an EHR-anchored, low-resource hypertension twin —
but only after the P0 fixes and a target-population validation, not before.
