# Validation status

Nothing in this repository is clinically validated. This file records what
each output actually is, so the caveat cannot be lost in a slide deck.

> **Read with `docs/critique_report.md`.** That review audits what the gates
> actually prove versus what they claim. The patient-specific-prior ablation
> and serving/report pressure inconsistency listed there now have synthetic
> cohort evidence and a single exact solver respectively; target-population
> shift, OCR regression, and the absence of paired real data remain open. The
> gate table below records implemented coverage, not clinical validity.

## Status vocabulary

| Term | Applies to |
|---|---|
| `deterministic` | OCR reconciliation, validation ranges, prior math, fusion, Windkessel solver, EHR rule scores |
| `research_only` | R/C/SV estimates, phi_M surrogate, sensor backbone, prior-aware learned model |
| `synthetic_only` | the prior-aware training experiment and its metrics |
| `real_data_validated` | HR/SBP/DBP/MAP/PP error checks on real held-out data (not a clinical claim) |
| `clinically_validated` | unused -- no result in this repo qualifies |

## Gate evidence

| Gate | What was verified | Tests |
|---|---|---|
| 1 Baseline | Level-1 real-data report gate unchanged after relocation | `tests/twin/test_level1_real_data.py` |
| 2 EHR extraction | OCR adapters, dual-engine reconciliation, conflicts, low confidence, invalid/missing values, structured upload | `tests/ehr/test_ehr_pipeline.py` |
| 3 Record contract | schema version, timestamps, identity, provenance, quality, review status, no predictions | `tests/ehr/test_ehr_pipeline.py` |
| 4 Prior construction | means/covariance/bounds, widening, quality, assumed vs measured SV, missing/conflict/stale records | `tests/ehr/test_prior_builder.py` |
| 5 Bayesian fusion | prior influence, uncertainty weighting, bounded posterior, contraction, R/C correlation | `tests/fusion/test_bayesian_fusion.py` |
| 6 Retraining | grouped split has no patient leakage, deterministic normalization, independent checkpoint load, baseline comparison, uncertainty | `tests/training/test_prior_aware_pipeline.py`, `tests/training/test_backbone.py` |
| 7 Physiology | numerical vs differentiable value agreement, gradients, invalid inputs, production solver unchanged | `tests/physiology/test_differentiable_consistency.py`, `test_numerical_windkessel.py` |
| 8 Events | hypertension events active, stroke removed and archived | `tests/twin/test_engine.py`, `test_event_store.py`, `test_state_transition.py` |
| 9 API | validation, auth, stage errors, health, EHR-only, prior-only, sensor-only, fusion, full analysis, missing artifacts | `tests/api/test_api.py` |
| 10 Status | every response carries a validation status block | API + analysis-layer tests |
| 11 Deployment | design documented only; runtime deployment not performed | `docs/deployment_plan.md` |
| 12 Identity/tenancy | registration/login/refresh rotation/reuse revocation, sessions, password reset, RBAC, tenant isolation, consent/grants | `tests/api/test_auth.py`, `tests/api/test_tenants.py` |
| 13 Persistence | Alembic upgrade/downgrade, PostgreSQL-capable store, uploads/devices/edge/assistant tables | `tests/api/test_migrations.py`, `tests/api/test_api.py` |
| 14 Binary sensor | packet encode/decode, CRC/SHA/scaling rejection, direct binary and multipart upload, idempotency, pairing, equal channels | `tests/sensor/test_binary_packet.py`, `tests/api/test_devices.py`, `tests/api/test_api.py` |
| 15 Assistant/what-if | deterministic guards, isolated scenarios, scenario/chart lifecycle, scenario audit | `tests/api/test_assistant.py` |
| 16 Edge sync | device credential auth, batch upload, `edge_syncs` persistence, audit | `tests/api/test_devices.py` |

## Real-data numbers retained (Gate 1)

Report pressures vs real held-out data, patient RMSE:

| Arm | mmHg |
|---|---|
| A (current) | 10.63 |
| B (baseline) | 11.08 |
| C | 10.84 |
| Cx | 10.79 |

`C - A = +0.204` against a `+0.25` tolerance -> PASS. HR correlation on the
same split is 0.957. These numbers validate the pressure/HR bridge only, not
R/C/SV.

## Paired synthetic cohort ablation (architecture evidence only)

`training/synthetic_cohort.py` generates 120 synthetic patients / 359 visits
with repeated-visit AR(1) drift, real ECG+PPG windows, and noisy measured EHR
fields. Priors are built by the production pipeline
(`compile_ehr_record` -> `build_ehr_prior`), not oracle-plus-noise. BP labels
come from the exact Windkessel solver. Split is patient-grouped
(train 255 / val 52 / test 52 visits). Everything here is `synthetic_only`.

`training/train_prior_aware_cohort.py` (200 epochs):

| Arm | mean BP RMSE | SBP RMSE | DBP RMSE | HR RMSE |
|---|---|---|---|---|
| Sensor, shipped MIMIC backbone | 73.12 | 84.28 | 61.97 | 4.40 |
| Sensor, retrained on cohort | 28.38 | 33.70 | 23.06 | 2.88 |
| Prior only | 39.21 | 41.27 | 37.16 | 3.90 |
| Bayesian fusion | 25.30 | 26.31 | 24.30 | 2.13 |
| Prior-aware learned | **17.40** | **19.07** | **15.72** | **2.63** |

Gate G (`training/eval_gate_g.py`, report in `gate_g_report.json`) passes all
predeclared criteria: retraining is required, fusion beats sensor, fusion is
not worse than prior, the learned model beats both, every metric is finite,
and the result is labelled `synthetic_only`. A pass is architecture evidence,
not clinical validity.

Split-conformal intervals are fitted on the validation split and measured on
test (`training/calibration.py`). The prior-aware model's 90% interval
half-width is 37.9 mmHg SBP / coverage 1.00, and 26.9 mmHg DBP / coverage
0.88; the small test set makes these wide and over-covered, so they are not
deployment calibration. No R/C/SV axis is claimed validated.

**This does not replace a paired real EHR + ECG/PPG + ABPM study.** The
shipped MIMIC backbone degrades to 73 mmHg mean BP RMSE on this cohort, so
domain adaptation/retraining is required before any real deployment claim.

## Prior-aware model: earlier oracle-plus-noise result

`training/train_prior_aware_model.py --epochs 80`, deterministic index split
(70/15/15; the synthetic dataset has no patient ids, so a patient-level
split is not possible there). Evaluation is restricted to the
**129 test samples whose true pressures are plausible** (60-220 / 30-140
mmHg), where the frozen surrogate is a meaningful reference.

| Arm | SBP RMSE | DBP RMSE | HR RMSE |
|---|---|---|---|
| Sensor only | 56.53 | 35.05 | 3.35 |
| Prior only | 44.71 | 36.77 | 10.65 |
| Bayesian fusion | **27.91** | **18.41** | 3.25 |
| Prior-aware learned | 29.96 | 19.54 | **2.91** |

Interpretation: combining a prior with the sensor signal is the dominant
effect, and both combination strategies beat either input alone in this
controlled synthetic setting. It says nothing about real EHR data.

**Clinical prior-aware retraining is blocked:** this repository has no paired
EHR + ECG/PPG cohort. The synthetic "EHR prior" is oracle-plus-noise by
construction. Any checkpoint produced here must be served as
`synthetic_only`.

## Current automated evidence

Last full local run: `python -m pytest -q` -> **446 passed, 1 skipped**
(`tests/test_1d.py`, optional PWV module absent). `ruff check app tests/api`
passes, `python -m compileall` passes for application packages, and
`scripts/check_ignore_rules.py` passes.

Not verified in this environment: Docker/Compose builds and smoke tests
(`docker`, `docker compose` unavailable), PostgreSQL/psql integration
(`psql` unavailable), frontend build (`node`/`npm` unavailable), a live Ollama
SLM, and real object-storage credentials. `mypy app` still reports existing
SQLAlchemy `Column` typing debt; it is not claimed as clean.

## Known limitations

- `tests/test_1d.py` is permanently skipped: it requires
  `oned_scripts/pwv.py`, which is not in this repository.
- HR is the loose axis for differentiable gradients (discrete phase
  extrema); value agreement is ~3e-5 mmHg but HR gradients are only
  envelope-accurate.
- PostgreSQL is the production store; the in-memory `PatientStore` is a
  development fallback only. `twin/event_store.py` provides append-only JSONL
  physiological-event persistence and deterministic replay; `app/audit.py`
  adds an optional hash-chained JSONL log. PostgreSQL audit entries cover
  identity/tenant/patient actions plus sensor/fusion/report writes and
  assistant scenarios. Precomputed sensor payloads are compatibility-only and
  contain no raw samples.
- Raw waveform retention is optional, consent/policy-gated, encrypted, and
  object-store dependent; with no object store the server records a skip reason
  instead of silently discarding or leaking packets.
- The assistant is deterministic and guarded; no SLM is required for normal
  behavior, and an unavailable Ollama endpoint must not block endpoints.
- Frontend, Docker/Compose runtime, and real object storage were not executed
  in this environment; their verification remains open.
- The prognosis adapter is integrated into analysis but remains
  `research_only`; short histories are low-confidence and missing or
  incompatible artifacts return `not_ready`.
- The synthetic cohort is generated from the same Windkessel model used for
  its BP labels, so it cannot demonstrate physiological validity; its purpose
  is to test the prior-aware architecture and its ablations.
- OCR confidence thresholds are calibrated on high-resolution fixtures;
  small default PIL fonts fail Tesseract, so document quality checks matter.
