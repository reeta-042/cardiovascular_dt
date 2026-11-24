# Data contracts

All contracts are versioned. Theta is always ordered `[R, C, HR, SV]`
with units `mmHg*s/mL`, `mL/mmHg`, `bpm`, `mL`.

## Version registry

| Contract | Version | Module |
|---|---|---|
| EHR record | `ehr-record-v1` | `ehr/schemas.py` |
| EHR prior | `ehr-prior-v1` | `ehr/schemas.py` |
| Fusion result | `bayesian-fusion-v1` | `fusion/schemas.py` |
| Twin state schema | `1` | `twin/state_schema.py` |
| Sensor model | `backbone_features_best.ckpt` | `twin/state_schema.py` |
| Prior-aware research model | `synthetic_only` | `training/train_prior_aware_model.py` |
| API | `cardiotwin-api-v1` | `app/main.py` |

## Review statuses (EHR record)

| Status | Meaning |
|---|---|
| `validated` | dual-engine agreement or structured upload, no critical conflict |
| `needs_review` | single-engine OCR, unresolved critical conflict, or low quality |
| `rejected` | no usable blood pressure or unusable document |

## Validation status vocabulary (all outputs)

| Value | Meaning |
|---|---|
| `deterministic` | pure arithmetic on measured values, reproducible |
| `research_only` | prototype/model output, not clinically validated |
| `synthetic_only` | trained/evaluated on synthetic data only |
| `real_data_validated` | reserved for HR/SBP/DBP/MAP/PP error checks |
| `clinically_validated` | not used anywhere in this repository |

## `EhrRecord` (`ehr-record-v1`)

```json
{
  "patient_id": "p1",
  "record_id": "uuid",
  "measurement_timestamp": 1700000000.0,
  "source": "ehr_endpoint",
  "static": {"sbp": 148.0, "dbp": 94.0, "heart_rate": 78.0},
  "ehr_derived": {"bp_category": "stage_2", "map": 112.0},
  "quality": {
    "record_quality": 0.95,
    "field_conflicts": [],
    "invalid_fields": [],
    "ocr_mode": "dual_engine"
  },
  "status": "validated",
  "schema_version": "ehr-record-v1",
  "provenance": {"engines": {"tesseract": {...}, "easyocr": {...}}}
}
```

Rules:
- Conflicts preserve both values in provenance and are excluded from
  `static`; they are never averaged.
- A record must not contain final predictions (`theta`, pressures, risk
  outputs).
- `record_id` is stable and used by `/ehr/priors` and `/patients/*/fuse`.

## `EhrPrior` (`ehr-prior-v1`)

```json
{
  "theta_names": ["R", "C", "HR", "SV"],
  "record_id": "uuid",
  "mean": [1.2, 1.0, 75.0, 80.0],
  "covariance": [[...], [...], [...], [...]],
  "quality": 0.82,
  "source": "ehr",
  "version": "ehr-prior-v1",
  "timestamp": 1700000000.0,
  "inputs_used": ["sbp", "dbp", "heart_rate"],
  "assumptions": ["stroke volume unmeasured: SV prior stays wide ..."],
  "validation_status": "research_only"
}
```

Blocking rules (`PriorBuildError` -> HTTP 422, stage `ehr`):
- record `rejected`;
- unresolved critical conflict (SBP/DBP/HR/sex/age);
- quality below floor (`0.05`).

Non-critical conflicts reduce quality and are recorded as assumptions.
Measured stroke volume (if present) replaces the wide SV prior and narrows
its variance; otherwise the wide SV prior is required.

## Sensor observation

Raw ECG/PPG are carried only by the canonical binary packet
(`sensor/binary_packet_schema.py`), never by JSON or Base64. The JSON response
after upload is metadata + derived result:

```json
{
  "observation_id": "uuid",
  "upload_id": "uuid",
  "packet_id": "uuid",
  "device_id": "uuid",
  "capture_start_us": 1700000000000000,
  "sample_rate_hz": 125,
  "packet_sha256": "hex",
  "packet_format_version": 1,
  "processing_status": "processed",
  "channels": ["ecg", "ppg"],
  "duration_seconds": 10.0,
  "theta_names": ["R", "C", "HR", "SV"],
  "theta_mean": [1.3, 1.05, 78.0, 84.0],
  "theta_cov": [[...], [...], [...], [...]],
  "quality": 0.71,
  "features": {"HR_bpm": 78.0, "PTT_ms": 180.0, "...": 0.0},
  "fs": 125.0,
  "source": "sensor"
}
```

`quality` is PTT strength in `[0, 1]`; it becomes the sensor weight in
fusion. The packet parser rejects short windows, bad CRC/SHA-256, non-finite
samples, unsupported flags, and invalid scaling. The route rejects missing
channels, unequal ECG/PPG lengths, unpaired devices, and patient mismatches
with stage `sensor` (or `device` for credential failures).

## `FusionResult` (`bayesian-fusion-v1`)

```json
{
  "theta_names": ["R", "C", "HR", "SV"],
  "mean": [1.25, 1.01, 78.5, 81.0],
  "covariance": [[...], [...], [...], [...]],
  "quality": 0.76,
  "version": "bayesian-fusion-v1",
  "provenance": {"prior_version": "ehr-prior-v1", "sensor_source": "sensor"},
  "notes": []
}
```

The posterior is constrained to the physiological box and is PSD. A
zero-quality input is dropped (never divided by zero) and named in `notes`.

## Twin state and analysis report

`State` carries `theta_mean`, `theta_cov`, `last_updated`,
`active_dynamic_state`, `med_effect`, optional `session_id`, and the latest
`Prior`. `analysis_layer.build_report(state, rule_derived, static)` returns
field blocks containing `value`, `unit`, `validated`, `detail` (intervals,
std, source), plus a plain-language `summary`. `validated` is `true` only for
HR and for measured-error-checked pressures; R/C/SV are always `false`.

## Error envelope

```json
{
  "error": {
    "stage": "ehr | sensor | fusion | analysis | auth | store | request | assistant | device | internal",
    "code": "prior_blocked",
    "message": "record has unresolved critical OCR conflicts",
    "details": {}
  }
}
```

HTTP status: 401 auth, 404 not found, 413 too large, 422 validation/stage
input, 503 store capacity, 500 unexpected.
