# Endpoint implementation guide

This is the implemented endpoint inventory, authorization model, and ownership
map. The deterministic backend owns every clinical calculation; clients and the
assistant only submit inputs or request hypotheticals.

## Authentication and security matrix

| Principal | How authenticated | Can do |
|---|---|---|
| Anonymous | none | `/health*`, OpenAPI/docs |
| User | bearer access JWT | Own profile, sessions, permitted hospitals/patients |
| `hospital_admin` | user JWT + active membership | Hospital settings, members, devices, patients, clinical reads/writes |
| `clinician` | user JWT + active membership | Create/update patients, EHR/sensor/predict, devices, clinical reads |
| `receptionist` | user JWT + active membership | Patient registration/admin, limited reads |
| `researcher` | user JWT + active membership | De-identified/aggregate reads where permitted; no patient writes |
| `patient` | user JWT + linked patient | Own profile/records granted by tenant policy |
| Service | `X-API-Key` when configured | Service/gateway clinical routes; no tenant administration |
| Device | `X-Device-Id` + `X-Device-Credential` | `/edge/*` only, bound to one paired patient |

Patient access checks require active, non-deleted patient status and consent
where applicable. Consent can restrict reads/writes; an explicit access grant
can extend a user's scope. Device credentials are shown once, stored as
SHA-256 hashes, and can be rotated or revoked. `CARDIOTWIN_AUTH_REQUIRED=true`
is the production setting; development open mode exists only when no API key,
no JWT secret, and auth is not required.

## Public

| Method | Path | Owner |
|---|---|---|
| GET | `/health/live` | `deployment/health.py` |
| GET | `/health/ready` | `deployment/health.py` |
| GET | `/health` | `deployment/health.py` |
| GET | `/openapi.json`, `/docs`, `/redoc` | FastAPI |

## Identity and sessions

| Method | Path | Notes |
|---|---|---|
| POST | `/auth/register` | Argon2id; staff may create a hospital; patients may not |
| POST | `/auth/login` | Generic failure messages; rate limited |
| POST | `/auth/refresh` | Rotates refresh token; reuse revokes the family |
| POST | `/auth/logout` | Revokes the refresh session |
| POST | `/auth/password/reset/request` | Enumeration-resistant; token exposure opt-in only |
| POST | `/auth/password/reset/confirm` | Single-use token, bumps `session_version` |
| GET | `/auth/sessions` | Active sessions for the current user |
| DELETE | `/auth/sessions/{session_id}` | Revoke one owned session |
| GET/PATCH | `/users/me` | Profile; email/password changes invalidate sessions |

Owner: `app/routers/auth.py`, `app/routers/users.py`,
`app/services/identity.py`.

## Hospitals, members, patients, audit

| Method | Path | Required role |
|---|---|---|
| GET | `/hospitals` | Any user (membership-filtered) |
| POST | `/hospitals` | Authenticated staff |
| GET/PATCH | `/hospitals/{id}` | Member; admin for writes |
| GET | `/hospitals/{id}/summary` | Member |
| GET/PATCH | `/hospitals/{id}/settings` | Member read; admin write |
| GET | `/hospitals/{id}/members` | Member |
| POST | `/hospitals/{id}/members/invitations` | Admin |
| PATCH/DELETE | `/hospitals/{id}/members/{user_id}` | Admin |
| GET/POST | `/hospitals/{id}/patients` | Member; create for admin/clinician/receptionist |
| GET/PATCH/DELETE | `/patients/{id}` | Patient grant/role; delete is soft |
| POST | `/patients/{id}/consent` | Patient grant/role |
| GET | `/patients/{id}/records|observations|reports|audit` | Patient grant/role |
| GET | `/patients/{id}/sensor-uploads` | Patient grant/role |
| GET/POST/DELETE | `/patients/{id}/access-grants[/{grant_id}]` | Admin/clinician |
| GET | `/patients/{id}/export` | Authorized metadata/derived export |

Owner: `app/routers/hospitals.py`, `app/routers/patients.py`,
`app/services/tenants.py`. Audit writes cover hospital/member/patient/
consent/grant changes, sensor/fusion/report store writes, assistant scenarios,
and edge syncs.

## EHR

| Method | Path | Notes |
|---|---|---|
| POST | `/ehr/records` | Exactly one of structured, OCR text, or multipart file |
| POST | `/ehr/priors` | Prior from stored or supplied record |

Owner: `app/main.py` + `ehr/pipeline.py`, `ehr/prior_builder.py`. Accepted
documents: PDF, PNG, JPEG, TIFF, WebP within the upload limit. Status is
derived from evidence and cannot be supplied by the client.

## Binary sensor, fusion, analysis

| Method | Path | Notes |
|---|---|---|
| POST | `/sensor/observe` | Raw `application/octet-stream` binary packet |
| POST | `/sensor/uploads` | Multipart packet, 202 status/result |
| POST | `/sensor/uploads/sync` | Offline multipart batch |
| GET | `/sensor/uploads/{id}` | Metadata/status |
| GET | `/sensor/uploads/{id}/result` | Observation or error |
| POST | `/patients/{id}/fuse` | `sensor_upload_id`/`observation_id` or compatibility sensor payload |
| POST | `/patients/{id}/predict` | Fusion + pressures + twin state + report |
| GET | `/patients/{id}/analysis` | Persisted analysis/twin/prognosis |
| POST | `/patients/{id}/agent/request` | Legacy alias for deterministic `/assistant/messages` |

Owner: `app/routers/sensor.py`, `app/services/observations.py`,
`app/main.py`, `fusion/`, `twin/`, `physiology/`. JSON never carries ECG/PPG
arrays. Equal-length ECG and PPG are required for a fusion-ready observation.

## Devices and edge

| Method | Path | Notes |
|---|---|---|
| GET/POST | `/hospitals/{id}/devices` | Register device; credential shown once |
| GET/PATCH | `/devices/{id}` | Metadata/pairing |
| POST | `/devices/{id}/pair` | Same-tenant patient only |
| POST | `/devices/{id}/rotate-credential` | New credential |
| POST | `/devices/{id}/revoke` | Immediate credential denial |
| GET | `/edge/status` | Device-authenticated |
| POST | `/edge/sync` | Device-authenticated packet batch; persists `edge_syncs` |

Owner: `app/routers/devices.py`, `app/routers/edge.py`,
`app/services/devices.py`.

## Assistant and charts

| Method | Path | Notes |
|---|---|---|
| POST | `/assistant/messages` | Guard, intent, action; deterministic fallback |
| POST | `/assistant/actions/validate` | Validate without executing |
| POST/GET/DELETE | `/patients/{id}/what-if[/{scenario_id}]` | Isolated hypothetical scenarios |
| GET | `/patients/{id}/charts/{chart_id}` | `baseline` or a scenario ID |

Owner: `app/routers/assistant.py`, `app/services/assistant.py`. No medication,
dose, diet, exercise, surgery, treatment, or diagnosis action is executed.
Scenarios expire, are auditable, and never mutate the real twin.

## Error and status contracts

Errors use `{"error": {stage, code, message, details}}` with stages `auth`,
`request`, `ehr`, `sensor`, `fusion`, `twin`, `analysis`, `store`, `assistant`,
`device`, `edge`, or `internal`. HTTP status: 401 auth/device credential, 403
authorization, 404 missing, 409 conflict/duplicate, 413 too large, 422
validation, 503 capacity or unavailable storage. Clinical responses include
validation flags and remain research-only; no route claims clinical validation.

## Persistence and storage ownership

| Data | Storage |
|---|---|
| Users, sessions, hospitals, memberships | PostgreSQL |
| Patients, consent, grants, audit | PostgreSQL |
| EHR records/priors, observations, fusion, reports, twin events | PostgreSQL |
| Sensor upload metadata/status/result | PostgreSQL |
| Devices and edge sync summaries | PostgreSQL |
| Assistant scenarios/charts metadata | PostgreSQL |
| Raw `.bin` packets | Private S3-compatible object storage, encrypted, retention-controlled |
| Model artifacts | Mounted `/models`, manifest-verified |
| Optional hash-chained JSONL audit | `CARDIOTWIN_AUDIT_DIR` (not a substitute for DB audit) |

No flow is UI-only or demo-only: every route above calls the same deterministic
service used by tests, and `/health` reports missing artifacts/configuration.
