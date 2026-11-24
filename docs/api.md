# CardioTwin API

Base URL: `http://localhost:8000`. Responses are JSON except binary sensor
intake requests. All errors use:

```json
{"error": {"stage": "auth|request|ehr|sensor|fusion|twin|analysis|store|assistant|device|internal",
           "code": "stable_code", "message": "human readable",
           "details": {}, "status": 422}}
```

## Authentication

User routes use bearer access tokens. Service/gateway routes use
`X-API-Key` only when `CARDIOTWIN_API_KEY` is configured; service credentials
do not grant hospital administration or patient RBAC.

```bash
curl -X POST localhost:8000/auth/register \
  -H 'Content-Type: application/json' \
  -d '{"email":"clinician@example.org","password":"StrongPass1","hospital_name":"Example Hospital"}'

curl -X POST localhost:8000/auth/login \
  -H 'Content-Type: application/json' \
  -d '{"email":"clinician@example.org","password":"StrongPass1"}'
```

| Endpoint | Purpose |
|---|---|
| `POST /auth/register` | Create account and optional hospital admin membership |
| `POST /auth/login` | Issue access + rotating refresh token |
| `POST /auth/refresh` | Rotate refresh token; reuse revokes the token family |
| `POST /auth/logout` | Revoke the refresh session |
| `GET/PATCH /users/me` | Account profile |
| `POST /auth/password/reset/request` | Enumeration-resistant reset request |
| `POST /auth/password/reset/confirm` | Consume single-use reset token |
| `GET /auth/sessions` | List active sessions |
| `DELETE /auth/sessions/{session_id}` | Revoke one session |

`CARDIOTWIN_AUTH_REQUIRED=true` is the production setting. Development may run
with auth disabled only when no JWT secret and no API key are configured.

## Hospitals and patients

| Endpoint | Notes |
|---|---|
| `POST /hospitals`, `GET/PATCH /hospitals/{id}` | Tenant administration |
| `GET /hospitals/{id}/summary`, `/settings` | Counts/settings; settings admin-only |
| `GET /hospitals/{id}/members` | Membership list |
| `POST /hospitals/{id}/members/invitations` | Invite/link by email |
| `PATCH/DELETE /hospitals/{id}/members/{user_id}` | Role/status or removal |
| `POST/GET /hospitals/{id}/patients` | Create/list with pagination |
| `GET/PATCH/DELETE /patients/{id}` | Profile, consent/retention, soft delete |
| `POST /patients/{id}/consent` | Consent and retention update |
| `GET /patients/{id}/records|observations|reports|audit` | Bounded, sanitized reads |
| `GET /patients/{id}/access-grants` | Representative access grants |
| `POST/DELETE /patients/{id}/access-grants[/{grant_id}]` | Grant/revoke |
| `GET /patients/{id}/export` | Metadata/derived export; raw OCR/waveforms excluded |

Roles: `hospital_admin`, `clinician`, `researcher`, `receptionist`, `patient`.
Writes require admin/clinician/receptionist or an explicit patient grant.

## EHR intake

`POST /ehr/records` accepts exactly one intake mode:

- JSON `structured_static` (`patient_id`, `context`, optional `record_id`).
- JSON OCR text (`tesseract_text` and/or `easyocr_text` with confidences).
- Multipart `file` for PDF/PNG/JPEG/TIFF/WebP plus `patient_id`.

Status is recomputed from evidence; clients cannot submit `status`.
`POST /ehr/priors` builds a prior from a stored record or a supplied record.

## Binary sensor intake

Sensor samples are **never** accepted as JSON arrays or Base64. The canonical
packet is defined by `sensor/binary_packet_schema.py` (magic `CTB1`, 128-byte
little-endian header, payload, CRC32, 32-byte SHA-256 trailer). The only parser
is `sensor/binary_packet.decode_packet`.

```bash
curl -X POST localhost:8000/sensor/observe \
  -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/octet-stream' \
  --data-binary @packet.bin
```

Multipart is also supported:

```bash
curl -X POST localhost:8000/sensor/uploads \
  -H "Authorization: Bearer $TOKEN" \
  -F file=@packet.bin -F idempotency_key=band-001-000123
```

The packet header carries packet/patient/device IDs, sample rate, capture time,
channel layout, scaling, CRC, and SHA-256. The server validates authorization,
device pairing, channel presence, equal channel lengths, duration, date,
duplicate packet hash, and idempotency before observation.

| Endpoint | Purpose |
|---|---|
| `POST /sensor/observe` | Parse, authorize, process, return theta/quality |
| `POST /sensor/uploads` | Same processing, returns upload status (202) |
| `POST /sensor/uploads/sync` | Offline multipart batch |
| `GET /sensor/uploads/{id}` | Upload metadata/status |
| `GET /sensor/uploads/{id}/result` | Observation result or error |
| `GET /patients/{id}/sensor-uploads` | Patient upload list |

Idempotency: a repeated `idempotency_key` or identical packet hash for the same
patient returns the prior upload with `duplicate: true`.

### Raw packet retention

Raw `.bin` files are not stored in SQL. If the packet requests raw retention,
the patient has `consent_status=granted`, the policy is `raw_30d`, `raw_90d`, or
`raw_1y`, and object storage is configured, the packet is encrypted with
AES-256-GCM (when `CARDIOTWIN_RAW_PACKET_ENCRYPTION_KEY` is set), uploaded to a
private bucket, and only its object key/hash/expiry are stored. Otherwise the
response reports a safe skip reason such as `object_store_not_configured` or
`consent_not_granted`.

## Fusion and prediction

`POST /patients/{id}/fuse` and `/predict` accept `sensor_upload_id` or
`observation_id` for the normal path. A precomputed `sensor` payload is
compatibility-only and carries theta/covariance/quality but no raw samples.
With no reference, the latest observation is used. With a prior, Bayesian
fusion and CardioSynx behavior are unchanged; final pressures always come from
`physiology/numerical_windkessel.pressure_dict`.

```json
{"record_id": "rec-1", "sensor_upload_id": "9d4f..."}
```

`GET /patients/{id}/analysis` returns the persisted report, twin state, event
count, and prognosis status.

## Assistant and what-if

| Endpoint | Purpose |
|---|---|
| `POST /assistant/messages` | Deterministic safety guard + intent + action |
| `POST /assistant/actions/validate` | Validate a proposed action without executing |
| `POST /patients/{id}/what-if` | Deep-copied deterministic scenario |
| `GET/DELETE /patients/{id}/what-if/{scenario_id}` | Scenario lifecycle |
| `GET /patients/{id}/charts/{chart_id}` | Windkessel waveform; chart_id is `baseline` or a scenario ID |

Whats-if supports hypothetical `sbp`, `dbp`, `heart_rate`, and
`stroke_volume_ml` changes, including combined changes. Medication, treatment,
diagnosis, diet, exercise, and unsupported phenotype changes are rejected.
A scenario never mutates or persists an EHR, sensor, fusion, or twin event.
Explanations preserve validation flags and are labeled hypothetical.

## Devices and edge

| Endpoint | Purpose |
|---|---|
| `POST/GET /hospitals/{id}/devices` | Register/list devices; credential shown once |
| `GET/PATCH /devices/{id}` | Device metadata/pairing |
| `POST /devices/{id}/pair` | Pair to a same-tenant patient |
| `POST /devices/{id}/rotate-credential` | Rotate device credential |
| `POST /devices/{id}/revoke` | Revoke device |
| `GET /edge/status` | Device-authenticated status |
| `POST /edge/sync` | Offline packet batch with `X-Device-Id`/`X-Device-Credential` |

Binary uploads from user sessions require an active device paired to the
patient. Edge sync authenticates the device credential and verifies the packet
device/patient binding.

## Health

`GET /health/live`, `GET /health/ready`, and `GET /health` are public and report
component/artifact status. `validation_status` remains deterministic/research-
only where applicable.

## Migrations

Alembic revisions: `0001` existing schema, `0002` identity/tenancy,
`0003` devices/uploads/edge sync, `0004` assistant scenarios. Run
`alembic upgrade head` before serving against PostgreSQL.
