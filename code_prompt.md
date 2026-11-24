# CODE PROMPT

## Mission

Complete the CardioTwin/CardioSynx repository as a production-quality,
fully connected prototype and deployment-ready application. Include every
backend endpoint, account and profile flow, authentication and authorization,
structured-form and document OCR intake, ECG/PPG ingestion, sensor/EHR fusion,
event-twin state, what-if simulation, charts, SLM explanation, persistence,
audit, devices, edge synchronization, frontend integration, containers, tests,
documentation, security, and deployment gates below.

Do not stop because code compiles or the basic demo passes. Declare the system
complete only after every item has code, tests, documentation, and executable
verification evidence. Ask no implementation question unless genuinely blocked
by missing credentials or external clinical policy. Make the safest
repository-standard choice and document it.

## Repository Baseline Rules

1. Inspect `git status --short` before changing anything.
2. Preserve unrelated user edits. Never reset, clean, checkout, or revert
   unrelated work.
3. Read package owners, tests, data contracts, architecture, API, and
   deployment docs before editing.
4. Keep source ownership boundaries:
   - `ehr/`: evidence compilation, OCR, reconciliation, quality, records, priors.
   - `sensor/`: feature extraction and observations.
   - `fusion/`: prior/observation fusion.
   - `physiology/numerical_windkessel.py`: production pressure solver.
   - `twin/`: event schema, state, filter, analysis.
   - `app/`: HTTP orchestration, auth, authorization, persistence.
   - `agents/`: SLM intent and presentation only.
   - `training/`: training and evaluation only.
5. Never duplicate clinical formulas or create a second SQLite/patient store.
6. Never let an SLM calculate, validate clinical values, persist real events,
   mutate twin state, or bypass server guards.
7. Never present R, C, SV, synthetic priors, or what-if scenarios as clinically
   validated. Preserve validated flags and caveats.
8. Never commit secrets or credentials. Never log private keys, passwords,
   database URLs, raw OCR text, waveforms, or unnecessary PHI.
9. Preserve stage errors:
   `{"error":{"stage","code","message","details"}}`.
10. Keep replay and pressure results deterministic.

## Binary Sensor Packet Contract

The product must stop transporting ECG/PPG sample arrays as JSON number arrays.
Use binary `.bin` packets as the normal device/mobile transport.

The implementation must add and use one versioned binary packet format for every
device, gateway, frontend prototype, test fixture, sensor upload, and edge-sync
payload. JSON remains allowed only for metadata, responses, and status fields.
Do not use JSON-encoded numeric sample arrays or Base64 in the normal protocol.

At minimum, the binary format must define:

- fixed or negotiated packet header
- magic/version bytes
- packet/upload UUID or binary-safe ID
- patient or pairing reference
- device ID
- capture start timestamp
- sample rate
- channel layout
- endian format
- ECG encoding, PPG encoding, and units
- ECG sample count and PPG sample count
- inter-channel synchronization and timestamp convention
- payload length and checksum
- reserved/unsupported feature flags
- a trailer or deterministic footer where needed

Use a documented little-endian signed 16-bit or float32 sample encoding unless
hardware or an approved data schema requires otherwise. Do not guess silently:
the exact channel units, scaling, calibration, offset, and ADC resolution must
exist in code and documentation. Expose them in the metadata or header.

Add a canonical parser and encoder in `sensor/`, for example:

- `sensor/binary_packet.py`
- `sensor/binary_packet_schema.py`

Only these modules may parse `.bin` packets. No route or agent may inspect or
parse raw bytes ad hoc.

The parser must:

- validate magic/version
- validate header length and payload length
- validate checksum or integrity fields
- reject truncated/extra/malformed data
- reject unsupported versions
- reject non-finite, out-of-range, or unscaled values
- validate channel counts and synchronization
- validate sample rate and minimum window
- convert encoded samples to the NumPy float64 arrays expected by
  `sensor/feature_extraction` and `twin/sensor_observation`
- return a typed `BinarySensorPacket` or equivalent dataclass
- emit explicit rejection reason codes

## Current Code Areas That Must Change

The coding agent must change the following active implementation areas:

- `app/api_models.py`
  - replace `SensorObservationRequest.ecg: List[float]` and
    `SensorObservationRequest.ppg: List[float]` with metadata plus a binary
    upload resource, or use FastAPI `UploadFile` endpoints.
  - remove raw ECG/PPG arrays from `FusionRequest` and `PredictRequest` once
    the binary upload flow is complete, except for a documented temporary
    compatibility mode.
  - add binary upload, packet metadata, processing status, and result models.
- `app/main.py`
  - replace JSON sample-array extraction with multipart or
    `application/octet-stream` handling.
  - use `sensor/binary_packet.py` only.
  - preserve `_observe_patient` only after a binary packet has been decoded.
  - change `/sensor/observe`, `/sensor/uploads`, `/sensor/uploads/sync`,
    `/patients/{patient_id}/fuse`, and `/patients/{patient_id}/predict` so the
    normal sensor path operates by binary upload ID or stored processed
    observation, not embedded arrays.
- `sensor/`
  - add the versioned binary packet encoder/parser.
  - keep `feature_extraction.py` focused on already-decoded NumPy arrays.
  - add binary packet and feature extraction tests.
- `twin/sensor_observation.py`
  - accept only typed, validated NumPy samples after binary parsing.
  - do not add protocol parsing or HTTP concerns here.
- `twin/event_store.py` and `twin/engine.py`
  - retain packet/upload IDs, binary hash, device, capture metadata, and
    processing status in the audit-safe event provenance.
  - never store raw `.bin` bytes in the clinical event log unless retention
    policy explicitly allows it.
- `app/store.py`, `app/store_db.py`, and `app/persistence_models.py`
  - add binary upload metadata/status fields and indexes.
  - do not put raw sample arrays or binary bytes into JSON database columns.
  - store raw packet bytes only in encrypted object storage, when enabled.
- `docs/api.md`, `docs/data_contracts.md`, `docs/architecture.md`,
  `docs/endpoint_implementation_guide.md`, and `README.md`
  - replace sensor JSON-array examples with binary packet examples.
  - document the exact binary header, endianness, scaling, units, checksum,
    upload ID, and deprecation behavior.
- `tests/api/`, `tests/sensor/`, `tests/twin/`, and new binary parser tests
  - generate synthetic `.bin` fixtures at test time or use an explicitly
    synthetic tracked fixture directory.
- `.gitignore` and `.dockerignore`
  - ignore real packets, raw ECG/PPG recordings, and generated packet files.
- `docker-compose.yml` and deployment manifests
  - add limits and object-storage configuration if raw packet retention is
    enabled; otherwise keep raw storage disabled.

Raw `.bin` storage is optional and must be separately governed by retention,
consent, encryption, and authorization. Derived features and observations may
be stored when raw binary retention is disabled.

## Database Choice

Use PostgreSQL, not MongoDB, for the primary application database. SQLAlchemy,
Alembic, PostgreSQL Compose support, relational event logs, audit entries,
clinical records, and JSON columns already match this repository. MongoDB is
not needed and would replace a coherent relational/audit architecture without
providing a required capability.

No MongoDB key or account is needed. PostgreSQL requires a connection URL and
credentials or an IAM/workload identity mechanism. For local development,
Docker Compose may use development credentials. For cloud deployment, inject
`DATABASE_URL` through a secret manager/secret volume and use TLS. Never log
or commit the connection URL.

## Part 1: Repository and .gitignore

1. Correct broad ignore rules that hide active source or future tests/docs.
2. Ignore `.env`, `.env.*`, private keys, certificates, kubeconfigs, virtual
   environments, caches, build output, coverage, local databases, dumps,
   runtime logs, audit data, raw uploads, OCR output, waveform files, and
   patient-derived fixtures unless synthetic/anonymized.
 - Ignore real `.bin` packets and raw ECG/PPG recordings by default. Synthetic,
   anonymized test `.bin` fixtures may be tracked only in an explicitly named
   test fixture directory with no patient/device secrets or real identifiers.
3. Ignore `/models/`, `/artifacts/`, staged artifacts, downloaded EasyOCR
   weights, model binaries, large datasets, object-store state, and Docker
   local volumes.
4. Explicitly allow source: application, agents, migrations, tests, active
   documentation, frontend, scripts, lock files, compose files, Dockerfiles,
   and `.env.example`.
5. Remove broad ignores that hide active `tests/`, `training/`, or `docs/`
   source. Add explicit exceptions for required source directories.
6. Update `.dockerignore`.
7. Add an ignore-verification script or CI step using `git check-ignore`.
8. Scan history/current files for secrets, PHI, private keys, database dumps,
   raw datasets, and credentials. Remove accidental tracked secrets. Existing
   tracked model artifacts may remain only if intentional and safe.

## Part 2: Migrations and Identity Data

Add or extend PostgreSQL/Alembic migrations for:

- User/account: opaque ID, normalized email, password hash metadata, account
  status, verification status, timestamps, optional MFA state.
- Refresh/session: opaque ID, user ID, rotated token family/session version,
  expiry, revocation, device metadata, timestamps.
- Hospital/tenant: opaque ID, name, status, settings, timestamps.
- Membership: hospital, user, role, status, timestamps.
- Patient: opaque ID, hospital ownership, stable external ID if approved,
  permitted demographics, consent/retention status, timestamps.
- Patient access grant: patient, user/representative, scope, status, expiry.
- Device: opaque ID, hospital/owner, patient pairing, credential hash,
  firmware/model, status, last-seen time.
- Sensor upload: upload ID, patient, device, status, sequence, timestamps,
  validation result, retained raw-data policy.
- Edge sync: sync ID, patient, device, snapshot version, status, timestamps.
- Assistant scenario: scenario ID, patient, actor, requested action, validated
  action, result metadata, chart references, timestamps.
- Foreign keys, indexes, constraints, soft deletion/tombstone fields, and
  migration upgrade/downgrade tests.

Keep existing patient, record, prior, observation, fusion, report, twin-event,
and audit tables. Add tenant ownership and server-enforced patient scoping.
Separate account identity, staff profile, and patient profile; do not use
staff or patient records as substitutes for account identity.

## Part 3: Authentication and Authorization

Implement established password hashing and token libraries. Do not write custom
password or JWT cryptography.

Required endpoints:

- `POST /auth/register`
- `POST /auth/login`
- `POST /auth/refresh`
- `POST /auth/logout`
- `GET /users/me`
- `PATCH /users/me`
- `POST /auth/password/reset/request`
- `POST /auth/password/reset/confirm`
- `GET /auth/sessions`
- `DELETE /auth/sessions/{session_id}`

Implement access/refresh lifetimes, refresh rotation and reuse detection,
revocation, rate limiting, enumeration resistance, secure cookie or bearer
policy, CORS, CSRF policy, issuer/audience validation, clock-skew handling,
and key rotation.

Keep `X-API-Key` only for explicitly identified service/gateway calls. It must
not replace user identity or RBAC.

Create one principal dependency exposing user ID, account type, memberships,
roles, and active hospital context. Enforce:

- public vs authenticated routes
- membership and role
- hospital tenant
- patient access
- service credential scope
- cross-tenant denial
- direct-object-reference denial

Define roles once: `hospital_admin`, `clinician`, `researcher`, `receptionist`,
`patient`, and `service` only if needed.

## Part 4: Hospital, Patient, and Consent APIs

Implement Pydantic request/response models and endpoints:

- `POST /hospitals`
- `GET /hospitals/{hospital_id}`
- `PATCH /hospitals/{hospital_id}`
- `GET /hospitals/{hospital_id}/summary`
- `PATCH /hospitals/{hospital_id}/settings`
- `GET /hospitals/{hospital_id}/members`
- `POST /hospitals/{hospital_id}/members/invitations`
- `PATCH /hospitals/{hospital_id}/members/{user_id}`
- `DELETE /hospitals/{hospital_id}/members/{user_id}`
- `POST /hospitals/{hospital_id}/patients`
- `GET /hospitals/{hospital_id}/patients`
- `GET /patients/{patient_id}`
- `PATCH /patients/{patient_id}`
- `GET /patients/{patient_id}/records`
- `GET /patients/{patient_id}/observations`
- `GET /patients/{patient_id}/reports`
- `GET /patients/{patient_id}/audit`

Add consent, representative access, consent revocation, retention, export,
and deletion workflow as required by policy.

Require stable opaque IDs, pagination, filtering, bounded page sizes, stable
ordering, explicit response models, and no direct database model responses.
Ordinary list responses must not expose raw OCR text or waveform arrays.

## Part 5: Clinical API Completion

Preserve and complete:

- `GET /health/live`
- `GET /health/ready`
- `GET /health`
- `POST /ehr/records`
- `POST /ehr/priors`
- `POST /sensor/observe`
- `POST /patients/{patient_id}/fuse`
- `POST /patients/{patient_id}/predict`
- `GET /patients/{patient_id}/analysis`

Add authorized individual retrieval/list/replay/export endpoints if needed,
including history and audit.

Structured form mode:

- Accept `patient_id`, `structured_static`, and `context`.
- Require exactly one intake mode: document, OCR text(s), or structured static.
- Validate field ranges and units.
- Recompute status from evidence, never trust a client status.
- Preserve missing/conflicting/held-back values and provenance.

OCR text mode:

- Accept Tesseract and/or EasyOCR text plus confidence.
- Reconcile dual-engine agreement.
- Single-engine output is `needs_review`.
- Critical conflicts block priors.
- No usable BP is `rejected`.

Document mode:

- Support PDF and image uploads.
- Enforce size and MIME type.
- Use preprocessing, usability checks, Tesseract, and EasyOCR.
- Reject blank/undersized/unreadable documents with stage errors.
- Store raw document/OCR text only according to retention policy.

Sensor mode:

- Replace JSON ECG/PPG arrays with binary `.bin` file or multipart upload.
  JSON may contain only metadata and references.
- Implement `application/octet-stream` and multipart binary upload handling.
- Support idempotent upload IDs and a stable HTTP contract for direct binary
  packets and offline sensor batches.
- Do not accept Base64 sensor sample arrays in the normal API contract.
- Remove `ecg` and `ppg` numeric arrays from the primary Pydantic sensor
  request models after the binary contract is implemented. Keep a temporary
  compatibility-only JSON input only behind an explicit environment or deprecation
  policy, and mark it deprecated in OpenAPI.
- Replace raw `ecg`/`ppg` arrays in `/fuse` and `/predict` with
  `sensor_upload_id` or `observation_id` for the normal path. A precomputed
  `SensorPayload` may remain compatibility-only and must carry provenance,
  quality, and no raw samples.
- Validate channel presence, equal finite sample lengths, sample rate,
  duration, timestamp, device ownership, patient authorization, and uniqueness.
- Never fabricate data for missing/empty/invalid packets.
- Reuse the canonical `sensor/binary_packet.py` parser, not route-local parsing.
- Use `twin/sensor_observation.observe` and propagate quality/caveats.

Update [app/api_models.py](/Users/USER/Documents/cardiotwin/app/api_models.py)
and [app/main.py](/Users/USER/Documents/cardiotwin/app/main.py) so
`SensorObservationRequest` is metadata-only or replaced with an upload request
that carries a binary file separately. `POST /sensor/observe` must accept an
authenticated binary packet for a paired patient/device or reject the request.
Every response must remain JSON and include upload/packet IDs, processing
status, sample metadata, and the normal theta/quality result only after parsing
and authorization succeed.

Fusion/predict mode:

- Resolve priors and observations according to the existing contract.
- Sensor-only fallback must be explicit.
- Use CardioSynx/Bayesian behavior exactly as documented.
- Use the numerical production Windkessel for final pressures.
- Attach report validation flags and uncertainty.

## Part 6: Complete Agent/SLM API

Replace the preliminary `/agent/request` route with the full server-owned flow.

Required endpoints:

- `POST /assistant/messages`
- `POST /assistant/actions/validate`
- `POST /patients/{patient_id}/what-if`
- `GET /patients/{patient_id}/charts/{chart_id}`
- `GET /patients/{patient_id}/what-if/{scenario_id}`
- `DELETE /patients/{patient_id}/what-if/{scenario_id}`

Create Pydantic:

- `AgentRequest`
- `AgentResponse`
- `AgentAction`
- `WhatIfRequest`
- `WhatIfResponse`
- `ChartResponse`
- scenario/status models

Flow:

```text
authenticated user text
  -> authorization
  -> deterministic safety guard
  -> Agent 2 JSON intent extraction
  -> strict server parsing/allowlists/ranges
  -> approved deterministic backend action
  -> deep-copied what-if state
  -> existing EHR/twin/physiology code
  -> fact sheet
  -> chart metadata
  -> Agent 1 explanation
  -> server numeric claim verification
  -> API response
```

What-if rules:

- Deep-copy state and never mutate real records.
- Never persist scenarios as EHR, sensor, fusion, or twin events.
- Validate duplicate parameters, range, pulse pressure, trend, horizon,
  booleans, and combined scenarios.
- Support reset, show current, list options, clarify, unsupported, and what-if.
- Block medication, dose, diet, exercise, surgery, treatment, and diagnosis
  unless separately approved.
- Provide deterministic fallback when Ollama is unavailable.
- Add timeouts and health reporting.
- Default to local Ollama. Never send ordinary production PHI to a remote SLM
  unless explicit consent, processing, encryption, and retention controls exist.

Agent 1 rules:

- Cite exact supplied numbers.
- Preserve validation flags.
- Never invent measurements/trends.
- Separate patient summary and clinician note.
- Preserve automated alerts/caveats.
- Verify all numeric claims against the fact sheet.
- State no conclusion for unavailable/rejected/not-ready data.

## Part 7: Charts and Frontend

Because no frontend package exists, create a production-quality frontend or
explicitly document it as the next project. Prototype screens must include:

- login/session
- account and staff/patient profiles
- hospital selection and role navigation
- patient search/profile
- structured EHR form
- OCR document upload
- OCR text/conflict review
- sensor prototype upload
- predict/fusion
- analysis report
- twin state and uncertainty
- prognosis status
- what-if chat
- baseline vs scenario charts
- audit/privacy status
- loading/error/empty/disconnected states

Frontend authorization is not security. All checks must also exist server-side.
Charts must use server-issued scenario data and label hypothetical values.

## Part 8: Devices, Mobile, and Edge Sync

Implement:

- `POST /devices`
- `GET /devices/{device_id}`
- `PATCH /devices/{device_id}`
- `POST /devices/{device_id}/pair`
- `POST /devices/{device_id}/unpair`
- `GET /patients/{patient_id}/devices`
- `POST /sensor/uploads`
- `GET /sensor/uploads/{upload_id}`
- `GET /sensor/uploads/{upload_id}/result`
- `POST /sensor/uploads/sync`
- `GET /patients/{patient_id}/sensor-uploads`
- `GET /patients/{patient_id}/edge-snapshot`
- `POST /patients/{patient_id}/edge-sync`
- `GET /patients/{patient_id}/edge-sync/{sync_id}`

Add revocable device identity, firmware/model, patient pairing approval,
idempotency, duplicate handling, offline queue status, stale snapshot policy,
cloud-authoritative reconciliation, event ordering, waveform retention
separation, and encrypted local storage for the mobile queue.

Bluetooth/Wi-Fi are transports, not authentication.

All mobile/device sensor transfers must use `.bin` payloads. Update
`POST /sensor/uploads`, `POST /sensor/uploads/sync`, and edge-sync endpoints
to accept multipart binary packets or `application/octet-stream` with metadata
in headers or a separate typed JSON metadata document. Do not turn the `.bin`
data into JSON arrays on the client or server boundary.

Implement:

- upload ID uniqueness and replay protection
- binary packet hash/SHA-256
- duplicate upload detection by upload ID and binary hash
- packet sequence and capture timestamp validation
- device credential and pairing verification
- raw binary retention/consent policy
- multipart size limits based on declared and actual byte counts
- partial upload and resume behavior if supported
- binary format/error status response
- stale or out-of-order packet handling
- safe cleanup of rejected or expired binary uploads

Update mobile example contracts, test fixtures, and edge snapshot documentation
to show binary packets rather than JSON ECG/PPG arrays.

## Part 9: Docker, PostgreSQL, and Cloud Runtime

Complete Docker/Compose:

- copy `agents/` into runtime
- lock/chart dependencies
- preload/lazy-load OCR according to environment
- keep Ollama external unless explicitly packaged
- mount versioned artifacts read-only
- verify artifact hashes
- fail readiness for missing required components
- run migrations before API readiness
- use PostgreSQL via `DATABASE_URL`
- use a single uvicorn worker until concurrency is tested

Prepare provider-neutral and Huawei-compatible topology, not a claim of actual
deployment:

- TLS/WAF/API gateway
- PostgreSQL RDS
- object storage
- queue/worker
- secrets manager
- logs/metrics/alerts
- immutable image/artifact versions
- migration job
- autoscaling
- rollback

Use IAM/workload identity for cloud storage and database access where possible.
Inject secrets at runtime. Do not bake credentials or static keys into images.

## Part 10: Security and Privacy

Implement and test:

- password hashing
- token/session rotation
- rate limits/brute-force protection
- tenant/patient authorization
- IDOR and cross-user denial
- CORS and CSRF
- secure headers
- request/upload limits
- MIME/content/path/traversal validation
- prompt-injection isolation
- no PHI in logs/metrics
- actor/patient/action audit
- tamper-evident audit verification
- retention/deletion/export
- encryption in transit/at rest
- secrets/dependency/container/lockfile/SBOM scanning
- backup/restore
- least privilege
- emergency break-glass logging

## Part 11: Software Quality

Audit all active code:

- remove stale imports, duplicate implementations, dead modules, and `sys.path`
  mutation
- repair syntax/import issues
- add explicit typing and Pydantic/dataclass contracts
- no broad catches or success-shaped fallbacks
- no silent clinical defaults
- no mutable global clinical state
- stable JSON and deterministic ordering
- bounded lists, pagination, requests, and queues
- structured logging
- locked dependencies
- consistent naming/formatting
- package exports
- idempotent writes
- transaction boundaries
- database indexes/constraints
- forward-compatible migrations
- compatibility shims documented

Choose existing lint/type/format tools or add them through manifests and Docker.
Do not introduce unrelated rewrites.

## Part 12: Test Matrix

Run unit, integration, contract, security, and end-to-end tests for:

Authentication:
- valid/invalid register/login
- password hash
- expiry/refresh rotation/reuse
- logout/revoke
- reset/session
- CORS/API key compatibility

Authorization:
- memberships/roles
- cross-hospital denial
- cross-user/patient denial
- direct object reference
- consent

EHR:
- structured valid
- missing/invalid range
- dual agreement/conflict
- single-engine needs review
- no BP rejected
- critical conflict blocked
- PDF/image
- blank/oversized/bad MIME
- OCR unavailable
- raw status bypass blocked

Sensor:
- valid synthetic window
- empty/unequal/NaN/Inf
- short/bad sample rate
- duplicate/stale/wrong device packet
- valid `.bin` packet
- unsupported binary version
- bad magic/header
- truncated binary
- extra bytes
- checksum mismatch
- endian mismatch
- invalid channel encoding
- invalid scaling/units
- duplicate packet ID
- binary hash mismatch for reused upload ID
- oversized binary packet
- multipart and `application/octet-stream` parsing
- binary data never placed in JSON/database JSON fields
- no normal JSON ECG/PPG arrays accepted after compatibility removal

Fusion/twin:
- prior-only, sensor-only, and fusion
- missing/incompatible artifacts
- out-of-order events
- replay determinism
- cuff rule
- pressure solver agreement
- covariance PSD
- report validation flags
- prognosis ready/not-ready

What-if/SLM:
- set/change
- combined scenario
- range/duplicate/pressure rejection
- trend insufficient visits
- reset
- medication/diet/exercise unsupported
- prompt injection
- malformed LLM JSON
- Ollama unavailable fallback
- scenario isolation
- no real event persistence
- numeric claim verification

Database/API:
- migrations
- PostgreSQL and SQLite test modes
- transaction rollback
- audit chain
- pagination/idempotency/concurrency
- all stage error envelopes
- OpenAPI implementation match

Deployment:
- Docker build
- non-root/read-only container
- PostgreSQL/migrations
- object storage
- health/smoke
- OCR/Ollama behavior
- clean teardown

## Part 13: Documentation

Update:

- `README.md`
- `docs/architecture.md`
- `docs/api.md`
- `docs/data_contracts.md`
- `docs/endpoint_implementation_guide.md`
- `docs/deployment_plan.md`
- `docs/model_training.md`
- `docs/validation_status.md`
- `.env.example`
- `DOCKER.md`

Document every endpoint, role, tenant, database choice, environment variable,
secret source, binary `.bin` packet format, upload contract, SLM/what-if
contract, event contract, device contract, artifact contract, retention,
logging, and clinical limitation.

Do not claim clinical validation unless evidence exists.

## Part 14: Completion Gates

No completion claim before all gates pass.

Gate A: clean repository and ignore rules.
Gate B: compile/import/lint/type/format.
Gate C: backend/auth/RBAC/PostgreSQL/EHR/OCR/sensor/fusion/twin/SLM pass.
Gate D: frontend build and role/profile/form/OCR/sensor/analysis/what-if pass.
Gate E: Docker/Compose/PostgreSQL/storage/health/smoke pass.
Gate F: authorization, prompt, secret, dependency, container, and privacy pass.
Gate G: clinical labels and safety boundaries pass.
Gate H: setup, API, database, profiles, deployment, and limitations documented.
Gate I: versioned `.bin` packet encoder/parser, direct binary API, mobile/edge
upload, idempotency, binary storage policy, and binary API tests all pass.

## Required Final Report

Report:

1. changed files;
2. endpoint inventory and auth matrix;
3. profile/role/tenant model;
4. PostgreSQL setup and MongoDB decision;
5. frontend/OCR/form/sensor/what-if/SLM status;
6. test command and pass/fail counts;
7. Docker/Compose smoke result;
8. security scan result;
9. ignored/tracked source verification;
10. remaining external blockers;
11. proof no flow is UI-only or demo-only;
12. no unqualified clinical validation claim.
13. binary sensor protocol version and exact tests/results;
14. proof that normal sensor traffic contains no JSON ECG/PPG sample arrays;
15. proof that real `.bin` packets and raw patient waveforms are ignored or
    encrypted and retention-controlled.

If a genuine external blocker remains, stop and report it exactly. Never mark
it complete or replace it with a mock and call the result complete.
