# Huawei Cloud deployment plan

**Status: design only.** Gates 1-10 are addressed (see
`validation_status.md`); runtime deployment has not been performed and Gate 11
stays open until the blockers at the bottom are resolved. This document
replaces "the API is written, therefore it is deployable".

## Target topology

```
 mobile / web clients
        |
   Huawei Cloud WAF  (TLS termination, OWASP rules, rate limits)
        |
   APIG API Gateway  (X-API-Key -> per-client key, request size caps, quotas)
        |
   CCE (Kubernetes)  --  cardiotwin-api Deployment (2+ CPU pods)
        |                 |                         |
   RDS PostgreSQL    DMS Kafka / Redis        OBS bucket (artifacts)
   (records, priors, (async OCR/analysis      ckpt, npz, metrics json
    reports, audit)   jobs, retries)
        |
   LTS (logs) + CES/AOM (metrics, alerts) + DEW/KMS (secrets, keys)
```

What belongs where:

| Component | Responsibility |
|---|---|
| Application server (CCE pod) | FastAPI, OCR engines, fusion, twin, analysis, artifact loading |
| Object storage (OBS) | `backbone_features_best.ckpt`, `phi_M_surrogate.ckpt`, `phi_M_norm_stats.npz`, `deploy_feature_stats.npz`, `prior_aware_synthetic.ckpt` + metrics; versioned prefixes |
| Database (RDS PostgreSQL) | patients, sessions, EHR records, priors, observations, reports, audit events |
| Queue/workers | long OCR and batch analysis; retries and backpressure |
| Clients | mobile/web; never receive PHI-bearing logs or raw model weights |
| Monitoring | CES/AOM metrics, LTS logs, alarms on 5xx, latency, OCR failure rate |

## Container and runtime

The repository now ships `Dockerfile`, `.dockerignore`, `docker-compose.yml`,
`docker-compose.test.yml`, and the manual build/test/push scripts documented
in `DOCKER.md`. The runtime image is provider-neutral; cloud manifests remain
deferred until the target is chosen.

- Base image: `python:3.9-slim` (Debian bookworm) plus `tesseract-ocr`,
  `tesseract-ocr-eng`, `libgl1`, `libglib2.0-0`, `libgomp1`.
- CPU-only; no GPU in the serving path (MindSpore CPU, NumPy 1.26.x pin).
- Install with a lock step (`pip install -r requirements.lock`) and verify
  `numpy==1.26.*`; the image build fails if MindSpore imports fail.
- Run as non-root `cardiotwin` user; read-only root filesystem except
  `/tmp` and the EasyOCR model cache.
- Artifacts are **not** baked into the image. They are pulled from OBS at
  startup into `/models/<artifact-version>/`; the image tag and artifact
  versions are recorded in the health response.

The checked-in `Dockerfile` is the source of truth. It uses a multi-stage
builder/runtime/test layout, installs `requirements.lock`, preloads EasyOCR,
runs as the non-root `cardiotwin` user, and uses `/health/live` for the
container health check. See `DOCKER.md` for the local Compose and Docker Hub
workflow.

SQLAlchemy persistence and Alembic migrations are checked in. Compose runs
`alembic upgrade head` in a one-shot `migrate` service before starting the API;
`/health/ready` fails until the schema exists. Production should run the same
migration command as a release job.

One uvicorn worker per pod; scale with pods, not threads (MindSpore and
EasyOCR readers are process-local and memory-heavy).

## Configuration and secrets

Environment variables (no secrets in source or images):

```
CARDIOTWIN_API_KEY                  from DEW/KMS via CSI secret volume
CARDIOTWIN_AUTH_REQUIRED            true in production
CARDIOTWIN_JWT_SECRET               from DEW/KMS; stable across restarts
CARDIOTWIN_JWT_PREVIOUS_SECRETS     optional comma-separated rotation window
CARDIOTWIN_JWT_ISSUER / AUDIENCE    cardiotwin / cardiotwin-api
CARDIOTWIN_MODEL_DIR                /models
CARDIOTWIN_MAX_UPLOAD_MB            20
CARDIOTWIN_MAX_STORE_PATIENTS       0 (disabled; use RDS in production)
CARDIOTWIN_CORS_ORIGINS             comma-separated allow-list
TESSERACT_CMD                       /usr/bin/tesseract
OCR_DPI=300, OCR_MIN_CONFIDENCE=0.70
DATABASE_URL                        RDS PostgreSQL (TLS required)
OBJECT_STORE_ENDPOINT/BUCKET        raw packets and optional artifacts
OBJECT_STORE_ACCESS_KEY/SECRET_KEY  from DEW/KMS (or IAM role)
CARDIOTWIN_RAW_PACKET_ENCRYPTION_KEY  AES-256-GCM key material
CARDIOTWIN_RAW_PACKET_RETENTION_DAYS  30 (policy caps patient choice)
```

Secrets are injected at runtime, rotated with DEW, and never logged. The
in-memory `PatientStore` is for development and single-pod demos; production
uses the RDS schema in `data_contracts.md`. Do not run production with
`CARDIOTWIN_AUTH_REQUIRED=false`; the development open mode exists only for a
credential-free local server and is reported by `/health`.

## Networking, limits, timeouts

- TLS everywhere: WAF/APIG terminates public TLS with an HSM-backed cert;
  pod-to-RDS and pod-to-OBS use private endpoints with TLS.
- APIG enforces the API key, per-client quotas, and a 25 MB request cap;
  the app independently enforces `CARDIOTWIN_MAX_UPLOAD_MB`.
- Timeouts: gateway 60 s for OCR uploads, 30 s for fuse/predict; app-level
  sensor timeout `CARDIOTWIN_SENSOR_TIMEOUT_S=30`.
- OCR and batch analysis move to queue workers when p95 latency exceeds the
  gateway limit; synchronous endpoints remain limited to one document and
  one sensor window.

## Model loading and warm-up

1. Pod starts, downloads/validates artifacts from OBS (SHA-256 pinned in a
   manifest); missing artifacts keep `/health` at `degraded`, not crash.
2. Warm-up job imports MindSpore, loads the sensor backbone and phi_M,
   builds a tiny zero input through both, and loads the EasyOCR reader once.
3. Readiness probe hits `/health` only after warm-up; liveness probe checks
   the process, not dependencies.

Expected footprint per pod: ~1.5-2.5 GB RAM with EasyOCR loaded; 2 vCPU
request / 4 vCPU limit. Scale on CPU and p95 latency; 2 replicas minimum.

## Observability and audit

- LTS structured logs: request id, stage, status, artifact versions,
  latency. **No raw OCR text, wave arrays, names, or patient identifiers** in
  logs; patient references are hashed.
- CES/AOM metrics: request rate, 4xx/5xx by stage, OCR failure rate,
  fusion quality, predict latency; alarms to SMN.
- Audit table: actor/client id (hashed key id), patient ref, action
  (record/prior/observe/predict/analysis), versions, timestamp. Retained per
  the data-retention policy; exportable for incident review.

## PHI protection and retention

- Encrypt RDS and OBS with KMS CMKs; TLS in transit; no PHI in image layers,
  logs, or metrics labels.
- Minimize: store only fields required by the record contract; OCR raw text
  is not persisted by default (provenance stores engine confidence and field
  candidates that were actually accepted/rejected).
- Retention: configurable per tenant; default 30 days for raw documents, 1
  year for de-identified reports; deletion jobs plus tombstone audit entries.
- Access control: IAM least privilege, separate dev/staging/prod projects,
  break-glass admin access logged.

## Scaling and rollback

- HPA on CPU/latency, 2-10 pods; OCR workers scale on queue depth.
- Immutable image tags (`cardiotwin-api:<git-sha>`) and versioned artifact
  prefixes (`s3://.../models/<version>/`). Rollback = redeploy the previous
  tag; artifacts roll back independently by manifest.
- Database migrations are forward-only with expand/contract steps; rollback
  keeps the previous API version compatible with the expanded schema.

## CI/CD

1. Lint + full test suite (`PYTHONDONTWRITEBYTECODE=1 python -m unittest
   discover -s tests -t .`) on the CPU runner (~5 min, Gate 7 dominates).
2. Build image, scan (trivy), push to SWR.
3. Upload artifacts to OBS under a new version prefix; write manifest with
   SHA-256 and validation status.
4. Deploy to staging with synthetic clients, run smoke: `/health`, structured
   record, prior, sensor window, predict, analysis.
5. Canary 10% -> 100%; automatic rollback on 5xx or latency alarms.

## Open blockers before Gate 11 can close

1. **No paired EHR + ECG/PPG data** -> prior-aware model is `synthetic_only`;
   production must not present it as clinical.
2. **Production retention/deletion job not implemented** -> PostgreSQL and
   object storage are wired, and audit entries are written, but scheduled
   expiry/deletion for raw packets and clinical data needs an approved policy
   and deployment job.
3. **No data-retention/PHI policy approval** for the target tenant.
4. **No load test** at expected concurrency; EasyOCR memory is the first
   scaling risk.
5. Clinical outputs (R/C/SV) remain `research_only`; a regulated deployment
   requires a clinical validation plan outside this repository.
