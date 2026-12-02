# Docker operations

Container build, local full-stack testing, and Docker Hub publishing for the
CardioTwin API.

## Prerequisites

- Docker Engine with Compose v2
- A Docker Hub account and access token for publishing
- Tracked serving model artifacts available for the image build

## Local stack

```bash
cp .env.example .env
./scripts/stage_models.sh
docker compose up --build
```

Services:

| Service | Purpose |
|---|---|
| `api` | FastAPI on `http://localhost:8000` |
| `migrate` | Runs `alembic upgrade head` before the API starts |
| `db` | PostgreSQL 16 durable patient store |
| `minio` | Local S3-compatible object storage |
| `minio-init` | Creates the object-storage bucket |
| `ollama` | Optional local SLM (`ollama` profile) |
| `ollama-init` | Pulls the configured model (`ollama` profile) |

The API starts without Ollama. When Ollama is disabled or unavailable,
`/assistant/messages` uses deterministic intent routing and explanation, and
`/health/ready` remains ready. Enable the optional SLM with:

```bash
docker compose --profile ollama up -d ollama ollama-init
# wait for `ollama-init` to finish, then enable the API client:
docker compose up -d --force-recreate api
```

Set `OLLAMA_ENABLED=true` before recreating the API. Keep
`OLLAMA_REQUIRED=false` for optional behavior. The bundled Compose URL is an
internal service; keep `OLLAMA_ALLOW_REMOTE=true` only for that trusted network
and `false` for external URLs.

With `DATABASE_URL` set, the API uses PostgreSQL for records, priors, sensor
observations, fusion/report snapshots, and the twin event log. Without it, the
API falls back to the in-memory development store.

## Health endpoints

| Endpoint | Purpose |
|---|---|
| `/health/live` | Process liveness; no dependency checks |
| `/health/ready` | Database/storage/artifact readiness |
| `/health` | Detailed component and artifact diagnostics |

`/health` and the probe endpoints are open. Compose enables
`CARDIOTWIN_AUTH_REQUIRED=true` and requires a stable JWT secret; user routes
use bearer tokens, while `X-API-Key` is limited to configured service calls.
With `DATABASE_URL` configured, readiness also checks that the schema exists.
Optional Ollama and object-storage failures are reported as degraded but do
not block readiness. Set `CARDIOTWIN_RAW_PACKET_ENCRYPTION_KEY` before allowing
raw retention; the MinIO bucket is private and raw packets are encrypted before
upload. Server-side object-store encryption is disabled by default because raw
packets already use client-side AES-GCM encryption and local MinIO is not
configured with KMS. Set `OBJECT_STORE_SSE` only when the target storage service
supports the selected server-side encryption mode.

Run migrations manually against another database:

```bash
DATABASE_URL=postgresql+psycopg://user:pass@host:5432/cardiotwin alembic upgrade head
```

## Model artifacts

Serving artifacts are copied into the image at `/models` and checksum-verified
during the build against `deployment/artifact_manifest.json`. They are not
mounted from the host at runtime.

```bash
./scripts/stage_models.sh          # stage and verify artifacts locally
python -m deployment.artifact_fetch --check
```

For a remote artifact source, add `url` fields to the manifest or set
`CARDIOTWIN_ARTIFACT_SOURCE_DIR` and run `python -m deployment.artifact_fetch`.
EasyOCR weights are preloaded at image build time (set `PRELOAD_EASYOCR=0` to
skip during development).

Sensor-observation uncertainty variances are precomputed in
`twin/sensor_observation.py`; inference does not require the calibration
datasets. `cardiotwin_population_data/val_features.npz` and
`synthetic_wave_features.npz` are used for offline calibration/model checks
only, not for running the API or Docker tests. If the serving checkpoint is
updated, rerun the sensor-observation calibration tests and update the
precomputed variances.

## Container tests

```bash
./scripts/docker_test.sh
```

This stages artifacts, builds the `test` stage, runs API tests, starts the
Compose stack, and runs `scripts/docker_smoke_test.py` against the live API.
The smoke flow covers bearer auth, tenant/patient/device setup, binary packet
upload, MinIO raw retention, fusion/prediction/analysis, and deterministic
assistant fallback.

For the optional live SLM phase:

```bash
docker compose --profile ollama up -d ollama ollama-init
# wait for model pull, set OLLAMA_ENABLED=true and
# CARDIOTWIN_EXPECT_OLLAMA=true, recreate api, then:
docker compose --profile smoke run --rm smoke
```

Set `KEEP_RUNNING=1` to leave the stack up for inspection. Tear down with:

```bash
./scripts/docker_down.sh
REMOVE_VOLUMES=1 ./scripts/docker_down.sh
```

## Build and push to Docker Hub

```bash
DOCKER_IMAGE=your-user/cardiotwin-api ./scripts/docker_push.sh
```

The script runs the Docker test gate, builds `linux/amd64`, and pushes
`:<git-sha>` and `:<version>` tags. Optional flags:

```bash
ALLOW_DIRTY=1      # allow a dirty worktree
SKIP_TESTS=1       # skip the test gate
PUSH_LATEST=1      # also push :latest
PUSH_STAGING=1     # also push :staging
PLATFORM=linux/amd64
```

The Dockerfile uses a named `wheelhouse` build context. Compose and the build
scripts provide `./wheelhouse` by default; set `WHEELHOUSE_DIR` to use another
directory. The directory can be empty to allow package installation from PyPI.

Log in first with a Docker Hub access token:

```bash
docker login
```

## Frontend integration

The frontend is a separate container making direct API calls. Configure the
allowed origins:

```bash
CARDIOTWIN_CORS_ORIGINS=http://localhost:3000,http://localhost:5173
```

Use bearer tokens rather than cookies unless CSRF protection is added. For
same-host container-to-container calls, use `http://api:8000`; for browser
calls use the published host URL (for example `http://localhost:8000`).

## Security notes

- The runtime container runs as the non-root `cardiotwin` user.
- Compose drops Linux capabilities and enables `no-new-privileges`.
- The root filesystem is read-only; `/tmp` is a writable tmpfs.
- Artifacts and secrets are not baked into the image.
- The Compose JWT default is development-only; deploy a generated secret.
- Production deployments must inject secrets at runtime and use TLS for
  database and object-storage connections.
- Raw `.bin` files are never written to the SQL database; only encrypted
  object keys, hashes, policy, and expiry are stored.
