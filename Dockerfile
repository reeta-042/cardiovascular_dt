# syntax=docker/dockerfile:1.7
ARG PYTHON_VERSION=3.9

FROM python:${PYTHON_VERSION}-slim-bookworm AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=180 \
    PIP_RETRIES=10

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        gcc \
        g++ \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

WORKDIR /build
COPY requirements.lock .
# The named `wheelhouse` build context must be provided by Compose/build scripts.
# When it contains wheels, install offline; otherwise fall back to PyPI.
COPY --from=wheelhouse . /wheelhouse/
RUN if ls /wheelhouse/*.whl >/dev/null 2>&1; then \
      pip install --no-index --find-links /wheelhouse -r requirements.lock; \
    else \
      pip install -r requirements.lock; \
    fi


FROM python:${PYTHON_VERSION}-slim-bookworm AS runtime

ARG APP_VERSION=dev
ARG GIT_SHA=unknown
ARG PRELOAD_EASYOCR=1

LABEL org.opencontainers.image.title="cardiotwin-api" \
      org.opencontainers.image.description="CardioTwin FastAPI service" \
      org.opencontainers.image.version="${APP_VERSION}" \
      org.opencontainers.image.revision="${GIT_SHA}"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/app \
    PIP_DEFAULT_TIMEOUT=180 \
    PIP_RETRIES=10 \
    CARDIOTWIN_MODEL_DIR=/models \
    CARDIOTWIN_EASYOCR_MODEL_DIR=/opt/easyocr \
    HOME=/tmp/cardiotwin

RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        tesseract-ocr-eng \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        ca-certificates \
        curl \
        tini \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd -r cardiotwin \
    && useradd -r -g cardiotwin -M -d /app -s /sbin/nologin cardiotwin

COPY --from=builder /opt/venv /opt/venv

# Preload EasyOCR weights so production containers do not depend on a
# first-request download. Prefer staged weights in easyocr_models/; otherwise
# download when PRELOAD_EASYOCR=1. Set PRELOAD_EASYOCR=0 to skip.
COPY easyocr_models/ /tmp/easyocr_models/
RUN mkdir -p /opt/easyocr \
    && if [ "${PRELOAD_EASYOCR}" = "1" ]; then \
         if ls /tmp/easyocr_models/*.pth >/dev/null 2>&1; then \
           mkdir -p /opt/easyocr/model \
           && cp /tmp/easyocr_models/*.pth /opt/easyocr/model/; \
         else \
           python -c "import easyocr; easyocr.Reader(['en'], gpu=False, verbose=False, model_storage_directory='/opt/easyocr')"; \
         fi; \
       fi \
    && rm -rf /tmp/easyocr_models \
    && chown -R cardiotwin:cardiotwin /opt/easyocr

WORKDIR /app
COPY --chown=cardiotwin:cardiotwin \
    cardiosynx_sensor.ckpt cardiosynx.ckpt deploy_feature_stats.npz \
    cardiosynx_sensor_weights.npz cardiosynx_weights.npz \
    phi_M_surrogate.ckpt phi_M_norm_stats.npz /models/
COPY --chown=cardiotwin:cardiotwin requirements.lock ./
COPY --chown=cardiotwin:cardiotwin alembic.ini ./
COPY --chown=cardiotwin:cardiotwin migrations ./migrations
COPY --chown=cardiotwin:cardiotwin agents/ ./agents/
COPY --chown=cardiotwin:cardiotwin app/ ./app/
COPY --chown=cardiotwin:cardiotwin deployment/ ./deployment/
COPY --chown=cardiotwin:cardiotwin ehr/ ./ehr/
COPY --chown=cardiotwin:cardiotwin fusion/ ./fusion/
COPY --chown=cardiotwin:cardiotwin physiology/ ./physiology/
COPY --chown=cardiotwin:cardiotwin sensor/ ./sensor/
COPY --chown=cardiotwin:cardiotwin training/ ./training/
COPY --chown=cardiotwin:cardiotwin twin/ ./twin/
COPY --chown=cardiotwin:cardiotwin docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN python -m deployment.artifact_fetch \
        --manifest /app/deployment/artifact_manifest.json \
        --destination /models --check \
    && python -c "import app.persistence_models; import deployment.config" \
    && chmod 0755 /usr/local/bin/entrypoint.sh \
    && mkdir -p /models \
    && chown cardiotwin:cardiotwin /models

USER cardiotwin

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/live', timeout=3)"]

ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/entrypoint.sh"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "1", "--proxy-headers", "--forwarded-allow-ips=*"]


FROM runtime AS test

USER root

COPY requirements-dev.txt .
COPY --from=wheelhouse . /wheelhouse/
RUN if ls /wheelhouse/*.whl >/dev/null 2>&1; then \
      pip install --no-index --find-links /wheelhouse -r requirements-dev.txt; \
    else \
      pip install -r requirements-dev.txt; \
    fi

COPY --chown=cardiotwin:cardiotwin tests ./tests

USER cardiotwin

# Container tests are API-level; the full data-dependent suite runs on the host.
CMD ["python", "-m", "unittest", "discover", "-s", "tests/api", "-t", "."]
