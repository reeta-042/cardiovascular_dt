"""Container smoke/e2e test for the CardioTwin HTTP surface.

Run against a Compose stack. The flow covers bearer auth, tenant/patient
creation, device pairing, binary packet upload, MinIO raw retention,
fusion/prediction/analysis, and optional live Ollama/SLM responses.
"""

from __future__ import annotations

import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict

import httpx

from sensor.binary_packet import encode_packet
from sensor.binary_packet_schema import PacketFlag
from sensor.synthetic import build_synthetic_ecg_ppg

for _path in (os.getcwd(), str(Path(__file__).resolve().parents[1])):
    if _path not in sys.path:
        sys.path.insert(0, _path)

API_URL = os.environ.get("CARDIOTWIN_API_URL", "http://localhost:8000")
API_KEY = os.environ.get("CARDIOTWIN_API_KEY", "")
CORS_ORIGIN = os.environ.get("CARDIOTWIN_CORS_ORIGIN", "")
EXPECT_OLLAMA = os.environ.get("CARDIOTWIN_EXPECT_OLLAMA", "").lower() in {
    "1", "true", "yes", "on"}
OBJECT_STORE_BUCKET = os.environ.get("OBJECT_STORE_BUCKET", "")


def _headers() -> Dict[str, str]:
    headers: Dict[str, str] = {}
    if API_KEY:
        headers["X-API-Key"] = API_KEY
    return headers


def _require(response: httpx.Response, expected: int, label: str,
             *, parse_json: bool = True) -> Any:
    if response.status_code != expected:
        raise RuntimeError(
            f"{label}: expected HTTP {expected}, got {response.status_code}: "
            f"{response.text[:800]}")
    if not parse_json:
        return None
    try:
        return response.json()
    except ValueError as exc:
        raise RuntimeError(
            f"{label}: expected JSON, got {response.text[:800]!r}") from exc


def _wait_for_api(client: httpx.Client) -> None:
    deadline = time.time() + 240
    last_error = None
    while time.time() < deadline:
        try:
            live = client.get("/health/live")
            if live.status_code == 200:
                ready = client.get("/health/ready")
                if ready.status_code == 200:
                    return
                last_error = RuntimeError(ready.text)
            else:
                last_error = RuntimeError(live.text)
        except Exception as exc:  # noqa: BLE001 - startup polling
            last_error = exc
        time.sleep(2)
    raise RuntimeError(f"API did not become ready: {last_error}")


def _register(client: httpx.Client, suffix: str) -> tuple[Dict[str, str], str]:
    email = f"docker-smoke-{suffix}@example.com"
    password = "SmokePass1!"
    registered = _require(
        client.post("/auth/register", json={
            "email": email,
            "password": password,
            "full_name": "Docker Smoke",
            "account_type": "staff",
            "hospital_name": f"Docker Smoke Hospital {suffix}",
        }), 201, "auth/register")
    memberships = registered["user"]["memberships"]
    if not memberships:
        raise RuntimeError("auth/register returned no hospital membership")
    return ({"Authorization": f"Bearer {registered['access_token']}"},
            str(memberships[0]["hospital_id"]))


def _create_patient(client: httpx.Client, headers: Dict[str, str],
                    hospital_id: str) -> str:
    patient = _require(
        client.post(f"/hospitals/{hospital_id}/patients", headers=headers,
                    json={"patient_id": str(uuid.uuid4()),
                          "full_name": "Docker Smoke Patient",
                          "consent_status": "granted",
                          "retention_policy": "raw_30d"}), 201,
        "hospitals/patients")
    return str(patient["patient_id"])


def _register_device(client: httpx.Client, headers: Dict[str, str],
                     hospital_id: str, patient_id: str) -> str:
    device = _require(
        client.post(f"/hospitals/{hospital_id}/devices", headers=headers,
                    json={"label": "Docker Smoke Device",
                          "model": "synthetic-v1",
                          "firmware": "0.0.0"}), 201,
        "hospitals/devices")
    device_id = str(device["device_id"])
    paired = _require(
        client.post(f"/devices/{device_id}/pair", headers=headers,
                    json={"patient_id": patient_id}), 200, "devices/pair")
    if paired.get("status") != "active":
        raise RuntimeError(f"device pairing failed: {paired}")
    return device_id


def _verify_raw_object(upload: Dict[str, Any]) -> None:
    retention = upload.get("raw_retention") or {}
    if not OBJECT_STORE_BUCKET:
        if retention.get("stored"):
            raise RuntimeError("raw object stored without configured bucket")
        return
    if not retention.get("stored"):
        raise RuntimeError(
            f"raw retention did not store packet: {retention}")
    object_key = retention.get("object_key")
    if not object_key:
        raise RuntimeError(f"raw retention missing object key: {retention}")

    import boto3
    from botocore.config import Config as BotoConfig

    endpoint = os.environ.get("OBJECT_STORE_ENDPOINT", "")
    use_ssl = os.environ.get("OBJECT_STORE_USE_SSL", "").lower() in {
        "1", "true", "yes", "on"}
    client = boto3.client(
        "s3",
        endpoint_url=endpoint or None,
        aws_access_key_id=os.environ.get("OBJECT_STORE_ACCESS_KEY"),
        aws_secret_access_key=os.environ.get("OBJECT_STORE_SECRET_KEY"),
        region_name=os.environ.get("OBJECT_STORE_REGION", "us-east-1"),
        config=BotoConfig(signature_version="s3v4",
                          s3={"addressing_style": "path"}),
        verify=use_ssl,
    )
    head = client.head_object(Bucket=OBJECT_STORE_BUCKET, Key=object_key)
    if int(head.get("ContentLength", 0)) <= 0:
        raise RuntimeError(f"stored raw object is empty: {object_key}")


def _check_assistant(client: httpx.Client, headers: Dict[str, str],
                     patient_id: str) -> None:
    blocked = _require(
        client.post("/assistant/messages", headers=headers,
                    json={"patient_id": patient_id,
                          "text": "what if I take lisinopril?"}), 200,
        "assistant/treatment")
    if blocked.get("type") != "unsupported":
        raise RuntimeError(f"treatment request was not blocked: {blocked}")

    simulated = _require(
        client.post("/assistant/messages", headers=headers,
                    json={"patient_id": patient_id,
                          "text": "what if my blood pressure were 132/86?"}),
        200, "assistant/what-if")
    if simulated.get("type") != "what_if" or not simulated.get("scenario_id"):
        raise RuntimeError(f"what-if response invalid: {simulated}")
    validation = simulated.get("validation_status") or {}
    source = validation.get("explanation_source")
    if EXPECT_OLLAMA:
        if source != "ollama":
            raise RuntimeError(
                f"expected live SLM explanation, got source={source!r}: "
                f"{simulated}")
        if validation.get("claim_verification") != "passed":
            raise RuntimeError(
                f"live SLM numeric verification failed: {validation}")
        text = str(simulated.get("text") or "")
        if "PATIENT SUMMARY" not in text or "CLINICIAN NOTE" not in text:
            raise RuntimeError(
                f"Agent 1 response missing required sections: {text[:500]}")
    elif source not in {"deterministic_fallback", "unavailable", None}:
        raise RuntimeError(
            f"expected deterministic fallback, got source={source!r}: "
            f"{simulated}")

    promoted = _require(
        client.post(
            f"/patients/{patient_id}/what-if/{simulated['scenario_id']}/promote",
            headers=headers,
            json={
                "share_with_patient": True,
                "share_with_cardiologist": True,
                "clinician_notes": "Docker smoke verification note",
            },
        ),
        200,
        "assistant/what-if-promote",
    )
    if not promoted.get("promoted_to_patient") or not promoted.get("promoted_to_cardiologist"):
        raise RuntimeError(f"what-if promote response invalid: {promoted}")

    promoted_list = _require(
        client.get(f"/patients/{patient_id}/what-if/promoted", headers=headers),
        200,
        "assistant/what-if-promoted",
    )
    if not isinstance(promoted_list, list) or not any(
        item.get("scenario_id") == simulated["scenario_id"]
        for item in promoted_list
    ):
        raise RuntimeError(f"promoted scenario missing from list: {promoted_list}")

    unsupported = _require(
        client.post("/assistant/messages", headers=headers,
                    json={"patient_id": patient_id,
                          "text": "what if I weigh 80 kg?"}), 200,
        "assistant/unsupported")
    if unsupported.get("type") == "what_if":
        raise RuntimeError(
            f"unsupported parameter reached simulation: {unsupported}")

    reset = _require(
        client.post("/assistant/messages", headers=headers,
                    json={"patient_id": patient_id, "text": "start over"}),
        200, "assistant/reset")
    if reset.get("type") != "reset":
        raise RuntimeError(f"reset response invalid: {reset}")


def _check_clinical_and_telemetry(
    client: httpx.Client,
    headers: Dict[str, str],
    hospital_id: str,
    patient_id: str,
) -> None:
    link_code = _require(
        client.post(
            f"/hospitals/{hospital_id}/link-codes",
            headers=headers,
            json={"max_uses": 1, "ttl_days": 7},
        ),
        201,
        "hospitals/link-codes/create",
    )
    if not link_code.get("code"):
        raise RuntimeError(f"link-code creation returned no code: {link_code}")
    codes = _require(
        client.get(f"/hospitals/{hospital_id}/link-codes", headers=headers),
        200,
        "hospitals/link-codes/list",
    )
    if not any(item.get("code_id") == link_code["code_id"] for item in codes):
        raise RuntimeError(f"created link code missing from list: {codes}")

    triage = _require(
        client.get(f"/hospitals/{hospital_id}/triage", headers=headers),
        200,
        "hospitals/triage",
    )
    if not any(item.get("patient_id") == patient_id for item in triage.get("patients", [])):
        raise RuntimeError(f"patient missing from hospital triage: {triage}")

    trends = _require(
        client.get(
            f"/patients/{patient_id}/vitals/trends?window=7d&resolution=daily",
            headers=headers,
        ),
        200,
        "patients/vitals/trends",
    )
    if trends.get("patient_id") != patient_id:
        raise RuntimeError(f"vitals trends mismatch: {trends}")

    dossier = _require(
        client.get(f"/patients/{patient_id}/cardiologist-dossier", headers=headers),
        200,
        "patients/cardiologist-dossier",
    )
    if dossier.get("patient_id") != patient_id or "hemodynamics" not in dossier:
        raise RuntimeError(f"cardiologist dossier invalid: {dossier}")

    # Verify live Uvicorn WebSocket telemetry pub/sub relay.
    from websockets.sync.client import connect as ws_connect

    token = headers["Authorization"].split(" ", 1)[1]
    ws_base = API_URL.replace("https://", "wss://", 1).replace("http://", "ws://", 1).rstrip("/")
    sub_url = f"{ws_base}/ws/telemetry/{patient_id}?token={token}&role=subscriber"
    pub_url = f"{ws_base}/ws/telemetry/{patient_id}?token={token}&role=publisher"

    with ws_connect(sub_url, open_timeout=10) as sub_ws:
        sub_conn = json.loads(sub_ws.recv(timeout=10))
        if sub_conn.get("type") != "connected" or sub_conn.get("role") != "subscriber":
            raise RuntimeError(f"unexpected ws subscriber handshake: {sub_conn}")
        with ws_connect(pub_url, open_timeout=10) as pub_ws:
            pub_conn = json.loads(pub_ws.recv(timeout=10))
            if pub_conn.get("type") != "connected" or pub_conn.get("role") != "publisher":
                raise RuntimeError(f"unexpected ws publisher handshake: {pub_conn}")
            pub_ws.send(json.dumps({"type": "telemetry", "hr": 74.0, "sbp": 122.0}))
            ack = json.loads(pub_ws.recv(timeout=10))
            if ack.get("type") != "ack" or ack.get("subscribers_reached", 0) < 1:
                raise RuntimeError(f"ws publisher ack failed: {ack}")
            relayed = json.loads(sub_ws.recv(timeout=10))
            if relayed.get("hr") != 74.0:
                raise RuntimeError(f"ws subscriber received unexpected payload: {relayed}")


def main() -> int:
    suffix = uuid.uuid4().hex[:10]
    with httpx.Client(base_url=API_URL, timeout=120.0) as client:
        _wait_for_api(client)

        live = _require(client.get("/health/live"), 200, "health/live")
        if live.get("status") != "ok":
            raise RuntimeError(f"unexpected liveness body: {live}")

        ready_response = client.get("/health/ready")
        _require(ready_response, 200, "health/ready")
        health = _require(client.get("/health"), 200, "health")
        if health.get("status") not in {"ok", "degraded"}:
            raise RuntimeError(f"unexpected health body: {health}")
        ollama_status = (health.get("components") or {}).get("ollama") or {}
        if EXPECT_OLLAMA:
            if not ollama_status.get("ok") or not ollama_status.get(
                    "model_present"):
                raise RuntimeError(
                    f"expected Ollama model to be available: {ollama_status}")
        elif ollama_status.get("enabled"):
            raise RuntimeError(
                f"expected optional Ollama to be disabled: {ollama_status}")

        headers, hospital_id = _register(client, suffix)
        patient_id = _create_patient(client, headers, hospital_id)
        device_id = _register_device(client, headers, hospital_id, patient_id)

        denied = client.post("/ehr/records", json={
            "patient_id": patient_id,
            "structured_static": {"sbp": 148.0, "dbp": 94.0},
        })
        if denied.status_code != 401:
            raise RuntimeError(
                f"auth: expected 401 without credentials, got "
                f"{denied.status_code}: {denied.text[:300]}")

        other_headers, _ = _register(client, f"other-{suffix}")
        cross = client.get(f"/patients/{patient_id}/analysis",
                           headers=other_headers)
        if cross.status_code not in {401, 403, 404}:
            raise RuntimeError(
                f"cross-tenant access was allowed: {cross.status_code} "
                f"{cross.text[:300]}")

        record = _require(
            client.post("/ehr/records", headers=headers, json={
                "patient_id": patient_id,
                "measurement_timestamp": 1_700_000_000.0,
                "structured_static": {
                    "sbp": 148.0, "dbp": 94.0, "heart_rate": 78.0,
                    "age": 61.0, "sex": "M", "creatinine": 1.1,
                    "weight_kg": 84.0, "height_cm": 176.0,
                },
                "context": {"bp_treated": True},
            }), 201, "ehr/records")
        prior = _require(
            client.post("/ehr/priors", headers=headers,
                        json={"record_id": record["record_id"]}), 200,
            "ehr/priors")
        if len(prior.get("mean", [])) != 4:
            raise RuntimeError(f"prior has unexpected shape: {prior}")

        ecg, ppg, _ = build_synthetic_ecg_ppg(1.2, 1.0, 75.0, 80.0, seed=3)
        packet = encode_packet(
            ecg, ppg, packet_id=str(uuid.uuid4()), patient_id=patient_id,
            device_id=device_id, capture_start_us=1700000000000000,
            sample_rate_hz=125.0,
            flags=int(PacketFlag.RAW_RETENTION_REQUESTED))
        upload = _require(
            client.post("/sensor/uploads", headers={
                **headers,
                "Content-Type": "application/octet-stream",
            }, content=packet), 202, "sensor/uploads")
        if upload.get("status") != "processed":
            raise RuntimeError(f"binary upload was not processed: {upload}")
        _verify_raw_object(upload)

        duplicate = _require(
            client.post("/sensor/uploads", headers={
                **headers,
                "Content-Type": "application/octet-stream",
            }, content=packet), 202, "sensor/uploads/duplicate")
        if not duplicate.get("duplicate"):
            raise RuntimeError(f"expected duplicate upload: {duplicate}")

        fusion = _require(
            client.post(f"/patients/{patient_id}/fuse", headers=headers,
                        json={"record_id": record["record_id"]}), 200,
            "patients/fuse")
        if "pressures" not in fusion:
            raise RuntimeError(f"fusion missing pressures: {fusion}")

        prediction = _require(
            client.post(f"/patients/{patient_id}/predict", headers=headers,
                        json={"record_id": record["record_id"],
                              "include_report": True}), 200,
            "patients/predict")
        if prediction.get("report") is None:
            raise RuntimeError("predict did not return a report")

        analysis = _require(
            client.get(f"/patients/{patient_id}/analysis", headers=headers),
            200, "patients/analysis")
        if analysis.get("patient_id") != patient_id:
            raise RuntimeError(f"analysis patient mismatch: {analysis}")

        _check_assistant(client, headers, patient_id)
        _check_clinical_and_telemetry(client, headers, hospital_id, patient_id)

        if CORS_ORIGIN:
            preflight = client.options("/health", headers={
                "Origin": CORS_ORIGIN,
                "Access-Control-Request-Method": "GET",
            })
            _require(preflight, 200, "cors/preflight", parse_json=False)
            if preflight.headers.get("access-control-allow-origin") != CORS_ORIGIN:
                raise RuntimeError(
                    "CORS origin was not allowed: "
                    f"{preflight.headers.get('access-control-allow-origin')!r}")

    print("docker smoke test passed")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"docker smoke test failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
