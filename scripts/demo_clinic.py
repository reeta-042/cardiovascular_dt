"""Loopback-only synthetic clinic for a doctor/patient demo. Run with --check for CI."""
import argparse
import base64
import hashlib
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager, nullcontext
from pathlib import Path
from urllib.parse import urlencode

import httpx
import uvicorn
from websockets.sync.client import connect

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts" / "demo-clinic"
RATE = 125
STEP = 25


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def register(client, role):
    profile = {
        "account_type": role,
        "email": f"demo-{role}@example.com",
        "full_name": "Synthetic Demo Patient" if role == "patient" else "Demo Clinician",
        "password": "Demo7!" + secrets.token_hex(8),
    }
    if role == "staff":
        profile["hospital_name"] = "Synthetic Demo Clinic"
    created = client.post("/auth/register", json=profile).raise_for_status().json()
    login = {key: profile[key] for key in ("email", "password")}
    session = client.post("/auth/login", json=login).raise_for_status().json()
    require(session["user"]["id"] == created["user"]["id"], "Login mismatch")
    client.headers["Authorization"] = "Bearer " + session["access_token"]
    return session["user"], (profile["email"], profile["password"])


def setup(doctor, phone):
    staff, doc_login = register(doctor, "staff")
    user, phone_login = register(phone, "patient")
    hospital = "/hospitals/" + staff["memberships"][0]["hospital_id"]
    code = doctor.post(hospital + "/link-codes", json={
        "doctor_id": staff["id"], "ttl_days": 1, "max_uses": 1
    }).raise_for_status().json()
    pid = phone.post("/users/me/link-hospital", json={"code": code["code"]}).raise_for_status().json()["patient_id"]
    require(pid == user["id"], "Wrong patient")
    chart = "/patients/" + pid
    phone.post(chart + "/consent", json={
        "consent_status": "granted", "consent_version": "v1", "retention_policy": "derived_only"
    }).raise_for_status()
    device = doctor.post(hospital + "/devices", json={
        "label": "Simulated wearable", "model": "Synthetic CTB1"
    }).raise_for_status().json()["device_id"]
    phone.post(chart + "/devices/" + device + "/pair").raise_for_status()
    return pid, device, doc_login, phone_login


def signals(seed):
    from sensor.synthetic import build_synthetic_ecg_ppg

    ecg, ppg, _ = build_synthetic_ecg_ppg(1.12, 1.0, 74, 80, seed=seed)
    require(len(ecg) == len(ppg) == 30 * RATE, "Expected 30 seconds of paired signals")
    return {key: (values * 1000).round().astype(int) for key, values in (("ecg", ecg), ("ppg", ppg))}


def stream(doctor, phone, pid, samples, *, repeat=False):
    """Verify the relay with separate credentials. Loop only the preview during filming."""
    def open_socket(client, role):
        query = urlencode({"role": role, "token": client.headers["Authorization"].split()[1]})
        url = str(client.base_url).replace("http:", "ws:").rstrip("/")
        return connect(f"{url}/ws/telemetry/{pid}?{query}", open_timeout=10, close_timeout=2)

    def read(ws):
        return json.loads(ws.recv(timeout=10))

    subscriber = nullcontext() if repeat else open_socket(doctor, "subscriber")
    with subscriber as monitor, open_socket(phone, "publisher") as source:
        require(read(source)["type"] == "connected", "Publisher login failed")
        if monitor:
            require(read(monitor)["type"] == "connected", "Subscriber login failed")
        while True:
            start = time.monotonic()
            for end in range(STEP, 30 * RATE + 1, STEP):
                if repeat:
                    time.sleep(max(0, start + end / RATE - time.monotonic()))
                frame = {key: values[max(0, end - 400):end].tolist() for key, values in samples.items()}
                source.send(json.dumps({"type": "telemetry", "simulated": True, **frame,
                                        "vitals": {"hr_bpm": 74}}))
                ack = read(source)
                require(ack["status"] == "relayed", "Stream not acknowledged")
                if not monitor:
                    continue
                require(ack["subscribers_reached"] >= 1, "Stream was not relayed")
                received = read(monitor)
                require(received["patient_id"] == pid and received["simulated"] is True
                        and all(received[k] == v for k, v in frame.items()),
                        "Mismatched patient or waveform")
            if not repeat:
                return


def visit(doctor, phone, pid, device, captured, sbp, dbp, seed, verify_stream=False,
          *, record_id=None, packet_id=None):
    from sensor.binary_packet import encode_packet

    record = doctor.post("/ehr/records", json={
        "patient_id": pid, "record_id": record_id, "measurement_timestamp": captured - 300,
        "source": "synthetic_demo",
        "structured_static": {"sbp": sbp, "dbp": dbp, "heart_rate": 73, "age": 54,
                              "sex": "M", "creatinine": 1.1, "total_chol": 176, "hdl": 55},
        "care_context": {"bp_source": "clinic_cuff", "symptoms": []},
    }).raise_for_status().json()
    require(record["status"] == "validated" and record["bp_prior_status"] == "eligible",
            "EHR prior ineligible")
    prior = doctor.post("/ehr/priors", json={
        "patient_id": pid, "record_id": record["record_id"],
    }).raise_for_status().json()
    require(prior["record_id"] == record["record_id"] and prior["quality"] > 0 and prior["mean"],
            "EHR prior unavailable")
    samples = signals(seed)
    if verify_stream:
        stream(doctor, phone, pid, samples)
    packet = encode_packet(samples["ecg"], samples["ppg"], patient_id=pid, device_id=device,
                           packet_id=packet_id or str(uuid.uuid4()), sample_rate_hz=RATE,
                           capture_start_us=int(captured * 1_000_000))
    digest = hashlib.sha256(packet).hexdigest()
    upload = phone.post("/sensor/uploads", content=packet, headers={
        "Content-Type": "application/octet-stream", "Idempotency-Key": "ctb1:" + digest,
    }).raise_for_status().json()
    require(upload["fusion_mode"] == "cardiosynx_prior_aware" and upload["plausible"], "Fusion failed")
    report = phone.get(f"/sensor/uploads/{upload['upload_id']}/report").raise_for_status().json()
    require(report["packet_sha256"] == digest, "Wrong capture in history")
    return samples, upload


def review(doctor, phone, pid, samples, upload):
    prefix = "/patients/" + pid + "/"

    def get(path, client=doctor):
        return client.get(prefix + path).raise_for_status().json()

    analysis = get("analysis")
    patient = get("reports", phone)
    require(patient["report"]["patient_summary"]["text"] and analysis["report"]["clinician_summary"]["text"],
            "Summaries unavailable")
    cuff = analysis["care_plan"]["latest_recorded_bp"]
    require(cuff["bp_source"] == "clinic_cuff" and (cuff["sbp"], cuff["dbp"]) == (120, 80),
            "Latest EHR cuff missing")
    baseline = get("charts/baseline")["metadata"]["baseline"]
    sim = doctor.post(prefix + "what-if", json={"changes": [
        {"parameter": "heart_rate", "mode": "change", "value": 5}
    ]}).raise_for_status().json()
    require(sim["baseline"]["pressures"] == baseline["pressures"]
            and abs(sim["pressure_delta_mmhg"]["SBP"]) > 0.1, "Incorrect scenario baseline or delta")
    chart = get("charts/" + sim["chart_id"])
    require(len(chart["series"]) == 2 and chart["series"][0]["y"] != chart["series"][1]["y"],
            "Missing chart comparison")
    doctor.post(prefix + "what-if/" + sim["scenario_id"] + "/promote", json={
        "share_with_patient": False, "share_with_cardiologist": True,
        "clinician_notes": "Synthetic demo only. Hypothetical change in heart rate."
    }).raise_for_status()
    dossier = get("cardiologist-dossier")
    require(len(dossier["promoted_scenarios"]) == 1 and not get("reports?ai=false", phone)["promoted_scenarios"],
            "Wrong scenario audience")
    require(get("analysis?ai=false")["twin_state"] == analysis["twin_state"], "Scenario changed patient state")
    pdf = doctor.get(prefix + "cardiologist-dossier/pdf?download=true").raise_for_status()
    require(pdf.content.startswith(b"%PDF-") and hashlib.sha256(pdf.content).hexdigest() ==
            pdf.headers["X-Content-SHA256"], "Invalid PDF")
    require(phone.get(prefix + "cardiologist-dossier/pdf").status_code == 403, "Patient could access dossier")
    for name, result in (("Patient", patient), ("Doctor", analysis), ("Scenario", sim), ("Dossier", dossier)):
        status = result["validation_status"]
        print(name, status["explanation_source"], status.get("explanation_model") or
              status.get("explanation_skip_reason", ""))
    data = {
        "signals": {key: values.tolist() for key, values in samples.items()},
        "rate": RATE, "cuff": [cuff["sbp"], cuff["dbp"]], "estimate": upload["pressures"],
        "baseline": baseline["pressures"], "scenario": sim["scenario"]["pressures"],
        "series": chart["series"], "source": sim["validation_status"]["explanation_source"],
        "patient": patient["report"]["patient_summary"]["text"],
        "doctor": analysis["report"]["clinician_summary"]["text"],
        "patientSource": patient["validation_status"]["explanation_source"],
        "doctorSource": analysis["validation_status"]["explanation_source"],
        "explanation": sim["explanation"],
        "pdf": base64.b64encode(pdf.content).decode("ascii"),
    }
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    (OUTPUT / "CardioSynX-demo.html").write_text(
        template.replace("__DEMO_DATA__", json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")),
        encoding="utf-8")
    (OUTPUT / "Synthetic-dossier.pdf").write_bytes(pdf.content)
    print("PASS - 3 visits with EHR priors, 150 live frames, CTB1 history, both summaries, "
          "comparison, promotion, unchanged twin and doctor PDF", flush=True)


@contextmanager
def local_server(tmp, *, port=0, allow_ai=False, web_root=None):
    # Override runtime settings before importing the application or running migrations.
    ai = "true" if allow_ai else "false"
    os.environ.update(
        DATABASE_URL="sqlite:///" + (tmp / "demo.sqlite").as_posix(),
        CARDIOTWIN_AUTH_REQUIRED="true", CARDIOTWIN_JWT_SECRET=secrets.token_urlsafe(48),
        CARDIOTWIN_API_KEY="", CARDIOTWIN_MODEL_DIR=str(ROOT), CARDIOTWIN_AUDIT_DIR="",
        CARDIOTWIN_UNPAIRED_TEST_HOSPITALS="", CARDIOTWIN_SLIM_MODE="true",
        CARDIOTWIN_INFERENCE_BACKEND="numpy", LLM_API_ENABLED=ai, CARDIOSYNX_AI_NARRATIVES=ai,
        CARDIOSYNX_ALLOW_LANGUAGE_PARSER="false", OLLAMA_ENABLED="false",
        OBJECT_STORE_ENDPOINT="", OBJECT_STORE_BUCKET="", OBS_ENDPOINT="", OBS_BUCKET="",
        SMS_PROVIDER="sandbox",
    )
    subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], check=True, cwd=ROOT)
    sys.path.insert(0, str(ROOT))
    from app.db import dispose
    from app.main import app
    from deployment.config import settings

    require(settings.auth_required and settings.database_url == os.environ["DATABASE_URL"],
            "Local isolation check failed")
    if web_root and (web_root / "index.html").is_file():
        from fastapi.staticfiles import StaticFiles

        # Only this private loopback process serves an optional Expo web export.
        app.mount("/", StaticFiles(directory=web_root, html=True), name="demo-web")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))
        url = "http://127.0.0.1:" + str(sock.getsockname()[1])
        server = uvicorn.Server(uvicorn.Config(app, log_level="error", access_log=False))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            for _ in range(300):
                if server.started or not thread.is_alive():
                    break
                time.sleep(0.05)
            require(server.started, "Demo server failed to start")
            yield url
        finally:
            server.should_exit = True
            thread.join(10)
            dispose()


def run(args, tmp):
    with local_server(tmp, port=0 if args.check else args.port, allow_ai=args.ai) as url:
        options = dict(base_url=url, timeout=95, trust_env=False)
        with httpx.Client(**options) as doctor, httpx.Client(**options) as phone:
            pid, device, doc_login, phone_login = setup(doctor, phone)
            captured = time.time() - 90
            for days, sbp, dbp, seed in [(14, 128, 84, 110), (7, 124, 82, 111), (0, 120, 80, 112)]:
                samples, upload = visit(doctor, phone, pid, device, captured - days * 86400,
                                        sbp, dbp, seed, verify_stream=days == 0)
            review(doctor, phone, pid, samples, upload)
            if not args.check:
                print("Local synthetic clinic", url, "\nDoctor login", *doc_login,
                      "\nPatient login", *phone_login, "\nReplaying the last capture. Ctrl+C to stop.", flush=True)
                stream(doctor, phone, pid, samples, repeat=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Exercise the loopback API once and exit")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--ai", action="store_true", help="Allow configured providers to explain synthetic facts")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory() as folder:
            run(parser.parse_args(), Path(folder))
    except KeyboardInterrupt:
        print("Stopped the local clinic.")
