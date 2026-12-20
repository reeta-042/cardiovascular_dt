"""Exercise the clinic journey with synthetic data. Run from the repository root.

Default: an isolated migrated SQLite database, ASGI and the slim NumPy path.
--demo-pdf PATH saves a synthetic clinician handover from that local test.
--render-synthetic: explicitly create test users and a private synthetic clinic
on the named Render service. Accounts and audit records persist. No notifications.
"""
import argparse
import hashlib
import json
import os
import secrets
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from urllib.parse import urlencode

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RENDER = "https://cardiovascular-dt.onrender.com"
ORIGIN = "https://demo.example.com"
NEW = [
    "/patients/{patient_id}/care-plan",
    "/patients/{patient_id}/assistant/check-in",
    "/sensor/uploads/{upload_id}/report",
    "/patients/{patient_id}/cardiologist-dossier/pdf/{digest}/acknowledge",
]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def packet(pid, did, captured, seed):
    from sensor.binary_packet import encode_packet
    from sensor.synthetic import build_synthetic_ecg_ppg

    ecg, ppg, _ = build_synthetic_ecg_ppg(1.12, 1.0, 74, 80, seed=seed)
    return encode_packet(ecg * 1000, ppg * 1000, patient_id=pid, device_id=did,
                         packet_id=str(uuid.uuid4()), sample_rate_hz=125,
                         capture_start_us=int(captured * 1_000_000))


def preview(client, pid, token, live):
    def connect(role):
        path = "/ws/telemetry/" + pid + "?" + urlencode({"role": role, "token": token})
        if live:
            from websockets.sync.client import connect as ws_connect
            return ws_connect(RENDER.replace("https:", "wss:") + path, open_timeout=20,
                              close_timeout=5)
        return client.websocket_connect(path)

    def receive(ws):
        return json.loads(ws.recv(timeout=12)) if live else ws.receive_json()

    with connect("subscriber") as doctor, connect("publisher") as phone:
        for ws in (doctor, phone):
            require(receive(ws)["type"] == "connected", "telemetry handshake")
        frame = {"type": "telemetry", "ecg": [0, 2, 0], "ppg": [0, 1, 0]}
        if live:
            phone.send(json.dumps(frame))
        else:
            phone.send_json(frame)
        require(receive(phone)["subscribers_reached"] >= 1, "no subscriber")
        sample = receive(doctor)
        require(sample["patient_id"] == pid and sample["ecg"] == frame["ecg"], "bad relay")


def clinic(client, live, tmp, demo_pdf=None):
    errors = []
    cleanup = []
    passed = []
    headers = {}
    test_id = uuid.uuid4().hex[:12]

    def call(step, method, path, expected=200, *, auth=None, **kw):
        extra = kw.pop("headers", {})
        h = {**(headers if auth is None else auth), **extra}
        r = client.request(method, path, headers=h, **kw)
        print(f"{step:32s} HTTP {r.status_code}", flush=True)
        if r.status_code != expected:
            try:
                code = r.json().get("error", {}).get("code", "unexpected response")
            except (ValueError, AttributeError):
                code = "non-JSON response"
            raise RuntimeError(f"{step}: expected {expected}, received {r.status_code} ({code})")
        passed.append(step)
        return r

    def post(step, path, payload, status=200, **kw):
        return call(step, "POST", path, status, json=payload, **kw).json()

    def get(step, path, **kw):
        return call(step, "GET", path, **kw).json()

    def register(role):
        body = {"account_type": role, "email": f"csx-demo-{role}-{test_id}@example.com",
                "password": "Cs9!" + secrets.token_urlsafe(25),
                "full_name": "Chidi (Synthetic)" if role == "patient" else "Demo clinician"}
        if role == "staff":
            body["hospital_name"] = "CardioSynx synthetic test " + test_id
        session = post(role + " registration", "/auth/register", body, 201, auth={})
        cleanup.append(("logout " + role, "POST", "/auth/logout",
                        {"json": {"refresh_token": session["refresh_token"]}, "auth": {}}))
        return session["user"], {"Authorization": "Bearer " + session["access_token"]}

    def optional(step, operation):
        try:
            operation()
        except Exception as exc:
            # Never log WebSocket URLs, user tokens, PDFs or response bodies.
            errors.append(step)
            print("FAILED", step, type(exc).__name__, getattr(getattr(exc, "response", None),
                                                               "status_code", ""))

    require(get("liveness", "/health/live")["status"] == "ok", "liveness")
    require(get("readiness", "/health/ready")["ready"], "readiness")
    paths = get("schema", "/openapi.json")["paths"]
    missing = [p for p in NEW if p not in paths]
    print("New routes present", 4 - len(missing), "of 4")
    if not live:
        require(not missing, "missing local routes")
    new = not missing
    try:
        staff, headers = register("staff")
        hid, doctor = staff["memberships"][0]["hospital_id"], staff["id"]
        hospital = f"/hospitals/{hid}"
        code = post("single-use clinic code", hospital + "/link-codes",
                    {"max_uses": 1, "ttl_days": 1}, 201)
        _, patient = register("patient")
        linked = post("patient claims code", "/users/link-hospital", {"code": code["code"]},
                      auth=patient)
        pid = linked["patient_id"]
        require(linked["hospital_id"] == hid, "wrong hospital")
        chart = f"/patients/{pid}"
        cleanup.append(("retire synthetic chart", "DELETE", chart, {}))
        call("doctor assignment", "PATCH", chart + "/assign-doctor", json={"doctor_id": doctor})
        post("derived data only", chart + "/consent",
             {"consent_status": "granted", "retention_policy": "derived_only"})
        dev = post("register kit", hospital + "/devices",
                   {"label": "Demo only", "model": "Simulated CTB1"}, 201)
        did = dev["device_id"]
        kit = "/devices/" + did
        cleanup.append(("revoke demo kit", "POST", kit + "/revoke", {}))
        post("pair kit", kit + "/pair", {"patient_id": pid})
        cleanup.append(("unpair demo kit", "POST", kit + "/unpair", {}))
        optional("telemetry", lambda: preview(client, pid, headers["Authorization"][7:], live))
        if "telemetry" not in errors:
            print("WebSocket frame relayed and acknowledged")
        anchor = time.time() - 120

        def upload(label, data):
            return call(label, "POST", "/sensor/uploads", 202, content=data, headers={
                "Content-Type": "application/octet-stream",
                "Idempotency-Key": "ctb1:" + hashlib.sha256(data).hexdigest()}).json()

        def show(label, item, mode):
            require(item.get("fusion_mode") == mode and item.get("plausible"), label + " mode")
            p = item["pressures"]
            print(label, mode, f"{p['SBP']:.1f}/{p['DBP']:.1f} mmHg", item.get("hr_bpm"), "bpm")

        first = packet(pid, did, anchor - 9 * 86400, 111)
        initial = upload("no cuff upload", first)
        show("Initial", initial, "sensor_only")
        repeated = upload("same CTB1 retry", first)
        require(repeated["duplicate"] and repeated["upload_id"] == initial["upload_id"],
                "duplicate upload")
        if new:
            require(get("initial twin", chart + "/analysis")["event_count"] == 1, "retry changed state")
        care = {"bp_source": "clinic_cuff", "symptoms": [], "pregnant_or_postpartum": False,
                "kidney_disease": False, "salty_seasoning": True, "dietary_restrictions": False,
                "agreed_goal": "reduce_salt"}
        for i, days in enumerate((7, 0)):
            body = {"patient_id": pid, "measurement_timestamp": anchor - days * 86400,
                    "structured_static": {"age": 54, "sex": "M", "heart_rate": 73,
                                          "sbp": 148 - 4*i, "dbp": 93 - i}}
            if new:
                body["care_context"] = care if not i else {**care, "previous_goal_progress": "partial"}
            saved = post("reviewed cuff intake", "/ehr/records", body, 201)
            require(saved["status"] == "validated", "prior not available")
            if new:
                require(saved["bp_prior_status"] == "eligible", "prior ineligible")
        current = packet(pid, did, anchor + 60, 112)
        visit = upload("after intake", current)
        show("Visit", visit, "cardiosynx_prior_aware")
        uid = visit["upload_id"]
        get("upload detail", f"/sensor/uploads/{uid}/result")
        if new:
            recalled = get("retrieve earlier report", f"/sensor/uploads/{initial['upload_id']}/report")
            require(recalled["packet_sha256"] == hashlib.sha256(first).hexdigest()
                    and recalled["pressures"] == initial["pressures"], "incorrect report")
        analysis = get("current chart", chart + "/analysis")
        summary = get("patient view", chart + "/reports", auth=patient)
        timeline = get("timeline", chart + "/timeline")
        require(timeline["count"] >= 4, "missing timeline entries")
        get("trend", chart + "/vitals/trends?window=30d")
        call("CSV", "GET", chart + "/timeline/csv")
        dashboard = get("clinician dashboard", hospital + "/triage?assigned_to_me=true")
        if new:
            plan = get("care plan", chart + "/care-plan")
            require(len(plan["trends"]["clinic_cuff"]["days"]) == 2, "cuff history")
            require(summary["care_plan"]["review"] == plan["review"], "patient review mismatch")
            row = next(p for p in dashboard["patients"] if p["patient_id"] == pid)
            require(row["review"] == plan["review"], "dashboard review mismatch")
            if live and "latest_clinic_cuff" not in row:
                require(row["reading_source"] == "clinic_cuff" and row["latest_sbp"] == 144,
                        "legacy dashboard mismatch")
            else:
                require(row["reading_source"] == "research_estimate"
                        and row["latest_sbp"] == visit["pressures"]["SBP"]
                        and row["latest_clinic_cuff"]["sbp"] == 144
                        and row["latest_recorded_bp"] == plan["latest_recorded_bp"],
                        "dashboard readings mismatch")
            print("Review", plan["review"], "events", analysis["event_count"])
            interview = chart + "/assistant/check-in"
            ask = post("start interview", interview, {"topic": "diet"}, auth=patient)
            require(ask["question"]["field"] == "symptoms", "warning screen")
            answer = post("answer interview", interview, {"topic": "diet", "age": 54,
                          "answers": care}, auth=patient)
            require(answer["decision"] == "discuss", "food discussion")
            require(post("safety interruption", interview, {"topic": "activity",
                    "answers": {"symptoms": ["chest_pain"]}})["decision"] == "urgent",
                    "warning symptoms missed")
        optional("agent", lambda: post("assistant current", chart + "/agent/request",
                                        {"text": "Show my latest blood pressure"}))

        def scenario():
            if not live:
                baseline = get("simulation baseline", chart + "/charts/baseline")["metadata"]["baseline"]
            sim = post("heart rate scenario", chart + "/what-if",
                       {"changes": [{"parameter": "heart_rate", "mode": "change", "value": 5}]})
            sid = sim["scenario_id"]
            bp = sim["baseline"]["pressures"]
            proposed = sim["scenario"]["pressures"]
            print("Simulation", sim.get("simulation_mode", "legacy"),
                  f"{bp['SBP']:.1f}/{bp['DBP']:.1f} -> {proposed['SBP']:.1f}/{proposed['DBP']:.1f}")
            overlay = get("overlay", chart + "/charts/" + sim["chart_id"])
            promotion = {"share_with_cardiologist": True, "clinician_notes": "Synthetic sensitivity check."}
            if not live:
                require(baseline["pressures"] == bp, "what-if baseline mismatch")
                require(overlay["metadata"]["simulation_mode"] == "forward", "chart mode")
                promotion["accepted_recommendations"] = [
                    "Review the recorded clinic readings alongside the sensor estimate.",
                    "Bring the blood pressure log to the follow-up visit.",
                ]
            post("share with clinician", chart + "/what-if/" + sid + "/promote",
                 promotion)
            if new:
                require(sim["simulation_mode"] == "forward" and
                        abs(sim["pressure_delta_mmhg"]["SBP"]) > 0.1, "forward sensitivity")
                target = post("fit target", chart + "/what-if", {"changes": [
                    {"parameter": "sbp", "value": 130}, {"parameter": "dbp", "value": 85}]})
                require(target["simulation_mode"] == "inverse_target", "inverse mode")
                require(get("unchanged twin", chart + "/analysis")["twin_state"] ==
                        analysis["twin_state"], "simulation changed chart")

        optional("simulation", scenario)

        def dossier():
            route = chart + "/cardiologist-dossier/pdf"
            r = call("PDF", "GET", route + "?ai=false", headers={"Origin": ORIGIN})
            require(r.content.startswith(b"%PDF-"), "PDF unavailable")
            if new:
                digest = hashlib.sha256(r.content).hexdigest()
                require(r.headers["X-Content-SHA256"] == digest, "digest mismatch")
                if not live:
                    require("x-content-sha256" in r.headers["access-control-expose-headers"].lower(),
                            "browser cannot read digest")
                post("assigned doctor receipt", route + "/" + digest + "/acknowledge", {})
                call("patient PDF exclusion", "GET", route, 403, auth=patient)

        optional("dossier", dossier)
        appt = post("schedule without reminder", chart + "/appointments",
                    {"follow_up_in_days": 7, "reason": "Synthetic visit", "auto_queue_reminder": False},
                    201)
        cleanup.append(("cancel demo appointment", "PATCH", "/appointments/" + appt["appointment_id"],
                        {"json": {"status": "cancelled"}}))
        require(not appt["queued_reminders"], "unexpected reminder")
        get("patient appointment", chart + "/appointments", auth=patient)
        if not live:
            referral = chart + "/cardiologist-dossier"
            details = get("review before export", referral)
            require(abs(details["next_appointment_at"] - appt["scheduled_at"]) < 0.0001,
                    "missing scheduled visit")
            require(len(details["accepted_recommendations"]) == 2, "missing clinician selections")
            download = call("save referral PDF", "GET", referral + "/pdf?download=true")
            require(download.headers["Content-Disposition"].startswith("attachment;")
                    and download.content.startswith(b"%PDF-")
                    and hashlib.sha256(download.content).hexdigest() == download.headers["X-Content-SHA256"],
                    "invalid download")
        if new:
            # Exercise the offline queue on a different capture following both prior visits.
            from sensor.offline import CaptureQueue, check_capture
            third = packet(pid, did, anchor + 90, 113)
            require(not check_capture(third)["repeat"], "offline quality")
            key = os.urandom(32)
            path = Path(tmp) / "gateway.sqlite"
            item = CaptureQueue(path, key).enqueue(third, patient_id=pid, device_id=did,
                                                   consent_granted=True)
            q = CaptureQueue(path, key)
            client.headers.update(headers)
            try:
                states = [r["state"] for r in q.sync_due(client)]
            finally:
                del client.headers["Authorization"]
            print("Restarted offline queue", states)
            require(q.report(item, patient_id=pid)["packet_sha256"] == hashlib.sha256(third).hexdigest(),
                    "offline sync mismatch")
        print("Synthetic clinical workflow finished.")
    finally:
        for step, method, path, args in reversed(cleanup):
            optional(step, partial(call, step, method, path, **args))
    print(len(passed), "HTTP checks and", len(errors), "failed sections.")
    require(not errors, ", ".join(errors))
    if not live and demo_pdf:
        with demo_pdf.open("xb") as output:
            output.write(download.content)
        print("Saved synthetic dossier", demo_pdf)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo-pdf", type=Path, help="Save the local synthetic dossier to a new PDF file.")
    mode.add_argument("--render-synthetic", action="store_true",
                        help="Create persistent synthetic staff/patient accounts on the former Render API.")
    args = parser.parse_args()
    live = args.render_synthetic
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp, ExitStack() as stack:
        if live:
            client = httpx.Client(base_url=RENDER, timeout=100, follow_redirects=False)
        else:
            os.environ.update(
                DATABASE_URL="sqlite:///" + (Path(tmp) / "clinic.sqlite").as_posix(),
                CARDIOTWIN_SLIM_MODE="true", CARDIOTWIN_INFERENCE_BACKEND="numpy",
                CARDIOTWIN_AUTH_REQUIRED="true", CARDIOTWIN_API_KEY="",
                CARDIOTWIN_JWT_SECRET=secrets.token_urlsafe(48), CARDIOTWIN_MODEL_DIR=str(ROOT),
                CARDIOTWIN_CORS_ORIGINS=ORIGIN, SMS_PROVIDER="sandbox", OLLAMA_ENABLED="false",
                LLM_API_ENABLED="false", CARDIOSYNX_ALLOW_LANGUAGE_PARSER="false",
                OBJECT_STORE_BUCKET="", OBJECT_STORE_ENDPOINT="",
            )
            subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=ROOT, check=True)
            from fastapi.testclient import TestClient

            from app.db import dispose
            from app.main import app
            stack.callback(dispose)
            client = TestClient(app, base_url="https://testserver", follow_redirects=False)
        clinic(stack.enter_context(client), live, tmp, args.demo_pdf)


if __name__ == "__main__":
    main()
