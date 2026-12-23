"""Create an isolated, reusable Wearable demo through the normal authenticated API.

--check uses the persistent local demo database and exits. --local also serves
it on loopback. --render creates a separate synthetic clinic on the app's host.
No existing test patient, hospital, physical wearable or phone number is used.
"""

import argparse
import hashlib
import json
import secrets
import sys
import time
import uuid
from contextlib import ExitStack, nullcontext
from pathlib import Path

import httpx
from demo_clinic import ROOT, local_server, require, signals, stream, visit

HOST = "https://cardiovascular-dt.onrender.com"
VISITS = [(14, 128, 84, 110), (7, 124, 82, 111), (0, 120, 80, 112)]
PRIVATE = ROOT / "secrets" / "wearable-clinic"


def persist(path: Path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temp.replace(path)


def new_account(role, tag):
    # Omit look-alike symbols for phone entry. Only generated credentials go to disk.
    chars = "abcdefghjkmnpqrstuvwxyz23456789"
    password = "Demo7-" + "".join(secrets.choice(chars) for _ in range(13))
    return {"email": f"{role}-{tag}@example.com", "password": password}


def account(client, role, path, state, sessions):
    credentials = state[role]
    key = role + "_id"
    if key not in state:
        profile = {**credentials, "account_type": role,
                   "full_name": "Wearable" if role == "patient" else "Demo Doctor"}
        if role == "staff":
            profile["hospital_name"] = "Wearable Demo Clinic (Synthetic)"
        created = client.post("/auth/register", json=profile)
        if created.status_code != 409:
            session = created.raise_for_status().json()
            state[key] = session["user"]["id"]
            persist(path, state)
            client.post("/auth/logout", json={"refresh_token": session["refresh_token"]}).raise_for_status()
    auth = client.post("/auth/login", json=credentials).raise_for_status().json()
    sessions.callback(logout, client, auth["refresh_token"])
    user = auth["user"]
    require(user["account_type"] == role and user["email"] == credentials["email"]
            and user["id"] == state.get(key, user["id"]), "Incorrect demo identity")
    state[key] = user["id"]
    persist(path, state)
    client.headers["Authorization"] = "Bearer " + auth["access_token"]
    return user


def logout(client, token):
    try:
        client.post("/auth/logout", json={"refresh_token": token}, timeout=8).raise_for_status()
    except httpx.HTTPError:
        print("Test session cleanup could not be verified.")


def setup(doctor, patient, path, state, sessions):
    staff = account(doctor, "staff", path, state, sessions)
    user = account(patient, "patient", path, state, sessions)
    pid = user["id"]
    require(len(staff["memberships"]) == 1, "Unexpected doctor memberships")
    hid = staff["memberships"][0]["hospital_id"]
    clinic = "/hospitals/" + hid
    chart = "/patients/" + pid
    if not user["memberships"] and not state.get("linked"):
        code = doctor.post(clinic + "/link-codes", json={
            "doctor_id": staff["id"], "ttl_days": 1, "max_uses": 1,
        }).raise_for_status().json()
        patient.post("/users/me/link-hospital", json={"code": code["code"]}).raise_for_status()
    person = patient.get(chart).raise_for_status().json()
    require(person["full_name"] == "Wearable" and person["patient_id"] == pid
            and person["hospital_id"] == hid and person["assigned_doctor_id"] == staff["id"],
            "Wrong demo patient or doctor")
    if not state.get("linked"):
        patient.post(chart + "/consent", json={"consent_status": "granted", "consent_version": "v1",
                                              "retention_policy": "derived_only"}).raise_for_status()
        state["linked"] = True
        persist(path, state)
    require(doctor.get(chart).raise_for_status().json()["consent_status"] == "granted",
            "Demo consent no longer active")
    device = state["device"]
    kits = doctor.get(clinic + "/devices").raise_for_status().json()
    if not kits and not state.get("paired"):
        doctor.post(clinic + "/devices", json={
            "device_id": device, "label": "Wearable simulator", "model": "Synthetic CTB1",
            "metadata": {"synthetic_test_only": True},
        }).raise_for_status()
    if not state.get("paired") and not patient.get(chart + "/devices").raise_for_status().json():
        patient.post(chart + "/devices/" + device + "/pair").raise_for_status()
    paired = patient.get(chart + "/devices").raise_for_status().json()
    require(any(d["device_id"] == device and d["patient_id"] == pid and d["status"] == "active"
                and not d.get("revoked_at") for d in paired), "Simulator is not paired")
    state["paired"] = True
    if "anchor" not in state:
        state["anchor"] = int(time.time()) - 90
    persist(path, state)
    return pid, chart, clinic


def dashboard(doctor, clinic, pid, report, cuff):
    board = doctor.get(clinic + "/triage?assigned_to_me=true").raise_for_status().json()
    row = next((r for r in board["patients"] if r["patient_id"] == pid), None)
    require(row and row["full_name"] == "Wearable", "Wearable missing from assigned triage")
    p = report["pressures"]
    require(row["reading_source"] == "research_estimate" and
            abs(row["latest_sbp"] - p["SBP"]) < 0.01 and abs(row["latest_dbp"] - p["DBP"]) < 0.01
            and abs(row["last_observation_time"] - report["capture_start_us"] / 1e6) < 0.01,
            "Doctor triage does not reflect the latest capture")
    latest = row["latest_clinic_cuff"]
    require((latest["sbp"], latest["dbp"]) == cuff, "Doctor triage lost the preceding cuff")
    print(f"Doctor triage {p['SBP']:.1f}/{p['DBP']:.1f} mmHg, HR {report['hr_bpm']:.1f}, "
          f"clinic cuff {cuff[0]}/{cuff[1]} mmHg", flush=True)


def seed(doctor, patient, path, state, pid, chart, clinic):
    for idx, (days, sbp, dbp, seed) in enumerate(VISITS):
        event = state["visits"][idx]
        if "upload" not in event:
            _, upload = visit(doctor, patient, pid, state["device"], state["anchor"] - days * 86400,
                              sbp, dbp, seed, record_id=event["record"], packet_id=event["packet"])
            event["upload"] = upload["upload_id"]
            persist(path, state)
        report = patient.get("/sensor/uploads/" + event["upload"] + "/report").raise_for_status().json()
        require(report["patient_id"] == pid and report["mode"] == "cardiosynx_prior_aware"
                and report["pressures"] and report["status"] == "ready", "Prior-aware capture missing")
        if not event.get("triage_checked") or idx == len(VISITS) - 1:
            dashboard(doctor, clinic, pid, report, (sbp, dbp))
            event["triage_checked"] = True
            persist(path, state)
    records = patient.get(chart + "/records").raise_for_status().json()["records"]
    uploads = patient.get(chart + "/sensor-uploads").raise_for_status().json()["uploads"]
    require({v["record"] for v in state["visits"]} <=
            {r["record_id"] for r in records if r["status"] == "validated"}, "Incomplete EHR history")
    require({v["upload"] for v in state["visits"]} <=
            {u["upload_id"] for u in uploads if u["status"] == "processed"}, "Incomplete capture history")
    print("Saved EHR records", len(records), "saved captures", len(uploads))


def verify(doctor, patient, path, state, chart):
    def view(suffix, client=doctor):
        return client.get(chart + "/" + suffix).raise_for_status().json()

    analysis = view("analysis?ai=false")
    summary = view("reports?ai=false", patient)
    require(analysis["report"]["clinician_summary"]["text"]
            and summary["report"]["patient_summary"]["text"], "Summaries unavailable")
    require(analysis["report"]["pressure"] == summary["report"]["pressure"], "Report mismatch")
    print("Both summaries available. Prognosis", analysis["prognosis"]["status"])
    baseline = view("charts/baseline")["metadata"]["baseline"]["pressures"]
    if not state.get("scenario"):
        result = doctor.post(chart + "/what-if?ai=false", json={
            "changes": [{"parameter": "heart_rate", "mode": "change", "value": 5}]
        }).raise_for_status().json()
        state["scenario"] = result["scenario_id"]
        persist(path, state)
    sid = state["scenario"]
    result = view("what-if/" + sid)["result"]
    lines = view("charts/" + sid)["series"]
    require(result["plausible"] and baseline == result["baseline"]["pressures"]
            and len(lines) == 2 and lines[0]["y"] != lines[1]["y"], "Incorrect what-if comparison")
    after = result["scenario"]["pressures"]
    print(f"HR +5 bpm, baseline {baseline['SBP']:.1f}/{baseline['DBP']:.1f}, "
          f"scenario {after['SBP']:.1f}/{after['DBP']:.1f} mmHg")
    promoted = view("what-if/promoted?for_cardiologist=true")
    if not state.get("promoted") and not any(item["scenario_id"] == sid for item in promoted):
        doctor.post(chart + "/what-if/" + sid + "/promote", json={
            "share_with_patient": False, "share_with_cardiologist": True,
            "clinician_notes": "Synthetic case. Heart rate increased by 5 bpm for comparison.",
        }).raise_for_status()
        state["promoted"] = True
        persist(path, state)
    dossier = view("cardiologist-dossier?ai=false")
    preview = dossier["waveform_preview"]
    require(preview and preview["ecg"] and preview["ppg"], "Missing saved ECG/PPG preview")
    require(any(p["scenario_id"] == sid for p in dossier["promoted_scenarios"])
            and not any(p["scenario_id"] == sid for p in view("reports?ai=false", patient)["promoted_scenarios"]),
            "Wrong promotion audience")
    require(view("analysis?ai=false")["twin_state"] == analysis["twin_state"], "Simulation changed saved data")
    pdf = doctor.get(chart + "/cardiologist-dossier/pdf?download=true&ai=false").raise_for_status()
    require(pdf.content.startswith(b"%PDF-") and hashlib.sha256(pdf.content).hexdigest()
            == pdf.headers["X-Content-SHA256"], "PDF verification failed")
    exported = view("export", patient)
    require(len(exported["records"]) >= 3 and len(exported["observations"]) >= 3, "Export incomplete")
    print("PASS consent, simulator pairing, EHR priors, doctor dashboard, both summaries, "
          "saved ECG/PPG, clinician-only comparison, PDF and patient export", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--render", action="store_true", help="Provision the hosted synthetic clinic")
    mode.add_argument("--check", action="store_true", help="Provision and verify the local clinic")
    mode.add_argument("--local", action="store_true", help="Run the persistent local clinic and replay")
    args = parser.parse_args()
    folder = PRIVATE / ("hosted" if args.render else "local")
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "accounts.json"
    web = ROOT / "artifacts" / "app-review" / "wearable-web"
    server = nullcontext(HOST) if args.render else local_server(
        folder, port=8765 if args.local else 0, web_root=web if args.local else None)
    with server as url, ExitStack() as stack:
        opts = dict(base_url=url, timeout=httpx.Timeout(110, connect=32), follow_redirects=False)
        doctor = stack.enter_context(httpx.Client(**opts))
        patient = stack.enter_context(httpx.Client(**opts))
        print("Checking", url, flush=True)
        require(doctor.get("/health/ready").raise_for_status().json()["ready"], "Backend not ready")
        if not path.exists():
            tag = secrets.token_hex(4)
            persist(path, {
                "patient": new_account("wearable", tag), "staff": new_account("doctor", tag),
                "device": str(uuid.uuid4()),
                "visits": [{"record": str(uuid.uuid4()), "packet": str(uuid.uuid4())} for _ in VISITS],
            })
        state = json.loads(path.read_text(encoding="utf-8"))
        pid, chart, clinic = setup(doctor, patient, path, state, stack)
        seed(doctor, patient, path, state, pid, chart, clinic)
        verify(doctor, patient, path, state, chart)
        if sys.stdout.isatty():
            for role in ("patient", "staff"):
                print(role, state[role]["email"], state[role]["password"])
        print("Private demo logins saved in", path.relative_to(ROOT), flush=True)
        if args.local:
            print("Replaying the latest synthetic recording. Press Ctrl+C to stop.", flush=True)
            stream(doctor, patient, pid, signals(VISITS[-1][-1]), repeat=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped.")
    except httpx.HTTPStatusError as exc:
        print(exc.request.method, exc.request.url.path, exc.response.status_code)
        raise SystemExit("The API rejected a demo step. Saved progress was retained.") from None
    except httpx.RequestError as exc:
        raise SystemExit(f"API connection failed ({type(exc).__name__}). Run again to resume.") from None
