"""Tests for hospital link-code pairing, doctor assignment, and patient triage."""

from __future__ import annotations

import time
import unittest
import uuid

from fastapi.testclient import TestClient

from app.db import session_scope
from app.main import app
from app.persistence_models import PatientRow
from app.security.rate_limit import reset_rate_limits


class LinkCodesAndTriageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def setUp(self):
        reset_rate_limits()

    def _register(self, label: str, account_type: str = "staff", hospital_name: str | None = None):
        suffix = uuid.uuid4().hex[:12]
        payload = {
            "email": f"{label}-{suffix}@example.com",
            "password": "StrongPassword123!",
            "full_name": label.title(),
            "account_type": account_type,
        }
        if hospital_name or account_type == "staff":
            payload["hospital_name"] = hospital_name or f"Hospital {label} {suffix}"

        r = self.client.post("/auth/register", json=payload)
        self.assertEqual(r.status_code, 201, r.text)
        body = r.json()
        return body, {"Authorization": f"Bearer {body['access_token']}"}

    def test_link_code_creation_revocation_and_claiming(self):
        admin, admin_headers = self._register("hospadmin")
        hospital_id = admin["user"]["memberships"][0]["hospital_id"]
        admin_id = admin["user"]["id"]

        # 1. Admin creates a single-use link code assigned to themselves as the doctor
        create_res = self.client.post(
            f"/hospitals/{hospital_id}/link-codes",
            headers=admin_headers,
            json={"doctor_id": admin_id, "max_uses": 1, "ttl_days": 7},
        )
        self.assertEqual(create_res.status_code, 201, create_res.text)
        code_data = create_res.json()
        code_str = code_data["code"]
        code_id = code_data["code_id"]
        self.assertTrue(code_str.startswith("CT-"))
        self.assertIn(code_str, code_data["qr_payload"])
        self.assertEqual(code_data["doctor_id"], admin_id)
        self.assertEqual(code_data["use_count"], 0)

        # 2. List link codes
        list_res = self.client.get(f"/hospitals/{hospital_id}/link-codes", headers=admin_headers)
        self.assertEqual(list_res.status_code, 200)
        codes = list_res.json()
        self.assertTrue(any(c["code_id"] == code_id for c in codes))

        # 3. Patient registers independently (no hospital)
        patient_user, patient_headers = self._register("patient1", account_type="patient")
        patient_id = patient_user["user"]["id"]
        self.assertEqual(len(patient_user["user"]["memberships"]), 0)

        # 4. Patient claims link code
        claim_res = self.client.post(
            "/users/link-hospital",
            headers=patient_headers,
            json={"code": code_str},
        )
        self.assertEqual(claim_res.status_code, 200, claim_res.text)
        claim_data = claim_res.json()
        self.assertEqual(claim_data["status"], "linked")
        self.assertEqual(claim_data["hospital_id"], hospital_id)
        self.assertEqual(claim_data["assigned_doctor_id"], admin_id)

        # Verify patient record now exists and is linked
        pat_check = self.client.get(f"/patients/{patient_id}", headers=admin_headers)
        self.assertEqual(pat_check.status_code, 200)
        self.assertEqual(pat_check.json()["hospital_id"], hospital_id)
        self.assertEqual(pat_check.json()["assigned_doctor_id"], admin_id)

        # 5. Claiming single-use code again fails (code_exhausted)
        other_patient, other_headers = self._register("patient2", account_type="patient")
        claim_again = self.client.post(
            "/users/link-hospital",
            headers=other_headers,
            json={"code": code_str},
        )
        self.assertEqual(claim_again.status_code, 410, claim_again.text)
        self.assertIn("exhausted", claim_again.text.lower())

        # 6. Revoking a code works and blocks further claims
        multi_code_res = self.client.post(
            f"/hospitals/{hospital_id}/link-codes",
            headers=admin_headers,
            json={"max_uses": 5, "ttl_days": 1},
        )
        self.assertEqual(multi_code_res.status_code, 201)
        multi_code = multi_code_res.json()["code"]
        multi_code_id = multi_code_res.json()["code_id"]

        del_res = self.client.delete(f"/hospitals/{hospital_id}/link-codes/{multi_code_id}", headers=admin_headers)
        self.assertEqual(del_res.status_code, 200)

        claim_revoked = self.client.post(
            "/users/link-hospital",
            headers=other_headers,
            json={"code": multi_code},
        )
        self.assertEqual(claim_revoked.status_code, 410)
        self.assertIn("revoked", claim_revoked.text.lower())

    def test_doctor_assignment_and_reassignment(self):
        admin, admin_headers = self._register("assignadmin")
        hospital_id = admin["user"]["memberships"][0]["hospital_id"]

        # Invite a clinician
        clinician, clinician_headers = self._register("docmember")
        clinician_id = clinician["user"]["id"]
        inv = self.client.post(
            f"/hospitals/{hospital_id}/members/invitations",
            headers=admin_headers,
            json={"email": clinician["user"]["email"], "role": "clinician"},
        )
        self.assertEqual(inv.status_code, 201)

        # Create patient
        pat_res = self.client.post(
            f"/hospitals/{hospital_id}/patients",
            headers=admin_headers,
            json={"full_name": "Unassigned Patient"},
        )
        self.assertEqual(pat_res.status_code, 201)
        patient_id = pat_res.json()["patient_id"]
        self.assertIsNone(pat_res.json()["assigned_doctor_id"])

        # Assign to clinician
        assign_res = self.client.patch(
            f"/patients/{patient_id}/assign-doctor",
            headers=admin_headers,
            json={"doctor_id": clinician_id},
        )
        self.assertEqual(assign_res.status_code, 200, assign_res.text)
        self.assertEqual(assign_res.json()["assigned_doctor_id"], clinician_id)

        # Unassign doctor
        unassign_res = self.client.patch(
            f"/patients/{patient_id}/assign-doctor",
            headers=admin_headers,
            json={"doctor_id": None},
        )
        self.assertEqual(unassign_res.status_code, 200)
        self.assertIsNone(unassign_res.json()["assigned_doctor_id"])

    def test_hospital_triage_dashboard_and_emergency_alerts(self):
        admin, admin_headers = self._register("triageadmin")
        hospital_id = admin["user"]["memberships"][0]["hospital_id"]
        admin_id = admin["user"]["id"]

        # Create 3 patients with different clinical pressure profiles
        # Patient 1: Hypertensive Crisis (SBP 185, DBP 125)
        p1 = self.client.post(
            f"/hospitals/{hospital_id}/patients",
            headers=admin_headers,
            json={"full_name": "Crisis Patient", "assigned_doctor_id": admin_id},
        ).json()["patient_id"]

        # Patient 2: Stage 1 (SBP 134, DBP 84)
        p2 = self.client.post(
            f"/hospitals/{hospital_id}/patients",
            headers=admin_headers,
            json={"full_name": "Stage 1 Patient", "assigned_doctor_id": admin_id},
        ).json()["patient_id"]

        # Patient 3: Normal with Tachycardia alert (SBP 115, DBP 75, HR 128)
        p3 = self.client.post(
            f"/hospitals/{hospital_id}/patients",
            headers=admin_headers,
            json={"full_name": "Tachycardia Patient"},
        ).json()["patient_id"]

        # Triage categories must be based on measured clinic BP, never the estimate.
        now = time.time()
        for pid, sbp, dbp, hr in ((p1, 185, 125, 78), (p2, 134, 84, 70), (p3, 115, 75, 128)):
            result = self.client.post("/ehr/records", headers=admin_headers, json={
                "patient_id": pid, "measurement_timestamp": now,
                "structured_static": {"sbp": sbp, "dbp": dbp, "heart_rate": hr,
                                      "age": 57, "sex": "M"},
                "care_context": {"bp_source": "clinic_cuff", "pregnant_or_postpartum": False}})
            self.assertEqual(result.status_code, 201, result.text)
        p4 = self.client.post(f"/hospitals/{hospital_id}/patients", headers=admin_headers,
                              json={"full_name": "Estimate only"}).json()["patient_id"]
        with session_scope() as session:
            session.get(PatientRow, p4).last_report = {
                "generated_from_timestamp": now,
                "pressure": {"SBP": {"value": 185.0}, "DBP": {"value": 125.0}}}

        # 1. Fetch full triage list
        triage_res = self.client.get(f"/hospitals/{hospital_id}/triage", headers=admin_headers)
        self.assertEqual(triage_res.status_code, 200, triage_res.text)
        triage_data = triage_res.json()

        self.assertEqual(triage_data["total_patients"], 4)
        by_id = {p["patient_id"]: p for p in triage_data["patients"]}
        self.assertEqual(by_id[p1]["reading_source"], "clinic_cuff")
        self.assertEqual(by_id[p4]["reading_source"], "research_estimate")
        self.assertFalse(by_id[p4]["has_emergency_alert"])
        self.assertEqual(by_id[p4]["risk_category"], "Unknown")
        self.assertEqual(triage_data["crisis_count"], 1)
        self.assertEqual(triage_data["stage_1_count"], 1)
        self.assertEqual(triage_data["normal_count"], 1)
        # Emergency alerts: Crisis (P1) + Tachycardia (P3) = 2
        self.assertEqual(triage_data["emergency_alert_count"], 2)

        # 2. Filter by alert_only=true
        alert_res = self.client.get(f"/hospitals/{hospital_id}/triage?alert_only=true", headers=admin_headers)
        self.assertEqual(alert_res.status_code, 200)
        alerts_list = alert_res.json()["patients"]
        self.assertEqual(len(alerts_list), 2)
        alert_ids = {p["patient_id"] for p in alerts_list}
        self.assertIn(p1, alert_ids)
        self.assertIn(p3, alert_ids)

        # 3. Filter by assigned_to_me=true
        my_res = self.client.get(f"/hospitals/{hospital_id}/triage?assigned_to_me=true", headers=admin_headers)
        self.assertEqual(my_res.status_code, 200)
        my_list = my_res.json()["patients"]
        self.assertEqual(len(my_list), 2)
        my_ids = {p["patient_id"] for p in my_list}
        self.assertIn(p1, my_ids)
        self.assertIn(p2, my_ids)
        self.assertNotIn(p3, my_ids)

        # 4. Filter by risk_category=crisis
        crisis_res = self.client.get(f"/hospitals/{hospital_id}/triage?risk_category=crisis", headers=admin_headers)
        self.assertEqual(crisis_res.status_code, 200)
        crisis_list = crisis_res.json()["patients"]
        self.assertEqual(len(crisis_list), 1)
        self.assertEqual(crisis_list[0]["patient_id"], p1)
        self.assertEqual(crisis_list[0]["risk_category"], "Crisis")
        self.assertTrue(crisis_list[0]["has_emergency_alert"])
        for name, pid in (("Hypertensive Crisis", p1), ("Hypertension Stage 1", p2),
                          ("stage_1", p2), ("Normal", p3), ("Unknown", p4)):
            with self.subTest(filter=name):
                filtered = self.client.get(f"/hospitals/{hospital_id}/triage",
                                           params={"risk_category": name}, headers=admin_headers)
                self.assertEqual([item["patient_id"] for item in filtered.json()["patients"]],
                                 [pid])
        self.client.post("/ehr/records", headers=admin_headers, json={
            "patient_id": p4, "care_context": {"symptoms": ["chest_pain"]}})
        updated = self.client.get(f"/hospitals/{hospital_id}/triage?alert_only=true",
                                  headers=admin_headers).json()["patients"]
        self.assertEqual(next(p["review"] for p in updated if p["patient_id"] == p4),
                         "emergency_symptoms")


if __name__ == "__main__":
    unittest.main()
