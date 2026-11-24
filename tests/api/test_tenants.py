"""Hospital, membership, consent, and tenant-isolation API tests."""

from __future__ import annotations

import unittest
import uuid

from fastapi.testclient import TestClient

from app.main import app


class TenantApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def _register(self, label="admin"):
        suffix = uuid.uuid4().hex[:12]
        payload = {
            "email": f"{label}-{suffix}@example.com",
            "password": "StrongPass1",
            "full_name": label.title(),
            "hospital_name": f"Hospital {label} {suffix}",
        }
        r = self.client.post("/auth/register", json=payload)
        self.assertEqual(r.status_code, 201, r.text)
        body = r.json()
        return body, {"Authorization": f"Bearer {body['access_token']}"}

    def test_hospital_patient_consent_and_isolation(self):
        admin, admin_headers = self._register("admin")
        other, other_headers = self._register("other")
        hospital_id = admin["user"]["memberships"][0]["hospital_id"]
        self.assertNotEqual(hospital_id,
                            other["user"]["memberships"][0]["hospital_id"])

        created = self.client.post(
            f"/hospitals/{hospital_id}/patients",
            headers=admin_headers,
            json={"external_id": "MRN-1", "full_name": "Test Patient",
                  "consent_status": "granted",
                  "retention_policy": "raw_30d"})
        self.assertEqual(created.status_code, 201, created.text)
        patient_id = created.json()["patient_id"]
        self.assertEqual(created.json()["hospital_id"], hospital_id)

        self.assertEqual(self.client.get(
            f"/patients/{patient_id}", headers=admin_headers).status_code,
            200)
        self.assertEqual(self.client.get(
            f"/patients/{patient_id}", headers=other_headers).status_code,
            403)

        consent = self.client.post(
            f"/patients/{patient_id}/consent", headers=admin_headers,
            json={"consent_status": "withdrawn",
                  "retention_policy": "derived_only"})
        self.assertEqual(consent.status_code, 200, consent.text)
        self.assertEqual(consent.json()["consent_status"], "withdrawn")

        audit = self.client.get(f"/patients/{patient_id}/audit",
                                headers=admin_headers)
        self.assertEqual(audit.status_code, 200)
        kinds = {entry["kind"] for entry in audit.json()["entries"]}
        self.assertIn("patient_create", kinds)
        self.assertIn("consent_update", kinds)

    def test_membership_invitation_grants_scoped_access(self):
        admin, admin_headers = self._register("inviteadmin")
        member, member_headers = self._register("invitemember")
        hospital_id = admin["user"]["memberships"][0]["hospital_id"]
        patient = self.client.post(
            f"/hospitals/{hospital_id}/patients", headers=admin_headers,
            json={"full_name": "Scoped Patient"})
        self.assertEqual(patient.status_code, 201, patient.text)
        patient_id = patient.json()["patient_id"]
        self.assertEqual(self.client.get(
            f"/patients/{patient_id}", headers=member_headers).status_code,
            403)

        invited = self.client.post(
            f"/hospitals/{hospital_id}/members/invitations",
            headers=admin_headers,
            json={"email": member["user"]["email"], "role": "clinician"})
        self.assertEqual(invited.status_code, 201, invited.text)
        self.assertEqual(self.client.get(
            f"/patients/{patient_id}", headers=member_headers).status_code,
            200)

        updated = self.client.patch(
            f"/patients/{patient_id}", headers=member_headers,
            json={"external_id": "MRN-UPDATED"})
        self.assertEqual(updated.status_code, 200, updated.text)
        self.assertEqual(updated.json()["external_id"], "MRN-UPDATED")

    def test_patient_export_excludes_raw_material(self):
        admin, admin_headers = self._register("exportadmin")
        hospital_id = admin["user"]["memberships"][0]["hospital_id"]
        patient = self.client.post(
            f"/hospitals/{hospital_id}/patients", headers=admin_headers,
            json={"full_name": "Export Patient",
                  "consent_status": "granted"})
        patient_id = patient.json()["patient_id"]
        exported = self.client.get(f"/patients/{patient_id}/export",
                                   headers=admin_headers)
        self.assertEqual(exported.status_code, 200, exported.text)
        text = exported.text.lower()
        for forbidden in ('"ecg"', '"ppg"', '"raw_text"', '"document"'):
            self.assertNotIn(forbidden, text)


if __name__ == "__main__":
    unittest.main()
