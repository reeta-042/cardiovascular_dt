"""Tests for the Specialist Cardiologist Dossier endpoint (Tier 3 MoBayes)."""

from __future__ import annotations

import time
import unittest
import uuid

import numpy as np
from fastapi.testclient import TestClient

from app.db import session_scope
from app.main import app
from app.persistence_models import PatientRow
from app.security.rate_limit import reset_rate_limits
from app.store import store
from twin.state_schema import State


class CardiologistDossierApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def setUp(self):
        reset_rate_limits()

    def _register(self, label: str, account_type: str = "staff", hospital_name: str | None = None):
        suffix = uuid.uuid4().hex[:10]
        payload = {
            "email": f"{label}-{suffix}@hospital.org",
            "password": "SecurePassword123!",
            "full_name": f"Dr. {label.title()}",
            "account_type": account_type,
        }
        if hospital_name or account_type == "staff":
            payload["hospital_name"] = hospital_name or f"Cardiac Institute {suffix}"

        r = self.client.post("/auth/register", json=payload)
        self.assertEqual(r.status_code, 201, r.text)
        body = r.json()
        return body, {"Authorization": f"Bearer {body['access_token']}"}

    def test_cardiologist_dossier_full_profile(self):
        doctor, doc_headers = self._register("cardiologist")
        hospital_id = doctor["user"]["memberships"][0]["hospital_id"]
        doctor_id = doctor["user"]["id"]

        patient_id = f"cardio-pat-{uuid.uuid4().hex[:8]}"

        # 1. Create patient in hospital with doctor assignment and DOB/sex
        create_res = self.client.post(
            f"/hospitals/{hospital_id}/patients",
            headers=doc_headers,
            json={
                "patient_id": patient_id,
                "full_name": "Eleanor Vance",
                "consent_status": "granted",
                "date_of_birth": "1965-04-12",
                "sex": "female",
                "assigned_doctor_id": doctor_id,
            },
        )
        self.assertEqual(create_res.status_code, 201, create_res.text)

        # 2. Add EHR clinical records with lab panel (creatinine, lipids, history)
        with session_scope() as session:
            p_row = session.get(PatientRow, patient_id)
            self.assertIsNotNone(p_row)
            p_row.records = {
                "visit_001": {
                    "record_id": "visit_001",
                    "patient_id": patient_id,
                    "vitals": {"sbp": 155.0, "dbp": 92.0, "hr": 78.0},
                    "labs": {
                        "creatinine": 1.35,  # mg/dL -> triggers eGFR calculation
                        "total_chol": 220.0,
                        "hdl": 42.0,
                    },
                    "history": {"smoker": False, "diabetes": True},
                }
            }
            # Add observations with PTT features and daytime/nighttime timestamps
            now = time.time()
            p_row.observations = [
                {
                    "observation_id": "obs_day_1",
                    "timestamp": now - 3600 * 8,  # Daytime
                    "sbp": 158.0,
                    "dbp": 94.0,
                    "features": {"ptt_mean": 142.5},  # Stiffening indicator
                },
                {
                    "observation_id": "obs_night_1",
                    "timestamp": now - 3600 * 18,  # Nighttime
                    "sbp": 152.0,
                    "dbp": 90.0,
                    "features": {"ptt_mean": 145.0},
                },
            ]
            session.commit()

        # 3. Initialize patient digital twin state (stiff compliance C = 0.65)
        # theta = [R, C, HR, SV]
        stiff_theta = np.array([1.45, 0.65, 78.0, 72.0], dtype=np.float64)
        twin_state = State(
            patient_id=patient_id,
            theta_mean=stiff_theta,
            theta_cov=np.eye(4) * 0.05,
            last_updated=time.time(),
            model_version="cardiosynx.ckpt",
        )
        with session_scope() as session:
            p_row = session.get(PatientRow, patient_id)
            p_row.twin_state = twin_state.to_dict()
            session.commit()
        if hasattr(store, "_patient"):
            try:
                store._patient(patient_id)["twin_state"] = twin_state.to_dict()
            except TypeError:
                pass

        # 4. Create and promote a what-if simulation to the cardiologist
        what_if_res = self.client.post(
            f"/patients/{patient_id}/what-if",
            headers=doc_headers,
            json={
                "changes": [
                    {"parameter": "sbp", "mode": "set", "value": 130.0},
                    {"parameter": "dbp", "mode": "set", "value": 80.0},
                ]
            },
        )
        self.assertEqual(what_if_res.status_code, 200, what_if_res.text)
        scenario_id = what_if_res.json()["scenario_id"]

        promote_res = self.client.post(
            f"/patients/{patient_id}/what-if/{scenario_id}/promote",
            headers=doc_headers,
            json={
                "share_with_patient": False,
                "share_with_cardiologist": True,
                "clinician_notes": "Simulated goal BP response on dual therapy titration.",
            },
        )
        self.assertEqual(promote_res.status_code, 200, promote_res.text)

        # 5. Fetch the Cardiologist Consultation Dossier
        dossier_res = self.client.get(
            f"/patients/{patient_id}/cardiologist-dossier",
            headers=doc_headers,
        )
        self.assertEqual(dossier_res.status_code, 200, dossier_res.text)
        dossier = dossier_res.json()

        # Assert dossier metadata
        self.assertEqual(dossier["patient_id"], patient_id)
        self.assertEqual(dossier["hospital_id"], hospital_id)
        self.assertEqual(dossier["assigned_doctor"]["doctor_id"], doctor_id)
        self.assertEqual(dossier["dossier_version"], "cardiologist-tier3-v2")

        # Assert hemodynamics
        hemo = dossier["hemodynamics"]
        self.assertAlmostEqual(hemo["R_systemic_resistance"], 1.45, places=2)
        self.assertAlmostEqual(hemo["C_arterial_compliance"], 0.65, places=2)
        self.assertIn("SBP", hemo["pressures"])
        self.assertIn("DBP", hemo["pressures"])
        self.assertIsNone(hemo["estimated_tpri"])
        self.assertGreater(hemo["cardiac_output_l_per_min"], 3.0)

        # A latent number alone cannot establish arterial stiffening.
        vasc = dossier["vascular_compliance"]
        self.assertFalse(vasc["stiffening_alert"])
        self.assertIn("Unverified", vasc["category"])

        # Assert PTT dynamics
        ptt = dossier["ptt_dynamics"]
        self.assertTrue(ptt["available"])
        self.assertAlmostEqual(ptt["mean_ptt_ms"], 143.8, places=1)
        self.assertIn("pre-ejection", ptt["stiffness_indicator"])

        # Assert EHR correlates (renal CKD-EPI eGFR and ASCVD risk)
        renal = dossier["ehr_correlates"]["renal_markers"]
        self.assertEqual(renal["creatinine_mg_dl"], 1.35)
        self.assertIsNotNone(renal["egfr_ckd_epi_2021"])
        self.assertLess(renal["egfr_ckd_epi_2021"], 60.0)  # Age ~61 female, cr=1.35 has eGFR ~44-48
        self.assertTrue(renal["target_organ_alert"])

        # Assert promoted scenarios
        promoted = dossier["promoted_scenarios"]
        self.assertEqual(len(promoted), 1)
        self.assertEqual(promoted[0]["scenario_id"], scenario_id)
        self.assertIn("dual therapy", promoted[0]["clinician_notes"])

        # Assert clinical decision support
        cds = dossier["clinical_decision_support"]
        self.assertIn("HEARTS", cds["source"])
        self.assertGreater(len(cds["diagnostic_considerations"]), 0)
        self.assertGreater(len(cds["pharmacological_considerations"]), 0)

        # Assert specialist narrative
        narrative = dossier["specialist_consult_narrative"]
        self.assertIn("text", narrative)
        self.assertIn("CARDIOLOGY SPECIALIST CONSULTATION DOSSIER", narrative["text"])
        self.assertNotIn("Severe Arterial Stiffening", narrative["text"])
        self.assertEqual(narrative["text"].count("Confirm with a validated cuff"), 1)
        self.assertNotIn("Unconfirmed estimate", narrative["text"])
        self.assertEqual(dossier["hemodynamics"]["bp_category"], "Unconfirmed estimate")
        self.assertIn("care_plan", dossier)

    def test_dossier_requires_twin_state(self):
        doctor, doc_headers = self._register("cardiodoc2")
        hospital_id = doctor["user"]["memberships"][0]["hospital_id"]
        patient_id = f"pat-nostate-{uuid.uuid4().hex[:8]}"

        self.client.post(
            f"/hospitals/{hospital_id}/patients",
            headers=doc_headers,
            json={"patient_id": patient_id, "full_name": "No State", "consent_status": "granted"},
        )

        res = self.client.get(
            f"/patients/{patient_id}/cardiologist-dossier",
            headers=doc_headers,
        )
        self.assertEqual(res.status_code, 404, res.text)
        self.assertEqual(res.json()["error"]["code"], "twin_state_not_found")

    def test_dossier_unauthorized_access(self):
        doctor1, doc1_headers = self._register("doc1")
        hosp1 = doctor1["user"]["memberships"][0]["hospital_id"]
        doctor2, doc2_headers = self._register("doc2")

        patient_id = f"pat-unauth-{uuid.uuid4().hex[:8]}"
        self.client.post(
            f"/hospitals/{hosp1}/patients",
            headers=doc1_headers,
            json={"patient_id": patient_id, "full_name": "Private Pat"},
        )

        # doctor2 from another hospital attempts to view doctor1's patient dossier
        res = self.client.get(
            f"/patients/{patient_id}/cardiologist-dossier",
            headers=doc2_headers,
        )
        self.assertEqual(res.status_code, 403, res.text)
