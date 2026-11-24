"""Authentication, session, and account API tests."""

from __future__ import annotations

import unittest
import uuid

from fastapi.testclient import TestClient

from app.db import session_scope
from app.main import app
from app.persistence_models import UserRow
from app.security.rate_limit import reset_rate_limits
from deployment.config import settings

PASSWORD = "correct-horse-123"


class AuthApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def setUp(self):
        reset_rate_limits()

    def _email(self) -> str:
        return f"user-{uuid.uuid4().hex[:12]}@example.com"

    def _register(self, email=None, password=PASSWORD, **extra):
        body = {"email": email or self._email(), "password": password}
        body.update(extra)
        return self.client.post("/auth/register", json=body)

    def test_register_login_and_profile(self):
        email = self._email()
        reg = self._register(email, full_name="Test User",
                             hospital_name="Test Hospital")
        self.assertEqual(reg.status_code, 201, reg.text)
        body = reg.json()
        self.assertEqual(body["token_type"], "bearer")
        self.assertGreater(body["expires_in"], 0)
        self.assertTrue(body["refresh_token"])
        self.assertEqual(body["user"]["email"], email)
        self.assertEqual(body["user"]["roles"], ["hospital_admin"])
        self.assertEqual(body["user"]["memberships"][0]["hospital_name"],
                         "Test Hospital")

        token = body["access_token"]
        me = self.client.get("/users/me",
                             headers={"Authorization": f"Bearer {token}"})
        self.assertEqual(me.status_code, 200)
        self.assertEqual(me.json()["email"], email)

        login = self.client.post("/auth/login",
                                 json={"email": email, "password": PASSWORD})
        self.assertEqual(login.status_code, 200)
        self.assertNotEqual(login.json()["refresh_token"],
                            body["refresh_token"])

    def test_password_is_argon2_hashed(self):
        email = self._email()
        self.assertEqual(self._register(email).status_code, 201)
        with session_scope() as session:
            user = session.query(UserRow).filter_by(
                email_normalized=email).one()
            self.assertTrue(user.password_hash.startswith("$argon2id$"))
            self.assertNotIn(PASSWORD, user.password_hash)

    def test_duplicate_registration_is_rejected(self):
        email = self._email()
        self.assertEqual(self._register(email).status_code, 201)
        duplicate = self._register(email)
        self.assertEqual(duplicate.status_code, 409)
        self.assertEqual(duplicate.json()["error"]["stage"], "auth")

    def test_invalid_credentials_are_generic(self):
        email = self._email()
        self.assertEqual(self._register(email).status_code, 201)
        wrong = self.client.post("/auth/login",
                                 json={"email": email, "password": "wrong-pass-1"})
        self.assertEqual(wrong.status_code, 401)
        missing = self.client.post(
            "/auth/login",
            json={"email": f"missing-{uuid.uuid4().hex}@example.com",
                  "password": PASSWORD})
        self.assertEqual(missing.status_code, 401)
        self.assertEqual(wrong.json()["error"]["code"],
                         missing.json()["error"]["code"])

    def test_patient_cannot_create_hospital(self):
        response = self._register(account_type="patient",
                                  hospital_name="Not Allowed")
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["error"]["code"],
                         "patient_cannot_create_hospital")

        patient = self._register(account_type="patient")
        self.assertEqual(patient.status_code, 201, patient.text)
        self.assertIn("patient", patient.json()["user"]["roles"])

    def test_weak_password_rejected(self):
        response = self._register(password="short")
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["error"]["code"], "weak_password")

    def test_refresh_rotation_and_reuse_detection(self):
        reg = self._register().json()
        refresh_token = reg["refresh_token"]
        first = self.client.post("/auth/refresh",
                                 json={"refresh_token": refresh_token})
        self.assertEqual(first.status_code, 200)
        rotated = first.json()["refresh_token"]
        self.assertNotEqual(rotated, refresh_token)

        reused = self.client.post("/auth/refresh",
                                  json={"refresh_token": refresh_token})
        self.assertEqual(reused.status_code, 401)
        self.assertEqual(reused.json()["error"]["code"],
                         "token_reuse_detected")

        # Reuse detection revokes the whole token family, including the
        # rotated token and its access token.
        after = self.client.post("/auth/refresh",
                                 json={"refresh_token": rotated})
        self.assertEqual(after.status_code, 401)
        access = first.json()["access_token"]
        denied = self.client.get("/users/me",
                                 headers={"Authorization": f"Bearer {access}"})
        self.assertEqual(denied.status_code, 401)

    def test_logout_revokes_refresh_family(self):
        reg = self._register().json()
        self.assertEqual(self.client.post(
            "/auth/logout",
            json={"refresh_token": reg["refresh_token"]}).status_code, 200)
        again = self.client.post("/auth/refresh",
                                 json={"refresh_token": reg["refresh_token"]})
        self.assertEqual(again.status_code, 401)

    def test_sessions_list_and_revoke(self):
        reg = self._register().json()
        token = reg["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        listing = self.client.get("/auth/sessions", headers=headers)
        self.assertEqual(listing.status_code, 200)
        sessions = listing.json()["sessions"]
        self.assertEqual(len(sessions), 1)
        session_id = sessions[0]["id"]
        self.assertTrue(sessions[0]["active"])

        revoked = self.client.delete(f"/auth/sessions/{session_id}",
                                     headers=headers)
        self.assertEqual(revoked.status_code, 200)
        self.assertFalse(revoked.json()["active"])
        self.assertEqual(self.client.get(
            "/users/me", headers=headers).status_code, 401)

    def test_password_reset_flow(self):
        email = self._email()
        reg = self._register(email).json()
        old_token = reg["access_token"]
        original = settings.expose_reset_token
        object.__setattr__(settings, "expose_reset_token", True)
        try:
            request = self.client.post("/auth/password/reset/request",
                                       json={"email": email})
            self.assertEqual(request.status_code, 200)
            reset_token = request.json()["reset_token"]
            confirm = self.client.post(
                "/auth/password/reset/confirm",
                json={"token": reset_token,
                      "new_password": "new-password-456"})
            self.assertEqual(confirm.status_code, 200)
        finally:
            object.__setattr__(settings, "expose_reset_token", original)

        self.assertEqual(self.client.post(
            "/auth/login",
            json={"email": email, "password": PASSWORD}).status_code, 401)
        self.assertEqual(self.client.post(
            "/auth/login",
            json={"email": email,
                  "password": "new-password-456"}).status_code, 200)
        self.assertEqual(self.client.get(
            "/users/me",
            headers={"Authorization": f"Bearer {old_token}"}).status_code, 401)

    def test_password_reset_is_enumeration_resistant(self):
        known = self._email()
        self.assertEqual(self._register(known).status_code, 201)
        for email in (known, f"absent-{uuid.uuid4().hex}@example.com"):
            response = self.client.post("/auth/password/reset/request",
                                        json={"email": email})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(
                response.json()["message"],
                "If that address exists, a reset link has been issued.")

    def test_users_me_requires_user_session(self):
        self.assertEqual(self.client.get("/users/me").status_code, 401)
        original = settings.api_key
        object.__setattr__(settings, "api_key", "service-secret")
        try:
            response = self.client.get(
                "/users/me", headers={"X-API-Key": "service-secret"})
            self.assertEqual(response.status_code, 401)
        finally:
            object.__setattr__(settings, "api_key", original)

    def test_unknown_session_cannot_be_deleted(self):
        reg = self._register().json()
        headers = {"Authorization": f"Bearer {reg['access_token']}"}
        response = self.client.delete(
            f"/auth/sessions/{uuid.uuid4()}", headers=headers)
        self.assertEqual(response.status_code, 404)

    def test_login_rate_limit(self):
        email = self._email()
        self.assertEqual(self._register(email).status_code, 201)
        codes = []
        for _ in range(settings.login_rate_limit_per_minute + 2):
            response = self.client.post(
                "/auth/login", json={"email": email, "password": "wrong-pass-1"})
            codes.append(response.status_code)
        self.assertIn(429, codes)
        self.assertEqual(codes.count(429), 2)


if __name__ == "__main__":
    unittest.main()
