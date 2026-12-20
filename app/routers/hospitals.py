"""Hospital, membership, and tenant-patient API."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query, Response

from app.security.principal import Principal, get_principal
from app.services import tenants
from app.tenant_models import (
    HospitalCreate,
    HospitalLinkCodeCreate,
    HospitalLinkCodeResponse,
    HospitalResponse,
    HospitalSettings,
    HospitalUpdate,
    MemberInvite,
    MemberResponse,
    MemberUpdate,
    PatientCreate,
    PatientListResponse,
    PatientResponse,
    PatientTriageResponse,
)

router = APIRouter(prefix="/hospitals", tags=["hospitals"])


@router.get("", response_model=list[HospitalResponse])
def hospitals(principal: Principal = Depends(get_principal)):
    return tenants.list_hospitals(principal)


@router.post("", status_code=201, response_model=HospitalResponse)
def create_hospital(payload: HospitalCreate,
                    principal: Principal = Depends(get_principal)):
    return tenants.create_hospital(principal, payload.name)


@router.get("/{hospital_id}", response_model=HospitalResponse)
def get_hospital(hospital_id: str,
                 principal: Principal = Depends(get_principal)):
    return tenants.get_hospital(principal, hospital_id)


@router.patch("/{hospital_id}", response_model=HospitalResponse)
def update_hospital(hospital_id: str, payload: HospitalUpdate,
                    principal: Principal = Depends(get_principal)):
    return tenants.update_hospital(principal, hospital_id,
                                   **payload.model_dump(exclude_none=True))


@router.get("/{hospital_id}/summary")
def summary(hospital_id: str,
            principal: Principal = Depends(get_principal)):
    return tenants.hospital_summary(principal, hospital_id)


@router.get("/{hospital_id}/settings")
def settings(hospital_id: str,
             principal: Principal = Depends(get_principal)):
    return tenants.get_hospital_settings(principal, hospital_id)


@router.patch("/{hospital_id}/settings")
def update_settings(hospital_id: str, payload: HospitalSettings,
                    principal: Principal = Depends(get_principal)):
    return tenants.update_hospital_settings(
        principal, hospital_id, payload.model_dump(exclude_none=True))


@router.get("/{hospital_id}/members", response_model=list[MemberResponse])
def members(hospital_id: str,
            principal: Principal = Depends(get_principal)):
    return tenants.list_members(principal, hospital_id)


@router.post("/{hospital_id}/members/invitations", status_code=201)
def invite_member(hospital_id: str, payload: MemberInvite,
                  principal: Principal = Depends(get_principal)):
    return tenants.invite_member(principal, hospital_id, payload.email,
                                 payload.role, payload.full_name)


@router.patch("/{hospital_id}/members/{user_id}")
def update_member(hospital_id: str, user_id: str,
                  payload: MemberUpdate,
                  principal: Principal = Depends(get_principal)):
    return tenants.update_member(principal, hospital_id, user_id,
                                 **payload.model_dump(exclude_none=True))


@router.delete("/{hospital_id}/members/{user_id}")
def delete_member(hospital_id: str, user_id: str,
                  principal: Principal = Depends(get_principal)):
    return tenants.delete_member(principal, hospital_id, user_id)


@router.get("/{hospital_id}/patients", response_model=PatientListResponse)
def patients(hospital_id: str, limit: int = Query(default=50, ge=1, le=200),
             offset: int = Query(default=0, ge=0),
             principal: Principal = Depends(get_principal)):
    return tenants.list_patients(principal, hospital_id, limit=limit,
                                 offset=offset)


@router.post("/{hospital_id}/patients", status_code=201,
             response_model=PatientResponse)
def create_patient(hospital_id: str, payload: PatientCreate,
                   principal: Principal = Depends(get_principal)):
    return tenants.create_patient(principal, hospital_id,
                                  **payload.model_dump(exclude_none=True))


@router.post("/{hospital_id}/link-codes", status_code=201,
             response_model=HospitalLinkCodeResponse)
def create_link_code(hospital_id: str, payload: HospitalLinkCodeCreate,
                     principal: Principal = Depends(get_principal)):
    return tenants.create_link_code(
        principal, hospital_id, doctor_id=payload.doctor_id,
        max_uses=payload.max_uses, ttl_days=payload.ttl_days or 7)


@router.get("/{hospital_id}/link-codes",
            response_model=list[HospitalLinkCodeResponse])
def list_link_codes(hospital_id: str,
                    principal: Principal = Depends(get_principal)):
    return tenants.list_link_codes(principal, hospital_id)


@router.delete("/{hospital_id}/link-codes/{code_id}")
def revoke_link_code(hospital_id: str, code_id: str,
                     principal: Principal = Depends(get_principal)):
    return tenants.revoke_link_code(principal, hospital_id, code_id)


@router.get("/{hospital_id}/triage", response_model=PatientTriageResponse)
def triage(hospital_id: str, response: Response,
           doctor_id: Optional[str] = Query(default=None),
           assigned_to_me: bool = Query(default=False),
           risk_category: Optional[str] = Query(default=None),
           alert_only: bool = Query(default=False),
           limit: int = Query(default=50, ge=1, le=200),
           offset: int = Query(default=0, ge=0),
           principal: Principal = Depends(get_principal)):
    response.headers["Cache-Control"] = "private, no-store"
    return tenants.hospital_triage(
        principal, hospital_id, doctor_id=doctor_id,
        assigned_to_me=assigned_to_me, risk_category=risk_category,
        alert_only=alert_only, limit=limit, offset=offset)

