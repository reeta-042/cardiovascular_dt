"""Authenticated account/profile endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.auth_models import UpdateUserRequest, UserResponse
from app.security.principal import Principal, require_user_principal
from app.services import identity, tenants
from app.tenant_models import ClaimHospitalCodeRequest, ClaimHospitalCodeResponse

router = APIRouter(prefix="/users", tags=["users"])


@router.get("/me", response_model=UserResponse)
def get_me(principal: Principal = Depends(require_user_principal)):
    return identity.get_user(principal.user_id)


@router.patch("/me", response_model=UserResponse)
def update_me(payload: UpdateUserRequest,
              principal: Principal = Depends(require_user_principal)):
    return identity.update_user(
        principal.user_id, full_name=payload.full_name)


@router.post("/link-hospital", response_model=ClaimHospitalCodeResponse)
@router.post("/me/link-hospital", response_model=ClaimHospitalCodeResponse)
def link_hospital(payload: ClaimHospitalCodeRequest,
                  principal: Principal = Depends(require_user_principal)):
    return tenants.claim_link_code(principal, payload.code)

