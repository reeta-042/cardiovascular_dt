"""Patient-scoped API: profile, consent, records, audit, export."""

from __future__ import annotations

import re

from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response

from app.security.principal import Principal, get_principal
from app.services import dossier, tenants, uploads
from app.tenant_models import (
    AccessGrantCreate,
    AccessGrantResponse,
    AssignDoctorRequest,
    ConsentResponse,
    ConsentUpdate,
    PatientResponse,
    PatientUpdate,
)

router = APIRouter(prefix="/patients", tags=["patients"])


@router.get("/{patient_id}", response_model=PatientResponse)
def get_patient(patient_id: str,
                principal: Principal = Depends(get_principal)):
    return tenants.get_patient(principal, patient_id)


@router.patch("/{patient_id}", response_model=PatientResponse)
def update_patient(patient_id: str, payload: PatientUpdate,
                   principal: Principal = Depends(get_principal)):
    return tenants.update_patient(principal, patient_id,
                                  **payload.model_dump(exclude_none=True))


@router.patch("/{patient_id}/assign-doctor", response_model=PatientResponse)
def assign_doctor(patient_id: str, payload: AssignDoctorRequest,
                  principal: Principal = Depends(get_principal)):
    return tenants.assign_patient_doctor(
        principal, patient_id, doctor_id=payload.doctor_id)


@router.delete("/{patient_id}")
def delete_patient(patient_id: str,
                   principal: Principal = Depends(get_principal)):
    return tenants.delete_patient(principal, patient_id)


@router.post("/{patient_id}/consent", response_model=ConsentResponse)
def update_consent(patient_id: str, payload: ConsentUpdate,
                   principal: Principal = Depends(get_principal)):
    return tenants.update_consent(principal, patient_id,
                                  **payload.model_dump(exclude_none=True))


@router.get("/{patient_id}/records")
def records(patient_id: str,
            limit: int = Query(default=50, ge=1, le=200),
            offset: int = Query(default=0, ge=0),
            principal: Principal = Depends(get_principal)):
    return tenants.patient_records(principal, patient_id, limit=limit,
                                   offset=offset)


@router.get("/{patient_id}/observations")
def observations(patient_id: str,
                 limit: int = Query(default=50, ge=1, le=200),
                 offset: int = Query(default=0, ge=0),
                 principal: Principal = Depends(get_principal)):
    return tenants.patient_observations(principal, patient_id, limit=limit,
                                        offset=offset)


@router.get("/{patient_id}/vitals/trends")
def vitals_trends(patient_id: str,
                  window: str = Query(default="7d", pattern="^(24h|7d|30d)$"),
                  resolution: str = Query(default="daily", pattern="^(hourly|daily)$"),
                  principal: Principal = Depends(get_principal)):
    from app.services import telemetry
    return telemetry.get_patient_trends(principal, patient_id,
                                        window=window,
                                        resolution=resolution)


@router.get("/{patient_id}/timeline")
def timeline(patient_id: str,
             limit: int = Query(default=200, ge=1, le=1000),
             principal: Principal = Depends(get_principal)):
    from app.services import telemetry
    return telemetry.get_patient_timeline(principal, patient_id, limit=limit)


@router.get("/{patient_id}/timeline/csv")
def timeline_csv(patient_id: str,
                 limit: int = Query(default=200, ge=1, le=1000),
                 principal: Principal = Depends(get_principal)):
    from app.services import telemetry
    data = telemetry.get_patient_timeline(principal, patient_id, limit=limit)
    csv_body = telemetry.format_timeline_csv(data)
    safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", patient_id)[:64] or "patient"
    return Response(
        content=csv_body,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="cardiosynx_timeline_{safe_id}.csv"',
        },
    )


@router.get("/{patient_id}/reports")
def reports(patient_id: str,
            principal: Principal = Depends(get_principal)):
    return tenants.patient_reports(principal, patient_id)


@router.get("/{patient_id}/cardiologist-dossier")
def cardiologist_dossier(patient_id: str,
                         ai: bool = Query(default=True),
                         principal: Principal = Depends(get_principal)):
    return dossier.build_cardiologist_dossier(principal, patient_id, use_ai=ai)


@router.get("/{patient_id}/cardiologist-dossier/pdf")
def cardiologist_dossier_pdf(patient_id: str,
                             ai: bool = Query(default=True),
                             principal: Principal = Depends(get_principal)):
    from app.services.dossier_pdf import render_cardiologist_dossier_pdf

    data = dossier.build_cardiologist_dossier(principal, patient_id, use_ai=ai)
    pdf_bytes = render_cardiologist_dossier_pdf(data)
    safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", patient_id)[:64] or "patient"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'inline; filename="cardiosynx_consult_{safe_id}.pdf"',
        },
    )


@router.get("/{patient_id}/audit")
def audit(patient_id: str,
          limit: int = Query(default=100, ge=1, le=500),
          offset: int = Query(default=0, ge=0),
          principal: Principal = Depends(get_principal)):
    return tenants.patient_audit(principal, patient_id, limit=limit,
                                 offset=offset)


@router.get("/{patient_id}/sensor-uploads")
def sensor_uploads(patient_id: str,
                   limit: int = Query(default=50, ge=1, le=200),
                   offset: int = Query(default=0, ge=0),
                   principal: Principal = Depends(get_principal)):
    from app.security.rbac import require_patient_access
    require_patient_access(principal, patient_id, scope="read")
    rows = uploads.list_uploads(patient_id, limit=limit, offset=offset)
    return {"uploads": rows, "count": len(rows)}


@router.get("/{patient_id}/access-grants")
def access_grants(patient_id: str,
                  principal: Principal = Depends(get_principal)):
    return tenants.list_access_grants(principal, patient_id)


@router.post("/{patient_id}/access-grants", status_code=201,
             response_model=AccessGrantResponse)
def create_access_grant(patient_id: str, payload: AccessGrantCreate,
                        principal: Principal = Depends(get_principal)):
    return tenants.create_access_grant(
        principal, patient_id, **payload.model_dump(exclude_none=True))


@router.delete("/{patient_id}/access-grants/{grant_id}")
def delete_access_grant(patient_id: str, grant_id: str,
                        principal: Principal = Depends(get_principal)):
    return tenants.delete_access_grant(principal, patient_id, grant_id)


@router.get("/{patient_id}/export")
def export(patient_id: str,
           principal: Principal = Depends(get_principal)):
    return tenants.export_patient(principal, patient_id)
