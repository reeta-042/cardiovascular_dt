"""Assistant messages, validated what-if scenarios, and charts."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from app.assistant_models import (
    ActionValidateRequest,
    ActionValidateResponse,
    AssistantMessageRequest,
    AssistantMessageResponse,
    ChartResponse,
    InterviewRequest,
    ScenarioPromoteRequest,
    ScenarioPromoteResponse,
    ScenarioResponse,
    WhatIfRequest,
    WhatIfResponse,
)
from app.security.principal import Principal, get_principal
from app.services import assistant

router = APIRouter(tags=["assistant"])


@router.post("/assistant/messages", response_model=AssistantMessageResponse)
def assistant_message(payload: AssistantMessageRequest,
                      principal: Principal = Depends(get_principal)):
    return assistant.message(principal, payload.patient_id, payload.text,
                             use_language_parser=payload.use_language_parser,
                             include_explanation=payload.include_explanation)


@router.post("/patients/{patient_id}/assistant/check-in")
def check_in(patient_id: str, payload: InterviewRequest,
             principal: Principal = Depends(get_principal)):
    from agents.dialogue import interview
    from app.security.rbac import require_patient_access
    from app.services.care import care_for

    require_patient_access(principal, patient_id, scope="read")
    plan = care_for(patient_id)
    return interview(payload.topic, payload.answers.model_dump(exclude_none=True),
                     age=payload.age, skipped=payload.skipped, review=plan["review"],
                     restrictions=plan["recorded_restrictions"])


@router.post("/assistant/actions/validate",
             response_model=ActionValidateResponse)
def validate_action(payload: ActionValidateRequest,
                    principal: Principal = Depends(get_principal)):
    return assistant.validate_action(principal, payload.patient_id,
                                     payload.action.model_dump())


@router.post("/patients/{patient_id}/what-if",
             response_model=WhatIfResponse)
def what_if(patient_id: str, payload: WhatIfRequest, ai: bool = True,
            principal: Principal = Depends(get_principal)):
    return assistant.what_if(principal, patient_id,
                             [item.model_dump() for item in payload.changes],
                             combine_with_previous=payload.combine_with_previous, use_ai=ai,
                             baseline_scenario_id=payload.baseline_scenario_id)


@router.get("/patients/{patient_id}/what-if/promoted",
            response_model=list[ScenarioResponse])
def get_promoted_scenarios(patient_id: str,
                           for_patient: bool = Query(default=False),
                           for_cardiologist: bool = Query(default=False),
                           principal: Principal = Depends(get_principal)):
    return assistant.list_promoted_scenarios(
        principal, patient_id, for_patient=for_patient,
        for_cardiologist=for_cardiologist)


@router.get("/patients/{patient_id}/what-if/{scenario_id}",
            response_model=ScenarioResponse)
def get_scenario(patient_id: str, scenario_id: str,
                 principal: Principal = Depends(get_principal)):
    return assistant.get_scenario(principal, patient_id, scenario_id)


@router.delete("/patients/{patient_id}/what-if/{scenario_id}")
def delete_scenario(patient_id: str, scenario_id: str,
                    principal: Principal = Depends(get_principal)):
    return assistant.delete_scenario(principal, patient_id, scenario_id)


@router.post("/patients/{patient_id}/what-if/{scenario_id}/promote",
             response_model=ScenarioPromoteResponse)
def promote_scenario(patient_id: str, scenario_id: str,
                     payload: ScenarioPromoteRequest,
                     principal: Principal = Depends(get_principal)):
    return assistant.promote_scenario(
        principal, patient_id, scenario_id,
        share_with_patient=payload.share_with_patient,
        share_with_cardiologist=payload.share_with_cardiologist,
        clinician_notes=payload.clinician_notes,
        accepted_recommendations=payload.accepted_recommendations)



@router.get("/patients/{patient_id}/charts/{chart_id}",
            response_model=ChartResponse)
def get_chart(patient_id: str, chart_id: str,
              principal: Principal = Depends(get_principal)):
    return assistant.chart(principal, patient_id, chart_id)
