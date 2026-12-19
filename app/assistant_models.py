"""Server-owned assistant, what-if, and chart contracts."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field

from app.api_models import CareContext

ActionName = Literal["what_if", "show_current", "list_options", "reset",
                     "clarify", "unsupported"]


class AgentAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: ActionName
    changes: List[Dict[str, Any]] = Field(default_factory=list)
    combine_with_previous: bool = False
    message: Optional[str] = Field(default=None, max_length=300)


class AssistantMessageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    patient_id: str = Field(min_length=1, max_length=255)
    text: str = Field(min_length=1, max_length=500)
    include_explanation: bool = True
    use_language_parser: bool = False


class InterviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    topic: Literal["diet", "activity", "medication"]
    age: Optional[int] = Field(default=None, ge=0, le=120)
    answers: CareContext = Field(default_factory=CareContext)
    skipped: List[Literal["age", "symptoms", "pregnant_or_postpartum", "kidney_disease",
                          "dietary_restrictions", "salty_seasoning", "activity_restricted",
                          "moderate_activity_minutes_week", "missed_medication"]] = Field(default_factory=list)


class AssistantMessageResponse(BaseModel):
    patient_id: str
    type: str
    text: str
    action: Optional[Dict[str, Any]] = None
    report: Optional[Dict[str, Any]] = None
    scenario_id: Optional[str] = None
    chart_id: Optional[str] = None
    validation_status: Dict[str, Any] = Field(default_factory=dict)


class ActionValidateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    patient_id: str = Field(min_length=1, max_length=255)
    action: AgentAction


class ActionValidateResponse(BaseModel):
    patient_id: str
    valid: bool
    action: Dict[str, Any]
    errors: List[Dict[str, Any]] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


class WhatIfChange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    parameter: str = Field(min_length=1, max_length=64)
    mode: Literal["set", "change"] = "set"
    value: Union[float, bool]


class WhatIfRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    changes: List[WhatIfChange] = Field(min_length=1, max_length=12)
    combine_with_previous: bool = False
    baseline_scenario_id: Optional[str] = None


class WhatIfResponse(BaseModel):
    simulation_mode: Literal["inverse_target", "forward"]
    baseline_timestamp: float
    baseline_scenario_id: Optional[str] = None
    pressure_delta_mmhg: Dict[str, float]
    requested_targets: Dict[str, float]
    plausible: bool
    scenario_id: str
    patient_id: str
    status: str
    hypothetical: bool = True
    applied_changes: List[Dict[str, Any]]
    baseline: Dict[str, Any]
    scenario: Dict[str, Any]
    explanation: str
    chart_id: str
    warnings: List[str] = Field(default_factory=list)
    validation_status: Dict[str, Any] = Field(default_factory=dict)


class ScenarioResponse(BaseModel):
    scenario_id: str
    patient_id: str
    status: str
    hypothetical: bool = True
    requested_action: Dict[str, Any]
    validated_action: Dict[str, Any]
    result: Dict[str, Any]
    chart_refs: List[Dict[str, Any]] = Field(default_factory=list)
    promoted_to_patient: bool = False
    promoted_to_cardiologist: bool = False
    clinician_notes: Optional[str] = None
    accepted_recommendations: List[str] = Field(default_factory=list)
    promoted_at: Optional[float] = None
    promoted_by_user_id: Optional[str] = None
    created_at: Optional[float] = None
    expires_at: Optional[float] = None


class ScenarioPromoteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    share_with_patient: bool = False
    share_with_cardiologist: bool = False
    clinician_notes: Optional[str] = Field(default=None, max_length=1000)
    accepted_recommendations: Optional[List[str]] = Field(default=None, max_length=20)


class ScenarioPromoteResponse(BaseModel):
    scenario_id: str
    patient_id: str
    promoted_to_patient: bool
    promoted_to_cardiologist: bool
    clinician_notes: Optional[str] = None
    accepted_recommendations: List[str] = Field(default_factory=list)
    promoted_at: Optional[float] = None
    promoted_by_user_id: Optional[str] = None
    status: str



class ChartResponse(BaseModel):
    chart_id: str
    patient_id: str
    term: str
    hypothetical: bool
    labels: List[str]
    series: List[Dict[str, Any]]
    units: Dict[str, str]
    metadata: Dict[str, Any] = Field(default_factory=dict)
