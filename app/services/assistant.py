"""Server-owned assistant routing, what-if simulation, and chart data.

The assistant never mutates the real twin. Scenarios are deep copies persisted
in ``assistant_scenarios`` only, never as EHR/sensor/fusion/twin events.
"""

from __future__ import annotations

import os
import re
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sqlalchemy import select

from agents.dialogue import URGENT
from app.db import session_scope
from app.errors import StageError
from app.persistence_models import AssistantScenarioRow, AuditEntryRow, PatientRow
from app.security.principal import Principal
from app.security.rbac import (
    CLINICIAN,
    HOSPITAL_ADMIN,
    has_active_consent,
    require_hospital_access,
    require_patient_access,
)
from app.services.care import care_for, with_care
from app.services.identity import ensure_identity_schema
from app.store import store
from deployment.config import settings
from physiology.numerical_windkessel import (
    C_RANGE,
    R_RANGE,
    is_plausible,
    pressure_dict,
    simulate,
    simulate_to_trace,
    validate_theta,
)
from twin.analysis_layer import build_report
from twin.care import CHECK, RED_FLAGS
from twin.state_schema import State

SUPPORTED_PARAMETERS = {
    "resistance": {"label": "R", "unit": "mmHg*s/mL", "kind": "number",
                   "min": R_RANGE[0], "max": R_RANGE[1]},
    "compliance": {"label": "C", "unit": "mL/mmHg", "kind": "number",
                   "min": C_RANGE[0], "max": C_RANGE[1]},
    "sbp": {"label": "Systolic blood pressure", "unit": "mmHg", "kind": "number",
            "min": 60, "max": 260},
    "dbp": {"label": "Diastolic blood pressure", "unit": "mmHg", "kind": "number",
            "min": 30, "max": 180},
    "heart_rate": {"label": "Heart rate", "unit": "bpm", "kind": "number",
                   "min": 45, "max": 140},
    "stroke_volume_ml": {"label": "Stroke volume", "unit": "mL", "kind": "number",
                         "min": 30, "max": 150},
}
UNSUPPORTED_PARAMETERS = {
    "weight_kg", "total_chol", "hdl", "ldl", "glucose", "creatinine",
    "smoker", "diabetes", "trend_multiplier", "horizon_months",
    "medication", "dose", "diet", "exercise", "surgery", "treatment",
}
BANNED_TEXT = re.compile(
    r"\b(medication|medicines?|drugs?|pills?|tablets?|dose|dosage|"
    r"prescription|treatment|therapy|statin|insulin|metformin|amlodipine|"
    r"lisinopril|losartan|atenolol|metoprolol|diuretic|beta[- ]?blocker|"
    r"ace[- ]?inhibitor|surgery|operation|stent|bypass|diet|exercise|"
    r"diagnos\w*)\b", re.IGNORECASE)
UNSUPPORTED_MESSAGE = (
    "I can't simulate medications, treatment, diet, exercise, or diagnoses. "
    "I can simulate changes in blood pressure, heart rate, stroke volume, "
    "resistance or compliance. This is not a treatment recommendation.")


def _now() -> float:
    return time.time()


def _state(patient_id: str) -> State:
    raw = store.get_twin_state(patient_id)
    if raw is None:
        raise StageError("assistant", "twin_state_required",
                         "no twin state yet: record an EHR prior or sensor "
                         "observation first", 409)
    return State.from_dict(raw)


def _baseline_values(state: State) -> Dict[str, Any]:
    theta = state.theta_mean
    pressures = pressure_dict(*[float(x) for x in theta])
    return {
        "theta_names": ["R", "C", "HR", "SV"],
        "theta_mean": [float(x) for x in theta],
        "pressures": pressures,
    }


def _current_value(name: str, theta: np.ndarray,
                   pressures: Dict[str, float]) -> float:
    if name == "resistance":
        return float(theta[0])
    if name == "compliance":
        return float(theta[1])
    if name == "sbp":
        return float(pressures["SBP"])
    if name == "dbp":
        return float(pressures["DBP"])
    if name == "heart_rate":
        return float(theta[2])
    if name == "stroke_volume_ml":
        return float(theta[3])
    raise StageError("assistant", "unsupported_parameter",
                     f"parameter {name!r} cannot be simulated", 422)


def _requested_values(changes: List[Dict[str, Any]], theta: np.ndarray,
                      pressures: Dict[str, float]) -> Dict[str, float]:
    if not changes:
        raise StageError("assistant", "changes_required",
                         "at least one change is required", 422)
    seen = set()
    values: Dict[str, float] = {}
    for change in changes:
        name = str(change.get("parameter") or "")
        if name in seen:
            raise StageError("assistant", "duplicate_parameter",
                             f"parameter {name!r} appears more than once", 422)
        seen.add(name)
        if name in UNSUPPORTED_PARAMETERS:
            raise StageError(
                "assistant", "unsupported_parameter",
                f"{name!r} is not an approved what-if parameter", 422)
        if name not in SUPPORTED_PARAMETERS:
            raise StageError("assistant", "unknown_parameter",
                             f"unknown parameter {name!r}", 422)
        mode = change.get("mode", "set")
        if mode not in ("set", "change"):
            raise StageError("assistant", "invalid_mode",
                             "mode must be 'set' or 'change'", 422)
        value = change.get("value")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise StageError("assistant", "invalid_value",
                             f"{name} requires a numeric value", 422)
        value = float(value)
        if not np.isfinite(value):
            raise StageError("assistant", "invalid_value", "A finite number is required.", 422)
        current = _current_value(name, theta, pressures)
        target = value if mode == "set" else current + value
        spec = SUPPORTED_PARAMETERS[name]
        if not (float(spec["min"]) <= target <= float(spec["max"])):
            raise StageError(
                "assistant", "value_out_of_range",
                f"{name}={target:g} outside [{spec['min']}, {spec['max']}]",
                422, {"parameter": name, "target": target})
        values[name] = target
    if "sbp" in values and "dbp" in values:
        if values["sbp"] <= values["dbp"]:
            raise StageError("assistant", "invalid_blood_pressure",
                             "systolic pressure must exceed diastolic pressure",
                             422)
        pulse = values["sbp"] - values["dbp"]
        if not (10.0 <= pulse <= 150.0):
            raise StageError("assistant", "invalid_pulse_pressure",
                             "pulse pressure must be in [10, 150] mmHg", 422)
    return values


def _solve_rc(hr: float, sv: float, target_sbp: float, target_dbp: float,
              r0: float, c0: float) -> Tuple[float, float]:
    from scipy.optimize import least_squares

    def residual(x):
        pressure = simulate(float(x[0]), float(x[1]), hr, sv)
        return np.array([pressure[0] - target_sbp,
                         pressure[1] - target_dbp], dtype=np.float64)

    result = least_squares(
        residual, x0=np.array([r0, c0]), bounds=([R_RANGE[0], C_RANGE[0]],
                                                  [R_RANGE[1], C_RANGE[1]]),
        max_nfev=100, xtol=1e-8, ftol=1e-8, gtol=1e-8,
        diff_step=0.05)
    r_value, c_value = float(result.x[0]), float(result.x[1])
    pressure = simulate(r_value, c_value, hr, sv)
    if (abs(float(pressure[0]) - target_sbp) > 1.0
            or abs(float(pressure[1]) - target_dbp) > 1.0):
        raise StageError("assistant", "scenario_not_reachable",
                         "requested pressure pair is not reachable with a "
                         "physiological R/C solution", 422)
    return r_value, c_value


def _compute_scenario(patient_id: str, changes: List[Dict[str, Any]], *,
                      parent: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if parent:
        baseline = parent["result"]["scenario"]
        captured = parent["result"]["baseline_timestamp"]
    else:
        state = _state(patient_id)
        baseline = {**_baseline_values(state), "report": build_report(state)}
        captured = state.last_updated
    theta = np.array(baseline["theta_mean"], dtype=np.float64, copy=True)
    pressures = baseline["pressures"]
    requested = _requested_values(changes, theta, pressures)
    inverse = bool({"sbp", "dbp"} & requested.keys())
    if inverse and {"resistance", "compliance"} & requested.keys():
        raise StageError("assistant", "overconstrained_scenario",
                         "Choose BP targets or vary R and C in a forward simulation.", 422)
    hr = float(requested.get("heart_rate", theta[2]))
    sv = float(requested.get("stroke_volume_ml", theta[3]))
    sbp = float(requested.get("sbp", pressures["SBP"]))
    dbp = float(requested.get("dbp", pressures["DBP"]))
    if sbp <= dbp:
        raise StageError("assistant", "invalid_blood_pressure",
                         "systolic pressure must exceed diastolic pressure", 422)

    if inverse:
        if not 10 <= sbp - dbp <= 150:
            raise StageError("assistant", "invalid_pulse_pressure",
                             "Check the target against the other pressure.", 422)
        r_value, c_value = _solve_rc(hr, sv, sbp, dbp, float(theta[0]), float(theta[1]))
        assumptions = ("BP is a supplied target. Any unspecified pressure stays at baseline. "
                       "The solver fits R and C for the selected HR and SV.")
    else:
        r_value = requested.get("resistance", float(theta[0]))
        c_value = requested.get("compliance", float(theta[1]))
        assumptions = ("Only the requested parameters change. All other parameters stay "
                       "fixed and the solver calculates the resulting BP.")
    scenario_theta = np.array(validate_theta(r_value, c_value, hr, sv),
                              dtype=np.float64)
    scenario_pressures = pressure_dict(*scenario_theta.tolist())
    plausible = bool(is_plausible(np.array([scenario_pressures[key]
                                            for key in ("SBP", "DBP", "MAP", "PP")])))
    # A synthetic branch has neither observed uncertainty nor a patient care plan.
    scenario_report = {
        "hypothetical": True, "clinically_validated": False,
        "model_version": "what-if-v2", "summary": assumptions,
        "theta": {k: {"value": float(v), "validated": False}
                  for k, v in zip(("R", "C", "HR", "SV"), scenario_theta)},
        "pressure": {k: {"value": float(v), "unit": "mmHg", "validated": False}
                     for k, v in scenario_pressures.items()},
    }
    applied = []
    labels = ["R", "C", "HR", "SV"]
    for index, name in enumerate(labels):
        applied.append({
            "parameter": name,
            "old": float(theta[index]),
            "new": float(scenario_theta[index]),
            "unit": ("mmHg*s/mL", "mL/mmHg", "bpm", "mL")[index],
        })
    explanation = _explain(baseline, scenario_theta, scenario_pressures,
                           applied)
    warnings = [assumptions, "This hypothetical calculation cannot predict a treatment response."]
    if not plausible:
        warnings.append("Result outside model plausibility checks. Do not interpret clinically.")
    return {
        "simulation_mode": "inverse_target" if inverse else "forward",
        "baseline_timestamp": captured,
        "baseline_scenario_id": parent["scenario_id"] if parent else None,
        "pressure_delta_mmhg": {key: float(val - pressures[key])
                                for key, val in scenario_pressures.items()},
        "plausible": plausible,
        "baseline": baseline,
        "scenario": {
            "theta_names": labels,
            "theta_mean": [float(x) for x in scenario_theta],
            "pressures": scenario_pressures,
            "report": scenario_report,
        },
        "applied_changes": applied,
        "requested_targets": {name: float(value)
                              for name, value in requested.items()},
        "explanation": explanation + "\n" + " ".join(warnings),
        "warnings": warnings,
    }


def _explain(baseline: Dict[str, Any], scenario_theta: np.ndarray,
             scenario_pressures: Dict[str, float],
             applied: List[Dict[str, Any]]) -> str:
    base = baseline["pressures"]
    base_theta = baseline.get("theta_mean") or [0.0, 0.0, 0.0, 0.0]
    base_co = (float(base_theta[2]) * float(base_theta[3])) / 1000.0
    scen_co = (float(scenario_theta[2]) * float(scenario_theta[3])) / 1000.0
    changed = ", ".join(
        f"{item['parameter']} {item['old']:.2f} -> {item['new']:.2f}"
        if item["parameter"] in ("R", "C")
        else f"{item['parameter']} {item['old']:.1f} -> {item['new']:.1f}"
        for item in applied if abs(item["old"] - item["new"]) > 1e-4)
    return (
        "HYPOTHETICAL WHAT-IF\n"
        f"Baseline: {base['SBP']:.1f}/{base['DBP']:.1f} mmHg "
        f"(MAP {base['MAP']:.1f}, PP {base['PP']:.1f}, CO {base_co:.2f} L/min).\n"
        f"Scenario: {scenario_pressures['SBP']:.1f}/"
        f"{scenario_pressures['DBP']:.1f} mmHg "
        f"(MAP {scenario_pressures['MAP']:.1f}, "
        f"PP {scenario_pressures['PP']:.1f}, CO {scen_co:.2f} L/min).\n"
        f"Parameter changes include {changed or 'none'}."
    )


_OLLAMA_CACHE: Dict[str, Any] = {"checked_at": 0.0, "client": None}
_OLLAMA_CACHE_TTL_S = 30.0
_API_CLIENT_CACHE: Dict[Tuple[Any, ...], Any] = {}


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _api_client() -> Any:
    """Return GeminiInteractionsClient or OpenAICompatibleClient when configured."""
    if not _env_flag("LLM_API_ENABLED", settings.llm_api_enabled):
        return None
    provider = (
        os.environ.get("LLM_PROVIDER") or settings.llm_provider or "auto"
    ).strip().lower()
    gemini_key = (
        os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
        or settings.gemini_api_key
    )
    generic_key = (
        os.environ.get("LLM_API_KEY")
        or os.environ.get("GROQ_API_KEY")
        or os.environ.get("QWEN_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or settings.llm_api_key
    )
    model_env = (os.environ.get("LLM_API_MODEL") or "").strip()
    is_gemini_model = model_env.lower().startswith(("gemini-", "gemma-", "models/"))
    try:
        timeout = float(
            os.environ.get("LLM_API_TIMEOUT_S") or settings.llm_api_timeout_s)
    except (TypeError, ValueError):
        timeout = settings.llm_api_timeout_s

    use_gemini = provider == "gemini" or (
        provider == "auto"
        and (
            bool(gemini_key and str(gemini_key).strip())
            or (bool(generic_key and str(generic_key).strip()) and is_gemini_model)
        )
    )
    if use_gemini:
        key = str(gemini_key or generic_key or "").strip()
        if not key:
            return None
        from agents.agent_two import (
            FallbackLLMClient,
            GeminiInteractionsClient,
            OpenAICompatibleClient,
        )

        model = (
            os.environ.get("GEMINI_MODEL")
            or (model_env if (provider == "gemini" or is_gemini_model) else None)
            or settings.gemini_model
        )
        thinking = (
            os.environ.get("GEMINI_THINKING_LEVEL")
            or settings.gemini_thinking_level
            or ""
        )
        backup_key = str(generic_key or "").strip()
        has_backup = (
            provider == "auto"
            and bool(backup_key)
            and backup_key != key
            and not is_gemini_model
        )
        backup_url = (os.environ.get("LLM_API_URL") or settings.llm_api_url) if has_backup else ""
        backup_model = (model_env or settings.llm_api_model) if has_backup else ""
        cache_key = (
            "gemini", key, str(model).strip(), float(timeout), thinking,
            backup_key, str(backup_url), str(backup_model),
        )
        cached = _API_CLIENT_CACHE.get(cache_key)
        if cached is not None:
            return cached
        primary = GeminiInteractionsClient(
            api_key=key,
            model=cache_key[2],
            timeout=cache_key[3],
            thinking_level=thinking or None,
        )
        if has_backup:
            secondary = OpenAICompatibleClient(
                api_key=backup_key,
                model=backup_model,
                base_url=backup_url,
                timeout=cache_key[3],
            )
            client: Any = FallbackLLMClient([primary, secondary])
        else:
            client = primary
        _API_CLIENT_CACHE[cache_key] = client
        return client

    if not generic_key or not str(generic_key).strip():
        return None
    from agents.agent_two import OpenAICompatibleClient

    base_url = os.environ.get("LLM_API_URL") or settings.llm_api_url
    model = model_env or settings.llm_api_model
    cache_key = ("openai", str(generic_key).strip(), str(base_url), str(model), float(timeout))
    cached = _API_CLIENT_CACHE.get(cache_key)
    if cached is not None:
        return cached
    client = OpenAICompatibleClient(
        api_key=cache_key[1],
        model=cache_key[3],
        base_url=cache_key[2],
        timeout=cache_key[4],
    )
    _API_CLIENT_CACHE[cache_key] = client
    return client


def _ollama_client() -> Any:
    """Return Ollama when enabled & reachable, else the hosted API client."""
    if _env_flag("OLLAMA_ENABLED", settings.ollama_enabled):
        now = time.monotonic()
        checked_at = float(_OLLAMA_CACHE.get("checked_at") or 0.0)
        if now - checked_at < _OLLAMA_CACHE_TTL_S:
            cached = _OLLAMA_CACHE.get("client")
            if cached is not None:
                return cached
        else:
            try:
                from agents.agent_two import OllamaClient

                client = OllamaClient(
                    base_url=settings.ollama_url,
                    model=settings.ollama_model,
                    timeout=settings.ollama_timeout_s,
                    allow_remote=settings.ollama_allow_remote,
                )
                available = client.has_model()
            except Exception:  # noqa: BLE001 - optional dependency boundary
                client = None
                available = False
            _OLLAMA_CACHE["checked_at"] = now
            _OLLAMA_CACHE["client"] = client if available else None
            if _OLLAMA_CACHE["client"] is not None:
                return _OLLAMA_CACHE["client"]
    return _api_client()


def _stage_error_message(exc: StageError) -> str:
    details = exc.to_dict().get("error", {})
    return str(details.get("message") or details.get("code")
               or "the requested scenario could not be simulated")


def _persist_scenario(principal: Principal, patient_id: str,
                      requested_action: Dict[str, Any],
                      result: Dict[str, Any]) -> str:
    ensure_identity_schema()
    scenario_id = str(uuid.uuid4())
    now = _now()
    with session_scope() as session:
        patient = session.get(PatientRow, patient_id)
        hospital_id = patient.hospital_id if patient is not None else None
        session.add(AssistantScenarioRow(
            scenario_id=scenario_id,
            patient_id=patient_id,
            hospital_id=hospital_id,
            actor_user_id=(principal.user_id
                           if principal.is_user else None),
            requested_action=requested_action,
            validated_action={"applied_changes": result["applied_changes"]},
            result=result,
            chart_refs=[{"chart_id": scenario_id,
                         "term": "baseline_vs_scenario"}],
            status="active",
            created_at=now,
            updated_at=now,
            expires_at=now + 86400,
        ))
        session.add(AuditEntryRow(
            patient_id=patient_id, kind="assistant_scenario_create",
            payload={"scenario_id": scenario_id,
                     "applied_changes": result["applied_changes"]},
            timestamp=now,
            actor_user_id=(principal.user_id
                           if principal.is_user else None),
            hospital_id=hospital_id, action="assistant_scenario_create",
            resource=f"assistant_scenario:{scenario_id}"))
    return scenario_id


def what_if(principal: Principal, patient_id: str,
            changes: List[Dict[str, Any]], *, persist: bool = True,
            baseline_scenario_id: Optional[str] = None,
            combine_with_previous: bool = False
            ) -> Dict[str, Any]:
    require_patient_access(principal, patient_id, scope="write")
    if combine_with_previous and not baseline_scenario_id:
        raise StageError("assistant", "baseline_required",
                         "Select the scenario ID to build on.", 422)
    parent = (get_scenario(principal, patient_id, baseline_scenario_id)
              if baseline_scenario_id else None)
    if parent and ((parent.get("expires_at") and parent["expires_at"] <= _now()) or
                   "baseline_timestamp" not in parent["result"] or
                   not parent["result"].get("plausible")):
        raise StageError("assistant", "invalid_baseline", "Start a new simulation.", 422)
    result = _compute_scenario(patient_id, changes, parent=parent)
    scenario_id = (_persist_scenario(
        principal, patient_id, {"changes": changes, "baseline_scenario_id": baseline_scenario_id}, result)
        if persist else None)
    return {
        "scenario_id": scenario_id or "",
        "patient_id": patient_id,
        "status": "active" if persist else "validated",
        "hypothetical": True,
        **result,
        "chart_id": scenario_id or "",
        "validation_status": {"deterministic": "True",
                              "clinical_validation": "research_only"},
    }


def get_scenario(principal: Principal, patient_id: str,
                 scenario_id: str) -> Dict[str, Any]:
    require_patient_access(principal, patient_id, scope="read")
    ensure_identity_schema()
    with session_scope() as session:
        row = session.get(AssistantScenarioRow, scenario_id)
        if (row is None or row.patient_id != patient_id
                or row.deleted_at is not None
                or (principal.account_type == "patient" and not row.promoted_to_patient
                    and row.actor_user_id != principal.user_id)
                or (row.expires_at and row.expires_at <= _now()
                    and not (row.promoted_to_cardiologist or row.promoted_to_patient))):
            raise StageError("assistant", "scenario_not_found",
                             "scenario not found", 404)
        return {
            "scenario_id": row.scenario_id,
            "patient_id": row.patient_id,
            "status": row.status,
            "hypothetical": True,
            "requested_action": row.requested_action,
            "validated_action": row.validated_action,
            "result": row.result,
            "chart_refs": row.chart_refs or [],
            "promoted_to_patient": bool(getattr(row, "promoted_to_patient", False)),
            "promoted_to_cardiologist": bool(getattr(row, "promoted_to_cardiologist", False)),
            "clinician_notes": getattr(row, "clinician_notes", None),
            "accepted_recommendations": list(getattr(row, "accepted_recommendations", None) or []),
            "promoted_at": getattr(row, "promoted_at", None),
            "promoted_by_user_id": getattr(row, "promoted_by_user_id", None),
            "created_at": row.created_at,
            "expires_at": row.expires_at,
        }


def delete_scenario(principal: Principal, patient_id: str,
                    scenario_id: str) -> Dict[str, Any]:
    require_patient_access(principal, patient_id, scope="write")
    ensure_identity_schema()
    with session_scope() as session:
        row = session.get(AssistantScenarioRow, scenario_id)
        if (row is None or row.patient_id != patient_id
                or row.deleted_at is not None):
            raise StageError("assistant", "scenario_not_found",
                             "scenario not found", 404)
        if (row.promoted_to_cardiologist or row.promoted_to_patient):
            raise StageError("assistant", "shared_scenario",
                             "Remove the sharing flags before deleting a shared scenario.", 409)
        if principal.is_user and row.actor_user_id != principal.user_id:
            raise StageError("assistant", "forbidden", "Only the author can delete this draft.", 403)
        row.status = "deleted"
        row.deleted_at = _now()
        row.updated_at = row.deleted_at
        patient = session.get(PatientRow, patient_id)
        now = row.deleted_at
        session.add(AuditEntryRow(
            patient_id=patient_id, kind="assistant_scenario_delete",
            payload={"scenario_id": scenario_id}, timestamp=now,
            actor_user_id=(principal.user_id
                           if principal.is_user else None),
            hospital_id=(patient.hospital_id if patient is not None else None),
            action="assistant_scenario_delete",
            resource=f"assistant_scenario:{scenario_id}"))
    return {"scenario_id": scenario_id, "status": "deleted"}


def _clean_recommendations(items: Optional[List[str]]) -> List[str]:
    if not items:
        return []
    cleaned: List[str] = []
    seen = set()
    for raw in items[:20]:
        text = " ".join(str(raw or "").split())[:300]
        if text and text.lower() not in seen:
            seen.add(text.lower())
            cleaned.append(text)
    return cleaned


def promote_scenario(principal: Principal, patient_id: str,
                     scenario_id: str,
                     share_with_patient: bool = False,
                     share_with_cardiologist: bool = False,
                     clinician_notes: Optional[str] = None,
                     accepted_recommendations: Optional[List[str]] = None) -> Dict[str, Any]:
    patient = require_patient_access(principal, patient_id, scope="write")
    require_hospital_access(principal, patient.hospital_id, allowed_roles={CLINICIAN, HOSPITAL_ADMIN})
    if (share_with_patient or share_with_cardiologist) and not has_active_consent(patient):
        raise StageError("assistant", "consent_required", "Check current consent before sharing.", 403)
    ensure_identity_schema()
    now = _now()
    cleaned_recs = (
        _clean_recommendations(accepted_recommendations)
        if accepted_recommendations is not None else None
    )
    with session_scope() as session:
        row = session.get(AssistantScenarioRow, scenario_id)
        if row is None or row.patient_id != patient_id or row.deleted_at is not None:
            raise StageError("assistant", "scenario_not_found",
                             "scenario not found", 404)
        if share_with_cardiologist or share_with_patient:
            if not (row.result or {}).get("plausible"):
                raise StageError("assistant", "review_required",
                                 "Repeat this simulation with a plausible v2 result.", 422)
            if row.expires_at and row.expires_at <= now:
                raise StageError("assistant", "scenario_expired", "Repeat this simulation.", 422)
        row.promoted_to_patient = bool(share_with_patient)
        row.promoted_to_cardiologist = bool(share_with_cardiologist)
        row.clinician_notes = clinician_notes.strip() if clinician_notes else None
        if cleaned_recs is not None:
            row.accepted_recommendations = cleaned_recs
        row.promoted_at = now
        row.promoted_by_user_id = principal.user_id if principal.is_user else None
        row.updated_at = now
        session.flush()
        saved_recs = list(getattr(row, "accepted_recommendations", None) or [])
        patient = session.get(PatientRow, patient_id)
        hospital_id = patient.hospital_id if patient is not None else None
        session.add(AuditEntryRow(
            patient_id=patient_id, kind="assistant_scenario_promote",
            payload={"scenario_id": scenario_id,
                     "promoted_to_patient": row.promoted_to_patient,
                     "promoted_to_cardiologist": row.promoted_to_cardiologist,
                     "clinician_notes": row.clinician_notes,
                     "accepted_recommendations_count": len(saved_recs)},
            timestamp=now,
            actor_user_id=(principal.user_id if principal.is_user else None),
            hospital_id=hospital_id,
            action="assistant_scenario_promote",
            resource=f"assistant_scenario:{scenario_id}"))
        return {
            "scenario_id": row.scenario_id,
            "patient_id": row.patient_id,
            "promoted_to_patient": row.promoted_to_patient,
            "promoted_to_cardiologist": row.promoted_to_cardiologist,
            "clinician_notes": row.clinician_notes,
            "accepted_recommendations": saved_recs,
            "promoted_at": row.promoted_at,
            "promoted_by_user_id": row.promoted_by_user_id,
            "status": "promoted" if (row.promoted_to_patient or row.promoted_to_cardiologist) else "active",
        }


def list_promoted_scenarios(principal: Principal, patient_id: str, *,
                            for_patient: bool = False,
                            for_cardiologist: bool = False) -> List[Dict[str, Any]]:
    require_patient_access(principal, patient_id, scope="read")
    ensure_identity_schema()
    with session_scope() as session:
        query = select(AssistantScenarioRow).where(
            AssistantScenarioRow.patient_id == patient_id,
            AssistantScenarioRow.deleted_at.is_(None),
        )
        if for_patient or principal.account_type == "patient":
            query = query.where(AssistantScenarioRow.promoted_to_patient.is_(True))
        elif for_cardiologist:
            query = query.where(AssistantScenarioRow.promoted_to_cardiologist.is_(True))
        else:
            query = query.where(
                (AssistantScenarioRow.promoted_to_patient.is_(True)) |
                (AssistantScenarioRow.promoted_to_cardiologist.is_(True))
            )
        rows = session.scalars(query.order_by(AssistantScenarioRow.promoted_at.desc())).all()
        return [{
            "scenario_id": r.scenario_id,
            "patient_id": r.patient_id,
            "status": r.status,
            "hypothetical": True,
            "requested_action": r.requested_action,
            "validated_action": r.validated_action,
            "result": r.result,
            "chart_refs": r.chart_refs or [],
            "promoted_to_patient": bool(r.promoted_to_patient),
            "promoted_to_cardiologist": bool(r.promoted_to_cardiologist),
            "clinician_notes": r.clinician_notes,
            "accepted_recommendations": list(getattr(r, "accepted_recommendations", None) or []),
            "promoted_at": r.promoted_at,
            "promoted_by_user_id": r.promoted_by_user_id,
            "created_at": r.created_at,
            "expires_at": r.expires_at,
        } for r in rows]



def _trace(theta) -> Dict[str, Any]:
    times, pressure, _, _ = simulate_to_trace(*[float(x) for x in theta])
    pressure = np.asarray(pressure, dtype=np.float64)
    step = max(1, int(len(pressure) // 400))
    values = pressure[::step]
    return {"x": [round(float(t), 3) for t in times[::step]],
            "y": [round(float(p), 3) for p in values]}


def chart(principal: Principal, patient_id: str,
          chart_id: str) -> Dict[str, Any]:
    require_patient_access(principal, patient_id, scope="read")
    if chart_id == "baseline":
        state = _state(patient_id)
        baseline = _baseline_values(state)
        timestamp = state.last_updated
        mode = None
        scenario_theta = None
        hypothetical = False
        term = "baseline_waveform"
    else:
        result = get_scenario(principal, patient_id, chart_id)["result"]
        baseline = result["baseline"]
        timestamp = result.get("baseline_timestamp")
        mode = result.get("simulation_mode")
        scenario_theta = result["scenario"]["theta_mean"]
        hypothetical = True
        term = "baseline_vs_scenario"
    series = [{"name": "baseline", **_trace(baseline["theta_mean"])}]
    if scenario_theta is not None:
        series.append({"name": "scenario", **_trace(scenario_theta)})
    # Independent autoscaling hides changes in pressure amplitude and beat period.
    domains = {axis: [min(min(s[axis]) for s in series), max(max(s[axis]) for s in series)]
               for axis in ("x", "y")}
    return {
        "chart_id": chart_id,
        "patient_id": patient_id,
        "term": term,
        "hypothetical": hypothetical,
        "labels": ["time_s"],
        "series": series,
        "units": {"x": "s", "y": "mmHg"},
        "metadata": {"source": "numerical_windkessel",
                     "baseline": {k: baseline[k] for k in ("pressures", "theta_names", "theta_mean")},
                     "baseline_timestamp": timestamp,
                     "shared_domain": domains,
                     "simulation_mode": mode,
                     "downsampled": True},
    }


def _list_options() -> List[Dict[str, Any]]:
    return [{"parameter": name, **spec}
            for name, spec in SUPPORTED_PARAMETERS.items()]


_SIMULATION = re.compile(r"\b(what if|simulate|suppose|imagine|try|model|hypothetical|set|increase|decrease|raise|lower|reduce)\b")
_TERMS = {"heart rate": "heart_rate", "hr": "heart_rate", "sv": "stroke_volume_ml",
          "stroke volume": "stroke_volume_ml", "sbp": "sbp", "systolic": "sbp",
          "dbp": "dbp", "diastolic": "dbp", "resistance": "resistance",
          "compliance": "compliance"}
_TERM = r"\b(" + "|".join(_TERMS) + r")\b"
_NUMBER = r"([+-]?\d+(?:\.\d+)?)"
_CHANGE = re.compile(
    r"(?:(increase|decrease|reduce|raise|lower)\s+(?:my\s+)?)?" + _TERM
    + r"\s*(?:(increases?|decreases?|drops?|rises?|falls?)\s*)?"
    + r"(?:was |were |is |of |at |to |[=:]\s*)?(by\s+)?" + _NUMBER)


def _fallback_intent(text: str) -> Dict[str, Any]:
    """Only explicit scenarios with supported units can reach the solver."""
    text = text.lower().strip(" .?!")
    if text in {"reset", "start over", "reset scenario"}:
        return {"action": "reset"}
    if re.search(r"\b(options|what can i simulate|list parameters)\b", text):
        return {"action": "list_options"}
    hypothetical = bool(_SIMULATION.search(text))
    if not hypothetical:
        for topic, terms in (("diet", r"diet|food|salt|sodium|eat|nutrition"),
                             ("activity", r"exercise|activity|walk|walking"),
                             ("medication", r"missed doses?|missed medication|refills?")):
            if re.search(r"\b(" + terms + r")\b", text):
                return {"action": "care", "topic": topic}
    if BANNED_TEXT.search(text) or re.search(
            r"\b(salt|sodium|food|walking|walk|running|smoking|alcohol|caffeine|refills?|weight)\b", text):
        return {"action": "unsupported"}
    if not hypothetical:
        if re.search(r"\d", text):
            return {"action": "clarify", "message": "Is this a measured reading or a hypothetical value? "
                    "Record measured readings in the visit form."}
        if re.search(r"\b(trend|progress|history|follow.up)\b", text):
            return {"action": "care", "topic": "monitoring"}
        if re.search(r"\b(how am i doing|current|latest|summary|my blood pressure|my bp)\b", text):
            return {"action": "show_current"}
        return {"action": "unsupported"}

    clarify = {"action": "clarify", "message": "Which single change or pressure pair should I model? "
               "Specify a target or a signed change with its parameter."}
    if re.search(r"%|\b(percent|kpa|mg|grams?|months?|days?|weeks?|hours?|years?|not|don't|instead|or)\b", text):
        return {**clarify, "allow_parser": False}
    changes = []
    bp = re.search(r"(?<![.\d+-])(\d{2,3})\s*/\s*(\d{2,3})(?![.\d])", text)
    if bp:
        changes.extend({"parameter": name, "mode": "set", "value": float(num)}
                       for name, num in zip(("sbp", "dbp"), bp.groups()))
        text = text[:bp.start()] + " " + text[bp.end():]
    for match in _CHANGE.finditer(text):
        before, name, after, by, number = match.groups()
        direction = before or after or ""
        relative = by or number[0] in "+-"
        if (by and not direction and number[0] not in "+-") or (direction and number[0] in "+-"):
            return clarify
        if direction and not by and "to " not in match.group():
            return clarify
        value = float(number)
        if relative and direction.startswith(("decrease", "reduce", "lower", "drop", "fall")):
            value = -value
        changes.append({"parameter": _TERMS[name], "mode": "change" if relative else "set",
                        "value": value})
    leftover = _CHANGE.sub(" ", text)
    if not changes or re.search(r"\d", leftover) or re.search(_TERM, leftover):
        return clarify
    if re.search(r"\b(weight|cholesterol|diabetes|glucose|creatinine|smoking|bmi)\b", text):
        return {"action": "unsupported"}
    return {"action": "what_if", "changes": changes}


def _parse_proposal(text, patient_id):
    """Optional parser for unfamiliar language. Never execute or display model prose."""
    from agents.agent_two import build_schema, build_system_prompt, parse_llm_output
    from app.assistant_models import WhatIfChange

    if not _env_flag("CARDIOSYNX_ALLOW_LANGUAGE_PARSER", False):
        return None, "disabled"
    client = _ollama_client()
    if client is None:
        return None, "unavailable"
    raw = client.complete_json(build_system_prompt(), [{"role": "user", "content": text}], build_schema())
    proposal, _ = parse_llm_output(raw)
    if not proposal or proposal["action"] != "what_if" or not 1 <= len(proposal["changes"]) <= 4:
        return None, "unconfirmed"
    changes = [WhatIfChange.model_validate(item).model_dump() for item in proposal["changes"]]
    state = _state(patient_id)
    _requested_values(changes, state.theta_mean, pressure_dict(*state.theta_mean.tolist()))
    numbers = sorted(abs(float(x)) for x in re.findall(_NUMBER, text))
    if numbers != sorted(abs(item["value"]) for item in changes):
        return None, "unconfirmed"
    return {"action": "what_if", "changes": changes}, getattr(client, "provider_name", "ollama")


def message(principal: Principal, patient_id: str, text: str, *,
            use_language_parser=False, include_explanation=True) -> Dict[str, Any]:
    patient = require_patient_access(principal, patient_id, scope="read")
    clean = " ".join(str(text or "").split())[:500]
    if not clean:
        raise StageError("assistant", "text_required", "Message text is required.", 422)
    plan = care_for(patient_id)
    status = {"deterministic": "True", "policy": "bounded-dialogue-v1",
              "explanation_source": "deterministic", "clinical_validation": "research_only"}

    def reply(kind, body, **kwargs):
        return {"patient_id": patient_id, "type": kind, "text": body,
                "validation_status": status, **kwargs}

    if URGENT.search(clean) or plan["review"] == "emergency_symptoms":
        return reply("urgent", RED_FLAGS)
    if plan["review"] in ("urgent_cuff_review", "low_cuff_review"):
        return reply("defer", plan["next_action"] + " " + RED_FLAGS)
    intent = _fallback_intent(clean)
    action = intent["action"]
    if action == "care":
        topic = intent["topic"]
        prompts = plan["guidance"].get(topic, ["Discuss your medicine questions with a pharmacist or clinician."])
        body = " ".join(prompts)
        if topic == "monitoring":
            days = plan["trends"]["clinic_cuff"]["days"]
            if len(days) >= 2:
                body = " ".join(f"{d['date']} clinic average {d['sbp']}/{d['dbp']} mmHg."
                                for d in days[-2:]) + " " + body
            else:
                body = "There are fewer than two eligible clinic days. " + body
        return reply("care", body, action=intent)
    if action == "show_current":
        report = with_care(store.get_report(patient_id), plan)
        if not report or not report.get("pressure"):
            return reply("defer", "There is no visit estimate to explain. " + CHECK)
        p = report["pressure"]
        summary = report.get("patient_summary", {})
        body = (f"Latest saved research estimate at {report.get('generated_from_timestamp_iso', 'unknown time')} "
                f"is {p['SBP']['value']:.0f}/{p['DBP']['value']:.0f} mmHg. "
                + summary.get("status_text", CHECK))
        return reply("show_current", body, action=intent, report=report)
    if action == "reset":
        # The client discards its selected ID. Persisted scenarios have an explicit DELETE route.
        return reply("reset", "Start a new simulation from the filtered state. Saved scenarios are unchanged.",
                     action=intent)
    if action == "list_options":
        return reply(action, "For a forward simulation change HR, SV, resistance or compliance. "
                     "To fit a pressure target, supply SBP or DBP.", action=intent)
    if action == "what_if":
        try:
            result = what_if(principal, patient_id, intent["changes"])
        except StageError as exc:
            if exc.status_code in (401, 403):
                raise
            return reply("defer", _stage_error_message(exc), action=intent)
        status["simulation_mode"] = result["simulation_mode"]
        body = result["explanation"] if include_explanation else " ".join(result["warnings"])
        return reply("what_if", body, action=intent, report=result["scenario"]["report"],
                     scenario_id=result["scenario_id"], chart_id=result["chart_id"])
    if action == "clarify":
        if (use_language_parser and has_active_consent(patient)
                and intent.get("allow_parser", True)
                and not BANNED_TEXT.search(clean) and _SIMULATION.search(clean.lower())):
            try:
                candidate, status["parser"] = _parse_proposal(clean, patient_id)
            except Exception:
                candidate, status["parser"] = None, "unavailable"
            if candidate:
                return reply("clarify", "Check the proposed parameters, values and direction before submitting.",
                             action={"action": "clarify", "proposal": candidate, "requires_confirmation": True})
        return reply("clarify", intent["message"], action=intent)
    return reply("unsupported", UNSUPPORTED_MESSAGE, action=intent)


def validate_action(principal: Principal, patient_id: str,
                    action: Dict[str, Any]) -> Dict[str, Any]:
    require_patient_access(principal, patient_id, scope="write")
    if action.get("combine_with_previous"):
        return {"patient_id": patient_id, "valid": False, "action": action,
                "errors": [{"code": "baseline_required", "message": "Select an explicit scenario ID."}],
                "warnings": []}
    if action.get("action") != "what_if":
        return {"patient_id": patient_id, "valid": True, "action": action,
                "errors": [], "warnings": []}
    try:
        what_if(principal, patient_id, action.get("changes") or [],
                persist=False)
    except StageError as exc:
        return {"patient_id": patient_id, "valid": False, "action": action,
                "errors": [exc.to_dict()["error"]], "warnings": []}
    return {"patient_id": patient_id, "valid": True, "action": action,
            "errors": [], "warnings": [
                "validated against the current twin state; not persisted"]}
