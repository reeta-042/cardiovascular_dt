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

from app.db import session_scope
from app.errors import StageError
from app.persistence_models import AssistantScenarioRow, AuditEntryRow, PatientRow
from app.security.principal import Principal
from app.security.rbac import STAFF_ROLES, require_patient_access
from app.services.claim_verifier import verify_numeric_claims
from app.services.identity import ensure_identity_schema
from app.store import store
from deployment.config import settings
from physiology.numerical_windkessel import (
    C_RANGE,
    R_RANGE,
    pressure_dict,
    simulate,
    simulate_to_trace,
    validate_theta,
)
from twin.analysis_layer import build_report
from twin.state_schema import State

SUPPORTED_PARAMETERS = {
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
    "I can simulate hypothetical systolic/diastolic pressure, heart rate, or "
    "stroke volume values. This is not a treatment recommendation.")


def _now() -> float:
    return time.time()


def _state(patient_id: str) -> State:
    raw = store.get_twin_state(patient_id)
    if raw is None:
        raise StageError("assistant", "twin_state_required",
                         "no twin state yet: record an EHR prior or sensor "
                         "observation first", 409)
    return State.from_dict(raw)


def _baseline(state: State) -> Dict[str, Any]:
    theta = state.theta_mean
    pressures = pressure_dict(*[float(x) for x in theta])
    report = build_report(state)
    return {
        "theta_names": ["R", "C", "HR", "SV"],
        "theta_mean": [float(x) for x in theta],
        "pressures": pressures,
        "report": report,
    }


def _current_value(name: str, theta: np.ndarray,
                   pressures: Dict[str, float]) -> float:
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


def _compute_scenario(patient_id: str, changes: List[Dict[str, Any]]
                      ) -> Dict[str, Any]:
    baseline_state = _state(patient_id)
    theta = np.asarray(baseline_state.theta_mean, dtype=np.float64).copy()
    pressures = pressure_dict(*[float(x) for x in theta])
    requested = _requested_values(changes, theta, pressures)
    baseline = _baseline(baseline_state)

    hr = float(requested.get("heart_rate", theta[2]))
    sv = float(requested.get("stroke_volume_ml", theta[3]))
    sbp = float(requested.get("sbp", pressures["SBP"]))
    dbp = float(requested.get("dbp", pressures["DBP"]))
    if sbp <= dbp:
        raise StageError("assistant", "invalid_blood_pressure",
                         "systolic pressure must exceed diastolic pressure", 422)

    r_value, c_value = _solve_rc(hr, sv, sbp, dbp, float(theta[0]),
                                 float(theta[1]))
    scenario_theta = np.array(validate_theta(r_value, c_value, hr, sv),
                              dtype=np.float64)
    scenario_state = State(
        patient_id=patient_id,
        theta_mean=scenario_theta,
        theta_cov=np.asarray(baseline_state.theta_cov, dtype=np.float64).copy(),
        last_updated=_now(),
        prior=baseline_state.prior,
        model_version="what-if-v1",
    )
    scenario_pressures = pressure_dict(*[float(x) for x in scenario_theta])
    scenario_report = build_report(scenario_state)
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
    return {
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
        "explanation": explanation,
        "warnings": [
            "hypothetical scenario; not a treatment recommendation",
            "scenario is a deep copy and is not stored as a twin/EHR event",
        ],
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
        f"Solved Windkessel shifts: {changed or 'none'}."
    )


def _hemodynamic_profile(theta: Any, pressures: Dict[str, float]) -> Dict[str, Any]:
    from ehr.clinical_scores import bp_category

    r_val, c_val, hr_val, sv_val = [float(x) for x in theta[:4]]
    co_val = (hr_val * sv_val) / 1000.0
    if r_val < 0.7:
        r_cat = "low_resistance"
    elif r_val <= 1.3:
        r_cat = "normal_resistance"
    else:
        r_cat = "elevated_resistance"
    if c_val < 0.8:
        c_cat = "severe_arterial_stiffening"
    elif c_val < 1.2:
        c_cat = "borderline_compliance"
    else:
        c_cat = "normal_compliance"
    return {
        "R_mmhg_s_per_ml": round(r_val, 3),
        "C_ml_per_mmhg": round(c_val, 3),
        "HR_bpm": round(hr_val, 1),
        "SV_ml": round(sv_val, 1),
        "CO_l_per_min": round(co_val, 2),
        "SBP_mmhg": round(float(pressures["SBP"]), 1),
        "DBP_mmhg": round(float(pressures["DBP"]), 1),
        "MAP_mmhg": round(float(pressures["MAP"]), 1),
        "PP_mmhg": round(float(pressures["PP"]), 1),
        "bp_category": bp_category(float(pressures["SBP"]), float(pressures["DBP"])),
        "resistance_category": r_cat,
        "compliance_category": c_cat,
    }


def _patient_clinical_context(patient_id: str) -> Dict[str, Any]:
    """Return compact, non-null latest EHR metadata for physics grounding."""
    ctx: Dict[str, Any] = {}
    records = store.list_records(patient_id, limit=1)
    if not records:
        return ctx
    rec = records[0] if isinstance(records[0], dict) else {}
    static = rec.get("static") if isinstance(rec.get("static"), dict) else {}
    derived = rec.get("ehr_derived") if isinstance(rec.get("ehr_derived"), dict) else {}
    for key in ("age", "sex", "smoker", "diabetes"):
        if static.get(key) is not None:
            ctx[key] = static[key]
    for key in ("sbp", "dbp"):
        if static.get(key) is not None:
            ctx[f"cuff_{key}_mmhg"] = round(float(static[key]), 1)
    for key in ("bmi", "bp_category", "egfr"):
        if derived.get(key) is not None:
            ctx[key] = derived[key]
    return ctx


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


def _compact_branch(branch: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(branch, dict):
        return {}
    out = {
        k: branch[k]
        for k in ("theta_names", "theta_mean", "pressures")
        if k in branch
    }
    report = branch.get("report")
    if isinstance(report, dict):
        for key in ("summary", "clinical"):
            if key in report:
                out[key] = report[key]
    return out


def _agent_one_payload(result: Dict[str, Any],
                       patient_context: Optional[Dict[str, Any]] = None
                       ) -> Dict[str, Any]:
    base_branch = _compact_branch(result.get("baseline", {}))
    scen_branch = _compact_branch(result.get("scenario", {}))
    deltas: Dict[str, float] = {}
    if base_branch.get("theta_mean") and base_branch.get("pressures"):
        bp = _hemodynamic_profile(base_branch["theta_mean"], base_branch["pressures"])
        base_branch["hemodynamics"] = bp
        if scen_branch.get("theta_mean") and scen_branch.get("pressures"):
            sp = _hemodynamic_profile(scen_branch["theta_mean"], scen_branch["pressures"])
            scen_branch["hemodynamics"] = sp
            deltas = {
                "dR_mmhg_s_per_ml": round(sp["R_mmhg_s_per_ml"] - bp["R_mmhg_s_per_ml"], 3),
                "dC_ml_per_mmhg": round(sp["C_ml_per_mmhg"] - bp["C_ml_per_mmhg"], 3),
                "dHR_bpm": round(sp["HR_bpm"] - bp["HR_bpm"], 1),
                "dSV_ml": round(sp["SV_ml"] - bp["SV_ml"], 1),
                "dCO_l_per_min": round(sp["CO_l_per_min"] - bp["CO_l_per_min"], 2),
                "dSBP_mmhg": round(sp["SBP_mmhg"] - bp["SBP_mmhg"], 1),
                "dDBP_mmhg": round(sp["DBP_mmhg"] - bp["DBP_mmhg"], 1),
                "dMAP_mmhg": round(sp["MAP_mmhg"] - bp["MAP_mmhg"], 1),
                "dPP_mmhg": round(sp["PP_mmhg"] - bp["PP_mmhg"], 1),
            }
    applied = {}
    for item in result.get("applied_changes", []):
        if not isinstance(item, dict):
            continue
        param = str(item.get("parameter"))
        digits = 3 if param in ("R", "C") else 1
        old_v = round(float(item["old"]), digits) if item.get("old") is not None else None
        new_v = round(float(item["new"]), digits) if item.get("new") is not None else None
        entry: Dict[str, Any] = {"old": old_v, "new": new_v, "unit": item.get("unit")}
        if old_v is not None and new_v is not None:
            entry["delta"] = round(new_v - old_v, digits)
        applied[param] = entry
    payload = {
        "hypothetical": True,
        "baseline": base_branch,
        "scenario": scen_branch,
        "deltas": deltas,
        "applied_changes": applied,
        "requested_targets": result.get("requested_targets", {}),
        "caveats": result.get("warnings", []),
        "alerts": [],
    }
    if patient_context:
        payload["patient_context"] = patient_context
    return payload


def _slm_explanation(result: Dict[str, Any],
                     intent: Dict[str, Any],
                     patient_id: Optional[str] = None
                     ) -> Tuple[str, str, str, Dict[str, Any]]:
    """Return ``(text, source, verification, extra)`` with deterministic fallback."""
    deterministic = str(result.get("explanation") or "")
    client = _ollama_client()
    if client is None:
        return deterministic, "deterministic_fallback", "unavailable", {}
    try:
        from agents.agent_one import AgentOne
        from app.services.claim_verifier import fact_numbers_from_text

        patient_ctx = _patient_clinical_context(patient_id) if patient_id else None
        payload = _agent_one_payload(result, patient_context=patient_ctx)
        payload["intent_changes"] = intent.get("changes") or []
        body = AgentOne(client).explain_whatif(payload)
        verifier_facts = {
            **payload,
            "delta_magnitudes": [abs(float(v)) for v in (payload.get("deltas") or {}).values()],
            "model_terms": [1, 2],
            "raw_baseline": result.get("baseline", {}).get("pressures", {}),
            "raw_scenario": result.get("scenario", {}).get("pressures", {}),
            "summary_numbers": (
                fact_numbers_from_text(payload["baseline"].get("summary", ""))
                + fact_numbers_from_text(payload["scenario"].get("summary", ""))
                + fact_numbers_from_text(deterministic)
            ),
        }
        ok, violations = verify_numeric_claims(body, verifier_facts)
        if not ok:
            return (deterministic, "deterministic_fallback",
                    "claim_verification_failed",
                    {"claim_violations": list(violations[:6])})
        return body, getattr(client, "provider_name", "ollama"), "passed", {}
    except Exception as exc:  # noqa: BLE001 - optional explanation boundary
        return (deterministic, "deterministic_fallback", "error",
                {"llm_error": str(exc)[:180]})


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
            changes: List[Dict[str, Any]], *, persist: bool = True
            ) -> Dict[str, Any]:
    require_patient_access(principal, patient_id, scope="write")
    result = _compute_scenario(patient_id, changes)
    scenario_id = (_persist_scenario(
        principal, patient_id, {"changes": changes}, result)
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
                or row.deleted_at is not None):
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
    require_patient_access(principal, patient_id, scope="write")
    if principal.is_user and not principal.roles.intersection(STAFF_ROLES):
        raise StageError("assistant", "forbidden",
                         "only staff/clinicians can promote what-if scenarios", 403)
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
        if for_patient:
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
    _, pressure, _, _ = simulate_to_trace(*[float(x) for x in theta])
    pressure = np.asarray(pressure, dtype=np.float64)
    step = max(1, int(len(pressure) // 400))
    values = pressure[::step]
    times = np.arange(len(values), dtype=np.float64) * (step * 0.004)
    return {"x": [round(float(t), 3) for t in times],
            "y": [round(float(p), 3) for p in values]}


def chart(principal: Principal, patient_id: str,
          chart_id: str) -> Dict[str, Any]:
    require_patient_access(principal, patient_id, scope="read")
    if chart_id == "baseline":
        state = _state(patient_id)
        baseline_theta = state.theta_mean
        scenario_theta = None
        hypothetical = False
        term = "baseline_waveform"
    else:
        scenario = get_scenario(principal, patient_id, chart_id)
        baseline_theta = scenario["result"]["baseline"]["theta_mean"]
        scenario_theta = scenario["result"]["scenario"]["theta_mean"]
        hypothetical = True
        term = "baseline_vs_scenario"
    series = [{"name": "baseline", **_trace(baseline_theta)}]
    if scenario_theta is not None:
        series.append({"name": "scenario", **_trace(scenario_theta)})
    return {
        "chart_id": chart_id,
        "patient_id": patient_id,
        "term": term,
        "hypothetical": hypothetical,
        "labels": ["time_s"],
        "series": series,
        "units": {"x": "s", "y": "mmHg"},
        "metadata": {"source": "numerical_windkessel",
                     "downsampled": True},
    }


def _list_options() -> List[Dict[str, Any]]:
    return [{"parameter": name, **spec}
            for name, spec in SUPPORTED_PARAMETERS.items()]


def _fallback_intent(text: str) -> Dict[str, Any]:
    if BANNED_TEXT.search(text):
        return {"action": "unsupported", "message": UNSUPPORTED_MESSAGE}
    lowered = text.lower()
    if "reset" in lowered or "start over" in lowered:
        return {"action": "reset", "message": "Scenario reset."}
    if "option" in lowered or "what can" in lowered or "list" in lowered:
        return {"action": "list_options"}
    if ("how" in lowered or "current" in lowered or "summary" in lowered
            or "doing" in lowered):
        return {"action": "show_current"}
    bp = re.search(r"(\d{2,3})\s*/\s*(\d{2,3})", text)
    changes: List[Dict[str, Any]] = []
    if bp:
        changes += [{"parameter": "sbp", "mode": "set",
                     "value": float(bp.group(1))},
                    {"parameter": "dbp", "mode": "set",
                     "value": float(bp.group(2))}]
    hr = re.search(r"(?:heart rate|hr)\D{0,12}(\d{2,3})", lowered)
    if hr:
        changes.append({"parameter": "heart_rate", "mode": "set",
                        "value": float(hr.group(1))})
    sv = re.search(r"(?:stroke volume|sv)\D{0,12}(\d{2,3})", lowered)
    if sv:
        changes.append({"parameter": "stroke_volume_ml", "mode": "set",
                        "value": float(sv.group(1))})
    if changes:
        return {"action": "what_if", "changes": changes}
    if ("what if" in lowered
            or re.search(r"\b(blood pressure|pressure|bp|heart rate|hr|stroke volume)\b", lowered)):
        return {"action": "clarify",
                "message": "What blood pressure, heart rate, or stroke volume "
                           "would you like to try?"}
    return {"action": "unsupported", "message": UNSUPPORTED_MESSAGE}


def message(principal: Principal, patient_id: str, text: str
            ) -> Dict[str, Any]:
    require_patient_access(principal, patient_id, scope="read")
    clean = " ".join(str(text or "").split())[:500]
    if not clean:
        raise StageError("assistant", "text_required",
                         "message text is required", 422)
    intent = _fallback_intent(clean)
    client = None
    router_error: Optional[str] = None
    try:
        from agents.agent_two import (
            build_schema,
            build_system_prompt,
            dispatch_guard,
            parse_llm_output,
        )
        guarded = dispatch_guard(clean)
        client = _ollama_client()
        if guarded["action"] != "delegate" or client is None:
            intent = _fallback_intent(clean)
        else:
            raw = client.complete_json(
                build_system_prompt(),
                [{"role": "user", "content": clean}],
                build_schema(),
            )
            routed, _reason = parse_llm_output(raw)
            if routed is not None:
                intent = routed
    except Exception as exc:  # noqa: BLE001 - optional router boundary
        intent = _fallback_intent(clean)
        router_error = str(exc)[:180]
    action = intent["action"]
    if action == "what_if":
        try:
            result = what_if(principal, patient_id, intent["changes"])
        except StageError as exc:
            return {
                "patient_id": patient_id,
                "type": "unsupported",
                "text": _stage_error_message(exc),
                "action": intent,
                "report": None,
                "validation_status": {"deterministic": "True"},
            }
        if router_error is not None:
            explanation = str(result.get("explanation") or "")
            explanation_source = "deterministic_fallback"
            claim_verification = "error"
            slm_meta = {"llm_error": router_error}
        else:
            explanation, explanation_source, claim_verification, slm_meta = _slm_explanation(
                result, intent, patient_id=patient_id)
        validation_status = dict(result["validation_status"])
        validation_status["explanation_source"] = explanation_source
        validation_status["claim_verification"] = claim_verification
        validation_status.update(slm_meta)
        return {
            "patient_id": patient_id,
            "type": "what_if",
            "text": explanation,
            "action": intent,
            "report": result["scenario"]["report"],
            "scenario_id": result["scenario_id"],
            "chart_id": result["chart_id"],
            "validation_status": validation_status,
        }
    if action == "show_current":
        state = _state(patient_id)
        report = store.get_report(patient_id) or build_report(state)
        theta = np.asarray(state.theta_mean, dtype=np.float64)
        pressures = pressure_dict(*[float(x) for x in theta])
        profile = _hemodynamic_profile(theta, pressures)
        patient_ctx = _patient_clinical_context(patient_id)
        deterministic_text = (
            f"Current twin state ({profile['bp_category']}): "
            f"{profile['SBP_mmhg']:.1f}/{profile['DBP_mmhg']:.1f} mmHg "
            f"(MAP {profile['MAP_mmhg']:.1f}, PP {profile['PP_mmhg']:.1f} mmHg), "
            f"HR {profile['HR_bpm']:.1f} bpm, CO {profile['CO_l_per_min']:.2f} L/min. "
            f"Windkessel profile: R {profile['R_mmhg_s_per_ml']:.2f} mmHg*s/mL "
            f"({profile['resistance_category'].replace('_', ' ')}), "
            f"C {profile['C_ml_per_mmhg']:.2f} mL/mmHg "
            f"({profile['compliance_category'].replace('_', ' ')})."
        )
        v_status: Dict[str, Any] = {"deterministic": "True"}
        client = _ollama_client()
        text_out = deterministic_text
        if router_error is not None:
            v_status["explanation_source"] = "deterministic_fallback"
            v_status["claim_verification"] = "error"
            v_status["llm_error"] = router_error
        elif client is not None and hasattr(client, "generate"):
            try:
                from agents.agent_one import AgentOne
                from app.services.claim_verifier import fact_numbers_from_text

                summary_payload: Dict[str, Any] = {
                    "hypothetical": False,
                    "hemodynamics": profile,
                    "patient_context": patient_ctx,
                    "summary": report.get("summary", ""),
                }
                candidate = AgentOne(client).write_initial_report(summary_payload)
                ok, violations = verify_numeric_claims(candidate, {
                    **summary_payload,
                    "model_terms": [1, 2],
                    "summary_numbers": (
                        fact_numbers_from_text(summary_payload["summary"])
                        + fact_numbers_from_text(deterministic_text)
                    ),
                })
                if ok and candidate:
                    text_out = candidate
                    v_status["explanation_source"] = getattr(client, "provider_name", "ollama")
                    v_status["claim_verification"] = "passed"
                else:
                    v_status["explanation_source"] = "deterministic_fallback"
                    v_status["claim_verification"] = "claim_verification_failed"
                    v_status["claim_violations"] = list(violations[:6])
            except Exception as exc:
                v_status["explanation_source"] = "deterministic_fallback"
                v_status["claim_verification"] = "error"
                v_status["llm_error"] = str(exc)[:180]
        return {
            "patient_id": patient_id,
            "type": "show_current",
            "text": text_out,
            "action": intent,
            "report": report,
            "validation_status": v_status,
        }
    if action == "list_options":
        return {
            "patient_id": patient_id,
            "type": "list_options",
            "text": "Supported hypothetical parameters: " + ", ".join(
                sorted(SUPPORTED_PARAMETERS)),
            "action": intent,
            "report": None,
            "validation_status": {"deterministic": "True"},
        }
    if action == "reset":
        ensure_identity_schema()
        now = time.time()
        with session_scope() as session:
            for row in session.scalars(
                    select(AssistantScenarioRow)
                    .where(AssistantScenarioRow.patient_id == patient_id)
                    .where(AssistantScenarioRow.deleted_at.is_(None))):
                row.status = "deleted"
                row.deleted_at = now
                row.updated_at = now
        return {"patient_id": patient_id, "type": "reset",
                "text": "Scenario reset; active what-if scenarios were cleared.",
                "action": intent, "report": None,
                "validation_status": {"deterministic": "True"}}
    if action == "clarify":
        return {"patient_id": patient_id, "type": "clarify",
                "text": intent["message"], "action": intent,
                "report": None,
                "validation_status": {"deterministic": "True"}}
    return {"patient_id": patient_id, "type": "unsupported",
            "text": intent.get("message") or UNSUPPORTED_MESSAGE,
            "action": intent, "report": None,
            "validation_status": {"deterministic": "True"}}


def validate_action(principal: Principal, patient_id: str,
                    action: Dict[str, Any]) -> Dict[str, Any]:
    require_patient_access(principal, patient_id, scope="write")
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
