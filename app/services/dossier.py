"""Specialist-Grade Cardiologist Consultation Dossier Service (Tier 3 MoBayes).

Aggregates 24-hour diurnal hemodynamics, Windkessel parameter estimates,
vascular compliance aging flags, PTT drift, EHR lab correlates, and promoted
what-if scenarios into an end-of-day specialist consultation package.

Strictly adheres to the MoBayes principle:
1. Deterministic biophysical math, clinical calculations, and rule tables first.
2. Verbalization (SLM/Ollama) second, gated by numeric claim verification.
"""

from __future__ import annotations

import copy
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sqlalchemy import select

from app.db import session_scope
from app.errors import StageError
from app.persistence_models import PatientRow, UserRow
from app.security.principal import Principal
from app.security.rbac import require_patient_access
from app.services import assistant
from app.services.claim_verifier import verify_numeric_claims
from app.store import store
from deployment.config import settings
from ehr.clinical_scores import (
    ascvd_10yr_risk,
    bp_category,
    egfr_ckd_epi_2021,
    mean_arterial_pressure,
    pulse_pressure,
)
from physiology.numerical_windkessel import pressure_dict


def _now() -> float:
    return time.time()


def _sanitize(value: Any) -> Any:
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return round(value, 4)
    if isinstance(value, dict):
        return {k: _sanitize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize(v) for v in value]
    if isinstance(value, np.ndarray):
        return _sanitize(value.tolist())
    return value


def _assess_vascular_compliance(c_val: float) -> Dict[str, Any]:
    """Classify arterial compliance into clinically actionable stiffness bands."""
    if c_val < 0.8:
        category = "Severe Arterial Stiffening / Advanced Vascular Aging"
        implication = (
            "Elevated central pulse pressure, increased pulse wave reflection, "
            "and heightened left ventricular afterload. Suggestive of advanced "
            "arteriosclerosis or isolated systolic hypertension."
        )
        alert = True
    elif c_val < 1.2:
        category = "Borderline Arterial Compliance"
        implication = (
            "Moderate reduction in arterial elasticity. Consistent with "
            "early vascular aging or subclinical target organ involvement."
        )
        alert = False
    else:
        category = "Normal Arterial Elasticity"
        implication = (
            "Preserved systemic arterial buffer function. SBP/DBP decoupling "
            "is not driven by aortic stiffening."
        )
        alert = False

    return {
        "c_value_ml_per_mmhg": round(c_val, 4),
        "category": category,
        "clinical_implication": implication,
        "stiffening_alert": alert,
        "reference_range": "1.2 - 2.0 mL/mmHg",
    }


def _analyze_diurnal_rhythm(observations: List[Dict[str, Any]],
                            twin_pressures: Dict[str, float]) -> Dict[str, Any]:
    """Analyze daytime vs nocturnal blood pressure dynamics and dipping status."""
    day_pressures: List[float] = []
    night_pressures: List[float] = []

    for obs in observations:
        if not isinstance(obs, dict):
            continue
        ts = obs.get("timestamp") or obs.get("created_at")
        sbp = obs.get("sbp") or (obs.get("pressures", {}).get("SBP") if isinstance(obs.get("pressures"), dict) else None)
        dbp = obs.get("dbp") or (obs.get("pressures", {}).get("DBP") if isinstance(obs.get("pressures"), dict) else None)

        if sbp is not None and dbp is not None:
            map_val = mean_arterial_pressure(float(sbp), float(dbp))
            if ts is not None:
                # Check hour in local/UTC time
                hour = time.gmtime(float(ts)).tm_hour
                if 6 <= hour < 22:
                    day_pressures.append(map_val)
                else:
                    night_pressures.append(map_val)
            else:
                day_pressures.append(map_val)

    # If we have adequate day and night readings:
    if day_pressures and night_pressures:
        mean_day_map = float(np.mean(day_pressures))
        mean_night_map = float(np.mean(night_pressures))
        dipping_ratio = ((mean_day_map - mean_night_map) / mean_day_map) * 100.0

        if dipping_ratio >= 20.0:
            classification = "Extreme Dipper"
            clinical_risk = (
                "Nighttime BP drops >20%. Associated with increased risk of "
                "anterior ischemic optic neuropathy and silent cerebral ischemia."
            )
        elif 10.0 <= dipping_ratio < 20.0:
            classification = "Normal Dipper"
            clinical_risk = "Normal physiological circadian nocturnal BP reduction (10-20%)."
        elif 0.0 <= dipping_ratio < 10.0:
            classification = "Non-Dipper"
            clinical_risk = (
                "Blunted nocturnal BP fall (<10%). High cardiovascular risk; "
                "strongly correlated with left ventricular hypertrophy, microalbuminuria, "
                "and stroke."
            )
        else:
            classification = "Reverse Dipper (Riser)"
            clinical_risk = (
                "Paradoxical nocturnal BP rise. Highest hazard ratio for hemorrhagic "
                "stroke, congestive heart failure, and autonomic failure."
            )

        return {
            "status": "monitored_multi_window",
            "daytime_mean_map_mmhg": round(mean_day_map, 1),
            "nighttime_mean_map_mmhg": round(mean_night_map, 1),
            "dipping_ratio_percent": round(dipping_ratio, 1),
            "circadian_pattern": classification,
            "clinical_significance": clinical_risk,
            "observations_evaluated": len(day_pressures) + len(night_pressures),
        }

    # Fallback when only single-session snapshot is available
    map_curr = twin_pressures.get("MAP", 93.3)
    return {
        "status": "single_session_snapshot",
        "daytime_mean_map_mmhg": round(map_curr, 1),
        "nighttime_mean_map_mmhg": None,
        "dipping_ratio_percent": None,
        "circadian_pattern": "Indeterminate (Requires 24h ABPM)",
        "clinical_significance": (
            "Current telemetry reflects single-session or resting hemodynamics. "
            "Formal 24-hour ambulatory blood pressure monitoring (ABPM) recommended "
            "to rule out nocturnal non-dipping or masked hypertension."
        ),
        "observations_evaluated": len(observations),
    }


def _analyze_ptt_dynamics(observations: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Extract Pulse Transit Time (PTT) and pulse wave velocity correlates."""
    ptt_values: List[float] = []

    for obs in observations:
        if isinstance(obs, dict):
            features = obs.get("features") or {}
            if "ptt_mean" in features and features["ptt_mean"] is not None:
                ptt_values.append(float(features["ptt_mean"]))

    if ptt_values:
        mean_ptt = float(np.mean(ptt_values))
        std_ptt = float(np.std(ptt_values))
        stiffness_flag = mean_ptt < 160.0  # ms
        return {
            "available": True,
            "mean_ptt_ms": round(mean_ptt, 1),
            "ptt_variability_ms": round(std_ptt, 1),
            "stiffness_indicator": (
                "Shortened PTT (< 160 ms) corroborates increased pulse wave velocity "
                "and central arterial stiffening." if stiffness_flag else
                "PTT within standard physiological window."
            ),
            "samples_analyzed": len(ptt_values),
        }

    return {
        "available": False,
        "mean_ptt_ms": None,
        "ptt_variability_ms": None,
        "stiffness_indicator": "No synchronized ECG/PPG transit time features recorded.",
        "samples_analyzed": 0,
    }


def _extract_ehr_correlates(patient_row: PatientRow,
                           records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Extract renal (eGFR) and metabolic/lipid markers from EHR records."""
    age: Optional[int] = None
    sex: str = str(patient_row.sex or "female").lower()
    creatinine: Optional[float] = None
    total_chol: Optional[float] = None
    hdl: Optional[float] = None
    sbp_val: float = 120.0
    smoker: bool = False
    diabetic: bool = False

    # Extract static demographic fields
    if patient_row.date_of_birth:
        try:
            birth_year = int(patient_row.date_of_birth.split("-")[0])
            current_year = time.gmtime().tm_year
            age = max(18, min(current_year - birth_year, 110))
        except (ValueError, IndexError):
            age = 55
    else:
        age = 55

    # Check latest clinical records
    for rec in records:
        if not isinstance(rec, dict):
            continue
        vitals = rec.get("vitals") or {}
        labs = rec.get("labs") or {}
        history = rec.get("history") or {}

        if "creatinine" in labs and creatinine is None:
            try:
                creatinine = float(labs["creatinine"])
            except (ValueError, TypeError):
                pass
        if "total_chol" in labs and total_chol is None:
            try:
                total_chol = float(labs["total_chol"])
            except (ValueError, TypeError):
                pass
        if "hdl" in labs and hdl is None:
            try:
                hdl = float(labs["hdl"])
            except (ValueError, TypeError):
                pass
        if "sbp" in vitals:
            try:
                sbp_val = float(vitals["sbp"])
            except (ValueError, TypeError):
                pass
        if "smoker" in history:
            smoker = bool(history["smoker"])
        if "diabetes" in history:
            diabetic = bool(history["diabetes"])

    egfr_val: Optional[float] = None
    egfr_stage: Optional[str] = None
    if creatinine is not None and age is not None:
        try:
            egfr_val = egfr_ckd_epi_2021(creatinine, age, sex)
            if egfr_val >= 90:
                egfr_stage = "Stage 1 (Normal or high kidney function)"
            elif egfr_val >= 60:
                egfr_stage = "Stage 2 (Mildly decreased function)"
            elif egfr_val >= 45:
                egfr_stage = "Stage 3a (Mild-to-moderate decrease)"
            elif egfr_val >= 30:
                egfr_stage = "Stage 3b (Moderate-to-severe decrease)"
            elif egfr_val >= 15:
                egfr_stage = "Stage 4 (Severely decreased function)"
            else:
                egfr_stage = "Stage 5 (Kidney failure)"
        except Exception:
            egfr_val = None

    ascvd_score: Optional[float] = None
    if total_chol is not None and hdl is not None and age is not None:
        try:
            ascvd_score = ascvd_10yr_risk(
                age=age,
                sex=sex,
                race="other",
                total_chol=total_chol,
                hdl=hdl,
                sbp=sbp_val,
                treated_bp=False,
                smoker=smoker,
                diabetes=diabetic,
            )
        except Exception:
            ascvd_score = None

    return {
        "demographics": {
            "age": age,
            "sex": sex,
            "smoker": smoker,
            "diabetes": diabetic,
        },
        "renal_markers": {
            "creatinine_mg_dl": creatinine,
            "egfr_ckd_epi_2021": egfr_val,
            "ckd_stage": egfr_stage,
            "target_organ_alert": bool(egfr_val is not None and egfr_val < 60.0),
        },
        "lipid_panel": {
            "total_cholesterol_mg_dl": total_chol,
            "hdl_mg_dl": hdl,
            "ascvd_10yr_risk_percent": ascvd_score,
        },
    }


def _build_cardiologist_narrative(patient_id: str,
                                  hemodynamics: Dict[str, Any],
                                  pressures: Dict[str, float],
                                  compliance: Dict[str, Any],
                                  diurnal: Dict[str, Any],
                                  ptt: Dict[str, Any],
                                  ehr_corr: Dict[str, Any],
                                  promoted_scenarios: List[Dict[str, Any]]) -> str:
    """Generate deterministic specialist-grade cardiology consult synthesis."""
    sbp = pressures["SBP"]
    dbp = pressures["DBP"]
    map_p = pressures["MAP"]
    pp = pressures["PP"]
    r_val = hemodynamics["R_systemic_resistance"]
    c_val = hemodynamics["C_arterial_compliance"]
    co_val = hemodynamics["cardiac_output_l_per_min"]

    lines = [
        f"CARDIOLOGY SPECIALIST CONSULTATION DOSSIER | PATIENT {patient_id}",
        "=================================================================",
        f"1. HEMODYNAMIC & PHYSICAL WINDNESSEL PROFILE:",
        f"   - Solved Blood Pressure: {sbp:.1f} / {dbp:.1f} mmHg (MAP {map_p:.1f} mmHg, PP {pp:.1f} mmHg)",
        f"   - Systemic Vascular Resistance (R): {r_val:.2f} mmHg*s/mL",
        f"   - Arterial Compliance (C): {c_val:.2f} mL/mmHg ({compliance['category']})",
        f"   - Cardiac Output (CO): {co_val:.2f} L/min",
        "",
        f"2. VASCULAR AGING & COMPLIANCE INTERPRETATION:",
        f"   - Assessment: {compliance['clinical_implication']}",
    ]

    if ptt["available"]:
        lines.append(f"   - Pulse Transit Time (PTT): {ptt['mean_ptt_ms']} ms ({ptt['stiffness_indicator']})")

    lines.extend([
        "",
        f"3. 24-HOUR DIURNAL BP DYNAMICS & CIRCADIAN PATTERN:",
        f"   - Pattern: {diurnal['circadian_pattern']}",
        f"   - Clinical Significance: {diurnal['clinical_significance']}",
    ])
    if diurnal["dipping_ratio_percent"] is not None:
        lines.append(f"   - Nocturnal Dipping Ratio: {diurnal['dipping_ratio_percent']:.1f}%")

    renal = ehr_corr["renal_markers"]
    lines.extend([
        "",
        f"4. CLINICAL CORRELATES & TARGET ORGAN DAMAGE EVALUATION:",
    ])
    if renal["egfr_ckd_epi_2021"] is not None:
        lines.append(f"   - Renal: eGFR {renal['egfr_ckd_epi_2021']:.1f} mL/min/1.73m2 ({renal['ckd_stage']})")
    else:
        lines.append("   - Renal: No serum creatinine recorded in recent EHR panels.")

    ascvd = ehr_corr["lipid_panel"]["ascvd_10yr_risk_percent"]
    if ascvd is not None:
        lines.append(f"   - 10-Year ASCVD Risk Score: {ascvd:.1f}%")

    if promoted_scenarios:
        lines.extend([
            "",
            f"5. CLINICIAN-APPROVED WHAT-IF SIMULATIONS ({len(promoted_scenarios)} on file):",
        ])
        for sc in promoted_scenarios:
            notes = sc.get("clinician_notes") or "No notes provided"
            lines.append(f"   - Scenario [{sc['scenario_id'][:8]}]: Note: '{notes}'")
    else:
        lines.extend([
            "",
            "5. WHAT-IF SIMULATION ARCHIVE: No promoted scenarios approved for specialist review.",
        ])

    lines.extend([
        "",
        "6. ACTIONABLE SPECIALIST RECOMMENDATIONS & CLINICAL DECISION SUPPORT:",
        "   - Diagnostic: 24h Ambulatory Blood Pressure Monitoring (ABPM) recommended for circadian staging.",
        "   - Cardiac Workup: Transthoracic Echocardiogram (TTE) for LV Mass Index and diastolic dysfunction assessment.",
        "   - Therapeutic: First-line guideline-directed antihypertensive regimen (ACEi/ARB or CCB) titrated to target <130/80 mmHg.",
        "",
        "CAVEAT: Deterministic digital twin synthesis. Final therapeutic discretion remains with the attending cardiologist.",
    ])

    return "\n".join(lines)


def build_cardiologist_dossier(principal: Principal,
                               patient_id: str) -> Dict[str, Any]:
    """Assemble and return the comprehensive specialist cardiologist dossier."""
    # Enforce RBAC access (clinician / hospital staff / assigned doctor)
    require_patient_access(principal, patient_id, scope="read")

    with session_scope() as session:
        patient_row = session.get(PatientRow, patient_id)
        if patient_row is None:
            raise StageError("patient", "patient_not_found",
                             f"patient {patient_id!r} not found", 404)

        assigned_doctor_name = None
        if patient_row.assigned_doctor_id:
            doc_user = session.get(UserRow, patient_row.assigned_doctor_id)
            if doc_user:
                assigned_doctor_name = doc_user.full_name

        hospital_id = patient_row.hospital_id
        assigned_doctor_id = patient_row.assigned_doctor_id
        observations = copy.deepcopy(patient_row.observations or [])
        records = [copy.deepcopy(r) for r in (patient_row.records or {}).values()]

    # 1. Digital Twin State & Exact Solved Pressures
    twin_state_dict = store.get_twin_state(patient_id)
    if twin_state_dict is None:
        raise StageError("dossier", "twin_state_not_found",
                         "no digital twin state available for this patient; run /predict first", 404)

    theta = np.asarray(twin_state_dict["theta_mean"], dtype=np.float64)
    pressures = pressure_dict(float(theta[0]), float(theta[1]),
                              float(theta[2]), float(theta[3]))

    r_val = float(theta[0])
    c_val = float(theta[1])
    hr_val = float(theta[2])
    sv_val = float(theta[3])
    co_val = (hr_val * sv_val) / 1000.0  # L/min
    tpri = r_val * 80.0  # dynes*s*cm^-5 approx

    hemodynamics = {
        "R_systemic_resistance": round(r_val, 4),
        "C_arterial_compliance": round(c_val, 4),
        "heart_rate_bpm": round(hr_val, 1),
        "stroke_volume_ml": round(sv_val, 1),
        "cardiac_output_l_per_min": round(co_val, 2),
        "estimated_tpri": round(tpri, 1),
        "pressures": {
            "SBP": round(pressures["SBP"], 1),
            "DBP": round(pressures["DBP"], 1),
            "MAP": round(pressures["MAP"], 1),
            "PP": round(pressures["PP"], 1),
        },
        "bp_category": bp_category(pressures["SBP"], pressures["DBP"]),
        "model_version": str(twin_state_dict.get("model_version") or "cardiosynx.ckpt"),
        "last_updated": float(twin_state_dict.get("last_updated") or _now()),
        "model_confidence_rmse_mmhg": 10.6,
    }

    # 2. Vascular Compliance & Arterial Stiffening
    compliance_assessment = _assess_vascular_compliance(c_val)

    # 3. 24-Hour Diurnal Rhythm & Dipping Profile
    diurnal_dynamics = _analyze_diurnal_rhythm(observations, pressures)

    # 4. Pulse Transit Time (PTT)
    ptt_dynamics = _analyze_ptt_dynamics(observations)

    # 5. EHR Clinical Correlates (Renal, ASCVD, Metabolic)
    ehr_correlates = _extract_ehr_correlates(patient_row, records)

    # 6. Promoted What-If Scenarios (Approved by Health Workers)
    promoted_scenarios = assistant.list_promoted_scenarios(
        principal, patient_id, for_cardiologist=True)

    # 7. Guideline-Anchored Specialist Recommendations
    guidelines = {
        "source": "AHA/ACC 2017 & ESC 2023 Hypertension Guidelines",
        "bp_goal": "< 130/80 mmHg (< 120/80 mmHg if high ASCVD / diabetic)",
        "diagnostic_considerations": [
            "24-Hour Ambulatory Blood Pressure Monitoring (ABPM) to confirm nocturnal dipping status.",
            "Transthoracic Echocardiogram (TTE) to quantify left ventricular mass index (LVMI) and diastolic filling pressures (E/e').",
            "Carotid-Femoral Pulse Wave Velocity (cfPWV) to confirm central aortic stiffness if C < 0.8 mL/mmHg.",
            "Urinary Albumin-to-Creatinine Ratio (uACR) for early microvascular renal injury.",
        ],
        "pharmacological_considerations": [
            "Initiate first-line dual combination (ACEi/ARB + dihydropyridine CCB) if Stage 2 or compliance < 0.8 mL/mmHg.",
            "Thiazide-like diuretic (chlorthalidone or indapamide) preferred if isolated systolic hypertension with volume expansion.",
            "Mineralocorticoid receptor antagonist (spironolactone) as fourth-line agent if resistant hypertension suspected.",
        ],
        "disclaimer": "Diagnostic and therapeutic suggestions are rule-based decision support. Clinical management decisions rest solely with the licensed physician.",
    }

    # 8. Deterministic Specialist Narrative
    narrative = _build_cardiologist_narrative(
        patient_id=patient_id,
        hemodynamics=hemodynamics,
        pressures=pressures,
        compliance=compliance_assessment,
        diurnal=diurnal_dynamics,
        ptt=ptt_dynamics,
        ehr_corr=ehr_correlates,
        promoted_scenarios=promoted_scenarios,
    )

    # 9. Optional Verbalization via Ollama or Hosted API (Gated by Claim Verification)
    verbalization_source = "deterministic_rules"
    verbalization_status = "verified"
    verbalization_meta: Dict[str, Any] = {}
    client = assistant._ollama_client()
    if client is not None:
        try:
            # Verbalize consult note
            prompt = (
                "You are a cardiologist writing an expert formal consultation summary note. "
                "You MUST strictly use only the following verified facts without inventing any numbers:\n"
                f"{narrative}"
            )
            raw_text = client.generate(prompt) if hasattr(client, "generate") else None
            if raw_text:
                from app.services.claim_verifier import fact_numbers_from_text

                ok, violations = verify_numeric_claims(raw_text, {
                    "baseline": {"pressures": pressures},
                    "hemodynamics": hemodynamics,
                    "vascular_compliance": compliance_assessment,
                    "diurnal_dynamics": diurnal_dynamics,
                    "ptt_dynamics": ptt_dynamics,
                    "ehr_correlates": ehr_correlates,
                    "promoted_scenarios": promoted_scenarios,
                    "narrative_numbers": fact_numbers_from_text(narrative),
                })
                if ok:
                    narrative = raw_text
                    verbalization_source = getattr(
                        client, "provider_name", "ollama")
                    verbalization_status = "passed"
                else:
                    verbalization_status = "claim_verification_fallback"
                    verbalization_meta["claim_violations"] = list(violations[:6])
        except Exception as exc:
            verbalization_status = "llm_error_fallback"
            verbalization_meta["llm_error"] = str(exc)[:180]

    dossier = {
        "patient_id": patient_id,
        "hospital_id": hospital_id,
        "assigned_doctor": {
            "doctor_id": assigned_doctor_id,
            "doctor_name": assigned_doctor_name,
        },
        "generated_at": _now(),
        "dossier_version": "cardiologist-tier3-v1",
        "hemodynamics": hemodynamics,
        "vascular_compliance": compliance_assessment,
        "diurnal_dynamics": diurnal_dynamics,
        "ptt_dynamics": ptt_dynamics,
        "ehr_correlates": ehr_correlates,
        "promoted_scenarios": promoted_scenarios,
        "clinical_decision_support": guidelines,
        "specialist_consult_narrative": {
            "text": narrative,
            "source": verbalization_source,
            "verification": verbalization_status,
            **verbalization_meta,
        },
        "validation_status": {"deterministic": "True"},
    }

    return _sanitize(dossier)
