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
from app.persistence_models import HospitalRow, PatientRow, UserRow
from app.security.principal import Principal
from app.security.rbac import require_patient_access
from app.services import assistant
from app.services.claim_verifier import verify_numeric_claims
from app.store import store
from ehr.clinical_scores import (
    ascvd_10yr_risk,
    bp_category,
    egfr_ckd_epi_2021,
    mean_arterial_pressure,
)
from physiology.numerical_windkessel import pressure_dict
from twin.analysis_layer import REPORT_DISCLAIMER

DOSSIER_SYSTEM_PROMPT = (
    "You are a senior attending cardiologist writing a crisp, scannable specialist "
    "consultation note from a CardioSynx digital-twin dossier (designed to be read "
    "in under 60 seconds).\n\n"
    "BIOPHYSICAL MODEL CONTEXT\n"
    "Hemodynamic state parameters [R, C, HR, SV] come from Bayesian fusion + the "
    "2-element Windkessel ODE (C * dP/dt + P / R = Q(t)): systemic vascular resistance "
    "R governs steady-state afterload and MAP (~ R * CO); arterial compliance C governs "
    "central arterial buffering and pulse pressure (low C widens PP); HR and SV govern "
    "cardiac output CO = HR * SV and diastolic runoff. Shortened synchronized ECG-to-PPG "
    "Pulse Transit Time (PTT_ms) corroborates faster pulse wave velocity / arterial stiffness.\n\n"
    "OUTPUT FORMAT (exact headings, plain text, no markdown bold/code fences):\n"
    "CARDIOLOGY SPECIALIST CONSULTATION DOSSIER | PATIENT <patient_id>\n\n"
    "FINDINGS:\n"
    "1-2 tight clinical paragraphs synthesizing (a) solved resting pressures and dominant "
    "Windkessel mechanism (resistance-driven vs. stiffness-driven vs. balanced), "
    "(b) compliance category phrase verbatim and PTT_ms concordance (or absence), "
    "(c) 24h diurnal dipping pattern (or note single-session snapshot), "
    "(d) EHR renal (creatinine/eGFR/CKD stage), metabolic/ASCVD, and risk-factor context, "
    "and (e) the referring clinician's promoted what-if scenario deltas/notes and accepted "
    "recommendations if present.\n\n"
    "IMPRESSION:\n"
    "3-5 numbered lines ('1) ...', '2) ...') tailored strictly to this patient's state: "
    "primary hemodynamic phenotype, vascular/target-organ signal, rhythm/circadian data gap "
    "or finding, interpretation of promoted hypothetical scenario(s), and focused consult "
    "discussion items.\n\n"
    "STRICT RULES\n"
    "- Cite ONLY exact numbers present verbatim in the JSON dossier or baseline text; "
    "NEVER compute new numbers, percentages, averages, or invent lab values or doses.\n"
    "- Include the exact arterial compliance category string from vascular_compliance.category.\n"
    "- Keep it concise (~180-280 words). Do not append boilerplate legal disclaimers (the "
    "application renders a single footer notice)."
)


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
            raw_ptt = features.get("PTT_ms")
            if raw_ptt is None:
                raw_ptt = features.get("ptt_mean")
            if raw_ptt is not None:
                try:
                    val = float(raw_ptt)
                    if not (math.isnan(val) or math.isinf(val)):
                        ptt_values.append(val)
                except (ValueError, TypeError):
                    pass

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


def _scalar(value: Any) -> Any:
    if isinstance(value, dict) and "value" in value:
        return value["value"]
    return value


def _to_float(value: Any) -> Optional[float]:
    raw = _scalar(value)
    if raw is None or isinstance(raw, bool):
        return None
    try:
        out = float(raw)
        return None if (math.isnan(out) or math.isinf(out)) else out
    except (ValueError, TypeError):
        return None


def _extract_latest_waveform_preview(
    observations: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    for obs in reversed(observations):
        if not isinstance(obs, dict):
            continue
        wp = obs.get("waveform_preview")
        if (
            isinstance(wp, dict)
            and isinstance(wp.get("ecg"), list)
            and isinstance(wp.get("ppg"), list)
            and len(wp["ecg"]) >= 10
            and len(wp["ppg"]) >= 10
        ):
            ecg_fs = wp.get("ecg_fs_hz") or wp.get("fs_hz", 100.0)
            ppg_fs = wp.get("ppg_fs_hz") or wp.get("fs_hz", 50.0)
            return {
                "observation_id": obs.get("observation_id"),
                "timestamp": obs.get("timestamp"),
                "fs_hz": ecg_fs,
                "ecg_fs_hz": ecg_fs,
                "ppg_fs_hz": ppg_fs,
                "native_fs_hz": wp.get("native_fs_hz", obs.get("fs")),
                "duration_s": wp.get("duration_s"),
                "total_duration_s": wp.get("total_duration_s", wp.get("duration_s")),
                "ecg": wp["ecg"],
                "ppg": wp["ppg"],
            }
    return None


def _extract_ehr_correlates(patient_dob: Optional[str],
                            patient_sex: Optional[str],
                            records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Extract demographics, renal (eGFR), and lipid markers from EHR records.

    Supports both canonical ``compile_ehr_record()`` schema (``static`` /
    ``ehr_derived``) and legacy nested ``vitals`` / ``labs`` / ``history`` maps.
    """
    age: Optional[int] = None
    sex: str = str(patient_sex or "female").lower()
    creatinine: Optional[float] = None
    total_chol: Optional[float] = None
    hdl: Optional[float] = None
    sbp_val: Optional[float] = None
    dbp_val: Optional[float] = None
    bmi_val: Optional[float] = None
    smoker: Optional[bool] = None
    diabetic: Optional[bool] = None
    bp_treated: bool = False
    medications: List[str] = []
    race: str = "other"

    if patient_dob:
        try:
            birth_year = int(str(patient_dob).split("-")[0])
            current_year = time.gmtime().tm_year
            age = max(18, min(current_year - birth_year, 110))
        except (ValueError, IndexError):
            age = None

    for rec in records:
        if not isinstance(rec, dict):
            continue
        static = rec.get("static") if isinstance(rec.get("static"), dict) else {}
        derived = rec.get("ehr_derived") if isinstance(rec.get("ehr_derived"), dict) else {}
        vitals = rec.get("vitals") if isinstance(rec.get("vitals"), dict) else {}
        labs = rec.get("labs") if isinstance(rec.get("labs"), dict) else {}
        history = rec.get("history") if isinstance(rec.get("history"), dict) else {}

        if age is None:
            parsed_age = _to_float(static.get("age"))
            if parsed_age is not None:
                age = max(18, min(int(round(parsed_age)), 110))
        if not patient_sex and _scalar(static.get("sex")) is not None:
            raw_sex = str(_scalar(static.get("sex"))).strip().lower()
            if raw_sex in ("m", "male"):
                sex = "male"
            elif raw_sex in ("f", "female"):
                sex = "female"
        if _scalar(static.get("race")):
            race = str(_scalar(static.get("race"))).strip().lower()
        if creatinine is None:
            creatinine = _to_float(labs.get("creatinine"))
            if creatinine is None:
                creatinine = _to_float(static.get("creatinine"))
        if total_chol is None:
            total_chol = _to_float(labs.get("total_chol"))
            if total_chol is None:
                total_chol = _to_float(static.get("total_chol"))
        if hdl is None:
            hdl = _to_float(labs.get("hdl"))
            if hdl is None:
                hdl = _to_float(static.get("hdl"))
        if sbp_val is None:
            sbp_val = _to_float(vitals.get("sbp"))
            if sbp_val is None:
                sbp_val = _to_float(static.get("sbp"))
        if dbp_val is None:
            dbp_val = _to_float(vitals.get("dbp"))
            if dbp_val is None:
                dbp_val = _to_float(static.get("dbp"))
        if bmi_val is None:
            bmi_val = _to_float(derived.get("bmi"))
            if bmi_val is None:
                bmi_val = _to_float(static.get("bmi"))
        if smoker is None:
            raw_smoker = _scalar(history.get("smoker") if "smoker" in history else static.get("smoker"))
            if raw_smoker is not None:
                smoker = bool(raw_smoker)
        if diabetic is None:
            raw_dm = _scalar(history.get("diabetes") if "diabetes" in history else static.get("diabetes"))
            if raw_dm is not None:
                diabetic = bool(raw_dm)
        if _scalar(static.get("bp_treated")) or _scalar(history.get("bp_treated")):
            bp_treated = True
        raw_meds = static.get("medications") or history.get("medications")
        if isinstance(raw_meds, list) and not medications:
            medications = [str(m).strip() for m in raw_meds if str(m).strip()][:12]

    effective_age = age if age is not None else 55
    effective_smoker = bool(smoker) if smoker is not None else False
    effective_diabetic = bool(diabetic) if diabetic is not None else False
    effective_sbp = sbp_val if sbp_val is not None else 120.0

    egfr_val: Optional[float] = None
    egfr_stage: Optional[str] = None
    if creatinine is not None:
        try:
            egfr_val = egfr_ckd_epi_2021(creatinine, effective_age, sex)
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
    if total_chol is not None and hdl is not None:
        try:
            ascvd_score = ascvd_10yr_risk(
                age=effective_age,
                sex="F" if sex.startswith("f") else "M",
                race=race,
                total_chol=total_chol,
                hdl=hdl,
                sbp=effective_sbp,
                bp_treated=bp_treated,
                smoker=effective_smoker,
                diabetes=effective_diabetic,
            )
        except Exception:
            ascvd_score = None

    return {
        "demographics": {
            "age": effective_age,
            "age_reported": age is not None,
            "sex": sex,
            "smoker": effective_smoker,
            "diabetes": effective_diabetic,
            "bmi": bmi_val,
            "cuff_sbp_mmhg": sbp_val,
            "cuff_dbp_mmhg": dbp_val,
            "medications": medications,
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


def _build_state_aware_guidelines(
    hemodynamics: Dict[str, Any],
    diurnal: Dict[str, Any],
    ehr_corr: Dict[str, Any],
) -> Dict[str, Any]:
    sbp = float(hemodynamics["pressures"]["SBP"])
    dbp = float(hemodynamics["pressures"]["DBP"])
    pp = float(hemodynamics["pressures"]["PP"])
    hr = float(hemodynamics["heart_rate_bpm"])
    c_val = float(hemodynamics["C_arterial_compliance"])
    egfr = ehr_corr["renal_markers"].get("egfr_ckd_epi_2021")
    diabetic = bool(ehr_corr["demographics"].get("diabetes"))
    ascvd = ehr_corr["lipid_panel"].get("ascvd_10yr_risk_percent")
    high_risk = diabetic or (ascvd is not None and ascvd >= 10.0) or (egfr is not None and egfr < 60.0)

    diagnostics: List[str] = []
    if diurnal["status"] != "monitored_multi_window":
        diagnostics.append(
            "24-Hour Ambulatory Blood Pressure Monitoring (ABPM) or paired home AM/PM cuff log to confirm circadian dipping status."
        )
    elif diurnal["circadian_pattern"] in ("Non-Dipper", "Reverse Dipper (Riser)"):
        diagnostics.append(
            f"Evaluate secondary causes of {diurnal['circadian_pattern']} pattern (e.g., sleep apnea, CKD, autonomic dysfunction)."
        )
    if sbp >= 130 or dbp >= 80 or c_val < 0.8:
        diagnostics.append(
            "Transthoracic Echocardiogram (TTE) to assess left ventricular mass index (LVMI) and diastolic filling if hypertension persists."
        )
    if c_val < 0.8 or pp >= 60.0:
        diagnostics.append(
            "Consider carotid-femoral pulse wave velocity (cfPWV) or central BP check given reduced modeled arterial compliance / widened pulse pressure."
        )
    if hr >= 100.0:
        diagnostics.append("12-lead ECG and metabolic screen (TSH, hemoglobin) for resting tachycardia (> 100 bpm).")
    elif hr < 55.0:
        diagnostics.append("12-lead ECG to rule out conduction delay or AV block given resting bradycardia (< 55 bpm).")
    if egfr is None:
        diagnostics.append("Baseline metabolic panel (serum creatinine/eGFR, electrolytes) and uACR to screen for target-organ involvement.")
    elif egfr < 60.0:
        diagnostics.append("Urinary albumin-to-creatinine ratio (uACR) and serial creatinine/potassium monitoring for CKD Stage 3+.")
    if not diagnostics:
        diagnostics.append("Confirm resting profile with standardized upper-arm oscillometric cuff at routine follow-up.")

    pharma: List[str] = []
    if sbp >= 180 or dbp >= 120:
        pharma.append("Hypertensive crisis range: prioritize immediate clinical evaluation for acute target-organ damage before outpatient titration.")
    elif sbp >= 140 or dbp >= 90:
        pharma.append("Consider guideline-directed dual first-line therapy (ACEi/ARB + dihydropyridine CCB, or thiazide-like diuretic) subject to confirmed cuff readings and labs.")
        if egfr is not None and egfr < 60.0:
            pharma.append("ACEi or ARB is typically favored in reduced eGFR with repeat creatinine and potassium check within 2-4 weeks.")
    elif sbp >= 130 or dbp >= 80:
        pharma.append(
            "Lifestyle intervention first; consider single-agent antihypertensive therapy if cuff-confirmed Stage 1 persists alongside elevated cardiovascular risk."
            if high_risk else
            "Emphasize structured lifestyle therapy (sodium reduction, aerobic activity, weight optimization) and repeat cuff reassessment in 3-6 months."
        )
    elif sbp < 90 or dbp < 60:
        pharma.append("Low-pressure signal: avoid antihypertensive escalation and review current vasoactive/diuretic agents if symptomatic.")
    else:
        pharma.append("No antihypertensive escalation indicated from resting profile; reinforce preventive lifestyle habits and routine screening.")

    return {
        "source": "AHA/ACC 2017 & ESC 2023 Hypertension Guidelines",
        "bp_goal": "< 120/80 mmHg (elevated cardiometabolic/renal risk)" if high_risk else "< 130/80 mmHg",
        "diagnostic_considerations": diagnostics,
        "pharmacological_considerations": pharma,
    }


def _scenario_brief(sc: Dict[str, Any]) -> str:
    res = sc.get("result") or {}
    bp_base = (res.get("baseline") or {}).get("pressures") or {}
    bp_scen = (res.get("scenario") or {}).get("pressures") or {}
    notes = sc.get("clinician_notes") or "No referral note provided"
    bp_str = ""
    if bp_base.get("SBP") is not None and bp_scen.get("SBP") is not None:
        bp_str = (
            f" ({float(bp_base['SBP']):.1f}/{float(bp_base['DBP']):.1f} -> "
            f"{float(bp_scen['SBP']):.1f}/{float(bp_scen['DBP']):.1f} mmHg)"
        )
    return f"Scenario [{str(sc.get('scenario_id', ''))[:8]}]{bp_str}: {notes}"


def _build_cardiologist_narrative(patient_id: str,
                                  hemodynamics: Dict[str, Any],
                                  pressures: Dict[str, float],
                                  compliance: Dict[str, Any],
                                  diurnal: Dict[str, Any],
                                  ptt: Dict[str, Any],
                                  ehr_corr: Dict[str, Any],
                                  promoted_scenarios: List[Dict[str, Any]],
                                  accepted_recommendations: List[str]) -> str:
    """Generate deterministic state- and physics-grounded consult note."""
    sbp = pressures["SBP"]
    dbp = pressures["DBP"]
    map_p = pressures["MAP"]
    pp = pressures["PP"]
    r_val = hemodynamics["R_systemic_resistance"]
    c_val = hemodynamics["C_arterial_compliance"]
    hr_val = hemodynamics["heart_rate_bpm"]
    sv_val = hemodynamics["stroke_volume_ml"]
    co_val = hemodynamics["cardiac_output_l_per_min"]
    bp_cat = hemodynamics["bp_category"]

    if r_val > 1.3 and c_val < 0.8:
        driver = "combined elevated systemic vascular resistance and reduced arterial compliance"
    elif r_val > 1.3:
        driver = "predominantly resistance-driven afterload elevation"
    elif c_val < 0.8:
        driver = "predominantly stiffness-driven arterial buffering loss with widened pulse pressure"
    elif r_val < 0.7:
        driver = "reduced modeled systemic vascular resistance"
    else:
        driver = "balanced systemic resistance and arterial buffering"

    findings_parts = [
        (
            f"Modeled resting 2-element Windkessel profile demonstrates blood pressure of "
            f"{sbp:.1f}/{dbp:.1f} mmHg (MAP {map_p:.1f} mmHg, PP {pp:.1f} mmHg; {bp_cat}), "
            f"HR {hr_val:.1f} bpm, SV {sv_val:.1f} mL, and CO {co_val:.2f} L/min. "
            f"Latent vascular estimates show R = {r_val:.2f} mmHg*s/mL and C = {c_val:.2f} mL/mmHg "
            f"({compliance['category']}), consistent with {driver}."
        )
    ]
    if ptt["available"]:
        findings_parts.append(
            f"Synchronized ECG/PPG pulse transit time averages {ptt['mean_ptt_ms']} ms "
            f"(SD {ptt['ptt_variability_ms']} ms across {ptt['samples_analyzed']} windows): "
            f"{ptt['stiffness_indicator']}"
        )
    if diurnal["dipping_ratio_percent"] is not None:
        findings_parts.append(
            f"Multi-window circadian profile shows daytime MAP {diurnal['daytime_mean_map_mmhg']} mmHg "
            f"vs. nighttime MAP {diurnal['nighttime_mean_map_mmhg']} mmHg "
            f"(dipping {diurnal['dipping_ratio_percent']:.1f}%; {diurnal['circadian_pattern']})."
        )
    else:
        findings_parts.append(
            f"Telemetry reflects a single-session snapshot (MAP {diurnal['daytime_mean_map_mmhg']} mmHg); "
            f"circadian pattern is {diurnal['circadian_pattern']}."
        )

    demo = ehr_corr["demographics"]
    renal = ehr_corr["renal_markers"]
    ascvd = ehr_corr["lipid_panel"]["ascvd_10yr_risk_percent"]
    ehr_bits: List[str] = []
    if demo.get("cuff_sbp_mmhg") is not None and demo.get("cuff_dbp_mmhg") is not None:
        ehr_bits.append(f"recorded cuff BP {demo['cuff_sbp_mmhg']:.1f}/{demo['cuff_dbp_mmhg']:.1f} mmHg")
    if renal["egfr_ckd_epi_2021"] is not None:
        ehr_bits.append(
            f"creatinine {renal['creatinine_mg_dl']} mg/dL, eGFR {renal['egfr_ckd_epi_2021']:.1f} "
            f"mL/min/1.73m2 ({renal['ckd_stage']})"
        )
    if ascvd is not None:
        ehr_bits.append(f"10-year ASCVD risk {ascvd:.1f}%")
    if demo.get("smoker"):
        ehr_bits.append("active smoker")
    if demo.get("diabetes"):
        ehr_bits.append("diabetes mellitus")
    if ehr_bits:
        findings_parts.append("EHR correlates: " + "; ".join(ehr_bits) + ".")
    else:
        findings_parts.append("No renal or lipid panel correlates currently recorded in EHR.")

    impressions = [
        f"1) {bp_cat} hemodynamic profile ({sbp:.1f}/{dbp:.1f} mmHg, MAP {map_p:.1f} mmHg) with {driver}.",
        f"2) {compliance['category']} (C = {c_val:.2f} mL/mmHg)"
        + (f", mean PTT {ptt['mean_ptt_ms']} ms." if ptt["available"] else "; no PTT series on file."),
    ]
    if renal["egfr_ckd_epi_2021"] is not None:
        impressions.append(
            f"3) Renal marker: eGFR {renal['egfr_ckd_epi_2021']:.1f} mL/min/1.73m2 ({renal['ckd_stage']})"
            + (" - target-organ alert." if renal["target_organ_alert"] else ".")
        )
    else:
        impressions.append(f"3) Circadian status: {diurnal['circadian_pattern']}; baseline renal panel pending.")
    if promoted_scenarios:
        briefs = "; ".join(_scenario_brief(sc).rstrip(".") for sc in promoted_scenarios[:3])
        impressions.append(
            f"4) {len(promoted_scenarios)} clinician-promoted what-if scenario(s): {briefs}."
        )
    if accepted_recommendations:
        impressions.append(
            f"{len(impressions) + 1}) {len(accepted_recommendations)} referring-clinician accepted recommendation(s) attached for review."
        )

    return "\n".join([
        f"CARDIOLOGY SPECIALIST CONSULTATION DOSSIER | PATIENT {patient_id}",
        "",
        "FINDINGS:",
        " ".join(findings_parts),
        "",
        "IMPRESSION:",
        *impressions,
    ])


def _merge_patient_records(patient_id: str, inline_records: Any) -> List[Dict[str, Any]]:
    """Combine normalized clinical_records rows (newest first) and inline records."""
    merged: List[Dict[str, Any]] = []
    seen = set()
    for rec in store.list_records(patient_id, limit=50):
        if not isinstance(rec, dict):
            continue
        rid = rec.get("record_id")
        if rid:
            seen.add(rid)
        merged.append(copy.deepcopy(rec))
    values = list(inline_records.values()) if isinstance(inline_records, dict) else []
    for rec in reversed(values):
        if not isinstance(rec, dict):
            continue
        rid = rec.get("record_id")
        if rid and rid in seen:
            continue
        if rid:
            seen.add(rid)
        merged.append(copy.deepcopy(rec))
    return merged


def _merge_patient_observations(patient_id: str, inline_observations: Any) -> List[Dict[str, Any]]:
    """Combine store observations and inline row observations oldest -> newest."""
    merged: List[Dict[str, Any]] = []
    seen = set()
    # store.list_observations returns newest first
    from_store = list(reversed(store.list_observations(patient_id, limit=50)))
    inline = list(inline_observations) if isinstance(inline_observations, list) else []
    for obs in from_store + inline:
        if not isinstance(obs, dict):
            continue
        oid = obs.get("observation_id")
        if oid and oid in seen:
            continue
        if oid:
            seen.add(oid)
        merged.append(copy.deepcopy(obs))
    merged.sort(key=lambda item: float(item.get("timestamp") or item.get("created_at") or 0.0))
    return merged


def build_cardiologist_dossier(principal: Principal,
                               patient_id: str, *,
                               use_ai: bool = True) -> Dict[str, Any]:
    """Assemble and return the comprehensive specialist cardiologist dossier."""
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

        hospital_name = None
        if patient_row.hospital_id:
            hosp = session.get(HospitalRow, patient_row.hospital_id)
            if hosp:
                hospital_name = hosp.name

        hospital_id = patient_row.hospital_id
        assigned_doctor_id = patient_row.assigned_doctor_id
        patient_meta = {
            "patient_id": patient_id,
            "full_name": patient_row.full_name,
            "external_id": patient_row.external_id,
            "date_of_birth": patient_row.date_of_birth,
            "sex": patient_row.sex,
            "hospital_name": hospital_name,
        }
        inline_observations = copy.deepcopy(patient_row.observations or [])
        inline_records = copy.deepcopy(patient_row.records or {})

    observations = _merge_patient_observations(patient_id, inline_observations)
    records = _merge_patient_records(patient_id, inline_records)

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
    co_val = (hr_val * sv_val) / 1000.0
    tpri = r_val * 80.0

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

    compliance_assessment = _assess_vascular_compliance(c_val)
    diurnal_dynamics = _analyze_diurnal_rhythm(observations, pressures)
    ptt_dynamics = _analyze_ptt_dynamics(observations)
    ehr_correlates = _extract_ehr_correlates(
        patient_meta["date_of_birth"], patient_meta["sex"], records)
    waveform_preview = _extract_latest_waveform_preview(observations)

    promoted_scenarios = assistant.list_promoted_scenarios(
        principal, patient_id, for_cardiologist=True)

    accepted_recommendations: List[str] = []
    seen_recs = set()
    for sc in promoted_scenarios:
        for rec_text in sc.get("accepted_recommendations") or []:
            key = str(rec_text).strip().lower()
            if key and key not in seen_recs:
                seen_recs.add(key)
                accepted_recommendations.append(str(rec_text).strip())

    guidelines = _build_state_aware_guidelines(
        hemodynamics, diurnal_dynamics, ehr_correlates)

    narrative = _build_cardiologist_narrative(
        patient_id=patient_id,
        hemodynamics=hemodynamics,
        pressures=pressures,
        compliance=compliance_assessment,
        diurnal=diurnal_dynamics,
        ptt=ptt_dynamics,
        ehr_corr=ehr_correlates,
        promoted_scenarios=promoted_scenarios,
        accepted_recommendations=accepted_recommendations,
    )

    verbalization_source = "deterministic_rules"
    verbalization_status = "verified"
    verbalization_meta: Dict[str, Any] = {}
    client = assistant._ollama_client() if use_ai else None
    if client is not None and hasattr(client, "generate"):
        try:
            import json
            from app.services.claim_verifier import fact_numbers_from_text

            prompt_context = {
                "patient_id": patient_id,
                "hemodynamics": hemodynamics,
                "vascular_compliance": compliance_assessment,
                "diurnal_dynamics": diurnal_dynamics,
                "ptt_dynamics": ptt_dynamics,
                "ehr_correlates": ehr_correlates,
                "accepted_recommendations": accepted_recommendations,
                "promoted_scenarios": [
                    {
                        "scenario_id": str(sc.get("scenario_id", ""))[:8],
                        "clinician_notes": sc.get("clinician_notes"),
                        "accepted_recommendations": sc.get("accepted_recommendations") or [],
                        "baseline_pressures": _sanitize(((sc.get("result") or {}).get("baseline") or {}).get("pressures")),
                        "scenario_pressures": _sanitize(((sc.get("result") or {}).get("scenario") or {}).get("pressures")),
                    }
                    for sc in promoted_scenarios[:5]
                ],
                "guidelines": guidelines,
            }
            user_prompt = (
                "Synthesize the specialist consultation note for this verified dossier JSON.\n"
                f"DOSSIER_JSON:\n{json.dumps(prompt_context, indent=2)}\n\n"
                f"BASELINE_REFERENCE_FACTS:\n{narrative}"
            )
            try:
                raw_text = client.generate(user_prompt, system=DOSSIER_SYSTEM_PROMPT)
            except TypeError:
                raw_text = client.generate(f"{DOSSIER_SYSTEM_PROMPT}\n\n{user_prompt}")
            if raw_text:
                id_nums = fact_numbers_from_text(patient_id)
                notes_blob = " ".join(
                    str(sc.get("clinician_notes") or "") for sc in promoted_scenarios[:5]
                )
                recs_blob = " ".join(accepted_recommendations)
                ok, violations = verify_numeric_claims(raw_text, {
                    "baseline": {"pressures": pressures},
                    "hemodynamics": hemodynamics,
                    "vascular_compliance": compliance_assessment,
                    "diurnal_dynamics": diurnal_dynamics,
                    "ptt_dynamics": ptt_dynamics,
                    "ehr_correlates": ehr_correlates,
                    "promoted_scenarios": prompt_context["promoted_scenarios"],
                    "list_indices": [1, 2, 3, 4, 5, 6],
                    "patient_id_numbers": id_nums + [abs(v) for v in id_nums],
                    "clinician_note_numbers": fact_numbers_from_text(notes_blob),
                    "accepted_rec_numbers": fact_numbers_from_text(recs_blob),
                    "narrative_numbers": fact_numbers_from_text(narrative),
                    "guideline_numbers": fact_numbers_from_text(json.dumps(guidelines)),
                })
                if ok:
                    narrative = raw_text
                    verbalization_source = getattr(client, "provider_name", "ollama")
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
        "patient": patient_meta,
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
        "waveform_preview": waveform_preview,
        "ehr_correlates": ehr_correlates,
        "accepted_recommendations": accepted_recommendations,
        "promoted_scenarios": promoted_scenarios,
        "clinical_decision_support": guidelines,
        "specialist_consult_narrative": {
            "text": narrative,
            "source": verbalization_source,
            "verification": verbalization_status,
            **verbalization_meta,
        },
        "validation_status": {"deterministic": "True"},
        "disclaimer": REPORT_DISCLAIMER,
    }

    return _sanitize(dossier)
