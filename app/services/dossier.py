"""Deterministic specialist review dossier from recorded and simulated data."""

from __future__ import annotations

import copy
import math
import time
from typing import Any, Dict, List, Optional

import numpy as np
from sqlalchemy import select

from app.db import session_scope
from app.errors import StageError
from app.persistence_models import AppointmentRow, HospitalRow, PatientRow, UserRow
from app.security.principal import Principal
from app.security.rbac import (
    CLINICIAN,
    HOSPITAL_ADMIN,
    has_active_consent,
    require_hospital_access,
    require_patient_access,
)
from app.services import assistant, narratives
from app.services.care import care_for
from app.store import store
from ehr.clinical_scores import egfr_ckd_epi_2021
from physiology.numerical_windkessel import pressure_dict
from twin.analysis_layer import REPORT_DISCLAIMER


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
    """Expose the parameter without assigning a vascular diagnosis."""
    return {
        "c_value_ml_per_mmhg": round(c_val, 4),
        "category": "Unverified model parameter",
        "clinical_implication": "Arterial stiffness cannot be established from this estimate.",
        "stiffening_alert": False,
        "reference_range": None,
    }


def _analyze_diurnal_rhythm(observations: List[Dict[str, Any]],
                            twin_pressures: Dict[str, float]) -> Dict[str, Any]:
    """Visit snapshots lack verified sleep/wake and ambulatory reference data."""
    return {
        "status": "insufficient_data",
        "daytime_mean_map_mmhg": None, "nighttime_mean_map_mmhg": None,
        "dipping_ratio_percent": None, "circadian_pattern": "Indeterminate",
        "clinical_significance": "Clinic recordings cannot establish nocturnal dipping.",
        "observations_evaluated": len(observations),
    }


def _analyze_ptt_dynamics(observations: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize ECG-to-PPG arrival timing under the legacy PTT key."""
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
        return {
            "available": True,
            "mean_ptt_ms": round(mean_ptt, 1),
            "ptt_variability_ms": round(std_ptt, 1),
            "stiffness_indicator": "Pulse arrival time includes the pre-ejection period. "
                                   "Arterial stiffness remains unverified.",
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
        if not isinstance(obs, dict) or obs.get("historical"):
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
                "timestamp": (obs.get("capture_start_us") or 0) / 1e6 or obs.get("timestamp"),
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
    sex = str(patient_sex or "").lower()
    creatinine: Optional[float] = None
    total_chol: Optional[float] = None
    hdl: Optional[float] = None
    sbp_val: Optional[float] = None
    dbp_val: Optional[float] = None
    bmi_val: Optional[float] = None
    smoker: Optional[bool] = None
    diabetic: Optional[bool] = None
    medications: List[str] = []

    if patient_dob:
        try:
            birth_year = int(str(patient_dob).split("-")[0])
            current_year = time.gmtime().tm_year
            age = current_year - birth_year
        except (ValueError, IndexError):
            age = None

    for rec in records:
        if not isinstance(rec, dict) or rec.get("status") not in (None, "validated"):
            continue
        static = rec.get("static") if isinstance(rec.get("static"), dict) else {}
        derived = rec.get("ehr_derived") if isinstance(rec.get("ehr_derived"), dict) else {}
        vitals = rec.get("vitals") if isinstance(rec.get("vitals"), dict) else {}
        labs = rec.get("labs") if isinstance(rec.get("labs"), dict) else {}
        history = rec.get("history") if isinstance(rec.get("history"), dict) else {}

        if age is None:
            parsed_age = _to_float(static.get("age"))
            if parsed_age is not None:
                age = int(parsed_age)
        if not sex and _scalar(static.get("sex")) is not None:
            raw_sex = str(_scalar(static.get("sex"))).strip().lower()
            if raw_sex in ("m", "male"):
                sex = "male"
            elif raw_sex in ("f", "female"):
                sex = "female"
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
            for source in (vitals, static):
                pair = (_to_float(source.get("sbp")), _to_float(source.get("dbp")))
                if None not in pair and pair[0] > pair[1]:
                    sbp_val, dbp_val = pair
                    break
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
        raw_meds = static.get("medications") or history.get("medications")
        if isinstance(raw_meds, list) and not medications:
            medications = [str(m).strip() for m in raw_meds if str(m).strip()][:12]

    egfr_val = None
    if (creatinine is not None and creatinine > 0 and age is not None
            and 18 <= age <= 120 and sex in ("m", "male", "f", "female")):
        egfr_val = egfr_ckd_epi_2021(creatinine, age, sex)

    return {
        "demographics": {
            "age": age,
            "age_reported": age is not None,
            "sex": sex or None,
            "smoker": smoker,
            "diabetes": diabetic,
            "bmi": bmi_val,
            "cuff_sbp_mmhg": sbp_val,
            "cuff_dbp_mmhg": dbp_val,
            "medications": medications,
        },
        "renal_markers": {
            "creatinine_mg_dl": creatinine,
            "egfr_ckd_epi_2021": egfr_val,
            "ckd_stage": None,
            "target_organ_alert": bool(egfr_val is not None and egfr_val < 60.0),
        },
        "lipid_panel": {
            "total_cholesterol_mg_dl": total_chol,
            "hdl_mg_dl": hdl,
            "ascvd_10yr_risk_percent": None,
            "reason": "An individual risk score requires verified inputs and a locally appropriate model.",
        },
    }


def _build_state_aware_guidelines(
    hemodynamics: Dict[str, Any],
    diurnal: Dict[str, Any],
    ehr_corr: Dict[str, Any],
) -> Dict[str, Any]:
    """Keep the dossier useful without inferring treatment from a simulation."""
    return {
        "source": "WHO HEARTS counselling and Nigeria hypertension guidelines",
        "bp_goal": "Confirm an individual goal with the treating clinician.",
        "diagnostic_considerations": [
            "Confirm blood pressure with a validated upper-arm cuff. Check symptoms, "
            "measurement conditions and readings on separate days.",
            "Review existing diagnoses and kidney history before agreeing lifestyle goals.",
        ],
        "pharmacological_considerations": [
            "No antihypertensive escalation or dose change can be determined from a "
            "model estimate. Review prescribed medicines, access and side effects with the clinician."
        ],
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
    mode = {"inverse_target": "BP target fitted", "forward": "fixed-input simulation"}.get(
        res.get("simulation_mode"), "legacy scenario")
    return f"{mode} [{str(sc.get('scenario_id', ''))[:8]}]{bp_str}. Clinician note: {notes}"


def _build_cardiologist_narrative(patient_id: str,
                                  hemodynamics: Dict[str, Any],
                                  pressures: Dict[str, float],
                                  compliance: Dict[str, Any],
                                  diurnal: Dict[str, Any],
                                  ptt: Dict[str, Any],
                                  ehr_corr: Dict[str, Any],
                                  promoted_scenarios: List[Dict[str, Any]],
                                  accepted_recommendations: List[str],
                                  opening: Optional[str] = None) -> str:
    """Keep the clinical impression, history and referral instructions local."""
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

    findings_parts = [
        opening or (
            f"The longitudinal filter estimates BP at "
            f"{sbp:.1f}/{dbp:.1f} mmHg (MAP {map_p:.1f} mmHg, PP {pp:.1f} mmHg; {bp_cat}), "
            f"HR {hr_val:.1f} bpm, SV {sv_val:.1f} mL, and CO {co_val:.2f} L/min."
        ),
        f"Latent vascular estimates show R = {r_val:.2f} mmHg*s/mL and C = {c_val:.2f} mL/mmHg "
        f"({compliance['category']}).",
    ]
    if ptt["available"]:
        findings_parts.append(
            f"ECG-to-PPG pulse arrival time averages {ptt['mean_ptt_ms']} ms "
            f"(SD {ptt['ptt_variability_ms']} ms across {ptt['samples_analyzed']} windows): "
            f"{ptt['stiffness_indicator']}"
        )
    findings_parts.append(diurnal["clinical_significance"])

    demo = ehr_corr["demographics"]
    renal = ehr_corr["renal_markers"]
    ascvd = ehr_corr["lipid_panel"]["ascvd_10yr_risk_percent"]
    ehr_bits: List[str] = []
    if demo.get("cuff_sbp_mmhg") is not None and demo.get("cuff_dbp_mmhg") is not None:
        ehr_bits.append(f"recorded BP {demo['cuff_sbp_mmhg']:.1f}/{demo['cuff_dbp_mmhg']:.1f} mmHg")
    if renal["egfr_ckd_epi_2021"] is not None:
        ehr_bits.append(
            f"creatinine {renal['creatinine_mg_dl']} mg/dL, eGFR {renal['egfr_ckd_epi_2021']:.1f} "
            "mL/min/1.73m2. Chronicity is unconfirmed"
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
        f"1) {bp_cat} hemodynamic profile ({sbp:.1f}/{dbp:.1f} mmHg, MAP {map_p:.1f} mmHg). Confirm with a validated cuff.",
        f"2) {compliance['category']} (C = {c_val:.2f} mL/mmHg)"
        + (f", mean pulse arrival time {ptt['mean_ptt_ms']} ms." if ptt["available"] else "; no arrival timing series on file."),
    ]
    if renal["egfr_ckd_epi_2021"] is not None:
        impressions.append(
            f"3) Renal marker: eGFR {renal['egfr_ckd_epi_2021']:.1f} mL/min/1.73m2"
            + (". Review prior results and repeat as clinically indicated." if renal["target_organ_alert"] else ".")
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
    merged.sort(key=lambda r: r.get("measurement_timestamp") or 0, reverse=True)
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
    merged.sort(key=lambda item: (item.get("capture_start_us") or 0) / 1e6
                or float(item.get("timestamp") or item.get("created_at") or 0.0))
    return merged


def build_cardiologist_dossier(principal: Principal,
                               patient_id: str, *,
                               use_ai: bool = True) -> Dict[str, Any]:
    """Assemble and return the comprehensive specialist cardiologist dossier."""
    patient = require_patient_access(principal, patient_id, scope="read")
    require_hospital_access(principal, patient.hospital_id,
                            allowed_roles={HOSPITAL_ADMIN, CLINICIAN})

    if not (principal.is_user or principal.is_dev) or not has_active_consent(patient):
        raise StageError("dossier", "forbidden", "Check staff login and patient consent.", 403)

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
        generated_at = _now()
        # The intake follow-up date is a plan. Only the appointment ledger
        # confirms a booking, and a cancelled visit must disappear on re-render.
        next_visit = session.scalar(
            select(AppointmentRow.scheduled_at).where(
                AppointmentRow.patient_id == patient_id,
                AppointmentRow.hospital_id == hospital_id,
                AppointmentRow.status == "scheduled",
                AppointmentRow.scheduled_at >= generated_at,
            ).order_by(AppointmentRow.scheduled_at).limit(1)
        )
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

    hemodynamics = {
        "R_systemic_resistance": round(r_val, 4),
        "C_arterial_compliance": round(c_val, 4),
        "heart_rate_bpm": round(hr_val, 1),
        "stroke_volume_ml": round(sv_val, 1),
        "cardiac_output_l_per_min": round(co_val, 2),
        "estimated_tpri": None,  # No verified indexed vascular resistance.
        "pressures": {
            "SBP": round(pressures["SBP"], 1),
            "DBP": round(pressures["DBP"], 1),
            "MAP": round(pressures["MAP"], 1),
            "PP": round(pressures["PP"], 1),
        },
        "bp_category": "Unconfirmed estimate",
        "source": "longitudinal_filter",
        "model_version": str(twin_state_dict.get("model_version") or "cardiosynx.ckpt"),
        "last_updated": float(twin_state_dict.get("last_updated") or _now()),
        "model_confidence_rmse_mmhg": None,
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

    plan = care_for(patient_id)
    status = {"deterministic": "True"}
    if use_ai:
        written = narratives.specialist(patient, hemodynamics, plan, status=status)
    else:
        written = None
        narratives.explain_status(status, reason="ai_disabled_for_request")
    origin = written[1] if written else {"source": "deterministic_rules"}
    narrative = _build_cardiologist_narrative(
        opening=written[0]["specialist"] if written else None,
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

    dossier = {
        "patient_id": patient_id,
        "hospital_id": hospital_id,
        "patient": patient_meta,
        "assigned_doctor": {
            "doctor_id": assigned_doctor_id,
            "doctor_name": assigned_doctor_name,
        },
        "generated_at": generated_at,
        "next_appointment_at": next_visit,
        "dossier_version": "cardiologist-tier3-v2",
        "hemodynamics": hemodynamics,
        "vascular_compliance": compliance_assessment,
        "diurnal_dynamics": diurnal_dynamics,
        "ptt_dynamics": ptt_dynamics,
        "waveform_preview": waveform_preview,
        "ehr_correlates": ehr_correlates,
        "accepted_recommendations": accepted_recommendations,
        "promoted_scenarios": promoted_scenarios,
        "clinical_decision_support": guidelines,
        "care_plan": plan,
        "specialist_consult_narrative": {
            "text": narrative,
            **origin,
            "verification": "clinical_review_required",
        },
        "validation_status": status,
        "disclaimer": REPORT_DISCLAIMER,
    }

    return _sanitize(dossier)
