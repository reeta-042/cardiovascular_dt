"""Single-page formal cardiology consultation PDF renderer (pure-Python fpdf2).

Renders the output of ``build_cardiologist_dossier()`` into an A4 one-page
specialist referral sheet with native vector ECG and PPG strip charts drawn on
clinical grid lines — no matplotlib or headless browser required on 512 MB hosts.
"""

from __future__ import annotations

import math
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from app.errors import StageError

_REPLACEMENTS = {
    "\u2014": "-",
    "\u2013": "-",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2022": "-",
    "\u2026": "...",
    "\u2192": "->",
    "\u00d7": "x",
    "\u00b5": "u",
    "\u03bc": "u",
    "\u2264": "<=",
    "\u2265": ">=",
    "\u00b1": "+/-",
    "\u00a0": " ",
}


def _safe(text: Any, max_len: Optional[int] = None) -> str:
    raw = "" if text is None else str(text)
    for src, dst in _REPLACEMENTS.items():
        raw = raw.replace(src, dst)
    raw = raw.encode("latin-1", "replace").decode("latin-1")
    raw = re.sub(r"[ \t]+", " ", raw).strip()
    if max_len is not None and len(raw) > max_len:
        return raw[: max_len - 3].rstrip() + "..."
    return raw


def _fmt_date(ts: Optional[float]) -> str:
    if not ts:
        return "N/A"
    return time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(float(ts)))


def _fmt_num(val: Any, digits: int = 1, suffix: str = "") -> str:
    if val is None or isinstance(val, bool):
        return "N/A"
    try:
        num = float(val)
        if math.isnan(num) or math.isinf(num):
            return "N/A"
        return f"{num:.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return "N/A"


def _split_narrative(text: str) -> Tuple[str, List[str]]:
    """Split FINDINGS prose and numbered IMPRESSION lines from narrative text."""
    cleaned = text.replace("\r\n", "\n").strip()
    findings = ""
    impressions: List[str] = []

    match_f = re.search(r"FINDINGS:\s*", cleaned, re.IGNORECASE)
    match_i = re.search(r"IMPRESSION:\s*", cleaned, re.IGNORECASE)
    if match_f and match_i and match_i.start() > match_f.end():
        findings = cleaned[match_f.end():match_i.start()].strip()
        imp_block = cleaned[match_i.end():].strip()
        for line in imp_block.splitlines():
            s = line.strip()
            if s:
                impressions.append(s)
    elif match_f:
        findings = cleaned[match_f.end():].strip()
    else:
        lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        if lines and lines[0].upper().startswith("CARDIOLOGY SPECIALIST"):
            lines = lines[1:]
        findings = " ".join(lines)

    findings = re.sub(r"\s+", " ", findings).strip()
    return findings, impressions


def _draw_trace(
    pdf,
    values: List[float],
    x: float,
    y: float,
    w: float,
    h: float,
    color_rgb: Tuple[int, int, int],
    label: str,
    grid_rgb: Tuple[int, int, int],
    minor_rgb: Tuple[int, int, int],
) -> None:
    # Subtle clinical paper background & grid lines
    pdf.set_fill_color(253, 250, 250)
    pdf.rect(x, y, w, h, style="F")

    pdf.set_line_width(0.08)
    pdf.set_draw_color(*minor_rgb)
    gx = x + 2.0
    while gx < x + w:
        pdf.line(gx, y, gx, y + h)
        gx += 2.0
    gy = y + 2.0
    while gy < y + h:
        pdf.line(x, gy, x + w, gy)
        gy += 2.0

    pdf.set_line_width(0.16)
    pdf.set_draw_color(*grid_rgb)
    gx = x + 10.0
    while gx < x + w:
        pdf.line(gx, y, gx, y + h)
        gx += 10.0
    gy = y + h / 2.0
    pdf.line(x, gy, x + w, gy)

    finite = [float(v) for v in values if isinstance(v, (int, float)) and math.isfinite(float(v))]
    if len(finite) >= 2:
        sorted_v = sorted(finite)
        lo = sorted_v[max(0, int(len(sorted_v) * 0.01))]
        hi = sorted_v[min(len(sorted_v) - 1, int(len(sorted_v) * 0.99))]
        span = hi - lo
        pad_top = h * 0.23
        pad_bot = h * 0.11
        usable_h = h - pad_top - pad_bot
        dx = w / float(len(finite) - 1)

        pdf.set_draw_color(*color_rgb)
        pdf.set_line_width(0.32)
        prev_x = x
        norm0 = 0.5 if span < 1e-9 else max(0.0, min(1.0, (finite[0] - lo) / span))
        prev_y = y + pad_top + (1.0 - norm0) * usable_h
        for idx in range(1, len(finite)):
            cur_x = x + idx * dx
            norm = 0.5 if span < 1e-9 else max(0.0, min(1.0, (finite[idx] - lo) / span))
            cur_y = y + pad_top + (1.0 - norm) * usable_h
            pdf.line(prev_x, prev_y, cur_x, cur_y)
            prev_x, prev_y = cur_x, cur_y

    # Outer border & crisp opaque label badge
    pdf.set_draw_color(170, 178, 189)
    pdf.set_line_width(0.22)
    pdf.rect(x, y, w, h, style="D")

    lbl_text = _safe(label)
    pdf.set_font("Helvetica", "B", 6.2)
    badge_w = pdf.get_string_width(lbl_text) + 2.2
    pdf.set_fill_color(255, 255, 255)
    pdf.set_xy(x + 0.8, y + 0.5)
    pdf.set_text_color(*color_rgb)
    pdf.cell(badge_w, 2.9, lbl_text, align="C", fill=True)


def _draw_kv(pdf, x: float, y: float, label: str, value: str, w: float = 90.0) -> None:
    pdf.set_xy(x, y)
    pdf.set_font("Helvetica", "B", 7.6)
    pdf.set_text_color(28, 37, 50)
    lbl = _safe(label) + " "
    lbl_w = min(w * 0.55, pdf.get_string_width(lbl) + 0.6)
    pdf.cell(lbl_w, 3.8, lbl)
    pdf.set_font("Helvetica", "", 7.6)
    pdf.set_text_color(45, 55, 72)
    rem_w = max(8.0, w - lbl_w)
    max_chars = max(10, int(rem_w / 1.38))
    pdf.cell(rem_w, 3.8, _safe(value, max_len=max_chars))


def _draw_comparison(pdf, result: Dict[str, Any], x: float, y: float, width: float) -> None:
    """Show the saved scenario's own baseline, even if the live chart has changed."""
    before = (result.get("baseline") or {}).get("pressures") or {}
    after = (result.get("scenario") or {}).get("pressures") or {}
    keys = ("SBP", "DBP", "MAP", "PP")
    if any(not isinstance(p.get(key), (float, int)) for key in keys for p in (before, after)):
        return
    pdf.set_xy(x, y)
    pdf.set_font("Helvetica", "B", 7)
    pdf.set_text_color(27, 73, 101)
    for title in ("mmHg", "Baseline", "Scenario", "Change"):
        pdf.cell(width / 4, 4.5, title, align="L" if title == "mmHg" else "R")
    pdf.set_font("Helvetica", "", 7.2)
    pdf.set_text_color(35, 45, 58)
    pdf.set_fill_color(232, 239, 245)
    for i, key in enumerate(keys):
        y += 4.5
        pdf.set_xy(x, y)
        delta = round(after[key] - before[key], 1)
        pdf.cell(width / 4, 4.5, key, fill=i % 2 == 0)
        for value in (f"{before[key]:.1f}", f"{after[key]:.1f}", f"{delta:+.1f}" if delta else "0.0"):
            pdf.cell(width / 4, 4.5, value, align="R", fill=i % 2 == 0)
    assumptions = (result.get("scenario", {}).get("report") or {}).get("summary")
    if assumptions:
        pdf.set_xy(x, y + 6)
        pdf.set_font("Helvetica", "I", 6.9)
        pdf.multi_cell(width, 3.2, _safe(assumptions, 150))


def render_cardiologist_dossier_pdf(dossier: Dict[str, Any]) -> bytes:
    """Render a dossier dict as a single-page A4 clinical PDF."""
    try:
        from fpdf import FPDF
    except ImportError as exc:
        raise StageError(
            "dossier", "pdf_unavailable",
            "PDF rendering requires fpdf2 (`pip install fpdf2`)", 503,
        ) from exc

    margin = 12.0
    page_w = 210.0
    content_w = page_w - 2.0 * margin

    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_margins(margin, 10.0, margin)
    pdf.set_auto_page_break(auto=False)
    pdf.add_page()

    patient = dossier.get("patient") or {}
    doctor = dossier.get("assigned_doctor") or {}
    hemo = dossier.get("hemodynamics") or {}
    pressures = hemo.get("pressures") or {}
    diurnal = dossier.get("diurnal_dynamics") or {}
    ptt = dossier.get("ptt_dynamics") or {}
    ehr = dossier.get("ehr_correlates") or {}
    demo = ehr.get("demographics") or {}
    renal = ehr.get("renal_markers") or {}
    cds = dossier.get("clinical_decision_support") or {}
    promoted = dossier.get("promoted_scenarios") or []
    accepted_recs = dossier.get("accepted_recommendations") or []
    narrative_obj = dossier.get("specialist_consult_narrative") or {}
    waveform = dossier.get("waveform_preview")

    # 1. Header bar
    pdf.set_xy(margin, 9.0)
    pdf.set_font("Helvetica", "B", 20)
    pdf.set_text_color(139, 30, 36)
    w_cardio = pdf.get_string_width("Cardio")
    pdf.cell(w_cardio, 8.0, "Cardio")
    pdf.set_text_color(27, 73, 101)
    pdf.cell(45, 8.0, "SynX")

    pdf.set_xy(margin, 16.5)
    pdf.set_font("Helvetica", "I", 7.3)
    pdf.set_text_color(74, 85, 104)
    pdf.cell(95, 3.5, "Research estimate  /  Specialist review required")

    hosp_name = patient.get("hospital_name") or dossier.get("hospital_id") or "Referring Clinic"
    pdf.set_xy(margin + content_w - 78, 9.5)
    pdf.set_font("Helvetica", "B", 7.8)
    pdf.set_text_color(28, 37, 50)
    pdf.cell(78, 3.6, _safe(hosp_name, 46), align="R")
    pdf.set_xy(margin + content_w - 78, 13.1)
    pdf.set_font("Helvetica", "", 6.9)
    pdf.set_text_color(90, 101, 119)
    pdf.cell(78, 3.2, f"Dossier: {_safe(dossier.get('dossier_version', 'tier3-v1'))}", align="R")
    pdf.set_xy(margin + content_w - 78, 16.3)
    source = _safe(narrative_obj.get("source", "deterministic")).replace("_", " ")
    credit = (f"Findings wording assisted by {source.title()}"
              if narrative_obj.get("mode") == "constrained_composition" else f"Narrative from {source}")
    pdf.cell(78, 3.2, credit, align="R")

    pdf.set_draw_color(27, 73, 101)
    pdf.set_line_width(0.65)
    pdf.line(margin, 21.0, page_w - margin, 21.0)

    # 2. Study protocol subtitle
    y = 22.8
    pdf.set_xy(margin, y)
    pdf.set_font("Helvetica", "BU", 8.2)
    pdf.set_text_color(20, 28, 38)
    pdf.cell(
        content_w, 4.0,
        "Recorded history and filtered Windkessel estimates  |  Clinical confirmation required",
    )

    # 3. 2-Column Patient / Referral Metadata Grid
    y = 28.6
    right_x = margin + content_w * 0.51
    col_w = content_w * 0.49
    pat_name = patient.get("full_name") or dossier.get("patient_id") or "Unknown"
    mrn = patient.get("external_id") or dossier.get("patient_id") or "N/A"
    age_txt = f"{demo['age']} yrs" if demo.get("age") is not None else "N/A"
    if demo.get("age_reported") is False:
        age_txt += " (est.)"
    sex_txt = str(demo.get("sex") or patient.get("sex") or "N/A").title()
    dob_txt = patient.get("date_of_birth") or "N/A"

    _draw_kv(pdf, margin, y, "PATIENT:", pat_name, col_w)
    _draw_kv(pdf, right_x, y, "REFERRING FACILITY:", hosp_name, col_w)
    y += 4.1
    _draw_kv(pdf, margin, y, "MRN / ID:", mrn, col_w)
    _draw_kv(pdf, right_x, y, "ASSIGNED DOCTOR:", doctor.get("doctor_name") or "Unassigned", col_w)
    y += 4.1
    _draw_kv(pdf, margin, y, "DOB / AGE / SEX:", f"{dob_txt} | {age_txt} | {sex_txt}", col_w)
    _draw_kv(pdf, right_x, y, "DATE OF STUDY:", _fmt_date(hemo.get("last_updated")), col_w)
    y += 4.1
    plan = dossier.get("care_plan") or {}
    review = str(plan.get("review") or "review required").replace("_", " ")
    _draw_kv(pdf, margin, y, "REVIEW:", review.upper(), col_w)
    _draw_kv(pdf, right_x, y, "DATE OF REPORT:", _fmt_date(dossier.get("generated_at")), col_w)

    # 4. Compact Risk-Factor / EHR Context Rows
    y += 5.4
    risk_flags = []
    if demo.get("diabetes"):
        risk_flags.append("diabetes")
    if demo.get("smoker"):
        risk_flags.append("current smoker")
    if demo.get("bmi") is not None:
        risk_flags.append(f"BMI {_fmt_num(demo.get('bmi'), 1)}")
    cuff_txt = (
        f"{_fmt_num(demo.get('cuff_sbp_mmhg'), 0)}/{_fmt_num(demo.get('cuff_dbp_mmhg'), 0)} mmHg"
        if demo.get("cuff_sbp_mmhg") is not None and demo.get("cuff_dbp_mmhg") is not None
        else "None recorded"
    )
    renal_txt = (
        f"Cr {_fmt_num(renal.get('creatinine_mg_dl'), 2)} mg/dL, eGFR {_fmt_num(renal.get('egfr_ckd_epi_2021'), 1)}"
        if renal.get("egfr_ckd_epi_2021") is not None
        else "Not recorded"
    )
    meds_list = demo.get("medications") or []
    meds_txt = ", ".join(meds_list[:6]) if meds_list else "None recorded"

    recorded = plan.get("latest_recorded_bp") or {}
    if recorded:
        setting = {"clinic_cuff": "clinic cuff", "home_cuff": "home cuff"}.get(
            recorded.get("bp_source"), "source unspecified")
        cuff_txt = (f"{recorded['sbp']:g}/{recorded['dbp']:g} mmHg"
                    f" ({setting}, {_fmt_date(recorded['measurement_timestamp'])})")
    _draw_kv(pdf, margin, y, "Recorded BP:", f"{cuff_txt}   |   Risk Factors: {', '.join(risk_flags) or 'None reported'}", content_w)
    y += 3.8
    _draw_kv(pdf, margin, y, "Labs & Risk:", f"Renal: {renal_txt}   |   Meds: {meds_txt}", content_w)

    # 5. Horizontal-Ruled 3-Column Hemodynamic Summary Table
    y += 5.2
    pdf.set_draw_color(28, 37, 50)
    pdf.set_line_width(0.45)
    pdf.line(margin, y, page_w - margin, y)
    y += 1.6
    c1 = margin
    c2 = margin + content_w * 0.34
    c3 = margin + content_w * 0.68
    cw = content_w * 0.32

    bp_str = f"{_fmt_num(pressures.get('SBP'), 1)} / {_fmt_num(pressures.get('DBP'), 1)} mmHg"
    map_pp = f"{_fmt_num(pressures.get('MAP'), 1)} / {_fmt_num(pressures.get('PP'), 1)} mmHg"
    ptt_str = (
        f"{_fmt_num(ptt.get('mean_ptt_ms'), 1)} ms"
        if ptt.get("available") else "N/A"
    )
    dip_str = (
        f"{_fmt_num(diurnal.get('dipping_ratio_percent'), 1)}% ({diurnal.get('circadian_pattern', '')})"
        if diurnal.get("dipping_ratio_percent") is not None
        else "Unknown"
    )
    rows = [
        (("Filtered BP:", bp_str), ("Resistance (R):", _fmt_num(hemo.get("R_systemic_resistance"), 2, " mmHg*s/mL")), ("Heart Rate:", _fmt_num(hemo.get("heart_rate_bpm"), 1, " bpm"))),
        (("MAP / PP:", map_pp), ("Compliance (C):", _fmt_num(hemo.get("C_arterial_compliance"), 2, " mL/mmHg")), ("Stroke Volume:", _fmt_num(hemo.get("stroke_volume_ml"), 1, " mL"))),
        (("BP Category:", hemo.get("bp_category") or "N/A"), ("R / C status:", "Unverified"), ("Cardiac Output:", _fmt_num(hemo.get("cardiac_output_l_per_min"), 2, " L/min"))),
        (("Cuff comparison:", "See history"), ("Source:", "Twin filter"), ("PAT / Dipping:", f"{ptt_str} | {dip_str}")),
    ]
    for left, mid, right in rows:
        _draw_kv(pdf, c1, y, left[0], left[1], cw)
        _draw_kv(pdf, c2, y, mid[0], mid[1], cw)
        _draw_kv(pdf, c3, y, right[0], right[1], cw)
        y += 3.9

    y += 0.9
    pdf.line(margin, y, page_w - margin, y)

    # 6. Native Vector Synchronized ECG & PPG Waveform Strip
    y += 3.0
    pdf.set_xy(margin, y)
    pdf.set_font("Helvetica", "B", 8.0)
    pdf.set_text_color(27, 73, 101)
    if isinstance(waveform, dict) and waveform.get("ecg") and waveform.get("ppg"):
        ecg_fs = float(waveform.get("ecg_fs_hz") or waveform.get("fs_hz") or 100.0)
        ppg_fs = float(waveform.get("ppg_fs_hz") or waveform.get("fs_hz") or 50.0)
        full_dur = float(
            waveform.get("total_duration_s")
            or waveform.get("duration_s")
            or (len(waveform["ecg"]) / ecg_fs if ecg_fs > 0 else 10.0)
        )
        pdf_window_s = min(10.0, full_dur) if full_dur > 0 else 10.0
        ecg_slice = waveform["ecg"][: max(10, int(round(ecg_fs * pdf_window_s)))]
        ppg_slice = waveform["ppg"][: max(10, int(round(ppg_fs * pdf_window_s)))]
        strip_title = (
            f"ECG / PPG PREVIEW   |   {pdf_window_s:.1f} s of {full_dur:.1f} s"
            f"   |   Display rates {ecg_fs:g} / {ppg_fs:g} Hz"
            "   |   Recorded " + _fmt_date(waveform.get("timestamp"))
        )
        pdf.cell(content_w, 3.6, _safe(strip_title))
        y += 4.0
        lane_h = 17.5
        _draw_trace(
            pdf, ecg_slice, margin, y, content_w, lane_h,
            color_rgb=(176, 28, 46),
            label="ECG (Lead I rhythm strip)",
            grid_rgb=(236, 198, 200),
            minor_rgb=(247, 232, 233),
        )
        y += lane_h + 1.4
        _draw_trace(
            pdf, ppg_slice, margin, y, content_w, lane_h,
            color_rgb=(15, 98, 146),
            label="PPG (Optical pulse wave)",
            grid_rgb=(199, 222, 235),
            minor_rgb=(233, 242, 248),
        )
        y += lane_h + 0.5
        pdf.set_font("Helvetica", "", 6.0)
        pdf.set_text_color(100, 110, 125)
        ticks = 5
        for i in range(ticks + 1):
            tx = margin + (content_w * i) / ticks
            t_lbl = f"{(pdf_window_s * i) / ticks:.1f}s"
            align = "L" if i == 0 else ("R" if i == ticks else "C")
            box_x = tx if i == 0 else (tx - 10 if i == ticks else tx - 5)
            pdf.set_xy(box_x, y)
            pdf.cell(10, 2.6, t_lbl, align=align)
        y += 3.8
    else:
        pdf.cell(content_w, 3.6, "SYNCHRONIZED WAVEFORM STRIP")
        y += 4.0
        pdf.set_fill_color(246, 248, 250)
        pdf.set_draw_color(203, 213, 224)
        pdf.set_line_width(0.2)
        pdf.rect(margin, y, content_w, 9.0, style="DF")
        pdf.set_xy(margin + 3, y + 2.7)
        pdf.set_font("Helvetica", "I", 7.3)
        pdf.set_text_color(100, 116, 139)
        pdf.cell(content_w - 6, 3.6, "No raw ECG/PPG waveform strip attached to the latest observation for this session.")
        y += 11.5

    # 7. FINDINGS & IMPRESSION
    findings_text, impression_lines = _split_narrative(str(narrative_obj.get("text") or ""))
    pdf.set_xy(margin, y)
    pdf.set_font("Helvetica", "B", 8.6)
    pdf.set_text_color(20, 28, 38)
    pdf.cell(content_w, 4.0, "FINDINGS:")
    y += 4.2
    pdf.set_xy(margin, y)
    pdf.set_font("Helvetica", "", 7.9)
    pdf.set_text_color(35, 45, 58)
    pdf.multi_cell(content_w, 3.7, _safe(findings_text or "No narrative findings generated.", 640))
    y = pdf.get_y() + 2.6

    pdf.set_xy(margin, y)
    pdf.set_font("Helvetica", "B", 8.6)
    pdf.set_text_color(20, 28, 38)
    pdf.cell(content_w, 4.0, "IMPRESSION:")
    y += 4.2
    if not impression_lines:
        impression_lines = [f"1) {_safe(hemo.get('bp_category', 'Resting'))} hemodynamic profile ({bp_str})."]
    pdf.set_font("Helvetica", "B", 7.7)
    pdf.set_text_color(30, 41, 59)
    for line in impression_lines[:3]:
        if y > 206.0:
            break
        pdf.set_xy(margin + 1.0, y)
        pdf.multi_cell(content_w - 1.0, 3.6, _safe(line, 210))
        y = pdf.get_y() + 0.6

    # 8. Show cuff measurements separately from the filtered estimate.
    if y <= 188:
        y += 2.0
        pdf.set_xy(margin, y)
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.cell(content_w, 4.0, "RECORDED CUFF HISTORY  /  Last two recorded days per setting, daily means in mmHg")
        y += 4.6
        for source, label in (("clinic_cuff", "Clinic:"), ("home_cuff", "Home:")):
            days = ((plan.get("trends") or {}).get(source) or {}).get("days") or []
            values = "     |     ".join(
                f"{d['date']}    {d['sbp']}/{d['dbp']}  (n={d['count']})" for d in days[-2:])
            _draw_kv(pdf, margin, y, label, values or "No eligible readings", content_w)
            y += 3.9
        goal = (plan.get("discussion") or {}).get("agreed_goal") or "No active goal"
        follow = plan.get("follow_up") or {}
        due = follow.get("date")
        appointment = dossier.get("next_appointment_at")
        booking = _fmt_date(appointment) if appointment else "No upcoming booking"
        if due:
            booking += f" | Planned review {due}"
        _draw_kv(pdf, margin, y, "Next appointment:", booking
                 + " | Goal: " + goal.replace("_", " "), content_w)
        y += 3.9

    # 9. Clinician notes and selected, explicitly hypothetical simulations
    y = max(y + 2.2, 190.0)
    y = min(y, 212.0)
    box_h = 254.0 - y
    gap = 4.0
    half_w = (content_w - gap) / 2.0

    # Left box: Accepted recommendations
    pdf.set_fill_color(248, 250, 252)
    pdf.set_draw_color(203, 213, 224)
    pdf.set_line_width(0.22)
    pdf.rect(margin, y, half_w, box_h, style="DF")
    pdf.set_xy(margin + 2.5, y + 2.0)
    pdf.set_font("Helvetica", "B", 7.6)
    pdf.set_text_color(27, 73, 101)
    pdf.cell(half_w - 5.0, 3.6, "FOLLOW-UP AND CLINICIAN REVIEW")

    ry = y + 6.4
    pdf.set_font("Helvetica", "", 7.1)
    pdf.set_text_color(35, 45, 58)
    if plan.get("next_action"):
        pdf.set_xy(margin + 2.5, ry)
        pdf.multi_cell(half_w - 5.0, 3.2, _safe(plan["next_action"], 200))
        ry = pdf.get_y() + 0.9
    if accepted_recs:
        pdf.set_xy(margin + 2.5, ry)
        pdf.set_font("Helvetica", "B", 6.9)
        pdf.cell(half_w - 5.0, 3.0, f"Accepted by clinician ({len(accepted_recs)} on file)")
        ry += 3.5
        pdf.set_font("Helvetica", "", 6.9)
        for rec in accepted_recs[:3]:
            if ry > y + box_h - 11:
                break
            pdf.set_xy(margin + 2.5, ry)
            pdf.multi_cell(half_w - 5.0, 3.2, f"[x] {_safe(rec, 125)}")
            ry = pdf.get_y() + 0.8
    else:
        fallback_items = (
            (cds.get("diagnostic_considerations") or [])[:2]
            + (cds.get("pharmacological_considerations") or [])[:1]
        )
        pdf.set_xy(margin + 2.5, ry)
        pdf.set_font("Helvetica", "I", 6.6)
        pdf.set_text_color(100, 116, 139)
        pdf.cell(half_w - 5.0, 3.0, "No recommendations accepted. Pending review")
        ry += 3.5
        pdf.set_font("Helvetica", "", 6.9)
        pdf.set_text_color(45, 55, 72)
        for item in fallback_items:
            if ry > y + box_h - 11:
                break
            pdf.set_xy(margin + 2.5, ry)
            pdf.multi_cell(half_w - 5.0, 3.1, f"[ ] {_safe(item, 180)}")
            ry = pdf.get_y() + 0.8

    # Right box: Accepted what-if simulations
    rx = margin + half_w + gap
    pdf.set_fill_color(248, 250, 252)
    pdf.rect(rx, y, half_w, box_h, style="DF")
    pdf.set_xy(rx + 2.5, y + 2.0)
    pdf.set_font("Helvetica", "B", 7.6)
    pdf.set_text_color(27, 73, 101)
    pdf.cell(half_w - 5.0, 3.6, f"HYPOTHETICAL SCENARIOS ({len(promoted)} ON FILE)")

    sy = y + 6.4
    if promoted:
        for sc in promoted[:4]:
            if sy > y + box_h - 12:
                break
            res = sc.get("result") or {}
            b_p = (res.get("baseline") or {}).get("pressures") or {}
            s_p = (res.get("scenario") or {}).get("pressures") or {}
            mode = {"forward": "Forward", "inverse_target": "Fitted BP"}.get(
                res.get("simulation_mode"), "Legacy")
            day = _fmt_date(res.get("baseline_timestamp"))[:10]
            compare = len(promoted) == 1 and box_h >= 55 and res.get("simulation_mode") in ("forward", "inverse_target")
            header_line = f"{mode}  {day}   "
            if compare:
                targets = res.get("requested_targets") or {}
                inputs = {"sbp": ("SBP", "mmHg"), "dbp": ("DBP", "mmHg"),
                          "heart_rate": ("HR", "bpm"), "stroke_volume_ml": ("SV", "mL"),
                          "resistance": ("R", "mmHg*s/mL"), "compliance": ("C", "mL/mmHg")}
                header_line += "  ".join(f"{inputs[k][0]} {v:.4g} {inputs[k][1]}"
                                         for k, v in targets.items()
                                         if k in inputs and isinstance(v, (float, int)))
            elif b_p.get("SBP") is not None and s_p.get("SBP") is not None:
                header_line += (
                    f"{_fmt_num(b_p.get('SBP'), 0)}/{_fmt_num(b_p.get('DBP'), 0)} -> "
                    f"{_fmt_num(s_p.get('SBP'), 0)}/{_fmt_num(s_p.get('DBP'), 0)} mmHg"
                )
            pdf.set_xy(rx + 2.5, sy)
            pdf.set_font("Helvetica", "B", 6.9)
            pdf.set_text_color(28, 37, 50)
            pdf.cell(half_w - 5.0, 3.1, _safe(header_line, 66))
            sy += 3.1
            note = " ".join((sc.get("clinician_notes") or "Promoted for specialist review.").split())
            pdf.set_xy(rx + 2.5, sy)
            pdf.set_font("Helvetica", "", 6.7)
            pdf.set_text_color(55, 65, 81)
            pdf.multi_cell(half_w - 5.0, 2.9, f"Note: {_safe(note, 115)}")
            sy = pdf.get_y() + 1.2
            if compare and sy + 34 < y + box_h:
                _draw_comparison(pdf, res, rx + 2.5, sy, half_w - 5.0)
    else:
        pdf.set_xy(rx + 2.5, sy + 1.0)
        pdf.set_font("Helvetica", "I", 7.0)
        pdf.set_text_color(100, 116, 139)
        pdf.multi_cell(half_w - 5.0, 3.4, "No hypothetical what-if simulations have been promoted for specialist review.")

    pdf.set_xy(margin, y + box_h + 0.5)
    pdf.set_font("Helvetica", "I", 6.4)
    pdf.cell(content_w, 3.4, "Brief extract. Review the full record, scenario dates and clinician notes in the clinic portal.")
    # 9. Signature / Sign-Off Area
    sig_y = 269.0
    pdf.set_draw_color(74, 85, 104)
    pdf.set_line_width(0.28)
    pdf.line(margin, sig_y, margin + 72.0, sig_y)
    pdf.line(page_w - margin - 72.0, sig_y, page_w - margin, sig_y)

    pdf.set_xy(margin, sig_y + 1.2)
    pdf.set_font("Helvetica", "B", 7.4)
    pdf.set_text_color(28, 37, 50)
    pdf.cell(72.0, 3.4, _safe(hosp_name, 40))
    pdf.set_xy(margin, sig_y + 4.4)
    pdf.set_font("Helvetica", "I", 6.4)
    pdf.set_text_color(100, 116, 139)
    pdf.cell(72.0, 3.0, "Referring Clinic / Health Worker")

    pdf.set_xy(page_w - margin - 72.0, sig_y + 1.2)
    pdf.set_font("Helvetica", "B", 7.4)
    pdf.set_text_color(28, 37, 50)
    pdf.cell(72.0, 3.4, "Pending specialist review")
    pdf.set_xy(page_w - margin - 72.0, sig_y + 4.4)
    pdf.set_font("Helvetica", "I", 6.4)
    pdf.set_text_color(100, 116, 139)
    pdf.cell(72.0, 3.0, "Reviewing Cardiologist")

    # 10. Single concise one-line footer disclaimer
    pdf.set_draw_color(210, 216, 224)
    pdf.set_line_width(0.2)
    pdf.line(margin, 283.5, page_w - margin, 283.5)
    pdf.set_xy(margin, 284.7)
    pdf.set_font("Helvetica", "", 6.6)
    pdf.set_text_color(100, 116, 139)
    disclaimer = "Research only. Confirm BP with a validated cuff. Scenarios cannot predict response to treatment."
    pdf.cell(content_w - 20.0, 3.4, _safe(disclaimer, 130))
    pdf.cell(20.0, 3.4, "Page 1 of 1", align="R")

    return bytes(pdf.output())
