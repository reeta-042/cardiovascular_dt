"""Deterministic primary-care discussion support. See CARDIOSYNX_CARE.md."""

from datetime import datetime, timedelta, timezone
from statistics import mean

LAGOS = timezone(timedelta(hours=1))
RED_FLAGS = (
    "For chest pain, trouble breathing, new weakness, speech or vision changes "
    "or a sudden severe headache, seek emergency care now. Do not wait for a BP check."
)
CHECK = (
    "Confirm BP with a validated upper-arm cuff at your health centre. "
    "Never change medication based on this estimate."
)
SOURCES = {
    "hearts": "https://iris.who.int/bitstream/handle/10665/260422/WHO-NMH-NVI-18.1-eng.pdf",
    "nigeria": "https://www.differentiatedservicedelivery.org/wp-content/uploads/HTN-GUIDELINES-2023_2028_21AUG_OK_131023.pdf",
    "food": "https://extranet.who.int/ncdccs/Data/NGA_B17_s21_NutritionalGuideline.pdf",
    "dash": "https://www.nhlbi.nih.gov/health/dash-eating-plan",
    "safety": "https://www.who.int/news-room/fact-sheets/detail/hypertension",
    "low": "https://www.heart.org/en/health-topics/high-blood-pressure/the-facts-about-high-blood-pressure/low-blood-pressure-when-blood-pressure-is-too-low",
    "severe": "https://www.heart.org/en/health-topics/high-blood-pressure/understanding-blood-pressure-readings/when-to-call-911-for-high-blood-pressure",
    "estimates": "https://newsroom.heart.org/news/cuffless-blood-pressure-technologies-in-wearable-devices-show-promise-to-transform-care",
}


def day(ts):
    return datetime.fromtimestamp(ts, LAGOS).date().isoformat()


def counselling(answers, *, hold=False, supervised=False):
    """Information for discussion. Never prescribe drugs, salt substitutes or exercise."""
    diet = ["Ask your care team how a DASH-style eating pattern with less sodium "
            "fits your needs. Discuss beans, vegetables and whole grains."]
    activity = ["Ask which movements are safe for you before increasing activity."]
    if answers.get("salty_seasoning"):
        diet.append("Try fewer seasoning cubes in soup or stew. Use onion, garlic "
                    "or other spices for flavour and avoid extra salt at the table.")
    if supervised or answers.get("kidney_disease") or answers.get("dietary_restrictions"):
        diet = ["Review your individual food and salt needs with your care team. "
                "Check before using a potassium salt substitute."]
    if hold:
        diet = ["Discuss food goals after the urgent assessment."]
        activity = ["Defer exercise until a health professional has assessed you."]
    elif (not supervised and answers.get("activity_restricted") is False
          and answers.get("symptoms") == []):
        minutes = answers.get("moderate_activity_minutes_week")
        if minutes is not None and minutes >= 150:
            activity.append("Discuss how to maintain your current routine safely.")
        else:
            activity.append("If cleared, start with short walks and increase gradually. "
                            "Discuss a goal of 150 minutes of moderate activity per week.")
    result = {"diet": diet, "activity": activity, "monitoring": [CHECK]}
    if not hold:
        if answers.get("tobacco_use"):
            result["tobacco"] = ["Ask the clinic for help choosing a quit date and support."]
        if answers.get("alcohol_use"):
            result["alcohol"] = ["Discuss your alcohol intake and a safe reduction plan."]
        if answers.get("missed_medication"):
            result["medication"] = ["Discuss missed doses, cost, refills and side effects "
                                    "with a clinician or pharmacist before changing doses."]
    return result


def _trend(points):
    """Average repeats by local day. Compare the most recent two observed days."""
    groups = {}
    for ts, sbp, dbp in points:
        groups.setdefault(day(ts), []).append((sbp, dbp))
    days = []
    for date in sorted(groups):
        pairs = groups[date]
        days.append({"date": date, "count": len(pairs),
                     "sbp": round(mean(p[0] for p in pairs), 1),
                     "dbp": round(mean(p[1] for p in pairs), 1)})
    delta = None
    if len(days) >= 2:
        delta = {k: round(days[-1][k] - days[-2][k], 1) for k in ("sbp", "dbp")}
    return {"days": days, "change_mmhg": delta,
            "status": "observed_change" if delta else "insufficient_days"}


def care_plan(records, observations, now):
    """Only explicitly sourced clinic readings inform the office BP review flag."""
    records = sorted((r for r in records if isinstance(r.get("measurement_timestamp"), (int, float))
                      and 0 < r["measurement_timestamp"] <= now),
                     key=lambda r: r["measurement_timestamp"])
    clinic, home, estimates = [], [], {}
    answers, goals = {}, []
    age = symptom_date = activity_screen_date = None
    latest_bp = None
    tagged_readings = []
    for r in records:
        ts, values = r["measurement_timestamp"], r.get("static") or {}
        context = r.get("care_context") or {}
        # A validated record can have vitals without a known measurement setting.
        # Keep it visible without treating it as a clinic or home cuff reading.
        if (r.get("status") == "validated" and
                all(isinstance(values.get(k), (float, int)) for k in ("sbp", "dbp"))):
            latest_bp = {
                "measurement_timestamp": ts, "sbp": values["sbp"], "dbp": values["dbp"],
                "heart_rate": values.get("heart_rate"), "bp_source": context.get("bp_source"),
            }
        if isinstance(values.get("age"), (int, float)):
            age = values["age"]
        if "activity_restricted" in context:
            activity_screen_date = day(ts)
        if "symptoms" in context:
            symptom_date = day(ts)
        if "agreed_goal" in context or "previous_goal_progress" in context:
            goals.append({"date": day(ts), "goal": context.get("agreed_goal"),
                          "previous_progress": context.get("previous_goal_progress")})
        answers.update(context)
        if context.get("bp_source") in ("clinic_cuff", "home_cuff"):
            # A safety prompt must not depend on the completeness of the
            # five-field model prior. Only full records enter the trends.
            tagged_readings.append((ts, values["sbp"], values["dbp"]))
            if r.get("status") != "validated":
                continue
            group = clinic if context["bp_source"] == "clinic_cuff" else home
            group.append((ts, values["sbp"], values["dbp"]))

    for obs in observations:
        p = obs.get("pressures")
        ts = (obs.get("capture_start_us") or 0) / 1e6
        if not (0 < ts <= now and p and obs.get("plausible") and obs.get("fusion_mode")):
            continue
        estimates.setdefault(obs["fusion_mode"], []).append((ts, p["SBP"], p["DBP"]))

    office = _trend(clinic)
    days = office["days"]
    today = day(now)
    symptoms = answers.get("symptoms")
    # A temporary interview cannot clear a documented restriction.
    restrictions = [field for field in ("pregnant_or_postpartum", "kidney_disease",
                                        "dietary_restrictions", "activity_restricted")
                    if answers.get(field) is True]
    if age is not None and age < 18:
        restrictions.append("age")
    if activity_screen_date != today:
        answers.pop("activity_restricted", None)
    if symptom_date != today:
        symptoms = None
    answers["symptoms"] = symptoms
    adult = age is not None and age >= 18 and answers.get("pregnant_or_postpartum") is False
    severe = any(day(ts) == today and (s >= 180 or d >= 120) for ts, s, d in tagged_readings)
    low = any(day(ts) == today and (s < 90 or d < 60) for ts, s, d in tagged_readings)
    high = [d["sbp"] >= 140 or d["dbp"] >= 90 for d in days[-2:]]
    if symptoms:
        review, action = "emergency_symptoms", RED_FLAGS
    elif severe:
        review = "urgent_cuff_review"
        action = ("Repeat the cuff check promptly and contact a clinician immediately "
                  "for urgent assessment. " + RED_FLAGS)
    elif low:
        review, action = "low_cuff_review", "Repeat the cuff reading and discuss symptoms with a clinician."
    elif not adult:
        review = "individual_review"
        action = "Confirm age and pregnancy or postpartum status and use the appropriate clinical pathway."
    elif high == [True, True]:
        review, action = "repeated_elevation", "Review the two elevated clinic days with a clinician."
    elif high and high[-1]:
        review, action = "repeat_clinic_bp", "Arrange a repeat clinic cuff check on a different day."
    else:
        review, action = "follow_up", CHECK

    due = answers.get("follow_up_date")
    guidance = counselling(answers, hold=bool(symptoms or severe or low),
                           supervised=not adult or bool(high and high[-1])
                           or bool(answers.get("kidney_disease")))
    if action != CHECK:
        guidance["monitoring"].insert(0, action)
    return {
        "purpose": "Education and clinician review only. Changes describe recorded days. "
                   "They cannot diagnose disease or predict an emergency.",
        "review": review, "next_action": action, "latest_recorded_bp": latest_bp,
        "safety_advice": RED_FLAGS, "red_flags": [action] if symptoms or severe else [],
        "recorded_restrictions": restrictions,
        "symptom_screen_date": symptom_date, "symptom_screen_current": symptoms is not None,
        "guidance": guidance, "goal_history": goals,
        "discussion": {
            "agreed_goal": answers.get("agreed_goal"),
            "review_barriers": answers.get("previous_goal_progress") in ("partial", "barrier"),
            "prompt": "Ask what made the goal difficult and agree on one achievable change."
                      if answers.get("previous_goal_progress") in ("partial", "barrier")
                      else "Agree on a feasible goal and a review date with the patient.",
        } if not (symptoms or severe or low) else None,
        "follow_up": {"date": due, "status": (
            "unscheduled" if not due else "overdue" if due < today
            else "due_today" if due == today else "planned")},
        "trends": {"clinic_cuff": office, "home_cuff": _trend(home),
                   "research_estimates": {mode: _trend(points) for mode, points in estimates.items()}},
        "evidence": SOURCES,
    }
