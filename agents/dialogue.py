"""Offline-compatible, fixed-order interview. Answers are temporary until reviewed."""

import re

from twin.care import CHECK, RED_FLAGS, counselling


URGENT = re.compile(
    r"\b(chest (?:pain|pressure|tightness)|pain in (?:the |my )?chest|"
    r"shortness of breath|short of breath|breathless|(?:can't|cannot|can’t) breathe|"
    r"(?:difficulty|trouble) breathing|sudden (?:weakness|numbness|vision loss)|"
    r"slurred speech|severe headache|fainting)\b", re.I)

QUESTIONS = {
    "symptoms": "Are any of these warning symptoms happening now?",
    "pregnant_or_postpartum": "Are you pregnant or have you recently given birth?",
    "kidney_disease": "Has a health professional told you that you have kidney disease?",
    "dietary_restrictions": "Has your care team advised any dietary restrictions?",
    "salty_seasoning": "Do you often use salty seasoning cubes or extra salt?",
    "activity_restricted": "Do symptoms or medical advice limit your physical activity?",
    "moderate_activity_minutes_week": "About how many minutes of moderate activity did you do this week?",
    "missed_medication": "Have you missed any prescribed doses or had problems with refills?",
}
TOPICS = {
    "diet": ("dietary_restrictions", "salty_seasoning"),
    "activity": ("activity_restricted", "moderate_activity_minutes_week"),
    "medication": ("missed_medication",),
}


def interview(topic, answers, *, age=None, skipped=(), review=None, restrictions=()):
    """One question per turn, or stop. No writes, posterior or generated advice."""
    result = {"policy": "care-interview-v1", "topic": topic, "persisted": False,
              "clinical_validation": "research_only", "question": None}
    if answers.get("symptoms") or review == "emergency_symptoms":
        return {**result, "decision": "urgent", "text": RED_FLAGS}
    if review in ("urgent_cuff_review", "low_cuff_review"):
        return {**result, "decision": "defer", "text": "Please contact your health worker now. " + RED_FLAGS}
    required = ["symptoms", "age", "pregnant_or_postpartum"]
    if topic != "medication":
        required.append("kidney_disease")
    for field in (*required, *TOPICS[topic]):
        value = age if field == "age" else answers.get(field)
        if field in restrictions:
            return {**result, "decision": "defer", "reason": field,
                    "text": "Ask a health worker to review the restriction in your record."}
        if field in skipped:
            return {**result, "decision": "defer", "reason": field,
                    "text": "Ask a health worker to review the unanswered question. " + CHECK}
        if value is None:
            question = "How old are you in years?" if field == "age" else QUESTIONS[field]
            return {**result, "decision": "ask", "question": {"field": field, "text": question},
                    "text": question + (" " + RED_FLAGS if field == "symptoms" else "")}
        if ((field == "age" and value < 18) or
                (field in ("pregnant_or_postpartum", "kidney_disease", "dietary_restrictions",
                           "activity_restricted") and value)):
            return {**result, "decision": "defer", "reason": field,
                    "text": "Discuss a suitable plan with your care team before making changes."}
    if topic == "activity" and review in ("repeat_clinic_bp", "repeated_elevation"):
        return {**result, "decision": "defer", "text": "Review your measured BP with the clinic first."}
    prompts = counselling(answers).get(topic, ["Discuss refill access and side effects with your clinic."])
    return {**result, "decision": "discuss", "text": " ".join(prompts),
            "next_step": "Review answers with a health worker before saving them."}
