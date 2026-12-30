"""Report generation module: turns a model output into a referral recommendation.

The follow-up intervals below follow the general pattern of international DR
screening guidance (ICO Guidelines for Diabetic Eye Care, 2017). THEY MUST BE
REVIEWED BY AN OPHTHALMOLOGIST before any real use - they are placeholders for
the project and can be edited here without touching the rest of the code.
"""
from .config import GRADES, LOW_CONFIDENCE, REFERABLE_FROM_GRADE, REFERABLE_PROB_ALERT

RULES = {
    0: ("routine", "No referral needed", "Repeat screening in 12 months."),
    1: ("routine", "No referral needed now", "Repeat screening in 6 to 12 months. Advise control of blood sugar and blood pressure."),
    2: ("refer", "Refer to an ophthalmologist", "Examination by an eye specialist within 3 months."),
    3: ("urgent", "Urgent referral to an ophthalmologist", "Examination by an eye specialist within 1 month."),
    4: ("urgent", "Urgent referral to an ophthalmologist", "Examination by an eye specialist as soon as possible, within 1 to 2 weeks."),
}


def recommend(probs, quality_warnings=()) -> dict:
    probs = [float(p) for p in probs]
    grade = max(range(len(probs)), key=probs.__getitem__)
    confidence = probs[grade]
    p_referable = sum(probs[REFERABLE_FROM_GRADE:])
    urgency, action, followup = RULES[grade]
    notes = []

    # Safety net: missing a serious case is worse than one extra referral.
    if grade < REFERABLE_FROM_GRADE and p_referable >= REFERABLE_PROB_ALERT:
        urgency, action = "refer", "Refer to an ophthalmologist for confirmation"
        followup = "Examination by an eye specialist within 3 months."
        notes.append(f"The model gives a {p_referable:.0%} chance of Moderate or worse DR, so referral is advised "
                     f"even though the most likely grade is {GRADES[grade]}.")
    if confidence < LOW_CONFIDENCE:
        notes.append(f"Low confidence ({confidence:.0%}). The result should be checked by a clinician.")
    if quality_warnings:
        notes.append("Image quality problems were detected. Retake the photo and screen again before relying on this result.")

    return {"grade": grade, "grade_name": GRADES[grade], "confidence": confidence,
            "p_referable": p_referable, "referable": urgency != "routine", "urgency": urgency,
            "action": action, "followup": followup, "notes": notes,
            "probabilities": dict(zip(GRADES, probs))}
