"""Shared constants. Change values here, not in individual scripts."""

GRADES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
NUM_CLASSES = len(GRADES)

IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# CLAHE on the L channel of LAB, same settings as the base paper (Rahaman et al., 2026)
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE = (8, 8)

# Grade >= 2 (Moderate or worse) is "referable DR": the patient must see an ophthalmologist.
REFERABLE_FROM_GRADE = 2

# Screening safety net used by the referral module (see drxai/referral.py)
LOW_CONFIDENCE = 0.60          # below this the result is flagged for manual review
REFERABLE_PROB_ALERT = 0.30    # P(grade >= 2) above this triggers referral even if the top grade is 0/1

SEED = 42
