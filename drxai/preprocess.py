
"""Fundus image preprocessing and basic input-quality checks.

The same preprocessing function is used during training and inference.
Input validation uses simple image heuristics and is not a substitute
for a dedicated, validated retinal-image detector.
"""

import cv2
import numpy as np

from .config import CLAHE_CLIP_LIMIT, CLAHE_TILE, IMG_SIZE


def crop_black_borders(img_bgr: np.ndarray, tol: int = 7) -> np.ndarray:
    """Remove the black frame around the circular retina."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mask = gray > tol

    if not mask.any():
        return img_bgr

    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]

    return img_bgr[
        rows[0]:rows[-1] + 1,
        cols[0]:cols[-1] + 1,
    ]


def pad_to_square(img_bgr: np.ndarray) -> np.ndarray:
    """Pad with black so resizing does not stretch the retina."""
    h, w = img_bgr.shape[:2]
    side = max(h, w)

    top = (side - h) // 2
    left = (side - w) // 2

    return cv2.copyMakeBorder(
        img_bgr,
        top,
        side - h - top,
        left,
        side - w - left,
        cv2.BORDER_CONSTANT,
        value=(0, 0, 0),
    )


def apply_clahe(img_bgr: np.ndarray) -> np.ndarray:
    """Enhance luminance while preserving colour information."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=CLAHE_CLIP_LIMIT,
        tileGridSize=CLAHE_TILE,
    )

    enhanced = cv2.merge((clahe.apply(l), a, b))
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


def preprocess(img_bgr: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """Convert BGR input to a resized, enhanced RGB image."""
    if (
        img_bgr is None
        or not isinstance(img_bgr, np.ndarray)
        or img_bgr.size == 0
        or img_bgr.ndim != 3
        or img_bgr.shape[2] != 3
    ):
        raise ValueError("Invalid image. Please upload a valid colour image.")

    img = pad_to_square(crop_black_borders(img_bgr))
    img = cv2.resize(
        img,
        (size, size),
        interpolation=cv2.INTER_AREA,
    )
    img = apply_clahe(img)

    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def quality_check(img_bgr: np.ndarray) -> list[str]:
    """Run basic image checks before DR classification.

    INVALID_FUNDUS warnings reject obvious non-fundus-looking images.
    These heuristic checks are not clinically validated and may have
    false positives or false negatives.
    """
    warnings = []

    if (
        img_bgr is None
        or not isinstance(img_bgr, np.ndarray)
        or img_bgr.size == 0
        or img_bgr.ndim != 3
        or img_bgr.shape[2] != 3
    ):
        return ["INVALID_FUNDUS: Please upload a valid colour image."]

    original = img_bgr
    h, w = original.shape[:2]

    if min(h, w) < 200:
        warnings.append(
            "Image resolution is very low. Retake the photo if possible."
        )

    # Inspect the original corners before cropping. Fundus images often
    # have a dark surround around the circular retinal field.
    # This is only a heuristic, not proof that an image is a fundus photo.
    patch_h = max(1, int(h * 0.08))
    patch_w = max(1, int(w * 0.08))

    corners = [
        original[:patch_h, :patch_w],
        original[:patch_h, w - patch_w:w],
        original[h - patch_h:h, :patch_w],
        original[h - patch_h:h, w - patch_w:w],
    ]

    dark_fractions = []

    for corner in corners:
        gray_corner = cv2.cvtColor(corner, cv2.COLOR_BGR2GRAY)
        dark_fractions.append(float(np.mean(gray_corner < 35)))

    dark_corner_count = sum(value > 0.50 for value in dark_fractions)

    # Reject images that have no dark corners at all, such as many
    # ordinary document or ID-card photographs. Some genuine fundus
    # photographs may not pass this heuristic.
    if dark_corner_count == 0:
        return [
            "INVALID_FUNDUS: This image does not appear to have the "
            "dark surround commonly found in retinal fundus photographs. "
            "Please upload a retinal fundus image."
        ]

    # Continue with quality checks on the cropped image.
    img = crop_black_borders(original)
    h, w = img.shape[:2]

    scale = 512 / max(h, w)
    small = cv2.resize(
        img,
        (
            max(1, int(w * scale)),
            max(1, int(h * scale)),
        ),
        interpolation=cv2.INTER_AREA,
    )

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    retina = gray > 7

    if retina.mean() < 0.20:
        warnings.append(
            "Almost the whole image is black. Retake the photo if possible."
        )
        return warnings

    brightness = float(gray[retina].mean())

    if brightness < 30:
        warnings.append(
            "Image is too dark. Retake the photo if possible."
        )
    elif brightness > 215:
        warnings.append(
            "Image is over-exposed. Retake the photo if possible."
        )

    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()

    if sharpness < 12:
        warnings.append(
            "Image looks blurred or out of focus. Retake the photo if possible."
        )

    b, g, r = [
        float(small[..., i][retina].mean())
        for i in range(3)
    ]

    if not (r > g and r > b):
        warnings.append(
            "This image may not be a colour fundus photograph. "
            "Check the uploaded file."
        )

    return warnings
