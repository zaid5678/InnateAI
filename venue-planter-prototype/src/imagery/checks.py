"""Cheap pixel-level checks that run before any paid vision call."""
from __future__ import annotations

import cv2
import numpy as np


def cheap_checks(img: np.ndarray | None, min_side: int = 480, exposure: bool = True) -> tuple[bool, dict]:
    """exposure=False for website photos: styled/edited marketing shots trip naive exposure stats,
    so only size and blur are checked and the vision gate judges the rest."""
    if img is None:
        return False, {"reasons": ["download_failed"]}
    h, w = img.shape[:2]
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap = float(cv2.Laplacian(cv2.resize(g, (640, int(640 * h / w))), cv2.CV_64F).var())
    mean = float(g.mean())
    clipped = float(((g < 8) | (g > 247)).mean())
    reasons = []
    if min(h, w) < min_side:
        reasons.append("too_small")
    if lap < 40:
        reasons.append("blurry")
    if exposure and mean < 45:
        reasons.append("too_dark")  # night captures
    if exposure and (mean > 225 or clipped > 0.35):
        reasons.append("overexposed")
    if exposure and g.std() < 18:
        reasons.append("low_contrast")
    return not reasons, {"w": w, "h": h, "sharpness": round(lap, 1), "mean_luma": round(mean, 1),
                         "clipped_frac": round(clipped, 3), "reasons": reasons}
