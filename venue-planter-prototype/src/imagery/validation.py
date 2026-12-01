import cv2
import numpy as np


def image_quality_ok(img) -> tuple[bool, list[str]]:
    reasons = []
    if img is None:
        return False, ["null_image"]
    h, w = img.shape[:2]
    if min(h, w) < 400:
        reasons.append("too_small")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    if gray.std() < 15:
        reasons.append("low_contrast")
    # blur check via laplacian variance
    lap = cv2.Laplacian(gray, cv2.CV_64F).var()
    if lap < 50:
        reasons.append("blurry")
    ok = len(reasons) == 0
    return ok, reasons
