import cv2
import numpy as np


def gate(original, composite) -> tuple[bool, list[str]]:
    reasons = []
    if composite is None:
        return False, ["null_composite"]
    # ensure background largely preserved: compare non-planter region
    diff = cv2.absdiff(original, composite)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY) if diff.ndim == 3 else diff
    # allow some change; reject if too much global change (e.g. >40% pixels changed significantly)
    changed = (gray > 25).sum()
    total = gray.size
    if changed / total > 0.45:
        reasons.append("too_much_background_changed")
    # basic sanity: not all black
    if composite.mean() < 5:
        reasons.append("blank_output")
    return len(reasons) == 0, reasons
