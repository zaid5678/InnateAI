"""Rejection criteria: what makes a generation bad enough that it must never reach a venue owner.

Hard, deterministic checks first (free, exact), then a strict vision judge for the perceptual
things code can't measure (does it LOOK real?). Any single failure rejects the image.
"""
from __future__ import annotations

import cv2
import numpy as np

from src import llm
from src.compositing.placement import Slot
from src.config import DOOR_HEIGHT_M

MIN_REALISM = 7
# Scale: planter/door height ratio vs the ratio the catalogue height implies (height_m / DOOR_HEIGHT_M).
# Deviations come only from the perspective factor k(x); beyond these bounds the facade lines were wrong.
SCALE_DEVIATION = (0.6, 1.6)
# Fidelity is judged on HUE and STRUCTURE, which are invariant to re-exposure: making a product darker
# for an overcast street (which also lowers Lab chroma) is legitimate; recolouring or reshaping it is not.
MAX_HUE_SHIFT_DEG = 15.0  # chroma-weighted mean hue-angle difference vs the raw cutout
MIN_LUMA_CORR = 0.90  # structural fidelity: product texture/shape must survive grading


def deterministic(before: np.ndarray, after: np.ndarray, allowed: np.ndarray, slots: list[Slot],
                  door: tuple[int, int, int, int], product_rgba: np.ndarray, product_height_m: float) -> tuple[list[str], dict]:
    fails, m = [], {}
    h, w = before.shape[:2]
    # 1. scene unaltered outside the planter + shadow footprint (bit-exact)
    changed_outside = int(np.any(before != after, axis=2)[allowed == 0].sum())
    m["changed_px_outside_footprint"] = changed_outside
    if changed_outside:
        fails.append("scene_altered_outside_footprint")
    m["footprint_frac"] = round(float(allowed.mean()), 4)
    if allowed.mean() > 0.25:
        fails.append("footprint_too_large")
    x0, y0, x1, y1 = door
    dh = y1 - y0
    for s in slots:
        # 2. in frame, not cut off
        if s.x < 0 or s.y < 0 or s.x + s.w > w or s.base_y > h:
            fails.append(f"{s.side}_planter_out_of_frame")
        # 3. never in front of the doorway
        if min(s.x + s.w, x1) - max(s.x, x0) > 0.05 * (x1 - x0):
            fails.append(f"{s.side}_planter_blocks_door")
        # 4. scale sanity relative to the reference object
        r = s.h / dh if dh else 0
        dev = r / (product_height_m / DOOR_HEIGHT_M)
        m[f"{s.side}_height_ratio"] = round(r, 2)
        m[f"{s.side}_scale_vs_expected"] = round(dev, 2)
        if not SCALE_DEVIATION[0] <= dev <= SCALE_DEVIATION[1]:
            fails.append(f"{s.side}_scale_implausible:{dev:.2f}x_expected")
        # 5. product fidelity vs the untouched cutout at the same size
        ref = cv2.resize(product_rgba, (s.w, s.h), interpolation=cv2.INTER_AREA)
        a = cv2.erode((ref[..., 3] > 240).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        if a.sum() < 100:
            continue
        got = after[s.y:s.y + s.h, s.x:s.x + s.w]
        lab_ref = cv2.cvtColor(ref[..., :3], cv2.COLOR_BGR2LAB).astype(np.float32)[a]
        lab_got = cv2.cvtColor(got, cv2.COLOR_BGR2LAB).astype(np.float32)[a]
        ar, br = lab_ref[:, 1] - 128, lab_ref[:, 2] - 128
        ag, bg = lab_got[:, 1] - 128, lab_got[:, 2] - 128
        cr = np.hypot(ar, br)
        dhue = np.abs((np.degrees(np.arctan2(bg, ag) - np.arctan2(br, ar)) + 180) % 360 - 180)
        w8 = np.clip(cr - 4, 0, None)  # near-neutral pixels have no meaningful hue
        hue = float((dhue * w8).sum() / w8.sum()) if w8.sum() > 0 else 0.0
        corr = float(np.corrcoef(lab_ref[:, 0], lab_got[:, 0])[0, 1])
        m[f"{s.side}_hue_shift_deg"] = round(hue, 1)
        m[f"{s.side}_luma_corr"] = round(corr, 3)
        if hue > MAX_HUE_SHIFT_DEG:
            fails.append(f"{s.side}_product_colour_drift:{hue:.1f}deg")
        if corr < MIN_LUMA_CORR:
            fails.append(f"{s.side}_product_structure_drift:{corr:.2f}")
    return fails, m


def vision(before: np.ndarray, after: np.ndarray, product_ref: np.ndarray, venue_name: str) -> tuple[list[str], dict]:
    v = llm.judge_composite(before, after, product_ref, venue_name)
    fails = []
    if v.realism_score < MIN_REALISM:
        fails.append(f"realism_{v.realism_score}_below_{MIN_REALISM}")
    for k in ("scale_plausible", "grounded", "perspective_consistent", "lighting_consistent", "product_faithful", "scene_unaltered"):
        if not getattr(v, k):
            fails.append(f"judge_{k}_false")
    if v.blocks_entrance:
        fails.append("judge_blocks_entrance")
    if not v.send_to_owner and not fails:
        fails.append("judge_would_not_send")
    return fails, v.model_dump()
