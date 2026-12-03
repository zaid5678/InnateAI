"""Frontage capture: try sources in order, gate each attempt automatically, stop at the first usable frame.

Order: Google Street View (if key) -> up to 3 geometrically-ranked Mapillary framings -> up to 2
website photos. Every attempt is recorded with its geometry, cheap pixel checks, vision verdict
and the accept/reject decision, so the run is auditable without anyone eyeballing images.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from src import llm
from src.imagery import checks, framing, mapillary, streetview, website
from src.models import Decision, FrameAttempt, Venue

MAX_STREET_ATTEMPTS = 3
MAX_WEBSITE_ATTEMPTS = 3
MIN_DOOR_PX = 110  # door leaf height in source pixels; below this scale + compositing get mushy


class Captured:
    def __init__(self, image: np.ndarray, door: tuple[int, int, int, int], verdict: llm.FrameVerdict, attempt: FrameAttempt,
                 base_line=None, top_line=None):
        self.image, self.door, self.verdict, self.attempt = image, door, verdict, attempt
        self.base_line, self.top_line = base_line, top_line  # pixel coords in the final crop


def _box_px(b: llm.Box, w: int, h: int) -> tuple[int, int, int, int]:
    return (int(b.x0 / 1000 * w), int(b.y0 / 1000 * h), int(b.x1 / 1000 * w), int(b.y1 / 1000 * h))


def judge_frame(v: llm.FrameVerdict, source: str, geometry: dict, door_px_h: int) -> Decision:
    """The written accept/reject bar for a framing (see design.md §2.4)."""
    r: list[str] = []
    if not v.is_exterior_street_view:
        r.append("not_exterior_street_view")
    if v.signage_match == "mismatch":
        r.append("wrong_business_in_frame")
    elif v.signage_match == "no_storefront":
        r.append("no_storefront_in_frame")
    elif v.signage_match == "plausible" and source != "website":
        # Unreadable sign: only trust it if the geometry says we're looking straight at the address.
        if not (geometry.get("obliquity_deg", 99) <= 35 and geometry.get("distance_m", 99) <= 20):
            r.append("identity_unconfirmed")
    if not v.entrance_visible or v.door_box is None:
        r.append("entrance_not_visible")
    elif door_px_h < MIN_DOOR_PX:
        r.append(f"door_too_small:{door_px_h}px")
    if v.obstruction == "heavy":
        r.append("frontage_obstructed")
    if v.image_quality == "poor":
        r.append("poor_image_quality")
    if v.entrance_visible and not (v.left_of_door_clear or v.right_of_door_clear):
        r.append("no_clear_ground_beside_door")
    if not v.usable and not r:
        r.extend(["vision_marked_unusable", *v.reasons])
    return Decision("frame", not r, r or ["usable_frame"], {"signage": v.signage_match, "read": v.signage_text_read})


def judge_fit(v: llm.FrameVerdict) -> Decision:
    """Is the VENUE a good prospect (separate from whether the photo is usable)?"""
    r = []
    if v.frontage_dressing == "well_dressed":
        r.append("already_well_dressed")
    if v.pavement_space == "none":
        r.append("no_pavement_space")
    return Decision("venue_fit", not r, r or [f"frontage_{v.frontage_dressing}", f"pavement_{v.pavement_space}"],
                    {"dressing": v.frontage_dressing, "pavement": v.pavement_space})


def _refine(img: np.ndarray, door: tuple[int, int, int, int]) -> tuple[tuple[int, int, int, int] | None, dict]:
    """Zoomed second look at the door: tighter box = better scale estimate."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = door
    dw, dh = x1 - x0, y1 - y0
    cx0, cy0 = max(0, int(x0 - dw * 0.9)), max(0, int(y0 - dh * 0.35))
    cx1, cy1 = min(w, int(x1 + dw * 0.9)), min(h, int(y1 + dh * 0.25))
    crop = img[cy0:cy1, cx0:cx1]
    rr = llm.refine_door(crop)
    if not rr.door_visible or rr.door_box is None:
        return None, {"refine": "door_not_found_on_zoom"}
    bx = _box_px(rr.door_box, crop.shape[1], crop.shape[0])
    ref = (bx[0] + cx0, bx[1] + cy0, bx[2] + cx0, bx[3] + cy0)
    # sanity: refined box must overlap the coarse one substantially
    ix = max(0, min(ref[2], x1) - max(ref[0], x0)) * max(0, min(ref[3], y1) - max(ref[1], y0))
    union = (ref[2] - ref[0]) * (ref[3] - ref[1]) + dw * dh - ix
    iou = ix / union if union else 0
    if iou < 0.3:
        return None, {"refine": f"disagrees_with_coarse_box iou={iou:.2f}"}
    return ref, {"refine": "ok", "iou_vs_coarse": round(iou, 2), "coarse": list(door), "refined": list(ref)}


def _evaluate(venue: Venue, img: np.ndarray | None, attempt: FrameAttempt, out_dir: Path, idx: int,
              min_w: int = 640) -> tuple[Captured | None, Decision | None]:
    """Returns (captured, fit_decision). captured is None if the frame was rejected."""
    ok, cc = checks.cheap_checks(img, min_side=360 if attempt.source != "mapillary" else 480,
                                 exposure=attempt.source != "website")
    attempt.cheap_checks = cc
    if img is not None:
        p = out_dir / f"attempt_{idx}_{attempt.source}.jpg"
        cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        attempt.image_path = str(p)
    if not ok:
        attempt.decision = Decision("frame", False, cc["reasons"])
        return None, None
    note = ", ".join(f"{k}={v}" for k, v in attempt.geometry.items() if k in ("distance_m", "obliquity_deg", "is_pano", "captured"))
    v = llm.assess_frame(img, venue.name, venue.category, venue.address, attempt.source, note or "n/a")
    attempt.vision = v.model_dump()
    h, w = img.shape[:2]
    door = _box_px(v.door_box, w, h) if v.door_box else None
    d = judge_frame(v, attempt.source, attempt.geometry, (door[3] - door[1]) if door else 0)
    attempt.decision = d
    if not d.accepted:
        return None, None
    fit = judge_fit(v)
    if not fit.accepted:
        return None, fit  # usable photo, but the venue itself isn't a prospect: stop searching
    ref, info = _refine(img, door)
    attempt.geometry.update(info)
    if ref is None:
        attempt.decision = Decision("frame", False, [info["refine"]])
        return None, None
    final, (ox, oy), err = framing.final_crop(img, ref, min_w=min_w)
    if err:
        attempt.decision = Decision("frame", False, [err])
        return None, None
    door_final = (ref[0] - ox, ref[1] - oy, ref[2] - ox, ref[3] - oy)
    attempt.geometry["final_crop_offset"] = [ox, oy]

    def line_px(ln):
        if ln is None:
            return None
        return (ln.x0 / 1000 * w - ox, ln.y0 / 1000 * h - oy, ln.x1 / 1000 * w - ox, ln.y1 / 1000 * h - oy)

    return Captured(final, door_final, v, attempt, line_px(v.facade_base_line), line_px(v.facade_top_line)), fit


def capture(venue: Venue, out_dir: Path, log: Callable[[str], None] = print) -> tuple[Captured | None, list[FrameAttempt], Decision]:
    out_dir.mkdir(parents=True, exist_ok=True)
    attempts: list[FrameAttempt] = []
    idx = 0

    def run(img, att, min_w=640):
        nonlocal idx
        attempts.append(att)
        cap, fit = _evaluate(venue, img, att, out_dir, idx, min_w)
        idx += 1
        log(f"    [{att.source}] attempt {idx}: {'ACCEPT' if cap else 'reject'} {att.decision.reasons if att.decision else ''}")
        return cap, fit

    # 1) Street level -------------------------------------------------------------------------
    street_tries = 0
    if streetview.enabled() and venue.facade_normal_deg is not None:
        img, g, rej = streetview.fetch_framed(venue)
        att = FrameAttempt("streetview", g.get("pano_id", "?"), geometry=g, attribution="Google Street View")
        if rej:
            att.decision = Decision("frame", False, [rej])
            attempts.append(att)
        else:
            street_tries += 1
            cap, fit = run(img, att, min_w=480)
            if cap or fit:
                return cap, attempts, fit
    ranked = mapillary.score(venue, mapillary.search(venue))
    usable = mapillary.pick_diverse(ranked, k=MAX_STREET_ATTEMPTS - street_tries)
    if not usable:
        from collections import Counter
        why = Counter(c.reject for c in ranked)
        att = FrameAttempt("mapillary", "-", geometry={"candidates": len(ranked), "rejections": dict(why)})
        att.decision = Decision("frame", False, ["no_geometrically_usable_street_imagery" if ranked else "no_street_imagery_within_35m"])
        attempts.append(att)
        log(f"    [mapillary] {len(ranked)} images, none usable: {dict(why)}")
    for c in usable:
        img, info = mapillary.fetch_framed(c)
        att = FrameAttempt("mapillary", c.id, geometry={**c.geometry(), **info}, attribution=mapillary.attribution(c))
        cap, fit = run(img, att)
        if cap or fit:
            return cap, attempts, fit

    # 2) Fallback: venue website -----------------------------------------------------------------
    if venue.website:
        tries = 0
        for url, prior, why in website.candidate_urls(venue.website):
            if tries >= MAX_WEBSITE_ATTEMPTS:
                break
            img = website.fetch(url)
            if img is None or min(img.shape[:2]) < 360:
                continue  # don't spend a vision call on thumbnails
            tries += 1
            att = FrameAttempt("website", url, geometry={"prior": prior, "why": why},
                               attribution=f"Image from venue website {venue.website} (rights: venue; not cleared)")
            cap, fit = run(img, att, min_w=560)
            if cap or fit:
                return cap, attempts, fit
    else:
        att = FrameAttempt("website", "-")
        att.decision = Decision("frame", False, ["no_website_in_osm"])
        attempts.append(att)
    return None, attempts, Decision("frame", False, ["no_usable_frontage_from_any_source"])
