"""Physically-motivated 2D compositing of a product cutout into a street photo.

Steps per planter:
  1. resample the cutout to the planned pixel size (INTER_AREA = proper low-pass when shrinking)
  2. light match: edge decontamination (no sky halos), one exposure gain in linear light from the local
     scene patch, highlight compression under overcast skies, a tiny capped colour cast (never a hue change),
     plus sky-light shading (brighter top, occluded base) that flat studio lighting lacks
  3. optics match: blur to the scene's local sharpness, add matching sensor grain
  4. grounding: soft contact shadow + tight ambient-occlusion line at the base; a projected cast
     shadow only if the scene has hard sunlight, in the scene's own shadow direction
  5. alpha blend over the shadowed scene

Invariant: every pixel outside (planter alpha U shadow) is copied from the input unchanged - the
building, people, signage etc. are never touched. This is enforced at the end, then verified in QA.
"""
from __future__ import annotations

import cv2
import numpy as np

from src.compositing.placement import Slot


def _scene_stats(scene: np.ndarray, box: tuple[int, int, int, int]):
    x0, y0, x1, y1 = box
    roi = scene[max(0, y0):y1, max(0, x0):x1]
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sharp = float(cv2.Laplacian(g, cv2.CV_32F).var())
    hp = g - cv2.GaussianBlur(g, (0, 0), 1.5)
    noise = float(1.4826 * np.median(np.abs(hp - np.median(hp))))
    return lab.mean(0), lab.std(0), sharp, noise, roi


def _to_linear(bgr: np.ndarray) -> np.ndarray:
    x = bgr.astype(np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _to_srgb(lin: np.ndarray) -> np.ndarray:
    x = np.clip(lin, 0, 1)
    return np.clip(np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055) * 255, 0, 255).astype(np.uint8)


def _luminance(lin: np.ndarray) -> np.ndarray:
    return lin[..., 2] * 0.2126 + lin[..., 1] * 0.7152 + lin[..., 0] * 0.0722


def _light_match(prod_bgr: np.ndarray, alpha: np.ndarray, scene_patch: np.ndarray, s_mean: np.ndarray, s_std: np.ndarray,
                 hard: bool = False) -> np.ndarray:
    """Re-expose the product for the scene's light.

    Exposure is a single MULTIPLICATIVE gain in linear light (what a change of illumination actually
    does), so dark materials stay proportionally dark instead of being crushed to black by an additive
    shift. Gain = sqrt(scene/product mean luminance): half-way in log terms, because the scene patch's
    luminance is part albedo, not just light. Saturation moves slightly toward the scene (sunlit foliage
    in an overcast street is too vivid); hue is never changed (checked in QA).
    """
    m = alpha > 0.5
    if m.sum() < 50:
        return prod_bgr
    lin = _to_linear(prod_bgr)
    y_p = float(_luminance(lin)[m].mean()) + 1e-4
    y_s = float(_luminance(_to_linear(scene_patch)).mean()) + 1e-4
    gain = float(np.clip((y_s / y_p) ** 0.65, 0.3, 1.1))
    lin = lin * gain
    if not hard:
        # overcast: no specular sun highlights - compress the brightest parts of a sunlit product shot
        t = np.clip((lin - 0.15) / 0.6, 0, 1)
        lin = lin * (1 - 0.35 * t * t * (3 - 2 * t))
    out = _to_srgb(lin)
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)
    # tiny ambient cast toward the scene's a/b offset, capped so neutral products stay neutral
    lab[..., 1] += float(np.clip(0.25 * (s_mean[1] - 128), -2, 2))
    lab[..., 2] += float(np.clip(0.25 * (s_mean[2] - 128), -2, 2))
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def _decontaminate_edges(bgr: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Semi-transparent edge pixels (leaf fringes) still carry the colour of the background they were shot
    against (often bright sky), which reads as a halo. Replace their colour with the nearby opaque colour
    (normalised convolution); alpha is untouched, so the silhouette is unchanged."""
    solid = (alpha > 0.95).astype(np.float32)
    if solid.sum() < 50:
        return bgr
    k = max(3, int(min(bgr.shape[:2]) * 0.02) | 1)
    num = cv2.GaussianBlur(bgr.astype(np.float32) * solid[..., None], (k, k), 0)
    den = cv2.GaussianBlur(solid, (k, k), 0)[..., None] + 1e-4
    fill = num / den
    edge = ((alpha > 0.01) & (alpha <= 0.95))[..., None]
    return np.where(edge & (den > 0.05), fill, bgr.astype(np.float32)).astype(np.uint8)


def _ambient_shading(bgr: np.ndarray, hard: bool, direction: str) -> np.ndarray:
    """Outdoor light comes from the sky: tops of objects are brighter, the base sits in ground
    occlusion. Studio product shots are lit flat, so add that gradient (and a side falloff away
    from the sun when there is direct light)."""
    h, w = bgr.shape[:2]
    t = np.linspace(0, 1, h)[:, None]
    v = 1.03 - 0.06 * t - 0.12 * np.clip((t - 0.8) / 0.2, 0, 1) ** 1.5  # gentle fall-off + base occlusion
    g = v * np.ones((1, w))
    if hard and direction in ("left", "right"):
        xs = np.linspace(-1, 1, w)[None, :]
        g = g * (1 + 0.08 * (xs if direction == "left" else -xs))  # shadows fall left => lit from right
    return np.clip(bgr.astype(np.float32) * g[..., None], 0, 255).astype(np.uint8)


def _optics_match(prod_bgr: np.ndarray, alpha: np.ndarray, scene_sharp: float, scene_noise: float, rng) -> np.ndarray:
    g = cv2.cvtColor(prod_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    p_sharp = float(cv2.Laplacian(g, cv2.CV_32F)[alpha > 0.5].var()) if (alpha > 0.5).any() else 0
    out = prod_bgr.astype(np.float32)
    if p_sharp > 1.6 * scene_sharp and scene_sharp > 0:
        sigma = float(np.clip(0.35 * np.log(p_sharp / scene_sharp), 0.3, 1.4))
        out = cv2.GaussianBlur(out, (0, 0), sigma)
    if scene_noise > 0.8:
        out += rng.normal(0, 0.7 * scene_noise, out.shape[:2])[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _shadows(h: int, w: int, slot: Slot, alpha: np.ndarray, hard: bool, direction: str) -> np.ndarray:
    """Shadow opacity map (0..1) for one planter, full-frame."""
    S = np.zeros((h, w), np.float32)
    cx, by, pw = slot.x + slot.w / 2, slot.base_y, slot.w
    # base footprint width from the bottom rows of the actual alpha (pots taper)
    rows = alpha[int(alpha.shape[0] * 0.9):]
    cols = np.where(rows.max(0) > 0.5)[0]
    fw = (cols.max() - cols.min() + 1) if len(cols) else pw
    fcx = slot.x + (cols.min() + cols.max()) / 2 if len(cols) else cx

    # broad ambient-occlusion pool: overcast sky light is blocked by the planter over a wide footprint
    pool = np.zeros_like(S)
    cv2.ellipse(pool, (int(fcx), int(by)), (int(fw * 1.1), max(3, int(fw * 0.32))), 0, 0, 360, 1.0, -1)
    pool = cv2.GaussianBlur(pool, (0, 0), max(2.0, fw * 0.15)) * 0.28
    # contact shadow: darker, tighter, visible beyond the pot's silhouette on the ground plane
    contact = np.zeros_like(S)
    cv2.ellipse(contact, (int(fcx), int(by + 0.01 * slot.h)), (int(fw * 0.9), max(2, int(fw * 0.28))), 0, 0, 360, 1.0, -1)
    contact = np.maximum(cv2.GaussianBlur(contact, (0, 0), max(1.5, fw * 0.06)) * (0.6 if hard else 0.75), pool)
    ao = np.zeros_like(S)
    cv2.ellipse(ao, (int(fcx), int(by - 0.005 * slot.h)), (int(fw * 0.53), max(1, int(fw * 0.05))), 0, 0, 360, 1.0, -1)
    ao = cv2.GaussianBlur(ao, (0, 0), max(1.0, fw * 0.02)) * 0.65
    S = np.maximum(S, np.maximum(contact, ao))

    if hard and direction in ("left", "right", "toward_camera", "away"):
        a = alpha.astype(np.float32)
        ah, aw = a.shape
        squash = {"left": 0.32, "right": 0.32, "toward_camera": 0.45, "away": 0.22}[direction]
        shear = {"left": -1.1, "right": 1.1, "toward_camera": 0.0, "away": 0.0}[direction]
        # flip so the top of the planter projects away from its base, then squash onto the ground plane
        sh = max(2, int(ah * squash))
        flipped = cv2.resize(a[::-1], (aw, sh), interpolation=cv2.INTER_AREA)
        pad = int(abs(shear) * sh) + 2
        # x' = x + shear*y : rows further from the base slide sideways in the light direction
        M = np.float32([[1, shear, pad], [0, 1, 0]])
        canvas = cv2.warpAffine(flipped, M, (aw + 2 * pad, sh))
        canvas = cv2.GaussianBlur(canvas, (0, 0), max(1.0, aw * 0.03)) * 0.42
        if direction == "away":
            canvas = canvas[::-1]
            oy = by - sh
        else:
            oy = by - int(0.02 * slot.h)
        ox = slot.x - pad
        y0, y1 = max(0, oy), min(h, oy + sh)
        x0, x1 = max(0, ox), min(w, ox + canvas.shape[1])
        if y1 > y0 and x1 > x0:
            sub = canvas[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
            S[y0:y1, x0:x1] = np.maximum(S[y0:y1, x0:x1], sub)
    return S


def composite(scene: np.ndarray, product_rgba: np.ndarray, slots: list[Slot],
              hard_shadows: bool, shadow_direction: str, seed: int = 0) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return (composited image, allowed-change mask uint8, debug info)."""
    rng = np.random.default_rng(seed)
    h, w = scene.shape[:2]
    out = scene.astype(np.float32)
    shadow = np.zeros((h, w), np.float32)
    layers = []
    stats = []
    for i, s in enumerate(slots):
        # light/optics reference = the patch of facade + pavement the planter will stand in front of
        s_mean, s_std, s_sharp, s_noise, patch = _scene_stats(scene, (s.x - s.w, s.y, s.x + 2 * s.w, s.base_y + s.h // 8))
        stats.append(float(s_mean[0]))
        rgba = cv2.resize(product_rgba, (s.w, s.h), interpolation=cv2.INTER_AREA)
        bgr, a = rgba[..., :3], rgba[..., 3].astype(np.float32) / 255.0
        bgr = _decontaminate_edges(bgr, a)
        bgr = _light_match(bgr, a, patch, s_mean, s_std, hard_shadows)
        bgr = _ambient_shading(bgr, hard_shadows, shadow_direction)
        bgr = _optics_match(bgr, a, s_sharp, s_noise, rng)
        shadow = np.maximum(shadow, _shadows(h, w, s, a, hard_shadows, shadow_direction))
        layers.append((s, bgr, a))
    out *= (1.0 - shadow)[..., None]
    alpha_full = np.zeros((h, w), np.float32)
    for s, bgr, a in layers:
        roi = out[s.y:s.y + s.h, s.x:s.x + s.w]
        roi[:] = roi * (1 - a[..., None]) + bgr.astype(np.float32) * a[..., None]
        alpha_full[s.y:s.y + s.h, s.x:s.x + s.w] = np.maximum(alpha_full[s.y:s.y + s.h, s.x:s.x + s.w], a)
    result = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    allowed = ((alpha_full > 1e-3) | (shadow > 1e-3)).astype(np.uint8)
    result[allowed == 0] = scene[allowed == 0]  # enforce the "building unaltered" invariant exactly
    return result, allowed, {"scene_sharpness": round(s_sharp, 1), "scene_noise": round(s_noise, 2),
                             "local_L_mean": [round(x, 1) for x in stats], "alpha": alpha_full}
