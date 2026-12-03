"""Client product catalogue: reference photo -> clean RGBA cutout + real-world dimensions.

Product fidelity is guaranteed by construction: the pixels composited into the scene ARE the
pixels of the client's reference photo (cut out, scaled, lightly colour-graded) - no generative
model ever redraws the product, so it cannot be "reinterpreted".

Cutouts are a one-off catalogue-prep step (cached to assets/products/cutouts/) - at 5,000
venues/week we cut each SKU out once, QA it once, and reuse it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.config import PRODUCTS_DIR

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}
DEFAULT_HEIGHT_M = 0.95  # planter + planting; overridden per SKU in products.json


@dataclass
class Product:
    name: str
    source_path: str
    rgba: np.ndarray  # BGRA, cropped tight to the product
    height_m: float
    cutout_method: str
    mask_info: dict

    @property
    def aspect(self) -> float:  # width / height
        return self.rgba.shape[1] / self.rgba.shape[0]

    def reference_bgr(self) -> np.ndarray:
        """The product exactly as it is composited (the cutout) on neutral grey: what the judge compares
        against. The full source photo would add colour context (a blue wall, sky) the product doesn't carry."""
        a = self.rgba[..., 3:].astype(np.float32) / 255.0
        return (self.rgba[..., :3] * a + 200 * (1 - a)).astype(np.uint8)


def _largest_component(mask: np.ndarray) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return mask
    keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    big = stats[keep, cv2.CC_STAT_AREA]
    out = np.zeros_like(mask)
    # keep the main body plus any sizeable detached parts (e.g. leaves separated by background)
    for i in range(1, n):
        if i == keep or stats[i, cv2.CC_STAT_AREA] > 0.02 * big:
            out[lab == i] = 255
    return out


def _fill_small_holes(mask: np.ndarray, max_frac: float = 0.004) -> np.ndarray:
    inv = cv2.bitwise_not(mask)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(inv, 4)
    out = mask.copy()
    h, w = mask.shape
    for i in range(1, n):
        x, y, bw, bh, a = stats[i]
        touches = x == 0 or y == 0 or x + bw == w or y + bh == h
        if not touches and a < max_frac * h * w:  # small enclosed hole = segmentation noise, not a gap between leaves
            out[lab == i] = 255
    return out


def cutout(img: np.ndarray) -> tuple[np.ndarray, str, dict]:
    """Return (BGRA tight crop, method, info)."""
    if img.ndim == 3 and img.shape[2] == 4 and (img[..., 3] < 250).mean() > 0.05:
        bgr, alpha = img[..., :3], img[..., 3]
        method = "provided_alpha"
    else:
        bgr = img[..., :3]
        alpha, method = _segment(bgr)
    ys, xs = np.where(alpha > 20)
    if len(xs) == 0:
        raise ValueError("empty cutout")
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    h, w = alpha.shape
    info = {
        "fg_fraction": round(float((alpha > 127).mean()), 3),
        "touches_border": bool(x0 == 0 or y0 == 0 or x1 == w or y1 == h),
    }
    rgba = np.dstack([bgr, alpha])[y0:y1, x0:x1].copy()
    return rgba, method, info


def _segment(bgr: np.ndarray) -> tuple[np.ndarray, str]:
    # Prefer a learned matting model when available (much better on foliage edges).
    try:
        from rembg import new_session, remove  # type: ignore

        sess = new_session("isnet-general-use")
        out = remove(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), session=sess, post_process_mask=True)
        return np.asarray(out)[..., 3].copy(), "rembg_isnet"
    except ImportError:
        pass
    return _grabcut(bgr), "grabcut"


def _grabcut(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ring = np.concatenate([lab[:6].reshape(-1, 3), lab[-6:].reshape(-1, 3), lab[:, :6].reshape(-1, 3), lab[:, -6:].reshape(-1, 3)])
    bg = np.median(ring, axis=0)
    uniform_bg = ring.std(axis=0).mean() < 10
    gc = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    if uniform_bg:  # studio shot: seed from colour distance to the backdrop
        dist = np.linalg.norm(lab - bg, axis=2)
        gc[dist > 22] = cv2.GC_PR_FGD
        gc[dist > 45] = cv2.GC_FGD
        gc[dist < 6] = cv2.GC_BGD
    else:
        m = int(0.03 * min(h, w))
        gc[m:h - m, m:w - m] = cv2.GC_PR_FGD
    gc[:3], gc[-3:], gc[:, :3], gc[:, -3:] = cv2.GC_BGD, cv2.GC_BGD, cv2.GC_BGD, cv2.GC_BGD
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(bgr, gc, None, bgd, fgd, 6, cv2.GC_INIT_WITH_MASK)
    mask = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = _fill_small_holes(_largest_component(mask))
    # pull the edge in 1px (kills backdrop halo) then feather
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=1)
    return cv2.GaussianBlur(mask, (0, 0), 1.0)


def load_products(force: bool = False) -> list[Product]:
    meta_path = PRODUCTS_DIR / "products.json"
    meta = {m["file"]: m for m in json.loads(meta_path.read_text())} if meta_path.exists() else {}
    cut_dir = PRODUCTS_DIR / "cutouts"
    cut_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for p in sorted(PRODUCTS_DIR.iterdir()):
        if p.suffix.lower() not in IMG_EXT or p.is_dir():
            continue
        m = meta.get(p.name, {})
        cache = cut_dir / (p.stem + ".png")
        info_path = cut_dir / (p.stem + ".json")
        if cache.exists() and info_path.exists() and not force:
            rgba = cv2.imread(str(cache), cv2.IMREAD_UNCHANGED)
            info = json.loads(info_path.read_text())
            method = info.pop("method", "cached")
        else:
            rgba, method, info = cutout(cv2.imread(str(p), cv2.IMREAD_UNCHANGED))
            cv2.imwrite(str(cache), rgba)
            info_path.write_text(json.dumps({**info, "method": method}, indent=2))
        h_m = float(m.get("height_m", DEFAULT_HEIGHT_M))
        if not 0.3 <= h_m <= 2.4:
            raise ValueError(f"{p.name}: catalogue height {h_m} m outside 0.3-2.4 m")
        out.append(Product(m.get("name", p.stem.replace("_", " ").title()), str(p), rgba, h_m, method, info))
    return out


def products_dir() -> Path:
    return PRODUCTS_DIR
