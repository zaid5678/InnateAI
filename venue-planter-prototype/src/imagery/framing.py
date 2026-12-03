"""Turn a raw street-level image + geometry into a crop centred on the venue frontage.

* Spherical panoramas (equirectangular): render a true rectilinear (pinhole) view at the
  chosen yaw/pitch/FOV - this is equivalent to asking Street View Static for
  heading/pitch/fov, so a 360 image can always be aimed straight at the venue.
* Perspective photos: cannot be re-aimed; the full frame is passed on and geometry only
  predicts the venue column x = cx + f*tan(rel_bearing).
* final_crop: after the vision model locates the door, re-centre and size the frame on it.
"""
from __future__ import annotations

import math

import cv2
import numpy as np


def target_hfov(distance_m: float, frontage_width_m: float = 16.0, lo: float = 70.0, hi: float = 100.0) -> float:
    """Coarse search FOV: ~3 shop units wide, so OSM position error (often 5-15 m) still keeps the
    venue in frame. The final, tight framing is done after the vision model locates the door."""
    fov = math.degrees(2 * math.atan((frontage_width_m / 2) / max(distance_m, 1.0)))
    return max(lo, min(hi, fov))


def render_pano(equi: np.ndarray, yaw_deg: float, pitch_deg: float, hfov_deg: float, out_w: int = 1280, out_h: int = 960) -> np.ndarray:
    """Rectilinear view from an equirectangular panorama.

    yaw_deg is relative to the panorama's centre column (Mapillary panos: image centre = compass_angle).
    """
    H, W = equi.shape[:2]
    f = (out_w / 2) / math.tan(math.radians(hfov_deg) / 2)
    xs = np.arange(out_w) - (out_w - 1) / 2
    ys = np.arange(out_h) - (out_h - 1) / 2
    xv, yv = np.meshgrid(xs, ys)
    # camera rays: x right, y down, z forward
    dirs = np.stack([xv, yv, np.full_like(xv, f)], axis=-1)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    p, yw = -math.radians(pitch_deg), math.radians(yaw_deg)
    # pitch (positive = look up) about x, then yaw about y
    rx = np.array([[1, 0, 0], [0, math.cos(p), math.sin(p)], [0, -math.sin(p), math.cos(p)]])
    ry = np.array([[math.cos(yw), 0, math.sin(yw)], [0, 1, 0], [-math.sin(yw), 0, math.cos(yw)]])
    d = dirs @ (ry @ rx).T
    lon = np.arctan2(d[..., 0], d[..., 2])  # 0 = pano centre
    lat = np.arcsin(np.clip(-d[..., 1], -1, 1))
    map_x = ((lon / (2 * math.pi)) + 0.5) * W
    map_y = (0.5 - lat / math.pi) * H
    return cv2.remap(equi, map_x.astype(np.float32) % W, map_y.astype(np.float32),
                     interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)


def perspective_hfov(width: int, height: int, focal_norm: float | None) -> float:
    """Mapillary perspective camera_parameters[0] is focal / max(width, height)."""
    if not focal_norm or focal_norm <= 0:
        return 65.0  # typical phone/dashcam
    fx_px = focal_norm * max(width, height)
    return math.degrees(2 * math.atan((width / 2) / fx_px))


def final_crop(img: np.ndarray, door: tuple[int, int, int, int], door_frac: float = 0.42, aspect: float = 4 / 3,
               min_w: int = 640) -> tuple[np.ndarray | None, tuple[int, int], str | None]:
    """Re-centre on the located door so it fills ~door_frac of the frame height.

    Keeps the threshold in the lower third (room for planters + ground) and returns the crop offset
    so door coordinates can be translated. Never upsamples beyond the source: if the result would be
    narrower than min_w, it is rejected as too low-resolution.
    """
    h, w = img.shape[:2]
    x0d, y0d, x1d, y1d = door
    dh = y1d - y0d
    ch = int(min(h, dh / door_frac))
    cw = int(min(w, ch * aspect))
    ch = int(min(ch, cw / aspect))
    if cw < min_w:
        return None, (0, 0), "too_low_res_after_crop"
    cx = (x0d + x1d) / 2
    x0 = int(max(0, min(w - cw, cx - cw / 2)))
    y0 = int(max(0, min(h - ch, y1d - ch * 0.72)))  # threshold at ~72% down the frame
    return img[y0:y0 + ch, x0:x0 + cw].copy(), (x0, y0), None
