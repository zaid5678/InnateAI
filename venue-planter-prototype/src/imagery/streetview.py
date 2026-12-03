"""Optional Google Street View provider (enabled only when GOOGLE_MAPS_API_KEY is set).

Same geometry as the Mapillary path: the free metadata endpoint gives the nearest outdoor pano's
location; heading = bearing(pano -> venue); obliquity vs the facade normal decides whether the
pano can see the shopfront head-on enough. Street View Static then renders the view server-side
with that heading/fov/pitch, so no local reprojection is needed.

NOTE: not exercised in the submitted run (no key available); kept small and mirrors the tested
Mapillary logic.
"""
from __future__ import annotations

import cv2
import numpy as np
import requests

from src import geo
from src.config import GOOGLE_MAPS_API_KEY
from src.imagery import framing
from src.models import Venue

META = "https://maps.googleapis.com/maps/api/streetview/metadata"
IMG = "https://maps.googleapis.com/maps/api/streetview"


def enabled() -> bool:
    return bool(GOOGLE_MAPS_API_KEY)


def fetch_framed(v: Venue) -> tuple[np.ndarray | None, dict, str | None]:
    """Returns (image, geometry, reject_reason)."""
    m = requests.get(META, params={"location": f"{v.lat},{v.lon}", "radius": 40, "source": "outdoor",
                                   "key": GOOGLE_MAPS_API_KEY}, timeout=15).json()
    if m.get("status") != "OK":
        return None, {}, f"no_pano:{m.get('status')}"
    plat, plon = m["location"]["lat"], m["location"]["lng"]
    d = geo.distance_m(plat, plon, v.lat, v.lon)
    heading = geo.bearing_deg(plat, plon, v.lat, v.lon)
    obl = abs(geo.ang_diff(heading, v.facade_normal_deg)) if v.facade_normal_deg is not None else 0
    g = {"pano_id": m.get("pano_id"), "distance_m": round(d, 1), "heading": round(heading, 1),
         "obliquity_deg": round(obl, 1), "captured": m.get("date")}
    if obl > 60:
        return None, g, "too_oblique"
    fov = framing.target_hfov(d)
    r = requests.get(IMG, params={"size": "640x480", "pano": m["pano_id"], "heading": heading, "fov": fov,
                                  "pitch": 2, "source": "outdoor", "key": GOOGLE_MAPS_API_KEY}, timeout=30)
    img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
    g["fov"] = round(fov, 1)
    return img, g, None
