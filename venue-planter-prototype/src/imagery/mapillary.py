"""Mapillary street-level imagery: candidate search + geometric scoring.

Scoring is pure geometry, computed before downloading any pixels:

  obliquity  angle between the camera->venue ray and the facade normal. 0 = looking at
             the shopfront head-on; >62 deg the door is too foreshortened to composite.
  in_front   the camera must be on the street side of the facade (dot product test).
  distance   6-30 m: closer is cropped/distorted, further is too small to scale.
  in_view    perspective images only: venue bearing must fall inside the camera FOV.
             Panoramas always pass (we re-aim them).
  recency    shopfronts change; prefer captures from the last ~3 years.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np
import requests

from src import geo
from src.config import MAPILLARY_TOKEN, USER_AGENT
from src.imagery import framing
from src.models import Venue

API = "https://graph.mapillary.com/images"
FIELDS = ",".join([
    "id", "captured_at", "compass_angle", "computed_compass_angle", "geometry", "computed_geometry",
    "is_pano", "camera_type", "camera_parameters", "width", "height", "thumb_2048_url", "thumb_original_url", "creator",
])

MAX_OBLIQUITY = 62.0
MIN_DIST, MAX_DIST = 6.0, 35.0


@dataclass
class Candidate:
    id: str
    lat: float
    lon: float
    heading: float
    is_pano: bool
    width: int
    height: int
    focal: float | None
    url_small: str
    url_full: str
    captured_at: int
    creator: str
    # derived
    distance: float = 0.0
    bearing_to_venue: float = 0.0
    rel_bearing: float = 0.0  # bearing_to_venue - heading
    obliquity: float = 0.0
    score: float = -1.0
    reject: str | None = None

    def geometry(self) -> dict:
        return {
            "distance_m": round(self.distance, 1), "bearing_to_venue": round(self.bearing_to_venue, 1),
            "camera_heading": round(self.heading, 1), "rel_bearing": round(self.rel_bearing, 1),
            "obliquity_deg": round(self.obliquity, 1), "is_pano": self.is_pano,
            "captured": time.strftime("%Y-%m-%d", time.gmtime(self.captured_at / 1000)) if self.captured_at else None,
            "score": round(self.score, 3), "camera": [round(self.lat, 6), round(self.lon, 6)],
        }


def search(venue: Venue, radius_m: float = 40.0, limit: int = 300) -> list[Candidate]:
    if not MAPILLARY_TOKEN:
        return []
    lat, lon = venue.facade_point or (venue.lat, venue.lon)
    dlat = radius_m / 111_320
    dlon = radius_m / (111_320 * math.cos(math.radians(lat)))
    params = {
        "access_token": MAPILLARY_TOKEN, "fields": FIELDS, "limit": limit,
        "bbox": f"{lon - dlon},{lat - dlat},{lon + dlon},{lat + dlat}",
    }
    r = requests.get(API, params=params, timeout=30, headers={"User-Agent": USER_AGENT})
    r.raise_for_status()
    out = []
    for d in r.json().get("data", []):
        g = (d.get("computed_geometry") or d.get("geometry") or {}).get("coordinates")
        heading = d.get("computed_compass_angle", d.get("compass_angle"))
        if not g or heading is None:
            continue
        if d.get("camera_type") == "fisheye":
            continue
        cp = d.get("camera_parameters") or []
        out.append(Candidate(
            id=str(d["id"]), lat=g[1], lon=g[0], heading=float(heading) % 360,
            is_pano=bool(d.get("is_pano")) or d.get("camera_type") in ("spherical", "equirectangular"),
            width=int(d.get("width") or 0), height=int(d.get("height") or 0),
            focal=float(cp[0]) if cp else None,
            url_small=d.get("thumb_2048_url", ""), url_full=d.get("thumb_original_url") or d.get("thumb_2048_url", ""),
            captured_at=int(d.get("captured_at") or 0), creator=(d.get("creator") or {}).get("username", "unknown"),
        ))
    return out


def score(venue: Venue, cands: list[Candidate], now_ms: float | None = None) -> list[Candidate]:
    now_ms = now_ms or time.time() * 1000
    flat, flon = venue.facade_point or (venue.lat, venue.lon)
    n = math.radians(venue.facade_normal_deg)
    for c in cands:
        c.distance = geo.distance_m(c.lat, c.lon, flat, flon)
        c.bearing_to_venue = geo.bearing_deg(c.lat, c.lon, flat, flon)
        c.rel_bearing = geo.ang_diff(c.bearing_to_venue, c.heading)
        # Facade normal points street->building; a head-on camera ray points the same way.
        c.obliquity = abs(geo.ang_diff(c.bearing_to_venue, venue.facade_normal_deg))
        # signed distance of the camera in front of the facade plane (positive = street side)
        cx, cy = geo.to_local_m(flat, flon, c.lat, c.lon)
        in_front = -(cx * math.sin(n) + cy * math.cos(n))
        if c.obliquity > 90 or in_front < 1.0:
            c.reject = "camera_behind_facade"
        elif c.obliquity > MAX_OBLIQUITY:
            c.reject = "too_oblique"
        elif not (MIN_DIST <= c.distance <= MAX_DIST):
            c.reject = "too_close" if c.distance < MIN_DIST else "too_far"
        elif not c.is_pano:
            hfov = framing.perspective_hfov(c.width, c.height, c.focal)
            if abs(c.rel_bearing) > hfov / 2 - 6:
                c.reject = "venue_outside_camera_fov"
        if c.reject:
            continue
        age_years = (now_ms - c.captured_at) / (365.25 * 86400e3) if c.captured_at else 10
        s = 1.0 - c.obliquity / MAX_OBLIQUITY  # 0..1, head-on best
        s += 0.5 * math.exp(-((c.distance - 13) / 8) ** 2)  # sweet spot ~13 m (across the street)
        s += 0.4 * max(0.0, 1 - age_years / 6)
        s += 0.25 if c.is_pano else 0.0  # can be re-aimed exactly
        if not c.is_pano:
            s -= 0.3 * abs(c.rel_bearing) / 45  # off-centre in a fixed camera = lens distortion + less context
        c.score = s
    return sorted(cands, key=lambda c: c.score, reverse=True)


def pick_diverse(ranked: list[Candidate], k: int = 3, min_sep_m: float = 4.0) -> list[Candidate]:
    """Top-k usable candidates that are not near-duplicates (same sequence, adjacent frames)."""
    picked: list[Candidate] = []
    for c in ranked:
        if c.reject:
            continue
        if all(geo.distance_m(c.lat, c.lon, p.lat, p.lon) >= min_sep_m for p in picked):
            picked.append(c)
        if len(picked) == k:
            break
    return picked


def fetch_framed(c: Candidate) -> tuple[np.ndarray | None, dict]:
    url = c.url_full if c.is_pano else c.url_small
    try:
        r = requests.get(url, timeout=60, headers={"User-Agent": USER_AGENT})
        r.raise_for_status()
        img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
    except requests.RequestException as e:
        return None, {"error": str(e)}
    if img is None:
        return None, {"error": "decode_failed"}
    hfov = framing.target_hfov(c.distance)
    if c.is_pano:
        # Mapillary equirect centre column = camera heading; aim the yaw at the venue. Cameras sit at
        # ~1.7-2.5 m; framing centre ~2 m (door top) keeps threshold AND fascia sign in shot -> ~level.
        pitch = 2.0
        out = framing.render_pano(img, yaw_deg=c.rel_bearing, pitch_deg=pitch, hfov_deg=hfov)
        return out, {"method": "pano_reprojection", "yaw": round(c.rel_bearing, 1), "pitch": round(pitch, 1),
                     "hfov": round(hfov, 1), "source_px": [img.shape[1], img.shape[0]]}
    # A fixed camera can't be re-aimed, and OSM positions are often 5-15 m off, so the full frame IS the
    # widest search view. We only record where geometry predicts the venue; the tight crop happens after
    # the vision model has located the actual door.
    img_hfov = framing.perspective_hfov(img.shape[1], img.shape[0], c.focal)
    f = (img.shape[1] / 2) / math.tan(math.radians(img_hfov) / 2)
    pred_x = img.shape[1] / 2 + f * math.tan(math.radians(c.rel_bearing))
    return img, {"method": "perspective_full_frame", "img_hfov": round(img_hfov, 1),
                 "predicted_venue_x_frac": round(pred_x / img.shape[1], 3)}


def attribution(c: Candidate) -> str:
    return f"Mapillary image {c.id} by {c.creator}, CC BY-SA 4.0 (https://www.mapillary.com/app/?pKey={c.id})"
