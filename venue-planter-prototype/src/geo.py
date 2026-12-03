"""Small geodesy helpers. At street scale a local equirectangular projection is accurate to cm."""
from __future__ import annotations

import math

R_EARTH = 6_371_000.0


def to_local_m(lat0: float, lon0: float, lat: float, lon: float) -> tuple[float, float]:
    """(east, north) metres of (lat, lon) relative to origin (lat0, lon0)."""
    x = math.radians(lon - lon0) * R_EARTH * math.cos(math.radians(lat0))
    y = math.radians(lat - lat0) * R_EARTH
    return x, y


def from_local_m(lat0: float, lon0: float, x: float, y: float) -> tuple[float, float]:
    lat = lat0 + math.degrees(y / R_EARTH)
    lon = lon0 + math.degrees(x / (R_EARTH * math.cos(math.radians(lat0))))
    return lat, lon


def distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    x, y = to_local_m(lat1, lon1, lat2, lon2)
    return math.hypot(x, y)


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compass bearing (0=N, 90=E) from point 1 to point 2."""
    x, y = to_local_m(lat1, lon1, lat2, lon2)
    return math.degrees(math.atan2(x, y)) % 360


def ang_diff(a: float, b: float) -> float:
    """Signed smallest difference a-b in degrees, in (-180, 180]."""
    d = (a - b + 180) % 360 - 180
    return 180.0 if d == -180 else d


def nearest_point_on_polyline(lat0: float, lon0: float, coords: list[tuple[float, float]]):
    """Return ((lat, lon), distance_m) of the closest point on a lat/lon polyline to (lat0, lon0)."""
    best = None
    pts = [to_local_m(lat0, lon0, la, lo) for la, lo in coords]
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        dx, dy = bx - ax, by - ay
        seg2 = dx * dx + dy * dy
        t = 0.0 if seg2 == 0 else max(0.0, min(1.0, -(ax * dx + ay * dy) / seg2))
        px, py = ax + t * dx, ay + t * dy
        d = math.hypot(px, py)
        if best is None or d < best[1]:
            best = ((px, py), d)
    if best is None:
        return None
    (px, py), d = best
    return from_local_m(lat0, lon0, px, py), d
