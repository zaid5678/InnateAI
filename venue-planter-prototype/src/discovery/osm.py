"""Candidate discovery from OpenStreetMap (Overpass API).

One Overpass request per search area returns both the venues and the street centrelines
around them; the street geometry is used later to work out which way each shopfront faces.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import requests

from src import geo
from src.config import OSM_OVERPASS_URL, OUTPUT_DIR, USER_AGENT
from src.models import Venue

# Independent-heavy London high streets. Centre + radius (m).
SEARCH_AREAS: dict[str, tuple[float, float, int]] = {
    "Stoke Newington Church St": (51.5627, -0.0790, 450),
    "Columbia Rd / Hackney Rd": (51.5296, -0.0715, 450),
    "Exmouth Market": (51.5262, -0.1094, 300),
    "Broadway Market": (51.5373, -0.0617, 350),
    "Upper St, Islington": (51.5420, -0.1025, 450),
    "Lordship Lane, East Dulwich": (51.4567, -0.0743, 450),
    "Northcote Rd, Battersea": (51.4600, -0.1660, 450),
    "Chatsworth Rd, Clapton": (51.5555, -0.0455, 400),
}

AMENITIES = "cafe|restaurant|ice_cream"
SHOPS = "hairdresser|beauty|barber|bakery|deli|nails"
ROAD_CLASSES = "primary|secondary|tertiary|residential|unclassified|living_street|pedestrian|trunk"

CACHE_DIR = OUTPUT_DIR / "cache" / "overpass"
OVERPASS_FALLBACK_URLS = (
    "https://ovp.dresel.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
)


def _overpass(query: str) -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = CACHE_DIR / (hashlib.sha1(query.encode()).hexdigest() + ".json")
    if key.exists() and time.time() - key.stat().st_mtime < 7 * 86400:
        return json.loads(key.read_text())
    endpoints = dict.fromkeys((OSM_OVERPASS_URL, *OVERPASS_FALLBACK_URLS))
    errors = []
    for endpoint in endpoints:
        try:
            r = requests.post(endpoint, data={"data": query}, headers={"User-Agent": USER_AGENT}, timeout=45)
            r.raise_for_status()
            data = r.json()
            key.write_text(json.dumps(data))
            return data
        except requests.exceptions.JSONDecodeError as e:
            body = " ".join(r.text.split())
            error_marker = body.find("<strong")
            if error_marker >= 0:
                body = body[error_marker:]
            errors.append(f"{endpoint}: invalid JSON response: {body[:240] or e}")
        except requests.HTTPError as e:
            status = e.response.status_code if e.response is not None else None
            if status is not None and 400 <= status < 500 and status not in (408, 429):
                raise RuntimeError(f"Overpass rejected the query at {endpoint}: {e}") from e
            errors.append(f"{endpoint}: {e}")
        except requests.RequestException as e:
            errors.append(f"{endpoint}: {e}")
    raise RuntimeError(f"Overpass failed on all {len(endpoints)} endpoints: {'; '.join(errors)}")


def discover_area(name: str, lat: float, lon: float, radius_m: int) -> list[Venue]:
    q = f"""[out:json][timeout:90];
(
  nwr["amenity"~"^({AMENITIES})$"]["name"](around:{radius_m},{lat},{lon});
  nwr["shop"~"^({SHOPS})$"]["name"](around:{radius_m},{lat},{lon});
)->.v;
.v out center tags;
way["highway"~"^({ROAD_CLASSES})$"](around:{radius_m + 60},{lat},{lon});
out geom tags;
way["building"](around:{radius_m + 20},{lat},{lon});
out geom;"""
    data = _overpass(q)
    roads, buildings = [], []
    venues: list[Venue] = []
    for el in data.get("elements", []):
        tags = el.get("tags", {})
        if "geometry" in el:  # only the road/building queries use `out geom`; venues use `out center`
            coords = [(p["lat"], p["lon"]) for p in el["geometry"]]
            if "highway" in tags:
                roads.append((tags.get("name"), coords))
            else:
                buildings.append(coords)
            continue
        if "name" not in tags:
            continue
        la = el.get("lat") or el.get("center", {}).get("lat")
        lo = el.get("lon") or el.get("center", {}).get("lon")
        if la is None:
            continue
        cat = tags.get("amenity") or tags.get("shop")
        venues.append(Venue(
            id=f"osm-{el['type'][0]}{el['id']}",
            name=tags["name"],
            category=cat,
            lat=la,
            lon=lo,
            housenumber=tags.get("addr:housenumber"),
            street=tags.get("addr:street"),
            postcode=tags.get("addr:postcode"),
            website=tags.get("website") or tags.get("contact:website") or tags.get("url"),
            tags={**tags, "_area": name},
        ))
    for v in venues:
        attach_facade(v, roads, buildings)
    return venues


def _match_street(v: Venue, roads):
    """The road the venue's door faces: prefer the one named in addr:street, else the nearest (<=40 m)."""
    best = None
    for rname, coords in roads:
        if len(coords) < 2:
            continue
        hit = geo.nearest_point_on_polyline(v.lat, v.lon, coords)
        if hit is None:
            continue
        (plat, plon), d = hit
        name_match = bool(v.street and rname and rname.lower() == v.street.lower())
        rank = (0 if name_match else 1, d)
        if d <= 40 and (best is None or rank < best[0]):
            best = (rank, (plat, plon), rname, coords)
    return None if best is None else best[1:]


def _point_in_poly(x: float, y: float, poly: list[tuple[float, float]]) -> bool:
    inside = False
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1:
            inside = not inside
    return inside


def _seg_dist(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy + 1e-12)))
    qx, qy = ax + t * dx, ay + t * dy
    return math.hypot(px - qx, py - qy), (qx, qy)


def attach_facade(v: Venue, roads, buildings) -> None:
    """Work out where the shopfront is and which way it faces.

    Preferred: the venue's building footprint. Of its edges, the facade is the one closest to the
    address street (weighted by closeness to the POI). The facade point is the POI projected onto that
    edge; the facade normal is the edge's perpendicular pointing INTO the building.
    Fallback: street-centreline geometry (bearing from nearest street point to the POI), which is
    noisy when the POI is mapped near the street (pedestrianised streets especially).
    """
    st = _match_street(v, roads)
    if st is None:
        return
    (splat, splon), rname, scoords = st
    v.street_point, v.street_name_used = (splat, splon), rname
    L = lambda la, lo: geo.to_local_m(v.lat, v.lon, la, lo)  # noqa: E731 - venue at origin
    street_xy = [L(*c) for c in scoords]

    def dist_to_street(x, y):
        return min(_seg_dist(x, y, *a, *b)[0] for a, b in zip(street_xy, street_xy[1:]))

    best_b = None
    for coords in buildings:
        poly = [L(*c) for c in coords]
        if len(poly) < 4:
            continue
        if poly[0] == poly[-1]:
            poly = poly[:-1]
        inside = _point_in_poly(0.0, 0.0, poly)
        d = 0.0 if inside else min(_seg_dist(0, 0, *a, *b)[0] for a, b in zip(poly, poly[1:] + poly[:1]))
        if d <= 12 and (best_b is None or d < best_b[0]):
            best_b = (d, poly)
    if best_b is not None:
        poly = best_b[1]
        cx = sum(p[0] for p in poly) / len(poly)
        cy = sum(p[1] for p in poly) / len(poly)
        best_e = None
        for a, b in zip(poly, poly[1:] + poly[:1]):
            if math.hypot(b[0] - a[0], b[1] - a[1]) < 2.5:
                continue
            mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            dpoi, q = _seg_dist(0, 0, *a, *b)
            score = dist_to_street(mx, my) + 0.5 * dpoi
            if best_e is None or score < best_e[0]:
                best_e = (score, a, b, q)
        if best_e is not None:
            _, a, b, q = best_e
            ex, ey = b[0] - a[0], b[1] - a[1]
            n = (-ey, ex)
            # inward = pointing from the facade toward the building interior (away from the street)
            if (cx - q[0]) * n[0] + (cy - q[1]) * n[1] < 0:
                n = (ey, -ex)
            v.facade_point = geo.from_local_m(v.lat, v.lon, q[0], q[1])
            v.facade_normal_deg = math.degrees(math.atan2(n[0], n[1])) % 360
            v.facade_source = "building_footprint"
            return
    d = geo.distance_m(splat, splon, v.lat, v.lon)
    if d < 1.0:  # POI sits on the street line itself: direction is undefined
        return
    v.facade_point = (v.lat, v.lon)
    v.facade_normal_deg = geo.bearing_deg(splat, splon, v.lat, v.lon)
    v.facade_source = "street_centreline"


def fill_postcode(v: Venue) -> None:
    """OSM often lacks addr:postcode; reverse-geocode via postcodes.io (open data, no key)."""
    if v.postcode:
        return
    try:
        r = requests.get("https://api.postcodes.io/postcodes",
                         params={"lon": v.lon, "lat": v.lat, "limit": 1, "radius": 100},
                         headers={"User-Agent": USER_AGENT}, timeout=15)
        res = r.json().get("result") or []
        if res:
            v.postcode = res[0]["postcode"]
            v.postcode_source = "postcodes.io (nearest)"
    except requests.RequestException:
        pass


def discover(areas: list[str] | None = None) -> list[Venue]:
    out: dict[str, Venue] = {}
    for name in areas or list(SEARCH_AREAS):
        lat, lon, r = SEARCH_AREAS[name]
        for v in discover_area(name, lat, lon, r):
            out.setdefault(v.id, v)
    # Dedupe same-name venues within 25 m (OSM sometimes has node + building way).
    uniq: list[Venue] = []
    for v in out.values():
        if any(u.name.lower() == v.name.lower() and geo.distance_m(u.lat, u.lon, v.lat, v.lon) < 25 for u in uniq):
            continue
        uniq.append(v)
    return uniq


def stable_order(venues: list[Venue], seed: str = "") -> list[Venue]:
    """Deterministic shuffle so a run samples across areas instead of exhausting the first one."""
    return sorted(venues, key=lambda v: hashlib.md5((seed + v.id).encode()).hexdigest())


