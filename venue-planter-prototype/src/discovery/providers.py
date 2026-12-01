import json
import urllib.request
from typing import List
from src.models import Venue
from src.config import OSM_OVERPASS_URL


class OSMProvider:
    CATEGORIES = ["cafe", "restaurant", "hairdresser", "beauty_salon", "bar"]

    def discover(self, lat: float, lon: float, radius_m: int = 1000) -> List[Venue]:
        query = f"""
        [out:json][timeout:25];
        (
          node["amenity"~"cafe|restaurant|bar"](around:{radius_m},{lat},{lon});
          node["shop"~"hairdresser|beauty"](around:{radius_m},{lat},{lon});
        );
        out body;
        """
        req = urllib.request.Request(OSM_OVERPASS_URL, data=query.encode(), method="POST")
        req.add_header("Content-Type", "text/plain")
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read())
        except Exception:
            return []
        venues = []
        for el in data.get("elements", []):
            tags = el.get("tags", {})
            name = tags.get("name")
            if not name:
                continue
            cat = tags.get("amenity") or tags.get("shop") or "unknown"
            venues.append(Venue(
                id=f"osm-{el['id']}",
                name=name,
                category=cat,
                lat=el["lat"],
                lon=el["lon"],
                address=tags.get("addr:street"),
                postcode=tags.get("addr:postcode"),
                source="osm",
            ))
        return venues


class MockVenueProvider:
    def discover(self, lat, lon, radius_m=1000):
        return [
            Venue("v1", "The Corner Cafe", "cafe", 51.5074, -0.1278, "1 High St", "SW1A 1AA"),
            Venue("v2", "Bloom Salon", "hairdresser", 51.5080, -0.1280, "2 High St", "SW1A 1AB"),
            Venue("v3", "Riverside Bistro", "restaurant", 51.5090, -0.1290, "3 High St", "SW1A 1AC"),
        ]
