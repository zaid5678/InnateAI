import os
import requests
from typing import List
from src.models import ImageCandidate
from src.config import MAPILLARY_TOKEN


class MapillaryProvider:
    BASE = "https://graph.mapillary.com/images"

    def candidates(self, venue) -> List[ImageCandidate]:
        if not MAPILLARY_TOKEN:
            return []
        params = {
            "access_token": MAPILLARY_TOKEN,
            "fields": "id,thumb_1024_url,compass_angle,is_pano,width,height",
            "closeto": f"{venue.lon},{venue.lat}",
            "radius": 50,
            "limit": 10,
        }
        try:
            r = requests.get(self.BASE, params=params, timeout=20)
            r.raise_for_status()
            data = r.json().get("data", [])
        except Exception:
            return []
        out = []
        for d in data:
            out.append(ImageCandidate(
                id=d["id"],
                url=d.get("thumb_1024_url", ""),
                heading=d.get("compass_angle", 0.0),
                fov=90.0,
                is_pano=d.get("is_pano", False),
                width=d.get("width", 0),
                height=d.get("height", 0),
            ))
        return out


class MockImageProvider:
    def candidates(self, venue):
        return [
            ImageCandidate(f"img-{venue.id}-a", "mock://front", heading=0, fov=90, width=1024, height=768, quality_score=0.9),
            ImageCandidate(f"img-{venue.id}-b", "mock://side", heading=90, fov=90, width=1024, height=768, quality_score=0.4),
        ]
