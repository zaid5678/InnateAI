from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Venue:
    id: str
    name: str
    category: str
    lat: float
    lon: float
    address: Optional[str] = None
    postcode: Optional[str] = None
    source: str = "osm"


@dataclass
class ImageCandidate:
    id: str
    url: str
    heading: float = 0.0
    fov: float = 90.0
    is_pano: bool = False
    width: int = 0
    height: int = 0
    quality_score: float = 0.0


@dataclass
class FrontageAssessment:
    venue_id: str
    score: float
    reasons: list[str] = field(default_factory=list)
    accepted: bool = False


@dataclass
class CompositeResult:
    venue_id: str
    before_path: str
    after_path: str
    qa_status: str = "pending"
    qa_reasons: list[str] = field(default_factory=list)
