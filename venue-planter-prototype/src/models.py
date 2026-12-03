"""Plain data records passed between pipeline stages and serialised into run.json."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass
class Venue:
    id: str
    name: str
    category: str
    lat: float
    lon: float
    housenumber: Optional[str] = None
    street: Optional[str] = None
    postcode: Optional[str] = None
    postcode_source: str = "osm"
    website: Optional[str] = None
    tags: dict = field(default_factory=dict)
    # Facade geometry (see discovery/osm.py attach_facade).
    street_point: Optional[tuple[float, float]] = None  # (lat, lon) nearest point on street
    facade_normal_deg: Optional[float] = None  # compass bearing pointing INTO the building (street -> shop)
    facade_point: Optional[tuple[float, float]] = None  # (lat, lon) of the shopfront on the facade line
    facade_source: Optional[str] = None  # building_footprint | street_centreline
    street_name_used: Optional[str] = None

    @property
    def address(self) -> str:
        parts = [p for p in [f"{self.housenumber or ''} {self.street or ''}".strip(), "London", self.postcode] if p]
        return ", ".join(parts)


@dataclass
class Decision:
    """One accept/reject decision, kept for the audit trail."""

    stage: str  # prefilter | frame | venue_fit | composite
    accepted: bool
    reasons: list[str] = field(default_factory=list)
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class FrameAttempt:
    source: str  # mapillary | streetview | website
    source_id: str
    image_path: Optional[str] = None
    geometry: dict[str, Any] = field(default_factory=dict)
    cheap_checks: dict[str, Any] = field(default_factory=dict)
    vision: dict[str, Any] = field(default_factory=dict)
    decision: Optional[Decision] = None
    attribution: Optional[str] = None


@dataclass
class VenueResult:
    venue: Venue
    status: str = "pending"  # rejected_prefilter | rejected_frame | rejected_fit | rejected_composite | delivered
    decisions: list[Decision] = field(default_factory=list)
    attempts: list[FrameAttempt] = field(default_factory=list)
    before_path: Optional[str] = None
    after_path: Optional[str] = None
    product: Optional[str] = None
    placement: dict[str, Any] = field(default_factory=dict)
    qa: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["venue"]["address"] = self.venue.address
        return d
