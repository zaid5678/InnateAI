from typing import Protocol, List
from src.models import Venue, ImageCandidate


class VenueProvider(Protocol):
    def discover(self, lat: float, lon: float, radius_m: int) -> List[Venue]: ...


class ImageProvider(Protocol):
    def candidates(self, venue: Venue) -> List[ImageCandidate]: ...


class Segmenter(Protocol):
    def segment(self, image) -> "object": ...  # returns mask (numpy array)


class StorageProvider(Protocol):
    def save(self, path: str, data: bytes) -> str: ...
