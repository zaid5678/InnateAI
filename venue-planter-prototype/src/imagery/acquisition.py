from typing import List
from src.models import ImageCandidate, Venue


def rank_candidates(candidates: List[ImageCandidate], target_heading: float = 0.0) -> List[ImageCandidate]:
    def score(c):
        s = c.quality_score
        if c.is_pano:
            s -= 0.1
        # penalise headings far from target (entrance-facing)
        diff = abs((c.heading - target_heading + 180) % 360 - 180)
        s -= diff / 360.0
        if c.width >= 800 and c.height >= 600:
            s += 0.1
        return s
    return sorted(candidates, key=score, reverse=True)


def pick_best(candidates: List[ImageCandidate]) -> ImageCandidate | None:
    ranked = rank_candidates(candidates)
    return ranked[0] if ranked else None
