from src.models import Venue, FrontageAssessment

INDEPENDENT_HINTS = ["cafe", "salon", "bistro", "corner", "bloom"]


def qualify(venue: Venue, greenery_score: float = 0.3, pavement_score: float = 0.7,
            entrance_visible: bool = True, existing_planters: int = 0) -> FrontageAssessment:
    reasons = []
    score = 0.5
    if venue.category in ("cafe", "restaurant", "hairdresser", "beauty_salon", "bar"):
        score += 0.1
    else:
        reasons.append("unsupported_category")
    if greenery_score < 0.4:
        score += 0.15
        reasons.append("low_greenery")
    if pavement_score >= 0.5:
        score += 0.15
        reasons.append("pavement_available")
    else:
        reasons.append("no_pavement")
    if entrance_visible:
        score += 0.15
        reasons.append("entrance_visible")
    else:
        reasons.append("entrance_hidden")
    if existing_planters == 0:
        score += 0.1
        reasons.append("no_existing_planters")
    else:
        reasons.append("existing_planters_present")
    accepted = (score >= 0.7 and entrance_visible and pavement_score >= 0.5)
    if not accepted:
        reasons.append("rejected")
    return FrontageAssessment(venue.id, round(score, 3), reasons, accepted)
