"""Stage 1 qualification: cheap, deterministic rules on OSM metadata. No images, no API cost.

A venue must pass ALL of these to be worth spending imagery + vision calls on.
"""
from __future__ import annotations

import re

from src.models import Decision, Venue

TARGET_CATEGORIES = {"cafe", "restaurant", "ice_cream", "hairdresser", "beauty", "barber", "bakery", "deli", "nails"}

# Chains / franchises we never pitch (head-office procurement, brand-mandated frontages).
CHAIN_PATTERNS = [
    r"\bpret\b", r"costa", r"starbucks", r"caff[eè] nero", r"greggs", r"\bleon\b", r"itsu", r"wasabi", r"nando",
    r"pizza express", r"pizzaexpress", r"wagamama", r"gail'?s", r"toni ?(&|and) ?guy", r"\brush\b", r"headmasters",
    r"joe (&|and) the juice", r"black sheep coffee", r"blank street", r"\beat\.?$", r"franco manca", r"honest burgers",
    r"dishoom", r"benugo", r"^paul$", r"le pain quotidien", r"mcdonald", r"burger king", r"kfc", r"subway",
    r"domino", r"pizza hut", r"five guys", r"wingstop", r"popeyes", r"tortilla", r"chipotle", r"grind\b",
    r"department of coffee", r"farmer j", r"crosstown", r"bread ahead", r"ole (&|and) steen", r"patisserie valerie",
    r"wildwood", r"bella italia", r"zizzi", r"ask italian", r"prezzo", r"byron", r"gbk", r"tossed", r"pod\b",
    r"coffee#1", r"caffe? concerto", r"knoops", r"birley", r"ladurée", r"hare & tortoise", r"rosa'?s thai",
    r"barburrito", r"boots", r"superdrug", r"regis", r"supercuts", r"blue tit", r"neville",
]
_chain_re = re.compile("|".join(CHAIN_PATTERNS), re.I)


def prefilter(v: Venue) -> Decision:
    reasons: list[str] = []
    t = v.tags
    if v.category not in TARGET_CATEGORIES:
        reasons.append(f"category_not_targeted:{v.category}")
    if t.get("brand") or t.get("brand:wikidata") or t.get("operator:wikidata") or _chain_re.search(v.name):
        reasons.append("chain_or_franchise")
    if not (v.housenumber and v.street):
        reasons.append("no_street_address")  # can't address outreach; also signals a poorly-mapped POI
    lvl = str(t.get("level", "0")).split(";")[0]
    if lvl not in ("0", "", "0.5") or t.get("indoor") == "yes":
        reasons.append("not_street_level")
    if t.get("disused:amenity") or t.get("disused:shop") or t.get("opening_hours") == "closed":
        reasons.append("closed")
    if v.facade_normal_deg is None:
        reasons.append("no_street_geometry")  # can't aim a camera at the frontage
    accepted = not reasons
    return Decision("prefilter", accepted, reasons or ["independent_target_category_with_address"],
                    {"area": t.get("_area"), "street_used": v.street_name_used,
                     "facade_normal_deg": round(v.facade_normal_deg, 1) if v.facade_normal_deg is not None else None})
