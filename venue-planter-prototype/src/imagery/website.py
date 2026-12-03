"""Fallback imagery: the venue's own website (og:image + exterior-looking <img> tags).

Used only when street-level imagery fails. These photos are often interiors or food shots, so
every one still goes through the same vision gate; we just rank likely-exterior images first.
"""
from __future__ import annotations

import re
from urllib.parse import urljoin, urlparse

import cv2
import numpy as np
import requests
from bs4 import BeautifulSoup

from src.config import USER_AGENT

EXTERIOR_HINTS = re.compile(r"front|exterior|outside|shopfront|storefront|facade|street|entrance|building|shop", re.I)
NEGATIVE_HINTS = re.compile(r"logo|icon|favicon|sprite|avatar|menu|payment|badge|svg", re.I)
HEADERS = {"User-Agent": f"Mozilla/5.0 (compatible; {USER_AGENT})"}


def _norm(url: str) -> str:
    return url if urlparse(url).scheme else "https://" + url


def candidate_urls(site: str, limit: int = 8) -> list[tuple[str, float, str]]:
    """[(image_url, prior_score, why)] ranked by how likely the image is an exterior shot."""
    try:
        r = requests.get(_norm(site), headers=HEADERS, timeout=20)
        r.raise_for_status()
    except requests.RequestException:
        return []
    soup = BeautifulSoup(r.text, "html.parser")
    base = r.url
    found: dict[str, tuple[float, str]] = {}

    def add(u: str | None, s: float, why: str):
        if not u or u.startswith("data:"):
            return
        u = urljoin(base, u.strip())
        if NEGATIVE_HINTS.search(u):
            return
        if u not in found or found[u][0] < s:
            found[u] = (s, why)

    for prop in ("og:image", "og:image:url", "twitter:image"):
        for m in soup.find_all("meta", attrs={"property": prop}) + soup.find_all("meta", attrs={"name": prop}):
            add(m.get("content"), 1.0, prop)
    for img in soup.find_all("img"):
        src = img.get("src") or img.get("data-src") or (img.get("srcset") or "").split(" ")[0]
        alt = img.get("alt") or ""
        s = 0.3 + (0.8 if EXTERIOR_HINTS.search(alt + " " + (src or "")) else 0)
        add(src, s, f"img alt='{alt[:40]}'")
    return sorted(((u, s, w) for u, (s, w) in found.items()), key=lambda t: -t[1])[:limit]


def fetch(url: str) -> np.ndarray | None:
    try:
        r = requests.get(url, headers=HEADERS, timeout=20)
        r.raise_for_status()
        return cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        return None
