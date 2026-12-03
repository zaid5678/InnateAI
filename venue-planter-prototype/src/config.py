"""Runtime configuration.

Values come from (in priority order): real environment variables, Streamlit
secrets (when running on Streamlit Cloud), then a local `.env` file.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env", override=False)


def _get(name: str, default: str = "") -> str:
    val = os.getenv(name)
    if val:
        return val.strip()
    try:  # Streamlit Cloud secrets
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name]).strip()
    except Exception:
        pass
    return default


ANTHROPIC_API_KEY = _get("ANTHROPIC_API_KEY")
GEMINI_API_KEY = _get("GEMINI_API_KEY")
MAPILLARY_TOKEN = _get("MAPILLARY_TOKEN")
GOOGLE_MAPS_API_KEY = _get("GOOGLE_MAPS_API_KEY")  # optional: enables Street View provider
OSM_OVERPASS_URL = _get("OSM_OVERPASS_URL", "https://overpass-api.de/api/interpreter")

# Vision model used for every judgement (venue fit, frame usability, door localisation, composite QA).
VISION_BACKEND = _get("VISION_BACKEND", "gemini").lower()
if VISION_BACKEND not in {"anthropic", "gemini", "ollama"}:
    raise ValueError(f"Unsupported VISION_BACKEND {VISION_BACKEND!r}; use 'anthropic', 'gemini', or 'ollama'")
default_vision_model = {
    "anthropic": "claude-opus-5-5",
    "gemini": "gemini-3.6-flash",
    "ollama": "qwen2.5vl:7b",
}[VISION_BACKEND]
VISION_MODEL = _get("VISION_MODEL", default_vision_model)
OLLAMA_BASE_URL = _get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")

def _path(name: str, default: Path) -> Path:
    p = Path(_get(name, str(default)))
    return p if p.is_absolute() else ROOT / p  # relative paths are relative to the project, not the CWD


PRODUCTS_DIR = _path("PRODUCTS_DIR", ROOT / "assets" / "products")
OUTPUT_DIR = _path("OUTPUT_DIR", ROOT / "outputs")
SHOWCASE_DIR = ROOT / "showcase"

# Reference object used for scale: a UK commercial door leaf is ~2.0-2.1 m tall
# (Approved Document M / BS 8300 clear-opening norms; leaf heights 1981-2100 mm).
DOOR_HEIGHT_M = float(_get("DOOR_HEIGHT_M", "2.05"))

USER_AGENT = "venue-planter-prototype/0.2 (research prototype)"
