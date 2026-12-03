"""Vision calls. Every automated judgement in the pipeline goes through here.

Three calls:
  * assess_frame     - is this image a usable, correctly-identified, well-framed view of
                       the venue's entrance, and is the venue a good fit (bare frontage)?
  * refine_door      - tight door-leaf bounding box on a zoomed crop (scale reference)
  * judge_composite  - would we send this "after" image to the owner?

Responses are validated against Pydantic schemas so downstream code never string-matches
model output.
"""
from __future__ import annotations

import base64
import threading
from collections import defaultdict
from typing import Literal, Optional, TypeVar

import anthropic
import cv2
import numpy as np
import requests
from pydantic import BaseModel, Field

from src.config import ANTHROPIC_API_KEY, GEMINI_API_KEY, OLLAMA_BASE_URL, VISION_BACKEND, VISION_MODEL

_client: Optional[anthropic.Anthropic] = None
_usage_lock = threading.Lock()
USAGE: dict[str, dict[str, int]] = defaultdict(lambda: {"calls": 0, "input_tokens": 0, "output_tokens": 0})
PRICE_PER_MTOK = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}
T = TypeVar("T", bound=BaseModel)


def usage_summary() -> dict:
    with _usage_lock:
        out = {k: dict(v) for k, v in USAGE.items()}
    total_in = sum(v["input_tokens"] for v in out.values())
    total_out = sum(v["output_tokens"] for v in out.values())
    rates = PRICE_PER_MTOK.get(VISION_MODEL)
    estimated_cost = None
    if VISION_BACKEND == "anthropic" and rates:
        pin, pout = rates
        estimated_cost = round(total_in / 1e6 * pin + total_out / 1e6 * pout, 3)
    elif VISION_BACKEND == "ollama":
        estimated_cost = 0.0
    return {"by_call": out, "input_tokens": total_in, "output_tokens": total_out,
            "est_cost_usd": estimated_cost}


def reset_usage() -> None:
    with _usage_lock:
        USAGE.clear()


def client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY or None, max_retries=3, timeout=120)
    return _client


def _record_usage(name: str, input_tokens: int, output_tokens: int) -> None:
    with _usage_lock:
        u = USAGE[name]
        u["calls"] += 1
        u["input_tokens"] += input_tokens
        u["output_tokens"] += output_tokens


def _parse_vision(name: str, schema: type[T], max_tokens: int, system: str | None,
                  messages: list[dict], effort: str) -> T:
    if VISION_BACKEND == "anthropic":
        options = {
            "model": VISION_MODEL,
            "max_tokens": max_tokens,
            "output_config": {"effort": effort},
            "messages": messages,
            "output_format": schema,
        }
        if system is not None:
            options["system"] = system
        resp = client().messages.parse(**options)
        _check(resp, name)
        return resp.parsed_output

    if VISION_BACKEND == "gemini":
        if not GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is required when VISION_BACKEND=gemini")
        contents = []
        for message in messages:
            parts = []
            for block in message["content"]:
                if block["type"] == "text":
                    parts.append({"text": block["text"]})
                elif block["type"] == "image":
                    source = block["source"]
                    parts.append({
                        "inlineData": {
                            "mimeType": source["media_type"],
                            "data": source["data"],
                        },
                    })
                else:
                    raise ValueError(f"Unsupported vision content block: {block['type']}")
            role = "model" if message["role"] == "assistant" else message["role"]
            contents.append({"role": role, "parts": parts})

        request_body = {
            "contents": contents,
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseJsonSchema": schema.model_json_schema(),
                "maxOutputTokens": max_tokens,
            },
        }
        if system:
            request_body["systemInstruction"] = {"parts": [{"text": system}]}
        try:
            response = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{VISION_MODEL}:generateContent",
                headers={"x-goog-api-key": GEMINI_API_KEY},
                json=request_body,
                timeout=120,
            )
        except requests.ConnectionError as exc:
            raise RuntimeError("Could not connect to the Gemini API") from exc
        response.raise_for_status()
        result = response.json()
        candidates = result.get("candidates", [])
        if not candidates:
            reason = result.get("promptFeedback", {}).get("blockReason", "no candidate returned")
            raise RuntimeError(f"Gemini returned no candidate: {reason}")
        candidate = candidates[0]
        text = "".join(
            part["text"] for part in candidate.get("content", {}).get("parts", [])
            if "text" in part
        )
        if not text:
            raise RuntimeError(f"Gemini returned no text (finishReason={candidate.get('finishReason')})")
        parsed = schema.model_validate_json(text)
        usage = result.get("usageMetadata", {})
        _record_usage(name, usage.get("promptTokenCount", 0), usage.get("candidatesTokenCount", 0))
        return parsed

    ollama_messages = []
    for message in messages:
        text, images = [], []
        for block in message["content"]:
            if block["type"] == "text":
                text.append(block["text"])
            elif block["type"] == "image":
                images.append(block["source"]["data"])
            else:
                raise ValueError(f"Unsupported vision content block: {block['type']}")
        ollama_message = {"role": message["role"], "content": "\n".join(text)}
        if images:
            ollama_message["images"] = images
        ollama_messages.append(ollama_message)

    if system:
        ollama_messages.insert(0, {"role": "system", "content": system})
    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={
                "model": VISION_MODEL,
                "messages": ollama_messages,
                "stream": False,
                "format": schema.model_json_schema(),
                "think": False,
                "options": {"temperature": 0, "num_predict": max_tokens},
            },
            timeout=300,
        )
    except requests.ConnectionError as exc:
        raise RuntimeError(
            f"Could not connect to Ollama at {OLLAMA_BASE_URL}; start Ollama and pull model {VISION_MODEL!r}"
        ) from exc
    response.raise_for_status()
    result = response.json()
    parsed = schema.model_validate_json(result["message"]["content"])
    _record_usage(name, result.get("prompt_eval_count", 0), result.get("eval_count", 0))
    return parsed


# ----------------------------------------------------------------------------- image helpers

def encode_jpeg(img: np.ndarray, max_dim: int = 1568, quality: int = 88) -> dict:
    h, w = img.shape[:2]
    s = min(1.0, max_dim / max(h, w))
    if s < 1.0:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.standard_b64encode(buf).decode()},
    }


def with_grid(img: np.ndarray, step: int = 100) -> np.ndarray:
    """Overlay a faint 0-1000 normalised coordinate grid with tick labels.

    Vision models localise noticeably better when they can read coordinates off the
    image rather than estimate them. The grid is only on the copy sent to the model.
    """
    out = img.copy()
    h, w = out.shape[:2]
    overlay = out.copy()
    for v in range(0, 1001, step):
        x = int(v / 1000 * (w - 1))
        y = int(v / 1000 * (h - 1))
        cv2.line(overlay, (x, 0), (x, h - 1), (0, 255, 255), 1)
        cv2.line(overlay, (0, y), (w - 1, y), (0, 255, 255), 1)
    out = cv2.addWeighted(overlay, 0.35, out, 0.65, 0)
    fs = max(0.4, min(w, h) / 1800)
    for v in range(0, 1001, step):
        x = int(v / 1000 * (w - 1))
        y = int(v / 1000 * (h - 1))
        for txt, org in ((str(v), (x + 2, int(14 * fs / 0.35))), (str(v), (2, y - 3 if y > 12 else y + 12))):
            cv2.putText(out, txt, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, txt, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 255, 255), 1, cv2.LINE_AA)
    return out


# ----------------------------------------------------------------------------- schemas

class Box(BaseModel):
    """Bounding box in the image's normalised 0-1000 coordinates (x right, y down)."""

    x0: int
    y0: int
    x1: int
    y1: int


class Line(BaseModel):
    """Two points in normalised 0-1000 image coordinates."""

    x0: int
    y0: int
    x1: int
    y1: int


class FrameVerdict(BaseModel):
    is_exterior_street_view: bool = Field(description="Exterior, street-level view of a shopfront (not interior, not food/product close-up, not aerial, not a logo)")
    signage_match: Literal["match", "plausible", "mismatch", "no_storefront"] = Field(
        description="match: signage legibly shows the venue name. plausible: name not legible anywhere, but a storefront consistent with the venue type is near the centre. mismatch: the venue is not in the image (only other, clearly different businesses). no_storefront: no shopfront visible.")
    signage_text_read: str = Field(description="Business name text you read on the shopfront you identified, or empty")
    entrance_visible: bool = Field(description="The venue's own street door is clearly visible, unobstructed at least from the threshold up to the top of the door")
    door_box: Optional[Box] = Field(description="Bounding box of the venue's door LEAF/opening only (exclude fanlights, transoms, signage, display windows). Null if not visible")
    door_type: Literal["single", "double", "unknown"]
    facade_base_line: Optional[Line] = Field(description="Where the venue's shopfront meets the pavement: from the left end of its frontage to the right end (follows perspective; not necessarily horizontal). Null if not visible")
    facade_top_line: Optional[Line] = Field(description="Bottom edge of the fascia/sign band (= top of the shopfront glazing and door frame), over the same left-to-right extent as facade_base_line. Null if not visible")
    obstruction: Literal["none", "partial", "heavy"] = Field(description="Vehicles, people, scaffolding, bins etc. blocking the frontage")
    frontage_dressing: Literal["bare", "light", "well_dressed"] = Field(
        description="bare: no plants/planters at the entrance. light: one small plant or minimal dressing. well_dressed: existing planters, trees, flower boxes or heavy greenery already frame the entrance")
    pavement_space: Literal["none", "narrow", "adequate"] = Field(description="Free pavement directly beside the door where a ~0.5 m planter could stand without blocking the footway")
    left_of_door_clear: bool = Field(description="The ground immediately left of the door (about one door-width) is empty pavement, not occupied by an A-board, bench, bin, plant or person")
    right_of_door_clear: bool = Field(description="Same for immediately right of the door")
    hard_shadows: bool = Field(description="Direct sunlight with crisp cast shadows on the ground")
    shadow_direction: Literal["left", "right", "toward_camera", "away", "none"] = Field(description="Image direction shadows fall on the ground, 'none' if diffuse/overcast")
    image_quality: Literal["good", "acceptable", "poor"] = Field(description="Sharpness, exposure, resolution of the entrance region")
    usable: bool = Field(description="Overall: a convincing 'planters installed' visual of THIS venue's entrance could be made from this exact image")
    reasons: list[str] = Field(description="Short snake_case reasons supporting the verdict, e.g. entrance_off_frame, wrong_business, motion_blur")


class DoorRefine(BaseModel):
    door_visible: bool
    door_box: Optional[Box] = Field(description="Tight box of the door leaf/opening only, in this crop's 0-1000 grid coordinates")
    threshold_y: Optional[int] = Field(description="y (0-1000) where the door meets the ground / step at its centre")


class CompositeVerdict(BaseModel):
    realism_score: int = Field(description="1-10: would a venue owner believe the planters are physically there? 8+ = indistinguishable at a glance")
    scale_plausible: bool = Field(description="Planters are a believable real-world size relative to the door and people/objects")
    grounded: bool = Field(description="Planters sit on the pavement with contact shadow; not floating, not sunk into the ground")
    perspective_consistent: bool = Field(description="Camera angle/perspective of the planters matches the scene")
    lighting_consistent: bool = Field(description="Brightness, colour temperature and shadow direction match the scene")
    blocks_entrance: bool = Field(description="A planter obstructs the doorway or would block access")
    product_faithful: bool = Field(description="The planters in the AFTER image are recognisably the exact product in the REFERENCE photo (shape, colour, material, plant)")
    scene_unaltered: bool = Field(description="Apart from the added planters and their shadows, BEFORE and AFTER are the same")
    visible_artifacts: list[str] = Field(description="e.g. halo_edges, leftover_background, cut_off_plant, double_shadow")
    send_to_owner: bool
    reasons: list[str]


# ----------------------------------------------------------------------------- calls

FRAME_SYSTEM = """You are the automated image gate in a prospecting pipeline for a London company that supplies \
design-led outdoor planters to independent cafes, restaurants and salons. For each candidate photo you decide, \
with no human in the loop, whether it can be used to render a realistic "your entrance with our planters" mock-up \
that will be sent to the venue owner. A wrong acceptance (wrong shop, door not visible, already full of plants) is \
far more costly than a wrong rejection: when unsure, reject. The image has a faint yellow 0-1000 coordinate grid \
overlaid to help you report positions; ignore it when judging quality."""


def assess_frame(img: np.ndarray, venue_name: str, category: str, address: str, source: str, geometry_note: str) -> FrameVerdict:
    prompt = f"""Candidate image for venue:
  name: {venue_name}
  type: {category}
  address: {address}
  image source: {source}
  capture geometry: {geometry_note}

The camera was aimed from map coordinates, which are often 5-15 m off, so the venue may be anywhere in
the frame, or absent. Find THIS venue's shopfront by its signage (or, if no sign is legible, the storefront
nearest the centre that is consistent with the venue type) and judge that shopfront and ITS door.
door_box must be the door of the venue you identified. Report every field of the schema."""
    return _parse_vision(
        "assess_frame", FrameVerdict, 4000, FRAME_SYSTEM,
        [{"role": "user", "content": [encode_jpeg(with_grid(img)), {"type": "text", "text": prompt}]}], "low",
    )


def refine_door(crop: np.ndarray) -> DoorRefine:
    # Upscale small crops so the grid labels stay legible (coordinates are normalised, so unaffected).
    h, w = crop.shape[:2]
    if max(h, w) < 1000:
        s = 1000 / max(h, w)
        crop = cv2.resize(crop, (int(w * s), int(h * s)), interpolation=cv2.INTER_CUBIC)
    return _parse_vision(
        "refine_door", DoorRefine, 2000, None,
        [{"role": "user", "content": [
            encode_jpeg(with_grid(crop, step=100)),
            {"type": "text", "text": "This is a zoomed crop around a shop's street door. Using the yellow 0-1000 grid, give a TIGHT "
                                     "box around the door leaf/opening only: top edge = top of the door leaf (NOT the fanlight, "
                                     "transom window or fascia sign above it), bottom edge = threshold where it meets the step/"
                                     "pavement, sides = door frame. Also give threshold_y."},
        ]}], "low",
    )


JUDGE_SYSTEM = """You are the final quality gate before an AI-generated mock-up is emailed to a real business owner. \
Image 1 = BEFORE (real photo). Image 2 = AFTER (same photo with planters composited in). Image 3 = the client's \
REFERENCE product photo. Be strict: anything that looks pasted-on, floating, mis-scaled, mis-lit, blocks the door, \
or that is not faithfully the reference product must fail. send_to_owner should be true only if realism_score >= 7 \
and no hard failure."""


def judge_composite(before: np.ndarray, after: np.ndarray, product_ref: np.ndarray, venue_name: str) -> CompositeVerdict:
    return _parse_vision(
        "judge_composite", CompositeVerdict, 4000, JUDGE_SYSTEM,
        [{"role": "user", "content": [
            {"type": "text", "text": "BEFORE:"}, encode_jpeg(before),
            {"type": "text", "text": "AFTER:"}, encode_jpeg(after),
            {"type": "text", "text": "REFERENCE product:"}, encode_jpeg(product_ref, max_dim=800),
            {"type": "text", "text": f"Venue: {venue_name}. Judge the AFTER image."},
        ]}], "medium",
    )


def _check(resp, name: str) -> None:
    _record_usage(name, resp.usage.input_tokens, resp.usage.output_tokens)
    if resp.stop_reason == "refusal":
        raise RuntimeError(f"model refused: {getattr(resp, 'stop_details', None)}")
    if resp.parsed_output is None:
        raise RuntimeError(f"no parsed output (stop_reason={resp.stop_reason})")
