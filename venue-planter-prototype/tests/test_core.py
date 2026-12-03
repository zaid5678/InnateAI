"""Offline tests (no network / API calls) for the geometry, placement, compositing and gating logic."""
from __future__ import annotations

import math

import numpy as np
import pytest

from src import geo
from src.compositing import placement, render
from src.compositing.products import cutout
from src.discovery import osm, prefilter
from src.imagery import capture, framing, mapillary
from src import llm
from src.llm import Box, FrameVerdict
from src.models import Venue
from src.quality import composite_qa


# ----------------------------------------------------------------------------- geometry

def test_bearing_cardinal():
    assert geo.bearing_deg(51.5, -0.1, 51.501, -0.1) == pytest.approx(0, abs=0.01)
    assert geo.bearing_deg(51.5, -0.1, 51.5, -0.099) == pytest.approx(90, abs=0.01)
    assert geo.ang_diff(10, 350) == pytest.approx(20)
    assert geo.ang_diff(350, 10) == pytest.approx(-20)


def _venue(normal_deg: float) -> Venue:
    v = Venue("t", "Test Cafe", "cafe", 51.5, -0.1, "1", "High St", "E1 1AA")
    v.facade_point, v.facade_normal_deg = (51.5, -0.1), normal_deg
    return v


def _cand(east_m: float, north_m: float, heading: float, pano=True) -> mapillary.Candidate:
    lat, lon = geo.from_local_m(51.5, -0.1, east_m, north_m)
    return mapillary.Candidate("c", lat, lon, heading, pano, 2048, 1024, 0.5, "", "", 1.7e12, "x")


def test_mapillary_scoring_prefers_head_on_and_rejects_behind():
    v = _venue(0.0)  # shopfront faces south: building is north of the facade point
    head_on = _cand(0, -12, 0)  # across the street, looking north
    oblique = _cand(-25, -6, 60)
    behind = _cand(0, 10, 180)  # inside/behind the building
    ranked = mapillary.score(v, [oblique, behind, head_on], now_ms=1.75e12)
    assert ranked[0] is head_on and head_on.reject is None
    assert behind.reject == "camera_behind_facade"
    assert oblique.reject == "too_oblique"


def test_perspective_camera_must_see_venue():
    v = _venue(0.0)
    looking_away = _cand(0, -12, 180, pano=False)
    mapillary.score(v, [looking_away], now_ms=1.75e12)
    assert looking_away.reject == "venue_outside_camera_fov"


def test_pano_render_aims_at_yaw():
    H, W = 256, 512
    eq = np.zeros((H, W, 3), np.uint8)
    eq[H // 2 - 6:H // 2 + 6, int(0.75 * W) - 6:int(0.75 * W) + 6] = 255  # marker at +90 deg
    view = framing.render_pano(eq, yaw_deg=90, pitch_deg=0, hfov_deg=60, out_w=100, out_h=80)
    assert view[40, 50].mean() > 200


def test_final_crop_centres_door_and_rejects_low_res():
    img = np.zeros((960, 1280, 3), np.uint8)
    crop, (ox, oy), err = framing.final_crop(img, (900, 400, 1000, 700))
    assert err is None
    cx = (900 + 1000) / 2 - ox
    assert abs(cx - crop.shape[1] / 2) < 2 or ox in (0, 1280 - crop.shape[1])
    _, _, err = framing.final_crop(np.zeros((300, 400, 3), np.uint8), (100, 50, 150, 250))
    assert err == "too_low_res_after_crop"


# ----------------------------------------------------------------------------- placement / scale

def test_scale_from_door_height():
    door = (500, 300, 600, 505)  # 205 px tall -> 100 px/m at 2.05 m
    slots, info, err = placement.plan(1280, 960, door, "single", 0.9, 0.5, True, True)
    assert err is None and len(slots) == 2
    assert info["px_per_m_at_door"] == pytest.approx(205 / placement.DOOR_HEIGHT_M, rel=1e-3)
    left, right = slots
    assert left.x + left.w <= door[0] and right.x >= door[2]  # flank, never block, the door
    assert left.h == pytest.approx(0.9 * 205 / placement.DOOR_HEIGHT_M, abs=1)


def test_facade_lines_scale_far_side_smaller():
    door = (600, 300, 700, 505)
    # facade receding to the right: shopfront height shrinks with x
    base = (300, 560, 900, 460)
    top = (300, 140, 900, 240)
    slots, info, err = placement.plan(1280, 960, door, "single", 0.9, 0.5, True, True, base, top)
    assert err is None and info["facade_lines"]["used"]
    left, right = slots
    assert left.h > right.h
    assert abs(left.base_y - placement.line_y(base, left.x + left.w / 2)) < 0.05 * 205 + 2


def test_rejects_non_door_shaped_box():
    _, _, err = placement.plan(1280, 960, (500, 300, 520, 600), "single", 0.9, 0.5, True, True)
    assert err and err.startswith("door_box_not_door_shaped")


def test_accepts_narrow_single_door_box():
    slots, _, err = placement.plan(1280, 960, (500, 300, 555, 565), "single", 0.9, 0.5, True, True)
    assert err is None and len(slots) == 2


# ----------------------------------------------------------------------------- compositing + QA

def _product() -> np.ndarray:
    img = np.full((400, 200, 3), 250, np.uint8)
    img[150:390, 40:160] = (60, 70, 80)  # pot
    img[30:160, 30:170] = (40, 130, 60)  # plant
    rgba, method, info = cutout(img)
    assert method in ("grabcut", "rembg_isnet") and not info["touches_border"]
    return rgba


def _scene() -> np.ndarray:
    rng = np.random.default_rng(0)
    s = np.full((720, 960, 3), 140, np.uint8)
    s[:500] = (120, 110, 100)
    return np.clip(s.astype(int) + rng.integers(-6, 7, s.shape), 0, 255).astype(np.uint8)


def test_composite_leaves_everything_else_untouched():
    scene, prod = _scene(), _product()
    door = (430, 300, 530, 505)
    slots, _, _ = placement.plan(960, 720, door, "single", 0.9, prod.shape[1] / prod.shape[0], True, True)
    after, allowed, _ = render.composite(scene, prod, slots, hard_shadows=True, shadow_direction="right")
    assert np.array_equal(after[allowed == 0], scene[allowed == 0])
    assert (after != scene).any()
    fails, m = composite_qa.deterministic(scene, after, allowed, slots, door, prod, 0.9)
    assert fails == [], (fails, m)


def test_qa_rejects_planter_over_door_and_bad_scale():
    scene, prod = _scene(), _product()
    door = (430, 300, 530, 505)
    bad = [placement.Slot("left", 440, 250, 120, 255)]  # over the door AND as tall as the door (catalogue: 0.9 m)
    after, allowed, _ = render.composite(scene, prod, bad, False, "none")
    fails, _ = composite_qa.deterministic(scene, after, allowed, bad, door, prod, 0.9)
    assert any("blocks_door" in f for f in fails)
    assert any("scale_implausible" in f for f in fails)


def test_qa_detects_scene_tampering():
    scene, prod = _scene(), _product()
    door = (430, 300, 530, 505)
    slots, _, _ = placement.plan(960, 720, door, "single", 0.9, 0.5, True, False)
    after, allowed, _ = render.composite(scene, prod, slots, False, "none")
    after[10:20, 10:20] = 0  # someone "cleaned up" the facade
    fails, _ = composite_qa.deterministic(scene, after, allowed, slots, door, prod, 0.9)
    assert "scene_altered_outside_footprint" in fails


# ----------------------------------------------------------------------------- gates

def _verdict(**kw) -> FrameVerdict:
    base = dict(is_exterior_street_view=True, signage_match="match", signage_text_read="TEST CAFE", entrance_visible=True,
                door_box=Box(x0=400, y0=300, x1=500, y1=800), door_type="single", facade_base_line=None,
                facade_top_line=None, obstruction="none", frontage_dressing="bare", pavement_space="adequate",
                left_of_door_clear=True, right_of_door_clear=True, hard_shadows=False, shadow_direction="none",
                image_quality="good", usable=True, reasons=[])
    base.update(kw)
    return FrameVerdict(**base)


def test_frame_gate():
    g = {"obliquity_deg": 20, "distance_m": 12}
    assert capture.judge_frame(_verdict(), "mapillary", g, 300).accepted
    assert "wrong_business_in_frame" in capture.judge_frame(_verdict(signage_match="mismatch"), "mapillary", g, 300).reasons
    # unreadable sign is only trusted when geometry says we're looking straight at the address
    assert capture.judge_frame(_verdict(signage_match="plausible"), "mapillary", g, 300).accepted
    far = {"obliquity_deg": 50, "distance_m": 28}
    assert "identity_unconfirmed" in capture.judge_frame(_verdict(signage_match="plausible"), "mapillary", far, 300).reasons
    assert any(r.startswith("door_too_small") for r in capture.judge_frame(_verdict(), "mapillary", g, 60).reasons)


def test_fit_gate():
    assert capture.judge_fit(_verdict()).accepted
    assert "already_well_dressed" in capture.judge_fit(_verdict(frontage_dressing="well_dressed")).reasons


def test_ollama_vision_call_validates_json_schema(monkeypatch):
    payload = {}

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "message": {"content": '{"door_visible":true,"door_box":{"x0":100,"y0":200,"x1":500,"y1":900},"threshold_y":900}'},
                "prompt_eval_count": 12,
                "eval_count": 8,
            }

    def post(url, json, timeout):
        payload.update(url=url, body=json, timeout=timeout)
        return Response()

    monkeypatch.setattr(llm, "VISION_BACKEND", "ollama")
    monkeypatch.setattr(llm, "VISION_MODEL", "qwen2.5vl:7b")
    monkeypatch.setattr(llm, "OLLAMA_BASE_URL", "http://localhost:11434")
    monkeypatch.setattr(llm.requests, "post", post)
    llm.reset_usage()

    result = llm.refine_door(np.zeros((100, 100, 3), dtype=np.uint8))

    assert result.door_visible
    assert result.door_box == Box(x0=100, y0=200, x1=500, y1=900)
    assert payload["url"] == "http://localhost:11434/api/chat"
    assert payload["body"]["model"] == "qwen2.5vl:7b"
    assert payload["body"]["format"]["properties"]["door_visible"]
    assert payload["body"]["think"] is False
    assert len(payload["body"]["messages"][0]["images"]) == 1
    assert llm.usage_summary()["input_tokens"] == 12
    assert llm.usage_summary()["output_tokens"] == 8


def test_gemini_vision_call_sends_schema_and_parses_response(monkeypatch):
    payload = {}

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "candidates": [{
                    "content": {"parts": [{"text": '{"door_visible":true,"door_box":{"x0":100,"y0":200,"x1":500,"y1":900},"threshold_y":900}'}]},
                    "finishReason": "STOP",
                }],
                "usageMetadata": {"promptTokenCount": 17, "candidatesTokenCount": 9},
            }

    def post(url, headers, json, timeout):
        payload.update(url=url, headers=headers, body=json, timeout=timeout)
        return Response()

    monkeypatch.setattr(llm, "VISION_BACKEND", "gemini")
    monkeypatch.setattr(llm, "VISION_MODEL", "gemini-3.6-flash")
    monkeypatch.setattr(llm, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(llm.requests, "post", post)
    llm.reset_usage()

    result = llm.refine_door(np.zeros((100, 100, 3), dtype=np.uint8))

    assert result.door_visible
    assert payload["url"].endswith("/models/gemini-3.6-flash:generateContent")
    assert payload["headers"]["x-goog-api-key"] == "test-key"
    assert payload["body"]["generationConfig"]["responseMimeType"] == "application/json"
    assert payload["body"]["generationConfig"]["responseJsonSchema"]["properties"]["door_visible"]
    assert payload["body"]["contents"][0]["parts"][0]["inlineData"]["mimeType"] == "image/jpeg"
    assert llm.usage_summary()["input_tokens"] == 17
    assert llm.usage_summary()["output_tokens"] == 9
    assert llm.usage_summary()["est_cost_usd"] is None


def test_gemini_vision_call_requires_server_key(monkeypatch):
    monkeypatch.setattr(llm, "VISION_BACKEND", "gemini")
    monkeypatch.setattr(llm, "GEMINI_API_KEY", "")
    monkeypatch.setattr(llm.requests, "post", lambda *args, **kwargs: pytest.fail("unexpected API call"))

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY is required"):
        llm.refine_door(np.zeros((100, 100, 3), dtype=np.uint8))


def test_prefilter_rejects_chains_and_missing_address():
    v = _venue(0)
    assert prefilter.prefilter(v).accepted
    chain = _venue(0)
    chain.name = "Pret A Manger"
    assert "chain_or_franchise" in prefilter.prefilter(chain).reasons
    noaddr = _venue(0)
    noaddr.housenumber = None
    assert "no_street_address" in prefilter.prefilter(noaddr).reasons


def test_overpass_fails_over_to_mirror_after_gateway_error(monkeypatch, tmp_path):
    calls = []

    class Response:
        def __init__(self, status_code, valid_json=True):
            self.status_code = status_code
            self.valid_json = valid_json
            self.text = "<html><strong>Error</strong>: database unavailable</html>" if not valid_json else ""

        def raise_for_status(self):
            if self.status_code >= 400:
                raise osm.requests.HTTPError(f"{self.status_code} Server Error", response=self)

        def json(self):
            if not self.valid_json:
                raise osm.requests.exceptions.JSONDecodeError("invalid JSON", "<html>", 0)
            return {"elements": []}

    def post(url, **kwargs):
        calls.append(url)
        if url == "https://primary.example/api/interpreter":
            return Response(502)
        if url == "https://ovp.dresel.systems/api/interpreter":
            return Response(200, valid_json=False)
        return Response(200)

    monkeypatch.setattr(osm, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(osm, "OSM_OVERPASS_URL", "https://primary.example/api/interpreter")
    monkeypatch.setattr(osm, "OVERPASS_FALLBACK_URLS", (
        "https://ovp.dresel.systems/api/interpreter",
        "https://overpass.private.coffee/api/interpreter",
    ))
    monkeypatch.setattr(osm.requests, "post", post)

    assert osm._overpass("[out:json];node(1);out;") == {"elements": []}
    assert calls == [
        "https://primary.example/api/interpreter",
        "https://ovp.dresel.systems/api/interpreter",
        "https://overpass.private.coffee/api/interpreter",
    ]


def test_line_y_interpolates():
    assert placement.line_y((0, 0, 100, 100), 50) == pytest.approx(50)
    assert math.isfinite(placement.line_y((10, 5, 10, 7), 50))
