"""Where and how big: real-world scale from the door, then a symmetric pair flanking it.

Scale model: the planters stand on the pavement at (approximately) the facade plane, i.e. the
same depth as the door. Objects at the same depth share one pixels-per-metre, so

    px_per_m = door_leaf_height_px / DOOR_HEIGHT_M        (UK commercial leaf ~2.05 m)
    planter_height_px = product.height_m * px_per_m

The door is the most reliable reference object on every shopfront: standardised height,
always present, always at ground level next to where planters go. Cross-check: the door's
width/height ratio must look like a door (single 0.35-0.65, double 0.7-1.3); if not, the box
probably included a fanlight or display glazing and the frame is rejected rather than mis-scaled.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from src.config import DOOR_HEIGHT_M

GAP_M = 0.15  # clearance between door frame and planter


@dataclass
class Slot:
    side: str
    x: int
    y: int  # top
    w: int
    h: int

    @property
    def base_y(self) -> int:
        return self.y + self.h


Line = tuple[float, float, float, float]  # x0, y0, x1, y1 in pixels


def line_y(line: Line, x: float) -> float:
    x0, y0, x1, y1 = line
    if abs(x1 - x0) < 1e-6:
        return (y0 + y1) / 2
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def plan(img_w: int, img_h: int, door: tuple[int, int, int, int], door_type: str, product_h_m: float,
         product_aspect: float, left_clear: bool, right_clear: bool,
         base_line: Line | None = None, top_line: Line | None = None) -> tuple[list[Slot], dict, str | None]:
    """Place a pair of planters flanking the door.

    Perspective: with the shopfront base line (facade meets pavement) and top line (bottom of the
    fascia) - two parallel horizontal lines on the facade plane - the image height between them at
    column x is proportional to the local scale. So each planter gets
        scale(x) = door scale * H(x) / H(door centre)
    and its base sits ON the base line at x. Without usable lines, fall back to door scale and the
    door threshold as a horizontal ground line (fine for head-on views, wrong for oblique ones).
    """
    x0, y0, x1, y1 = door
    dh, dw = y1 - y0, x1 - x0
    ratio = dw / dh if dh else 0
    lo, hi = (0.7, 1.35) if door_type == "double" else (0.32, 0.75) if door_type == "single" else (0.32, 1.35)
    info = {"door_px": [dw, dh], "door_w_h_ratio": round(ratio, 2), "door_height_m": DOOR_HEIGHT_M}
    if not (lo <= ratio <= hi):
        return [], info, f"door_box_not_door_shaped:{ratio:.2f}"
    ppm = dh / DOOR_HEIGHT_M
    dcx = (x0 + x1) / 2

    use_lines = False
    if base_line and top_line:
        # Trust the model for the line's SLOPE (perspective), but anchor it at the measured threshold:
        # the refined door box is more precise than a line drawn across the whole frontage.
        off = y1 - line_y(base_line, dcx)
        base_line = (base_line[0], base_line[1] + off, base_line[2], base_line[3] + off)
        hb = line_y(base_line, dcx) - line_y(top_line, dcx)
        slope = abs((base_line[3] - base_line[1]) / (base_line[2] - base_line[0] + 1e-6))
        use_lines = 0.8 * dh <= hb <= 2.5 * dh and slope < 0.6
        info["facade_lines"] = {"anchor_shift_px": round(off), "facade_h_at_door_px": round(hb),
                                "base_slope": round(slope, 3), "used": use_lines}

    def local(xc: float) -> tuple[float, float]:
        """(scale factor vs door, ground y) at image column xc."""
        if not use_lines:
            return 1.0, y1 + 0.04 * dh
        k = (line_y(base_line, xc) - line_y(top_line, xc)) / (line_y(base_line, dcx) - line_y(top_line, dcx))
        k = max(0.6, min(1.6, k))
        return k, line_y(base_line, xc) + 0.03 * dh * k  # a touch in front of the facade line

    slots = []
    for side, clear in (("left", left_clear), ("right", right_clear)):
        if not clear:
            continue
        k = 1.0
        for _ in range(2):  # iterate: scale depends on position, position depends on width
            ph = product_h_m * ppm * k
            pw = ph * product_aspect
            gap = GAP_M * ppm * k
            xc = (x0 - gap - pw / 2) if side == "left" else (x1 + gap + pw / 2)
            k, base = local(xc)
        ph, pw = int(round(product_h_m * ppm * k)), int(round(product_h_m * ppm * k * product_aspect))
        slots.append(Slot(side, int(round(xc - pw / 2)), int(round(base)) - ph, pw, ph))
        info[f"{side}_scale_vs_door"] = round(k, 2)
    info.update({"px_per_m_at_door": round(ppm, 1), "planter_m": round(product_h_m, 2)})
    inside = [s for s in slots if s.x >= 0 and s.x + s.w <= img_w and s.y >= 0 and s.base_y <= img_h]
    dropped = [s.side for s in slots if s not in inside]
    info["slots"] = [asdict(s) for s in inside]
    if dropped:
        info["dropped_out_of_frame"] = dropped
    if not inside:
        return [], info, "no_slot_fits_in_frame"
    return inside, info, None
