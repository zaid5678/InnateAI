"""End-to-end: discover -> prefilter -> capture frontage -> composite -> QA -> deliver.

Every stage's accept/reject decision is written to run.json; nothing relies on a human looking
at images. Venues are processed concurrently and the run stops once `target` visuals pass QA.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

import cv2

from src import llm
from src.compositing import placement, render
from src.compositing.products import Product, load_products
from src.config import OUTPUT_DIR, VISION_MODEL
from src.discovery import osm, prefilter
from src.imagery import capture
from src.models import Decision, Venue, VenueResult
from src.quality import composite_qa

Log = Callable[[str], None]


def _rel(p: str | Path | None, root: Path) -> str | None:
    return None if p is None else str(Path(p).resolve().relative_to(root.resolve()))


def composite_venue(res: VenueResult, cap: capture.Captured, products: list[Product], vdir: Path, log: Log) -> None:
    v = cap.verdict
    before = cap.image
    h, w = before.shape[:2]
    cv2.imwrite(str(vdir / "before.jpg"), before, [cv2.IMWRITE_JPEG_QUALITY, 92])
    res.before_path = str(vdir / "before.jpg")
    start = int(hashlib.md5(res.venue.id.encode()).hexdigest(), 16) % len(products)
    order = products[start:] + products[:start]  # spread SKUs across venues
    for attempt, prod in enumerate(order[:2]):
        slots, pinfo, err = placement.plan(w, h, cap.door, v.door_type, prod.height_m, prod.aspect,
                                           v.left_of_door_clear, v.right_of_door_clear, cap.base_line, cap.top_line)
        if err:
            res.decisions.append(Decision("composite", False, [err], {"product": prod.name, **pinfo}))
            log(f"    composite: placement failed ({err})")
            return  # geometry problem, a different SKU won't fix it
        after, allowed, rinfo = render.composite(before, prod.rgba, slots, v.hard_shadows, v.shadow_direction,
                                                 seed=attempt)
        rinfo.pop("alpha", None)
        fails, metrics = composite_qa.deterministic(before, after, allowed, slots, cap.door, prod.rgba, prod.height_m)
        judge = {}
        if not fails:
            vf, judge = composite_qa.vision(before, after, prod.reference_bgr(), res.venue.name)
            fails += vf
        out = vdir / f"after_{attempt}.jpg"
        cv2.imwrite(str(out), after, [cv2.IMWRITE_JPEG_QUALITY, 92])
        detail = {"product": prod.name, "placement": pinfo, "render": rinfo, "metrics": metrics, "judge": judge,
                  "image": str(out)}
        res.decisions.append(Decision("composite", not fails, fails or ["passed_all_gates"], detail))
        log(f"    composite[{prod.name}]: {'PASS' if not fails else 'reject'} {fails or ''} "
            f"realism={judge.get('realism_score', '-')}")
        if not fails:
            res.after_path, res.product, res.placement, res.qa = str(out), prod.name, pinfo, {**metrics, "judge": judge}
            res.status = "delivered"
            return
    res.status = "rejected_composite"


def process_venue(venue: Venue, products: list[Product], run_dir: Path, log: Log) -> VenueResult:
    res = VenueResult(venue)
    vdir = run_dir / venue.id
    vdir.mkdir(parents=True, exist_ok=True)
    try:
        osm.fill_postcode(venue)
        cap, attempts, dec = capture.capture(venue, vdir, log=lambda m: log(f"[{venue.name}] {m.strip()}"))
        res.attempts = attempts
        res.decisions.append(dec)
        if cap is None:
            res.status = "rejected_fit" if dec.stage == "venue_fit" else "rejected_frame"
            return res
        composite_venue(res, cap, products, vdir, lambda m: log(f"[{venue.name}] {m.strip()}"))
        if res.status == "pending":
            res.status = "rejected_composite"
    except Exception as e:  # one bad venue must never kill a batch
        res.status = "error"
        res.decisions.append(Decision("error", False, [type(e).__name__], {"msg": str(e)[:500],
                                                                             "trace": traceback.format_exc()[-1500:]}))
        log(f"[{venue.name}] ERROR {e}")
    return res


def run(areas: list[str] | None = None, target: int = 3, max_candidates: int = 30, workers: int = 4,
        seed: str = "", log: Log = print, out_root: Path | None = None) -> Path:
    t0 = time.time()
    run_id = time.strftime("run_%Y%m%d_%H%M%S")
    run_dir = (out_root or OUTPUT_DIR / "runs") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    llm.reset_usage()
    products = load_products()
    if not products:
        raise RuntimeError("No product photos in assets/products/")
    log(f"Loaded {len(products)} products: {[p.name for p in products]}")

    venues = osm.discover(areas)
    log(f"Discovered {len(venues)} venues from OSM in {len(areas or osm.SEARCH_AREAS)} areas")
    pre = [(v, prefilter.prefilter(v)) for v in venues]
    passed = osm.stable_order([v for v, d in pre if d.accepted], seed)
    log(f"Prefilter: {len(passed)} pass, {len(venues) - len(passed)} rejected")

    results: list[VenueResult] = []
    for v, d in pre:
        if not d.accepted:
            results.append(VenueResult(v, "rejected_prefilter", [d]))
    prefilter_ok = {v.id: d for v, d in pre if d.accepted}

    lock = threading.Lock()
    delivered = 0
    queue = passed[:max_candidates]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        i = 0
        running = {}
        while (running or i < len(queue)) and delivered < target:
            while i < len(queue) and len(running) < workers and delivered + len(running) < target + workers:
                v = queue[i]
                log(f"-> {v.name} ({v.category}, {v.address})")
                running[ex.submit(process_venue, v, products, run_dir, log)] = v
                i += 1
            done = next(as_completed(running))
            v = running.pop(done)
            r = done.result()
            r.decisions.insert(0, prefilter_ok[v.id])
            with lock:
                results.append(r)
                if r.status == "delivered":
                    delivered += 1
            log(f"<- {v.name}: {r.status.upper()}  ({delivered}/{target} delivered)")
        for f in running:  # let in-flight venues finish so their spend is recorded
            r = f.result()
            r.decisions.insert(0, prefilter_ok[running[f].id])
            results.append(r)
    not_reached = [v for v in queue[i:]] + passed[max_candidates:]

    summary = {
        "run_id": run_id, "seconds": round(time.time() - t0, 1), "model": VISION_MODEL,
        "areas": areas or list(osm.SEARCH_AREAS), "target": target,
        "discovered": len(venues), "prefilter_passed": len(passed),
        "processed": sum(1 for r in results if r.status != "rejected_prefilter"),
        "not_reached": len(not_reached),
        "status_counts": dict(Counter(r.status for r in results)),
        "frame_attempts": sum(len(r.attempts) for r in results),
        "reject_reasons": dict(Counter(reason for r in results if r.status != "delivered"
                                       for d in r.decisions if not d.accepted for reason in d.reasons).most_common(25)),
        "products": [],
        "vision_usage": llm.usage_summary(),
    }
    (run_dir / "products").mkdir(exist_ok=True)
    for p in products:  # copy cutouts so a run folder is self-contained (showcase, sharing)
        fn = f"products/{Path(p.source_path).stem}.png"
        cv2.imwrite(str(run_dir / fn), p.rgba)
        summary["products"].append({"name": p.name, "height_m": p.height_m, "cutout": p.cutout_method,
                                    "cutout_file": fn, **p.mask_info})
    data = {"summary": summary, "venues": []}
    for r in sorted(results, key=lambda r: ["delivered", "rejected_composite", "rejected_fit", "rejected_frame", "error",
                                            "rejected_prefilter"].index(r.status)):
        d = r.to_dict()
        for k in ("before_path", "after_path"):
            d[k] = _rel(d[k], run_dir)
        for a in d["attempts"]:
            a["image_path"] = _rel(a["image_path"], run_dir)
        for dec in d["decisions"]:
            if "image" in dec["detail"]:
                dec["detail"]["image"] = _rel(dec["detail"]["image"], run_dir)
        d["venue"].pop("tags", None)
        data["venues"].append(d)
    (run_dir / "run.json").write_text(json.dumps(data, indent=2, default=str))
    log(f"Done in {summary['seconds']}s: {summary['status_counts']} -> {run_dir}")
    return run_dir
