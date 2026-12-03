"""Print the design.md venue tables (selected + rejected) straight from a run.json, so the doc can't drift from the run.

python scripts/venue_table.py showcase
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main(run_dir: str) -> None:
    d = json.loads((Path(run_dir) / "run.json").read_text())
    s, vs = d["summary"], d["venues"]
    print(f"Run `{s['run_id']}`: {s['discovered']} discovered → {s['prefilter_passed']} passed prefilter → "
          f"{s['processed']} imagery-checked ({s['frame_attempts']} frame attempts) → "
          f"{s['status_counts'].get('delivered', 0)} delivered, in {s['seconds'] / 60:.1f} min.\n")
    print("**Selected (passed every gate)**\n")
    print("| Venue | Type | Address | Postcode | Frontage source | Why selected |")
    print("|---|---|---|---|---|---|")
    for v in vs:
        if v["status"] != "delivered":
            continue
        ven = v["venue"]
        used = next(a for a in v["attempts"] if a["decision"] and a["decision"]["accepted"])
        fit = next((x for x in v["decisions"] if x["stage"] == "venue_fit"), {"reasons": []})
        addr = f"{ven['housenumber']} {ven['street']}"
        pc = ven["postcode"] + ("" if ven["postcode_source"] == "osm" else " †")
        print(f"| {ven['name']} | {ven['category']} | {addr} | {pc} | {used['source']} | "
              f"{', '.join(fit['reasons'])}; signage “{used['vision'].get('signage_text_read', '')}”; "
              f"realism {v['qa']['judge'].get('realism_score')}/10 |")
    print("\n† postcode not in OSM; nearest postcode from postcodes.io\n")
    print("**Rejected after imagery checks**\n")
    print("| Venue | Address | Outcome | Reasons |")
    print("|---|---|---|---|")
    for v in vs:
        if v["status"] in ("delivered", "rejected_prefilter"):
            continue
        ven = v["venue"]
        rs = []
        for a in v["attempts"]:
            if a.get("decision") and not a["decision"]["accepted"]:
                rs.append(f"{a['source']}: {', '.join(a['decision']['reasons'][:3])}")
        for x in v["decisions"]:
            if x["stage"] in ("venue_fit", "composite", "error") and not x["accepted"]:
                rs.append(f"{x['stage']}: {', '.join(x['reasons'][:4])}")
        print(f"| {ven['name']} | {ven['housenumber']} {ven['street']}, {ven['postcode'] or ''} | {v['status']} | {'; '.join(rs)} |")
    pre = [v for v in vs if v["status"] == "rejected_prefilter"]
    from collections import Counter
    c = Counter(r.split(":")[0] for v in pre for x in v["decisions"] for r in x["reasons"])
    print(f"\n**Prefilter rejections ({len(pre)})**: " + ", ".join(f"{k} ×{n}" for k, n in c.most_common()))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "showcase")
