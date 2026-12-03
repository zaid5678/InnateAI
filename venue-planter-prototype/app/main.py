"""Streamlit front end: browse the showcase run or launch a live one.

streamlit run app/main.py
"""
from __future__ import annotations

import base64
import json
import queue
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src import config  # noqa: E402
from src.discovery.osm import SEARCH_AREAS  # noqa: E402

st.set_page_config(page_title="Planter prospecting – frontage visualiser", page_icon="🪴", layout="wide")

STATUS_LABEL = {
    "delivered": "✅ delivered", "rejected_composite": "🟧 composite failed QA", "rejected_fit": "🟨 not a fit",
    "rejected_frame": "🟥 no usable frontage", "error": "⚠️ error", "rejected_prefilter": "⬜ prefilter",
}


# ----------------------------------------------------------------------------- helpers

def b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def before_after(before: Path, after: Path, height: int = 560) -> None:
    b, a = b64(before), b64(after)
    st.iframe(f"""
<div style="position:relative;width:100%;max-width:1100px;margin:auto;user-select:none" id="ba">
  <img src="data:image/jpeg;base64,{a}" style="width:100%;display:block;border-radius:6px">
  <div id="clip" style="position:absolute;top:0;left:0;height:100%;width:50%;overflow:hidden;border-radius:6px 0 0 6px">
    <img src="data:image/jpeg;base64,{b}" id="bimg" style="height:100%;display:block;max-width:none">
  </div>
  <div id="bar" style="position:absolute;top:0;left:50%;height:100%;width:3px;background:#fff;box-shadow:0 0 6px #0008"></div>
  <span style="position:absolute;top:8px;left:10px;color:#fff;font:600 13px sans-serif;text-shadow:0 0 4px #000">BEFORE</span>
  <span style="position:absolute;top:8px;right:10px;color:#fff;font:600 13px sans-serif;text-shadow:0 0 4px #000">AFTER</span>
  <input type="range" min="0" max="100" value="50" id="r"
         style="position:absolute;top:0;left:0;width:100%;height:100%;opacity:0;cursor:ew-resize;margin:0">
</div>
<script>
const r=document.getElementById('r'),c=document.getElementById('clip'),bar=document.getElementById('bar'),
      bi=document.getElementById('bimg'),box=document.getElementById('ba');
function sz(){{bi.style.width=box.clientWidth+'px';}}
window.addEventListener('resize',sz); bi.onload=sz; sz();
r.oninput=()=>{{c.style.width=r.value+'%';bar.style.left=r.value+'%';}};
</script>""", height=height)  # our own images only; no untrusted HTML


def list_runs() -> dict[str, Path]:
    runs = {}
    if (config.SHOWCASE_DIR / "run.json").exists():
        runs["Showcase run (committed)"] = config.SHOWCASE_DIR
    rd = config.OUTPUT_DIR / "runs"
    if rd.exists():
        for p in sorted(rd.iterdir(), reverse=True):
            if (p / "run.json").exists():
                runs[p.name] = p
    return runs


def reasons(v: dict, accepted: bool | None = False) -> str:
    out = []
    for d in v["decisions"]:
        if accepted is None or d["accepted"] == accepted:
            out.append(f"{d['stage']}: {', '.join(d['reasons'])}")
    return " | ".join(out)


# ----------------------------------------------------------------------------- live run

def live_run_panel() -> Path | None:
    st.sidebar.subheader("Live run")
    required = ["MAPILLARY_TOKEN"]
    if config.VISION_BACKEND == "anthropic":
        required.append("ANTHROPIC_API_KEY")
    elif config.VISION_BACKEND == "gemini":
        required.append("GEMINI_API_KEY")
    missing = [k for k in required if not getattr(config, k)]
    if missing:
        st.sidebar.warning(f"Live runs need {', '.join(missing)} (env or Streamlit secrets).")
        return None
    if config.VISION_BACKEND == "ollama":
        st.sidebar.caption(
            f"Vision: local Ollama at {config.OLLAMA_BASE_URL} · model {config.VISION_MODEL}. "
            "Keep Ollama running and pull the model before starting."
        )
    elif config.VISION_BACKEND == "gemini":
        st.sidebar.caption(f"Vision: hosted Gemini · model {config.VISION_MODEL}")
    areas = st.sidebar.multiselect("Search areas", list(SEARCH_AREAS), default=list(SEARCH_AREAS)[:3])
    target = st.sidebar.slider("Stop after N delivered visuals", 1, 3, 1)
    max_c = st.sidebar.slider("Max venues to try (cost cap)", 4, 40, 16)
    seed = st.sidebar.text_input("Shuffle seed", value=time.strftime("%Y%m%d"))
    if config.VISION_BACKEND == "anthropic":
        st.sidebar.caption("Typical: 3-6 min and ~$0.05-0.10 of vision calls per venue tried.")
    elif config.VISION_BACKEND == "gemini":
        st.sidebar.caption("Gemini usage follows your Google AI Studio quota and pricing.")
    if not st.sidebar.button("▶ Run pipeline", type="primary", disabled=not areas):
        return None

    from src import pipeline

    q: queue.Queue = queue.Queue()
    box: dict = {}

    def work():
        try:
            box["dir"] = pipeline.run(areas, target, max_c, workers=4, seed=seed, log=q.put)
        except Exception as e:  # surfaced in the UI below
            box["err"] = e
        finally:
            q.put(None)

    threading.Thread(target=work, daemon=True).start()
    lines: list[str] = []
    with st.status("Running pipeline…", expanded=True) as status:
        area = st.empty()
        while True:
            try:
                m = q.get(timeout=0.5)
            except queue.Empty:
                continue
            if m is None:
                break
            lines.append(m)
            area.code("\n".join(lines[-40:]), language=None)
        if "err" in box:
            status.update(label=f"Failed: {box['err']}", state="error")
            st.exception(box["err"])
            return None
        status.update(label="Done", state="complete", expanded=False)
    return box["dir"]


# ----------------------------------------------------------------------------- views

def show_run(run_dir: Path) -> None:
    data = json.loads((run_dir / "run.json").read_text())
    s, venues = data["summary"], data["venues"]
    sc = s["status_counts"]
    c = st.columns(6)
    c[0].metric("Discovered (OSM)", s["discovered"])
    c[1].metric("Passed prefilter", s["prefilter_passed"])
    c[2].metric("Imagery checked", s["processed"])
    c[3].metric("Frame attempts", s["frame_attempts"])
    c[4].metric("Delivered", sc.get("delivered", 0))
    c[5].metric("Run time", f"{s['seconds'] / 60:.1f} min")
    st.caption(f"Run `{s['run_id']}` · vision model `{s['model']}` · areas: {', '.join(s['areas'])}")

    t1, t2, t3, t4 = st.tabs(["🪴 Delivered visuals", "🔎 Venue selection", "📷 Framing attempts", "📦 Products & QA bar"])
    with t1:
        delivered = [v for v in venues if v["status"] == "delivered"]
        if not delivered:
            st.info("No venue passed every gate in this run. See the other tabs for why.")
        for v in delivered:
            ven = v["venue"]
            st.markdown(f"### {ven['name']}  \n{ven['category'].replace('_', ' ').title()} · {ven['address']}")
            before_after(run_dir / v["before_path"], run_dir / v["after_path"])
            used = next((a for a in v["attempts"] if a["decision"] and a["decision"]["accepted"]), None)
            j = v["qa"].get("judge", {})
            k = st.columns(4)
            k[0].metric("Judge realism", f"{j.get('realism_score', '–')}/10")
            k[1].metric("Product", v["product"])
            k[2].metric("px per metre at door", v["placement"].get("px_per_m_at_door"))
            k[3].metric("Frontage source", used["source"] if used else "–")
            with st.expander("Why this was accepted (all gates)"):
                for d in v["decisions"]:
                    st.markdown(f"- **{d['stage']}** → {'accepted' if d['accepted'] else 'rejected'}: `{', '.join(d['reasons'])}`")
                st.json({"placement": v["placement"], "qa_metrics": {k_: v_ for k_, v_ in v["qa"].items() if k_ != "judge"},
                         "judge": j}, expanded=False)
                if used:
                    st.caption(f"Image credit: {used.get('attribution')}")
            st.divider()

    with t2:
        rows = []
        for v in venues:
            ven = v["venue"]
            rows.append({"status": STATUS_LABEL.get(v["status"], v["status"]), "name": ven["name"],
                         "category": ven["category"], "address": ven["address"],
                         "facade": ven.get("facade_source"), "why": reasons(v, None if v["status"] == "delivered" else False)})
        df = pd.DataFrame(rows)
        st.dataframe(df, width="stretch", hide_index=True, height=480)
        st.markdown("**Most common rejection reasons**")
        if s["reject_reasons"]:
            rr = pd.Series(s["reject_reasons"]).sort_values()
            st.bar_chart(rr, horizontal=True, height=420)

    with t3:
        tried = [v for v in venues if v["attempts"]]
        names = [f"{STATUS_LABEL.get(v['status'], v['status'])} — {v['venue']['name']}" for v in tried]
        if not tried:
            st.info("No imagery attempts in this run.")
        else:
            pick = st.selectbox("Venue", range(len(tried)), format_func=lambda i: names[i])
            v = tried[pick]
            st.caption(v["venue"]["address"])
            for i, a in enumerate(v["attempts"]):
                dec = a.get("decision") or {}
                cols = st.columns([2, 3])
                if a.get("image_path"):
                    cols[0].image(str(run_dir / a["image_path"]), width="stretch")
                else:
                    cols[0].markdown("_(no image fetched)_")
                ok = dec.get("accepted")
                cols[1].markdown(f"**Attempt {i + 1} · {a['source']}** → {'✅ ACCEPT' if ok else '❌ reject'}  \n"
                                 f"`{', '.join(dec.get('reasons', []))}`")
                vis = a.get("vision") or {}
                if vis:
                    cols[1].markdown(f"Signage: **{vis.get('signage_match')}** “{vis.get('signage_text_read', '')}” · "
                                     f"entrance visible: **{vis.get('entrance_visible')}** · dressing: **{vis.get('frontage_dressing')}** · "
                                     f"obstruction: **{vis.get('obstruction')}**")
                with cols[1].expander("geometry / raw verdict"):
                    st.json({"geometry": a.get("geometry"), "cheap_checks": a.get("cheap_checks"), "vision": vis}, expanded=False)
                if a.get("attribution"):
                    cols[1].caption(a["attribution"])
            comp = [d for d in v["decisions"] if d["stage"] == "composite"]
            for d in comp:
                st.markdown(f"**Composite ({d['detail'].get('product')})** → {'✅' if d['accepted'] else '❌'} `{', '.join(d['reasons'])}`")
                if d["detail"].get("image"):
                    st.image(str(run_dir / d["detail"]["image"]), width=520)
                jr = d["detail"].get("judge", {}).get("reasons")
                if jr:
                    st.caption(" · ".join(jr))

    with t4:
        st.markdown("Product cutouts used for compositing. These are the client's own pixels, never regenerated.")
        cols = st.columns(max(1, len(s["products"])))
        for col, p in zip(cols, s["products"]):
            if p.get("cutout_file") and (run_dir / p["cutout_file"]).exists():
                col.image(str(run_dir / p["cutout_file"]), width="stretch")
            col.caption(f"**{p['name']}** · {p['height_m']} m tall · cutout: {p['cutout']}")
        st.markdown("""**Rejection bar: a visual never reaches an owner if any of these fail**
- Bit-exact: no pixel outside the planter and its shadow footprint changed
- Planter height / door height within 0.25–0.70 (scale from the door as reference object)
- No planter overlaps the doorway; every planter is fully in frame
- Product fidelity vs the raw cutout: mean ΔE ≤ 14 and luminance-structure correlation ≥ 0.90
- Vision judge: realism ≥ 7/10, and scale, grounding, perspective, lighting, product match and unaltered scene all true""")


# ----------------------------------------------------------------------------- page

st.title("🪴 Storefront capture & planter visualisation")
st.caption("Finds independent London venues with bare frontages, captures a usable photo of each entrance, and composites "
           "the client's real planters in at the correct scale. Every accept/reject decision is automated and shown here.")

new_dir = live_run_panel()
runs = list_runs()
if new_dir:
    st.session_state["run"] = Path(new_dir).name
st.sidebar.subheader("Browse runs")
if not runs:
    st.info("No runs yet. Start a live run from the sidebar.")
else:
    keys = list(runs)
    default = keys.index(st.session_state["run"]) if st.session_state.get("run") in keys else 0
    choice = st.sidebar.selectbox("Run", keys, index=default)
    show_run(runs[choice])

st.sidebar.divider()
st.sidebar.caption("Imagery: Mapillary (CC BY-SA 4.0) and venue websites; map data © OpenStreetMap contributors (ODbL). "
                   "Visuals are internal prospecting mock-ups; see design.md §5 on rights.")
