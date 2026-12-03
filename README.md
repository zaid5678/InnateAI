# Storefront capture & planter visualisation: prototype

Finds independent London cafes, restaurants and salons with bare frontages, captures a usable photo of each
venue's actual entrance, and composites the client's real planters in at the correct scale. Every accept/reject
decision is automated and recorded.

- **Live app:** <!-- APP_URL -->
- **Design note:** [design.md](design.md), covering framing, fallbacks, scale, fidelity, rejection criteria and imagery rights
- **Showcase run:** [venue-planter-prototype/showcase/](venue-planter-prototype/showcase/), the committed output of the run documented in design.md (`run.json` + images)

## What happens for each venue
1. **Discover**: OpenStreetMap (Overpass) returns venues, street centrelines and building footprints for 8 London high streets.
   If the configured endpoint is unavailable or rate-limited, discovery tries independent public mirrors, including DResel's
   Europe instance. Public endpoints can still have outages.
2. **Prefilter**: rules reject chains, non-target categories, venues without a street address, and venues not at street level.
3. **Capture the frontage**: the building footprint gives the facade's position and facing direction. Mapillary images are scored on
   geometry (distance, obliquity, in front of the facade, in view). Panoramas are re-aimed with yaw/pitch/FOV. The configured
   vision model finds the venue by its signage, checks the entrance is usable, and localises the door. The frame is re-cropped on the door.
   Fallback order: Street View (only if keyed), up to 3 Mapillary framings, then up to 3 website photos.
4. **Venue fit**: reject frontages that are already well dressed, or that have no pavement space.
5. **Composite**: the real product cutout is scaled from the door height (2.05 m) with a perspective
   correction from the shopfront base and top lines. It's light-matched, given contact and cast shadows, and blended so that every
   other pixel is left bit-identical.
6. **QA**: deterministic checks (scene unaltered, door not blocked, scale ratio, product colour and structure fidelity), then a strict
   vision-model judge that sees the before, the after and the product cutout.

## Run it locally
```bash
cd venue-planter-prototype
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # set GEMINI_API_KEY and MAPILLARY_TOKEN for hosted live runs
# product photos live in assets/products/ (heights in products.json). The shipped ones are openly
# licensed stand-ins for the client's SKUs: replace them, update products.json, delete cutouts/

# Gemini is the hosted default; create a Google AI Studio key for GEMINI_API_KEY.
# The default Gemini model is gemini-3.6-flash.
# For local vision without a hosted API key, install/run Ollama, then:
# ollama pull qwen2.5vl:7b
# Set VISION_BACKEND=ollama in .env (MAPILLARY_TOKEN is still required).
streamlit run app/main.py                                  # browse the showcase run, or launch a live run
python scripts/run_pipeline.py --target 3 --max 40         # CLI; writes outputs/runs/<id>/run.json
python scripts/run_pipeline.py --target 3 --showcase       # same, and replaces showcase/
python scripts/venue_table.py showcase                     # regenerate the venue tables in design.md
pytest -q                                                  # offline tests: geometry, scale, compositing invariants, gates
```

## Deploying (Streamlit Community Cloud)
New app → this repo → main file `venue-planter-prototype/app/main.py`. To let visitors launch live runs without
their own keys, store the app owner's credentials under *Secrets*:

```toml
VISION_BACKEND = "gemini"
GEMINI_API_KEY = "..."
MAPILLARY_TOKEN = "..."
```

Create a Gemini key in [Google AI Studio](https://aistudio.google.com/apikey). The app sends vision requests with
that server-side key; visitors don't need a provider key. Gemini free-tier quotas and data-use terms apply. The
showcase works without secrets. Ollama can also be selected, but its `OLLAMA_BASE_URL` must be reachable from the
Streamlit host; an Ollama instance running on your own computer is not reachable from Streamlit Community Cloud.

## Layout
```
venue-planter-prototype/
  app/main.py              Streamlit UI (before/after slider, selection funnel, every framing attempt)
  src/discovery/           OSM discovery, facade geometry, prefilter rules
  src/imagery/             Mapillary scoring + framing, website/Street View fallbacks, capture gate
  src/compositing/         product cutouts, door-based scale/placement, render (light, shadow, blend)
  src/quality/             composite rejection criteria
  src/llm.py               vision prompts, provider adapters + Pydantic schemas
  src/pipeline.py          orchestration, run.json
  assets/products/         product reference photos (+ cached cutouts). Currently two CC BY-SA stand-ins, see CREDITS.md
  showcase/                committed run shown by default in the app
```

Image credits: Mapillary contributors (CC BY-SA 4.0, per-image attribution in `run.json` and the app); map data
© OpenStreetMap contributors (ODbL).
