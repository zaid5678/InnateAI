# Design Note — Venue Planter Prototype

## 1. Capabilities
- **Frontage capture**: derive a well-framed image of a real venue entrance from its location (OSM lat/lon → Mapillary candidates → heading/FOV ranking → fallback to venue website).
- **Compositing**: segment the client's real planter from reference photo, estimate scale via door-height heuristic, perspective-warp onto ground plane, add contact + directional shadows, alpha-blend preserving background.

## 2. Automated venue selection
Source: OpenStreetMap Overpass (amenity=cafe/restaurant/bar, shop=hairdresser/beauty) within London bounding box. Dedupe by name+coords. Score each candidate:
- category in supported set (+0.1)
- greenery score <0.4 (+0.15) — bare/under-dressed
- pavement score >=0.5 (+0.15)
- entrance visible (+0.15)
- no existing planters (+0.1)
Accept if score>=0.7 and entrance visible and pavement available.

**Selected venues (mock/demo):**
| Name | Address | Postcode |
|---|---|---|
| The Corner Cafe | 1 High St | SW1A 1AA |
| Bloom Salon | 2 High St | SW1A 1AB |
| Riverside Bistro | 3 High St | SW1A 1AC |

Rejections: venues with existing planters, hidden entrances, no pavement, or low image quality.

## 3. Frontage image capture
Mapillary candidates fetched by proximity; ranked by heading proximity to entrance, resolution, panorama penalty. If nearest imagery faces wrong way or is unusable (blurry/low contrast/too small), fall back to venue's own website/Google Business photos. Acceptance bar: image must be sharp, well-lit, entrance visible, min 400px.

## 4. Imagery rights
Mapillary imagery is CC BY-SA 4.0: attribution required; modified composites may be share-alike derivatives (unresolved legal question — flagged for legal review before commercial outreach). Website/Google Business photos are not reused without explicit rights. Store attribution metadata alongside outputs.

## 5. Compositing method
OpenCV colour/edge segmentation extracts planter mask from reference photo (preserves product appearance; no generative reinterpretation). Scale estimated from door height (~2.1m) heuristic when no reference object. Perspective warp simulates ground plane. Contact + directional shadows for grounding. Alpha blend leaves building and all unrelated pixels unaltered.

## 6. Rejection criteria
- Frontage: too_small, low_contrast, blurry.
- Composite: too_much_background_changed (>45% pixels), blank_output.

## 7. Scaling to 5,000+/week
Queue (Celery/RQ) + workers, caching of imagery, retries with backoff, object storage (S3), observability (structured logs/metrics), cost control (cache, batch, open-source models only).
