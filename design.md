# Design

See TASK 001 investigation. Architecture: discovery (OSM) -> qualification scoring -> imagery (Mapillary) -> segmentation (OpenCV) -> scale/perspective -> compositing (shadows) -> quality gates -> output.

## Automated venue selection
OSM Overpass queries by amenity/shop tags within London bounds; dedupe by name+location; score by business type, greenery, pavement, entrance visibility, existing planters; reject if score<0.7 or no entrance/pavement.

## Image sourcing
Mapillary candidates ranked by heading, FOV, resolution; reject blurry/low-contrast/small images.

## Compositing method
OpenCV segmentation of planter; door-height heuristic scale; perspective warp; contact + directional shadows; alpha blend preserving background.

## Fallback logic
Mock providers for offline dev; retries on provider calls; per-venue status tracking.

## Imagery rights
Mapillary CC BY-SA 4.0 requires attribution; share-alike on modified images unresolved (legal review needed). Website images not reused by default.

## Rejection criteria
Frontage: too_small, low_contrast, blurry. Composite: too_much_background_changed, blank_output.
