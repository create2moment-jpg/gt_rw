# Feature-map explorer ✅ (Feature maps tab, W28 viewer)

## What it answers
What did the encoder produce per sensor? Where are the camera and BEV feature-map norms high, do they light up on the ground-truth objects, how much do they change from one frame to the next, and how do the scales of one sensor relate?

## How to use
Open **Feature maps** (Model internals). Pick a map (camera maps by sensor and stride, BEV maps by id), then a mode:
- **Overlay:** the map drawn over the BEV (with GT boxes) or over the camera image (cell grid; the hovered cell is outlined). The opacity slider and the GT checkbox apply.
- **Map only:** the map alone, fully opaque (for a camera it covers the image; the opacity slider and GT boxes are off).
- **Δ previous frame:** absolute difference to the previous frame of the sequence. It is a raw grid difference, not ego-compensated, on per-frame scaled values. While the previous frame loads the current view stays with a "loading Δ" note; if there is no previous frame, or it lacks the map, has another shape or fails to load, the view says which.
- **Multiscale:** every map of the selected sensor side by side; finer BEV maps are also shown pooled (block mean) onto the coarsest grid.

Side card: shape, mean, median / p95, max, share of zero and saturated cells, a 16-bin histogram, and for BEV maps the contrast of cells inside non-ignored GT boxes against the background (from the backend). Hover the map for the cell, its value and the world x, y (BEV) or pixel range (camera). The strip lists every map of the frame (click to select; a map that the manifest lists but the frame did not store is shown as "no tensor"). The bottom chart gives mean and GT contrast per frame of the sequence; click a point to jump to that frame.

## Reading it
- **Contrast** (BEV): mean inside GT cells / mean elsewhere. Around 1 means the map does not separate objects from background; the synthetic lidar maps give about 5-6 on frames with objects.
- Camera maps: bright cells should sit on objects; a uniformly flat map means the encoder carries little spatial signal for that camera.
- Zero or saturated shares near 100 % mean the per-frame scaling collapsed (a constant or one-hot map).

## Limits
- Values are u8, min-max scaled per frame (relative within a frame): levels are not comparable across frames or maps, and the real scale is not stored. Real captures do not store it either.
- Channel L2 norm only; no channel subsets or per-channel views.
- Needs capture level `full` (`fm.*` tensors). Other runs get an explanatory empty state, never an error.
- A map whose grid does not match stride x image size is stretched to the image ("scaled to image" in the camera title).
- Sequence statistics read every sampled frame: the tab asks for at most 200, the route allows `max_frames` up to 1000. Results are cached per run, sequence, maps and `max_frames` in the run's derived cache, which is cleared when the run grows (live runs) or is evicted.
- A stored `fm.*` tensor that is not a u8 [H, W] map is reported per map (`error`, and a note in the tab) and does not fail the request. A tensor without a manifest entry is shown as a plain grid without geometry.
- Real-data capture of `fm.*` is not verified yet (open item B1); the explorer is tested on synthetic runs.

## API
`GET /api/x/featuremaps/` lists the routes. `runs/{run}/catalog` (maps, shapes, frames with the map), `runs/{run}/frames/{seq}/{i}/stats[?maps=a,b]` (statistics per map; an id that is neither in the manifest nor stored in the requested frames is 400; ids are deduplicated; only `/catalog` scans the run for presence), `runs/{run}/sequence/{seq}/stats?maps=a,b&max_frames=200` (per-frame mean, p95, zero_frac, contrast; `cached` marks a repeated request).

## Tests
`tests/backend/test_featuremaps.py` (catalog, statistics against direct computation, in-GT contrast on a crafted BEV map, sequence cache, absent maps, HTTP errors) and `tests/frontend/test_featuremaps.js` (statistics definitions, camera cell grid, BEV cell/world mapping, difference, pooling, catalog).

## Related
- `sensor_data_explorer.md` (encoder outputs stage, channel health)
- `feature_patches.md` (feature-norm patches around the sampling points)
- `detection_explorer.md` (the BEV map underlay of the Detections tab)
