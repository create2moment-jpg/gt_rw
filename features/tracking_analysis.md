# Tracking analysis ✅ (tab 8)

## What it answers
- When are tracks born, and how do they end?
- Was a track killed by the miss rule or **evicted** because its query fell out of the top-K memory?
- Where do ID switches and fragmentation happen?

## How to use
Open **Tracking**.
- **Summary tiles:** tracks, explicit deaths, evictions, evicted with misses ≤ tolerance, sequence ends, ID switches, fragmented GT tracks.
- **Lanes:** one row per track across frames. Filter by end reason, minimum length and minimum matched frames; sort by birth, length or ID switches. Ctrl+wheel zooms frames.
- **Selected track:** score and misses over frames; the slot per frame (learned slot at birth, memory slots afterwards); its GT association.

## What it needs
`standard` capture of a model **with temporal memory**. Models without memory show an explanatory empty state (W6).

## Limits
- GT association is a majority vote over TP frames.
- The end reason is derived from memory selection. Score ties can make eviction and explicit death ambiguous; such cases are marked.

## Related
- `docs/ground_truth/07_inference_and_tracking.md`
- Finding F-32
- `backend/gtdebug_backend/tracks.py`
- `docs/sensors/fusion_and_tracking.md`
