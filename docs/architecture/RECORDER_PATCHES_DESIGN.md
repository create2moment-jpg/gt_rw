# Flight recorder (W22) and feature patches (W23): contract (schema 1.4)

Both are optional additions to the schema-1.x bundle. Capture side: `adapters/capture/`. Workbench side: synthetic
generator, backend, frontend. This document fixes names so the two sides can be built in parallel.

## 1. Flight recorder (W22)

**Goal:** debug long runs and GT-less online runs (1v5r at 15 Hz) without capturing every frame at full detail.
The adapter keeps a ring buffer of the last `pre` frames (full chosen capture level, in memory, bounded by
`--recorder-max-mb`), evaluates triggers on every frame from cheap standard-level tensors, and when a trigger fires
persists `pre` frames before and `post` frames after. Overlapping windows merge. Frames outside windows are either
dropped or written at `standard` level (`--recorder-background standard|none`).

### Triggers (each with a threshold, all config-agnostic; GT optional)
| id | fires when | needs |
|---|---|---|
| `unsupported_birth` | a track is born whose box has < N sensor points (any sensor) and score ≥ thr | sensor export or per-slot support counts |
| `score_spike` | a slot's score rises by ≥ Δ within one frame without a matching GT (or without GT at all) | standard |
| `sensor_disagreement` | contribution / sensor-norm share of the dominant sensor ≥ thr while the other modalities see < N points in the box | detailed or explain_contrib |
| `kept_by_boost_fp` | a slot kept in memory only by the active-track boost, unmatched (or below score thr for ≥ k frames) | explain_topk |
| `ego_yaw_spike` | |ego yaw rate| ≥ thr deg/s | ego pose |
| `track_flicker` | the same track id is born/killed ≥ n times within w frames | standard |
| `fp_burst` | FP count (GT) or new-track count (no GT) in a frame ≥ thr | standard |
| `custom` | a Python predicate given by import path | — |

### Bundle additions
- `manifest.source.recorder`: `{enabled, pre, post, background, max_mb, triggers: [{id, params}], dropped_frames, windows: [{seq_id, start, end, events: [event_id]}]}`.
- `events.jsonl` in the run root: one JSON per event `{event_id, trigger, seq_id, index, slot?, track_id?, value, threshold, summary}`.
- Frame JSON optional `recorder: {level: "full"|"background", events: [event_id]}`.
- Backend route group `/api/x/recorder/runs/{run}/events|windows|stats`, plus `GET /api/runs` change-detection support so a run that is still being written can be followed (`tail`: `runs/{run}/tail?since=<frame counter>`).

## 2. Feature patches at sampled locations (W23)

**Goal:** show what a query actually saw at each sampling point, not only the norm of the sampled vector.

For selected slots S (default: all output detections above score threshold, capped by `--patch-max-slots`, plus all
explain-selected slots) and every layer l and feature map m where the sample is valid:

| Key | dtype/shape | Meaning |
|---|---|---|
| `p.slots` | i32 [S] | slots with patches |
| `p.cam.rgb` | u8 [S,L,C,R,R,3] | camera image crop of R×R pixels (default R=48, downsampled from a crop of `--patch-cam-px` px) centred on the projected sample point; zeros when invalid |
| `p.cam.valid` | u8 [S,L,C] | crop valid |
| `p.cam.box` | f32 [S,L,C,4] | crop rectangle in original image pixels |
| `p.fm.norm` | u8 [S,L,M,r,r] | channel-L2-norm of feature map m in an r×r neighbourhood (default r=9) of the sample cell, min-max scaled per patch; `p.fm.scale` f32 [S,L,M,2] holds min/max |
| `p.fm.center_val` | f16 [S,L,M] | norm at the exact sample location (bilinear) |
| `p.bev.lidar` | u8 [S,L,r,r] | lidar BEV occupancy/point-count around the sample point (metric window `--patch-bev-m`, default 8 m) |
| `p.bev.radar` | f32 [S,L,K,F] + `p.bev.radar_n` i32 [S,L] | up to K radar points within the window with their fields (field names in manifest) |

`manifest.model.capabilities.feature_patches = true` when present; `manifest.model.patches = {R, r, cam_px, bev_m, fields}`.
Backend route `/api/x/patches/runs/{run}/frames/{seq}/{i}/slot/{n}` → per layer, per map: crop (PNG data URL or raw),
norm patch, centre value, lidar/radar window. UI: a "What it saw" strip in FP Backtrace (layer × sensor grid) and a
patch panel in the Sampling Microscope.

## 3. Work split
- Capture agent: `adapters/capture/**` (recorder, triggers, patch extraction, CLI flags, bundle checker update),
  `tests/capture/**`, `schemas/README.md` (Schema 1.4 section).
- Workbench agent: `tools/synth/**` (synthetic run with recorder windows/events and patches), backend
  `recorder/`, `patches/`, `ext/recorder.py`, `ext/patches.py`, frontend tabs/panels, tests, feature pages.

## 4. Capture implementation: refinements of this contract (2026-11-29)
All additive; the full field list is `schemas/README.md`, "Schema 1.4". Readers built against §1–§2 keep working.
- **Live following files** (run root): `progress.json` (`{state: running|finished|failed, frames_written, events,
  last: {seq_id, index}, updated, ...}`, replaced atomically per frame) and `frames.jsonl` (`{n, seq_id, index, level,
  t}` per written frame, append-only, `n` = 0-based write counter = the `since` of the `tail` route). Every file is
  written as `<name>.part` + rename; per frame the tensors come before the frame JSON. Trailing partial JSONL lines
  are still being written and must be ignored.
- **Frame indices** keep the per-sequence capture counter; with `background = "none"` the manifest frame list has gaps.
- `frame.recorder.events` = the events fired **at** that frame; every event's frame is written at full level.
- `manifest.source.recorder` also has `num_events`, `stats` (incl. `pre_truncated`: frames forced out of the ring
  buffer by `max_mb`, which shortens that pre-window), `unavailable_triggers` (trigger → reason when the run lacks its
  inputs) and `events_file`. Window starts are clipped to the oldest frame still buffered.
- **Patches:** extra tensor `p.fm.valid` u8 [S,L,M]; `p.cam.box` is NaN when the crop is invalid and is in
  `image_size` pixels (as `q.layer.cam_uv`); `p.fm.norm` uses native map rows/cols (BEV maps: row = +x, col = +y, as
  `grid_sample` reads them), `p.bev.lidar` uses the same orientation; `p.bev.radar_n` = stored rows (≤ K).
  `--patch-max-slots` caps the **total** S (explain-selected slots first, then by score) so the size stays bounded.
  For P > 1 sampling points the patches use point 0 (`patches.sampling_point_index`). `manifest.model.patches` also
  has `max_slots, radar_k, score_thr, lidar_sensors, radar_sensors, rgb_conversion, image_source, image_type,
  orientation, max_bytes_per_frame`. Extra CLI flag `--patch-radar-k` (default 32).
- **Ego motion from the data interface** (owner request): frames get `ego_pose` from the batch `EgoMotionData`,
  `ego_motion {velocity [3], yaw_rate, angular_rates, speed, source: "loomy_odometry", timestamp_ns}`, `rel_ego
  {curr_T_prev, dt_s, source}` and `capture_checks.ego` (consistency with the model's `rel_odometry`); the
  `ego_yaw_spike` trigger reads `ego_motion.yaw_rate`.
