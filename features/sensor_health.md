# Sensor health + display health (Sensor Player) ✅

## What it answers
- **Sensor health (data):** is every sensor of the run spec present and plausible in this frame, and where across
  the sequence does it drop out? Every lidar, radar, radar device (`device_role`), camera view, ego motion and GT.
- **Display health (drawing):** of what the bundle holds for this frame, what is actually drawn, and if something is
  missing, is it missing in the **DATA** or only **not SHOWN** ("camera: no image in the bundle" vs "camera image
  failed to load" vs "camera hidden by setting")?

Owner request (2026-11-30): debug real reference data quickly (1v5r trifocal: FC1 + 5 radars, no lidar; GT config:
5 cameras + reference lidar + radars).

## How to use
Sensor Player toolbar: the **health chip** (green / amber / red dot, "2 fail · 1 warn"; hover lists the worst items,
the sequence counts and the display gaps). Click it to open the **Sensor health + Display health** card (collapsible,
below the legends):
- **Sensor health (data)** tab: one row per sensor / radar device (↳) / camera / ego / GT for the current frame, the
  failing items first with value, expected value and a short hint (hover for all). Below: the **sequence strip**, one
  cell per frame per row (green ok, amber warn, red fail, grey = not captured by design, e.g. flight-recorder
  background frames); the current frame is outlined, hover shows the reason, **click a cell to jump to that frame**.
  "fold radar devices" merges the device rows into the radar row. "Worst over the sequence" lists the most frequent
  problems with a button to the first frame.
- **Display health (drawn vs available)** tab: points per sensor (in bundle → received → removed by the tab filters →
  by the settings filters → by the decimation strategy / cap → drawn, with a verdict DATA / DISPLAY / shown); cameras
  (image in bundle, loaded / failed / loading / not shown, native / rectified, drawn, boxes drawn); renderer (WebGL2 or
  Canvas fallback), last frame time (data / draw / images), stale-frame guard (stale loads dropped, view state), frame
  buffer (`frameBuffer.stats()`), last load stages (Server-Timing bottleneck), GT / detections drawn of available,
  backend decimation, camera overlay settings.
- Emoji labels follow `appearance.emoji`.
- Diagnostics tab, **Real data** group: `real.<run>.health` per run with point sensors (worst items over up to 12
  frames of 2 sequences).

## Health items and thresholds
Statuses are `ok / warn / fail`; a row's status is its worst item. Medians are per sequence: point totals from the
tensor index of every frame (no decode), radar device counts over ≤ 15 sampled frames (frames without the tensor are
not counted).

| Row | Item | ok | warn | fail |
|---|---|---|---|---|
| lidar / radar | present | tensor in the frame | sensor absent in every frame | absent while other frames have it |
| | point count vs sequence median | 0.5–2× | < `player.health.dropout_ratio` (0.5) or > `spike_ratio` (2.0) | 0 points or < 0.1× |
| | time offset (frame.<sensor-timing key>.stream_dt_ms of the sensor's stream, else lidar `point_time_offset`) | ≤ 30 ms (`time_offset_warn_ms`) | ≤ 50 ms (`time_offset_fail_ms`, reference sync window ±50 ms) | > 50 ms |
| | NaN / inf / constant fields | finite; non-model fields all-NaN or constant are a note | model field all-NaN (lidar `delta_t` = **F-58**), inf values, constant intensity / rcs / Doppler | x / y / z all-NaN, > 1 % NaN or constant |
| | out-of-range share | ≤ 0.5 % | ≤ 5 % | > 5 % |
| | windows: lidar range ≤ 320 m, z ∈ [−8, 40] m; radar range ≤ max(1.6 × declared device max range, 320 m), rcs ∈ [−60, 60] dBsm, \|v\| ≤ 70 m/s | | | |
| radar | devices present | all expected roles | — | a role missing (hint names the loader cap when the cloud holds exactly 100 000 points) |
| radar device | points vs device median | as point count | as point count | 0 points |
| camera | in frame | calibration entry | — | listed in `model.cameras`, no frame entry |
| | image | file decodes (PNG IHDR/IEND, JPEG SOF/EOI), size = calibration `image_size` | no image in the bundle; other size (same aspect: note) | file missing / truncated / not an image |
| | calibration | R orthonormal, det > 0, intrinsics, optical axis → (u0, v0), camera y axis down (≤ 45°), optical axis pitch ≤ 35°, mount on the vehicle; reference points (lidar ≤ 80 m, else radar, else GT centres) in the image ≥ 0.2 × hfov/360 | < 0.2 × expected share | hard problem or no reference point lands in the image |
| | time offset | `image_timestamp_ns` − frame time, else the camera stream offset; thresholds as above | | |
| ego | present | frame.ego_motion | derived (poses / radar fit) | none while radar is present |
| | speed / yaw rate | ≤ 70 m/s / ≤ 1 rad/s | yaw rate > 1 rad/s | speed > 70 m/s |
| | frame interval vs median | 0.5–1.5× | outside | ≤ 0 or > 3× |
| | speed change | ≤ 12 m/s² | > 12 | > 24 |
| | pose advance vs speed × dt | \|err\| ≤ max(1 m, 0.5 × expected) | above | > 3 m + expected |
| gt | GT boxes | boxes, or a no-GT run | none in this frame of a GT run | — |

Flight-recorder background frames (`frame.recorder.level == "background"`) carry no sensor data by design: their
sensor / device / image items are ok "not captured" and the strip shows them grey.

Thresholds `player.health.*` are settings (Settings tab, group Plot): `seq_max_frames` (400, the strip samples evenly
above), `dropout_ratio`, `spike_ratio`, `time_offset_warn_ms`, `time_offset_fail_ms`. The fixed windows above are
constants in `sensors/health.py` with their source.

## API
| Route | Returns |
|---|---|
| `GET /api/x/player/runs/{run}/health?seq=&frame=` | `{rows: [{id, kind lidar/radar/radar_device/camera/ego/gt, label, parent?, status, present, captured, items: [{id, title, status, value, expected, hint}]}], summary {status, counts, worst[]}, detail {sensor: {fields: {name: {nan, inf, min, max, const}}, roles, k}}, baseline, config}` (defaults: first sequence, first frame) |
| `GET /api/x/player/runs/{run}/health/sequence?seq=&max_frames=` | `{frames, total_frames, stride, rows, cells [row][frame] (0 ok, 1 warn, 2 fail, 3 not captured, -1 n/a), reasons {row: {frame: text}}, summary {status, counts, per_row, worst [{row, item, status, frames, example, first}]}}` |
| `GET /api/diagnostics` | check `real.<run>.health` (group real_data) |

Caching: raw per-frame measurements in the RAM LRU `player.health` and the derived disk tier (producer
`player.health`, keyed by the frame JSON + neighbours, tensors, manifest and image files); baselines and sequence
results in `player.health_seq`. The sequence is computed frame by frame with `guard.pace` between frames, bounded by
`seq_max_frames`. Real data: ~0.5 s for the first frame of a sequence (baseline), ~0.3 s for a 10-frame strip once the
frames are measured; synthetic_recorder (400 frames, radar only) ~2 s cold.

## What it showed on the real bundle (`real_dyo_gt_tiny_test`)
- **F-58** in every frame: lidar `delta_t` all-NaN (warn, hint to `docs/ground_truth/11_findings.md`).
- Lidar +12.5 ms, TV cameras −0.7 ms, FC1 / radar / odometry 0 ms vs the FC1 frame time: all ok.
- r0 (gen5): 6 of 6 radar devices in every frame; `radial_velocity_range_min / max` all-NaN (gen7-only fields in the
  union; a note, not a warning).
- r1 (gen7, 9 devices): **side_left_188 is missing in frames 0-2 and at 11 % in frame 3** — the cloud holds exactly
  100 000 points in those frames and 188 is stored last: the radar loader's 100 000-point cap (alliance/loader/radar.py
  first 100 000) truncates it. Visible as red cells in the strip.
- Cameras: images decode at the calibration size, 21-32 % of lidar points land in each image, GT centres project.
- Ego: odometry present, pose advance matches speed × 0.467 s.

## Limits
- The calibration check catches gross errors (convention, roll / flip, pitch, mount, nothing in view), not small
  extrinsic offsets; for those look at the projected points on the image.
- "Decodable" is a header + end-marker parse (no image decoder in the backend); the browser reports real decode
  failures as "failed to load" in Display health.
- Medians need a few frames: in a 1-3 frame sequence a dropout is relative to itself.
- Display health describes this browser tab; it is not sent to the backend.

## Related
`backend/gtdebug_backend/sensors/health.py`, `backend/gtdebug_backend/ext/player.py` (routes),
`backend/gtdebug_backend/diagnostics/checks.py` (`sensor_health_check`), `frontend/js/tabs/ext/player_health.js`,
`frontend/js/tabs/ext/player_health_logic.js`, tests `tests/backend/test_sensor_health.py`,
`tests/frontend/test_player_health.js`; `features/sensor_player.md`, `features/diagnostics.md`,
`features/real_test_data.md`.
