# gtdebug artifact schema v1 and workbench API

This is the contract between capture (`adapters/capture`), analysis (`backend/`) and UI (`frontend/`). A change that breaks it bumps `schema_version` (semver: a major bump means old readers must refuse; a minor bump only adds optional fields).

## Core and namespaces (v1, frozen)

Schema v1 is **core + `det3d` + `sq` + `s` + `integ.ref`, each at 1.0**. No field is renamed or moved: a namespace is a list of today's
paths (`owns`), the checks of those fields and, for `sq`, the view an open run gives (`run.view("sq")`: slots, capabilities).

| Namespace | Plugin | Owns |
|---|---|---|
| core | the store (`backend/gtdebug_backend/bundle.py`) | layout, ids, `source`, `sequences`, frame index and time, tensor blob, `recorder`, `capture_checks`, `synthetic*`, `training`; `model.config_name`, `task_id`, `notes` |
| `det3d` | `task.det3d` | `gt[]`, `detections[]`, `model.classes`, `bev_range`, score thresholds, `reference_metrics` |
| `sq` | `family.sparse_query` | `num_learned_queries`, `num_memory_tokens`, layers, `slot_groups`, `capabilities`, `feature_maps`, `explain`, `patches`; `detections[].query`, `memory_selected_slots`, `dn`, `aux_detections`; tensors `q. post. mem. trk. m. dn. x. p. fm.` |
| `s` | `sensor.player` | `model.cameras`, `sensors`; frame `cameras`, `ego_pose`, `ego_motion`, `rel_ego`, `sensor_stats`; tensors `s0.` |
| `integ.ref` | `integ.ref` | what only the reference integration writes: `fov_metric_ranges_deg`, `fov_sector_cameras`, `label_stream`, `radar_detection_range`, `radar_proposals`, tensors `r.prop.` (with the parking rule), the sensor-timing frame key (declared in `integrations/gtwb_integ_ref/namespace.py`) |

- The exact lists are in `backend/gtdebug_backend/namespaces/`; `tests/backend/test_schema_compat.py` fails when a field the synthetic
  generator writes, or a tensor named in this file, has no owner or two.
- A v1 bundle must satisfy core, `det3d`, `sq` and `s`. A second task or model family needs v2, where these become optional.
- The built-in namespaces check a run whether or not their plugin is switched on. Another plugin adds one with `[provides] schemas`
  (`docs/runbooks/WRITE_A_PLUGIN.md`).
- A new optional field: add its path to one namespace, document it here, and raise the minor.

## Conventions

- **Ego frame** of the current frame: x forward, y left, z up, metres. Yaw: rotation about +z from +x, radians in (−π, π].
- **Box:** `center [x,y,z]`, `size [l,w,h]` (full extents, metres), `yaw`.
- **Camera model** (as in the model, `SD/deformable_cross_attention.py:203-292`):
  - Extrinsics: `R` is a 3×3 row-major camera-to-vehicle rotation (columns = camera axes in the vehicle frame); `t` is the camera position in the vehicle frame.
  - Camera frame: z forward, x right, y down. A vehicle point `p` maps to `pc = Rᵀ (p − t)`.
  - `cylindrical`: `u = u0 + fu·atan2(x, z)`, `v = v0 + fv·y / sqrt(x² + z²)`, in pixels of `image_size`. Valid iff `z > 0.5` and `0 ≤ u < W`, `0 ≤ v < H`.
- **Query slots per frame:** `[0, num_learned)` are learned queries (896), `[num_learned, num_learned + num_memory)` are memory/tracked queries (256). DN queries are never mixed into these arrays; they go in the optional `dn` block.
- **Layers:** index 0..L−1 (L = 4). Arrays named `q.layer.*` have the leading dim L.
- **Track id** −1 means inactive.

## Layout

```
<run_dir>/
  manifest.json
  frames/<seq_id>/<frame_index:06d>.json
  tensors/<seq_id>/<frame_index:06d>.bin
  tensors/<seq_id>/<frame_index:06d>.idx.json
  images/<seq_id>/<frame_index:06d>/<camera_id>.png      (optional; .jpeg also accepted, see "Camera images")
```

## manifest.json

```json
{
  "schema": "gtdebug.artifact",
  "schema_version": "1.0.0",
  "run_id": "string, unique",
  "created": "ISO-8601",
  "source": {
    "kind": "capture | synthetic",
    "config_name": "synthetic_ground_truth",
    "checkpoint": "path or id or null",
    "checkpoint_sha256": "hex or null",
    "reference_baseline_manifest_sha256": "hex or null",
    "capture_level": "minimal | standard | detailed | full",
    "capture_code_version": "string",
    "notes": "string"
  },
  "model": {
    "num_learned_queries": 896,
    "num_memory_tokens": 256,
    "num_layers": 4,
    "embed_dim": 512,
    "classes": ["car", "..."],
    "bev_range": {"x": [-96, 192], "y": [-48, 48], "z": [-5, 5]},
    "cameras": [{"id": "tv_front", "model": "cylindrical", "image_size": [W, H]}],
    "feature_maps": [{"id": "tv_front_s16", "sensor": "tv_front", "kind": "camera"}, {"id": "lidar_s4", "sensor": "lidar", "kind": "bev", "stride": 4}]
  },
  "sequences": [
    {"id": "seq_0001", "name": "optional", "frames": [{"index": 0, "timestamp_ns": 0}]}
  ]
}
```
`source.config` (optional, runs started from Run Control): the workbench configuration, `{solution, plugins: {id: version}, values: {setting key: value}, hash}` (`features/solutions.md`). A record; nothing reads it to decode the bundle.
`sequences[].split_sha` (optional, captures of a dataset): the split SHA of the recording (`split_hash` of the dataset index), noted by the capture's recording filter; the top bar's **SHA** button copies it (**⧉** copies the sequence name, which *Evaluate a checkpoint > Sequences* takes).
`model.feature_maps` defines the order of the `M` axis in `q.layer.sensor_norm`. `model.cameras` defines the order of the `C` axis in camera arrays.

## Frame JSON

```json
{
  "seq_id": "seq_0001",
  "index": 0,
  "timestamp_ns": 0,
  "ego_pose": [[4x4 row-major world_from_ego]],
  "cameras": [{"id": "tv_front", "image": "images/seq_0001/000000/tv_front.png or null",
               "image_size": [W, H], "intrinsics": {"fu": 0, "fv": 0, "u0": 0, "v0": 0},
               "R": [[3x3]], "t": [x, y, z]}],
  "gt": [{"id": 0, "track_id": 17, "cls": 0, "center": [x,y,z], "size": [l,w,h], "yaw": 0.0,
          "velocity": [vx, vy], "ignore": false, "manual": true}],
  "detections": [{"id": 0, "query": 903, "cls": 0, "score": 0.91, "center": [x,y,z], "size": [l,w,h],
                  "yaw": 0.0, "velocity": [vx, vy], "track_id": 17}],
  "memory_selected_slots": [/* 256 ints: slots of THIS frame kept into memory; memory slot j of the next frame = this frame's slot memory_selected_slots[j] */],
  "tensors": "tensors/seq_0001/000000.bin",
  "dn": null
}
```
`detections` are the model's decoded top-K (K = 256 in the GT config, F-01) **without** a score threshold. Thresholding is a UI/analysis parameter.

### Camera images (optional; capture `gtdebug_capture/cameras.py`, `adapters/` dataset export)
- `cameras[].image`: run-relative path of an 8-bit RGB `.jpeg` or `.png`, or null. The frontend scales the image to `image_size`; the capture writes the calibration for the stored image (downscaled images get scaled intrinsics: `fu·s`, `u0' = (u0 + 0.5)·s − 0.5`).
- `cameras[].model`: `cylindrical` or `deformed_cylinder` (`intrinsics.cut_angle` in radians, > 0). Frame cameras carry the full calibration every frame (constant per recording in practice).
- Extra optional fields (ignored by readers): `input_id`, `view` (index within the input), `native_size` (loader image size), `image_scale` [sx, sy], `extrinsics_source`, `image_view` (model captures: the batch view whose image a model camera shows), `image_timestamp_ns`.
- Model captures list the model's cameras first (the `C` axis, `model.cameras`), then batch views that are not the same camera; `--no-model` exports list all views in `model.cameras` and as `kind: camera` sensors.
- `capture_checks.cameras` (frame) and `manifest.model.camera_export` (options, encoder, views, bytes per frame, `projection_check`): GT boxes in each camera's field projected with the written calibration; `flag` `suspect` when < 50 % land in the image.

## Tensor index (`*.idx.json`) and blob (`*.bin`)

```json
{"byte_order": "little",
 "tensors": {"q.slot_type": {"dtype": "u8", "shape": [1152], "offset": 0, "nbytes": 1152}}}
```
dtypes: `u8, i32, f16, f32`. Offsets are 8-byte aligned.

| Name | dtype | Shape | Level | Meaning |
|---|---|---|---|---|
| `q.slot_type` | u8 | [N] | standard | 0 learned, 1 memory |
| `q.track_id` | i32 | [N] | standard | track id after this frame's update (−1 inactive) |
| `q.num_misses` | i32 | [N] | standard | misses after update |
| `q.ref_point` | f32 | [N,3] | standard | metric reference point (ego) used by all layers |
| `q.layer.score` | f32 | [L,N] | standard | max-over-class sigmoid |
| `q.layer.cls` | u8 | [L,N] | standard | argmax class |
| `q.layer.center` | f32 | [L,N,3] | standard | predicted centre |
| `q.layer.size` | f32 | [L,N,3] | standard | predicted size (exp of log-size) |
| `q.layer.yaw` | f32 | [L,N] | standard | predicted yaw |
| `q.layer.sample_point` | f32 | [L,N,3] | detailed | 3D sampling point (ego, metric) |
| `q.layer.cam_uv` | f32 | [L,N,C,2] | detailed | projected pixel coordinates |
| `q.layer.cam_valid` | u8 | [L,N,C] | detailed | projection validity |
| `q.layer.sensor_norm` | f32 | [L,N,M] | detailed | L2 norm of each feature map's sampled 512-d vector (what enters the fixed sum) |
| `q.layer.attn_topk_idx` | i32 | [L,N,K] | detailed | top-K attended slots (head-averaged self-attention) |
| `q.layer.attn_topk_w` | f32 | [L,N,K] | detailed | their weights |
| `q.layer.embedding` | f16 | [L,N,E] | full | output embedding per layer |
| `fm.<feature_map_id>` | u8 | [H,W] | full | channel-L2-norm map, min-max scaled to 0..255 |

Readers must tolerate missing tensors (capture level dependent) and unknown extra tensors.

## Schema 1.1: config-agnostic additions (decision 0002)

All additions are **optional**. Writers set `schema_version: "1.1.0"`. Readers accept every 1.x and apply the defaults below when a field is missing.

### `manifest.model` additions
```json
{
  "config_name": "synthetic_ground_truth",
  "task_id": "sparse_detection",
  "head_type": "sparse_fusion",
  "slot_groups": [
    {"id": "learned", "kind": "learned", "start": 0,   "count": 896},
    {"id": "radar",   "kind": "radar",   "start": 896, "count": 32},
    {"id": "memory",  "kind": "memory",  "start": 928, "count": 256}
  ],
  "capabilities": {
    "temporal_memory": true,
    "memory_size": 256,
    "cross_attn_weights": false,
    "num_sampling_points": 1,
    "radar_queries": false,
    "camera_heads": false,
    "subclasses": false,
    "self_attention": true
  },
  "notes": [{"id": "F-12", "level": "info", "text": "One sampling point per query, fixed unweighted sum over sensors.", "ref": "docs/ground_truth/11_findings.md#f-12"}]
}
```

**Slot groups:**
- They are contiguous, ordered and cover `[0, N)`.
- Group `kind` is one of `learned | radar | memory | other`.
- `q.slot_type` codes are 0 learned, 1 memory, 2 radar, 3 other.
- Default (1.0 bundles): `learned [0, num_learned_queries)`, then `memory [num_learned, num_learned + num_memory_tokens)`.

**Capability defaults (1.0 bundles):**

| Capability | Default |
|---|---|
| `temporal_memory` | `num_memory_tokens > 0` |
| `memory_size` | `num_memory_tokens` |
| `cross_attn_weights` | false |
| `num_sampling_points` | 1 |
| `radar_queries` | false |
| `camera_heads` | false |
| `subclasses` | false |
| `self_attention` | true if `q.layer.attn_topk_idx` exists in a frame |

**Memory selection:** `memory_selected_slots` (frame) has length `memory_size`; memory slot j of the next frame is `memory.start + j`.

### `manifest.source` additions
- `data` (capture 0.6.0, runs on raw recordings, decision 0005): `{"kind": "scene", "gt": false, "origin": "config|trifocal_builder|mono_default", "odometry_source", "radar_source", "camera_context", "camera_timesync", "mock_calstorage", "syscal_sha256", "radar_debug_fields": null|"auto"|[names], "scenes": [{"id", "file", "index_sha256", "start_frame_id", "num_frames", "every_n_frames"}]}`. `gt: false` means the run has no labels at all: the backend summary returns `has_gt: false` with `null` TP / FP / FN, precision / recall and calibration precision, empty FP hypotheses and worst frames, and only the detection counts (`totals.detections`, `per_class[].detections`); GT studies are skipped and matching is unavailable. A `--no-model` export of a recording carries the same block. Absent for dataset runs (`split` is `null` for scene runs).
- `radar_accumulation` (capture, decision 0008, additive; absent in older runs): `{"voxelizer_frames_per_sensor": int|null, "requested": int|null, "model_default": int|null, "overridden": bool, "instances": [module names], "latency_s": {"<generation>": s}, "window_s": [min, max]|null, "status"}`. `voxelizer_frames_per_sensor` is the number of newest scans per sensor the model's radar voxelizer kept (the voxelizer's `k`, not what the loader accumulated); null when the model has no radar voxelizer. `requested` is the `--radar-frames-per-sensor` value (null = not set).
- `task_id`
- `unsupported_tasks`: `[{"task_id", "reason"}]`
- `profile`: the name of the capture profile that supplied `notes`

### Tensor additions and rank rules
`P = capabilities.num_sampling_points`. Readers decide by **rank**:

| Name | P = 1 (1.0 layout) | P > 1 |
|---|---|---|
| `q.layer.sample_point` | f32 [L,N,3] | f32 [L,N,P,3] |
| `q.layer.cam_uv` | f32 [L,N,C,2] | f32 [L,N,P,C,2] |
| `q.layer.cam_valid` | u8 [L,N,C] | u8 [L,N,P,C] |
| `q.layer.sensor_norm` | f32 [L,N,M] | f32 [L,N,P,M] |
| `q.layer.xattn_w` (new, only if `cross_attn_weights`) | f32 [L,N,M] | f32 [L,N,P,M], head-averaged weights over (point, feature map) |

### Frame additions (optional)
- **`aux_detections`:** `[{"head": "camera_focal|radar_bev", "camera_id"?, "cls", "score", "center"?, "size"?, "yaw"?, "box2d"?}]`. Auxiliary-head outputs when `camera_heads` / radar head exist. Display only; not matched.

## Schema 1.2: sensor data

All additions are **optional** (minor bump). Writers that add sensor points set `schema_version: "1.2.0"`; 1.0/1.1 readers ignore the new fields and tensors. Producers: `run_capture --no-model` (sensor export through the config's dataset module, `adapters/capture/gtdebug_capture/sensor_export.py`), model captures (later), and `tools/synth/make_synthetic_run.py --sensors`. Reader: the sensor player (`backend/gtdebug_backend/ext/player.py`).

### `manifest.model.sensors`
```json
[
  {"id": "radar", "kind": "radar", "frame": "vehicle", "tensor": "s0.radar.points",
   "fields": [{"name": "x", "unit": "m", "description": "vehicle frame"}, {"name": "y", "unit": "m"}, {"name": "z", "unit": "m"},
              {"name": "radial_velocity_over_ground", "unit": "m/s", "description": "ego-motion compensated Doppler"},
              {"name": "rcs", "unit": "dBsm"}, {"name": "delta_t", "unit": "s"}, {"name": "device_role", "unit": "id"}],
   "devices": [{"role": 0, "id": "front", "mount": [3.7, 0.0, 0.5], "yaw_deg": 0.0, "fov_deg": 120, "max_range_m": 200}]},
  {"id": "lidar", "kind": "lidar", "frame": "vehicle", "tensor": "s0.lidar.points",
   "fields": [{"name": "x"}, {"name": "y"}, {"name": "z"}, {"name": "intensity", "unit": "0..255"}, {"name": "delta_t", "unit": "s"}],
   "mount": [1.0, 0.0, 2.0], "resolution": {"azimuth_deg": 0.5, "elevation_deg": 0.45}},
  {"id": "tv_front", "kind": "camera", "camera_id": "tv_front", "fields": []}
]
```
- `id`: `[A-Za-z0-9_-]`, unique. `kind`: `lidar | radar | camera` (camera entries only reference `model.cameras`; they have no points).
- `fields`: the column order of the points tensor. The first three are always `x, y, z` (vehicle frame of the frame, metres); the rest are the loaded features **with the loader's names** (e.g. radar `radial_velocity_over_ground, rcs, delta_t, device_role, device_model`, lidar `intensity, delta_t`), plus any extra PCD field the producer loads (`radial_velocity`, `signal_to_noise_ratio`, quality flags). Strings instead of objects are accepted (`["x", "y", "z", "rcs"]`).
- `tensor`: default `s0.<id>.points`. `frame`: `vehicle` (the only value so far).
- Optional: `devices` (radar: `role` = the value in the `device_role` column, mount position, boresight yaw, FOV, range; used for the line of sight and the static-world Doppler curve), `mount` (lidar), `resolution` (lidar angular spacing, used for the expected point count), `notes`, `source`.

### Tensors
| Name | dtype | Shape | Meaning |
|---|---|---|---|
| `s0.radar.debug` | f32 | [K, D] | optional (MI-T-01, `--radar-debug-fields`; readers: the sensor player and the radar attributes analysis merge it into the radar point columns, `sensors/points.py load_cloud`): the raw radar fields the model does not use, one row per row of `s0.radar.points` (same order); the names are `debug_fields` of the sensor spec (fixed by the first frame; frames with another field set carry no debug tensor and are counted in `debug_frames_dropped`), the tensor name is `debug_tensor`; raw values are cast to f32 |
| `s0.<sensor>.points` | f32 (or f16) | [K, F] | K real points (loader padding removed), F = `len(fields)`; NaN = missing value (e.g. the lidar `delta_t` of the reference loader, F-58) |
| `synthetic.s0.<sensor>.points.tag` | u8 | [K] | synthetic runs only: what produced each point (`manifest.synthetic.point_tags`); for testing hints |

K may differ per frame (and be 0, shape `[0, F]`). f16 halves the size (resolution 0.06 m at 100 m; fine for display, not for metrology).

### Frame additions (optional)
- `gt` may be an empty list for runs without labels (no-GT runs). Detections may be empty (`--no-model`).
- `ego_motion`: `{"velocity": [vx, vy], "yaw_rate": w, "source": "..."}` in current ego axes (m/s, rad/s). Without it the player uses the ego-pose finite difference, else a least-squares fit of `v_r_og - v_r = v_s . u` over the radar points (needs the raw `radial_velocity`).
- `sensor_stats`: `{"points": {sensor: K}}` (small aggregates for run-level plots).

### Sensor player API (`/api/x/player/...`, GET)
| Path | Returns |
|---|---|
| `runs/{run}/sensors` | normalised sensor specs (+ first-frame dtype/shape), `has_gt`, classes, synthetic tag names, derived-quantity catalogue |
| `runs/{run}/frames/{seq}/{i}/points [sensor, format=bin\|json, derived=1, fields, max]` | `bin`: `GTPC` + u32 header length + JSON header (padded to 4 bytes) + float32 columns `[C][K]`; `json`: `{columns, rows}` (≤ 10000 rows) |
| `.../point [sensor, i]` | raw fields, derived quantities, point context, containing GT box, hints |
| `.../box [kind=gt\|det, id]`, `.../boxes [kind, min_score]` | per-box point statistics (counts per sensor, RCS/SNR/intensity stats, Doppler consistency, expected lidar points) + hints |
| `.../stats/hist`, `.../stats/scatter` | histogram / 2D binned scatter of any raw or derived field, `group`, `where`, `scope=frame\|seq`, `curve=static` |
| `fields`, `hints` | field catalogue; `knowledge/sensor_hints.json` |
| `.../summary` | per-sensor counts, ego motion, ground model, static boundary |
| `runs/{run}/health [seq, frame]`, `runs/{run}/health/sequence [seq, max_frames]` | sensor health of a frame (rows per sensor / radar device / camera / ego / GT, items ok/warn/fail) and the per-frame strip of a sequence (features/sensor_health.md) |

## Schema 1.3: explain

All additions are **optional** (minor bump). Producer: `run_capture --level explain` or individual `--explain-*` flags (`adapters/capture/gtdebug_capture/explain/`); writers set `schema_version: "1.3.0"`, `source.capture_level` is `explain` (or the 1.x level when only individual flags are given). The full contract with code references is `docs/architecture/EXPLAIN_DESIGN.md` §2; validation: `adapters/capture/EXPLAIN_VALIDATION.md`. 1.0–1.2 readers ignore everything below.

### `manifest.model` additions
- `capabilities.explain_logits | explain_topk | explain_matching | explain_dn | explain_contrib | explain_attrib` (bool, default false): true only when the tensors were produced.
- `score_threshold`: the task's metric threshold (`eval_objectness_threshold`) used by `post.score_thr_keep`.
- `explain`: `{"flags": {...}, "matching": {"cost_terms": [{"name", "kind": "label|box|bias", "weight"|"value", "split_of"?}], "sparse_r", "dense_budget"}, "attrib": {"ablate_names": [...], "ablations": [{"name", "maps", "global", ...}]}, "tracker": {"high", "low", "miss_tolerance"}, "prioritise_tracks", "decision_codes": {"none": 0, "birth": 1, "continue": 2, "miss": 3, "kill": 4}}`.

### Frame additions
- `capture_checks.explain`: per-frame self-checks (equivalence with the reference functions, reconstruction errors, guards); `attrib_status`: `fp | tp | unlabelled` per `x.slots` entry.

### Tensors
N slots (head order, `slot_groups`), L layers, K classes, M feature maps (`feature_maps` order), G loss-GT rows, T cost terms, D DN queries, S selected slots, A ablations.

| Name | dtype | Shape | Flag | Meaning |
|---|---|---|---|---|
| `q.layer.logits` | f16 | [L,N,K] | logits | raw class logits |
| `q.layer.quality` | f16 | [L,N,Qd] | logits | quality-head logits (if the head has one) |
| `post.rank` | i32 | [N] | topk | rank of the final max (parent) logit, 0 = best |
| `post.topk_keep` / `post.out_index` | u8 / i32 | [N] | topk | in the decoder's top-k / output index or −1 |
| `post.score_thr_keep` | u8 | [N] | topk | final score ≥ `score_threshold` |
| `mem.boosted_score` / `mem.keep` / `mem.kept_by_boost` | f32 / u8 / u8 | [N] | topk | memory-selection score, kept for the next frame, kept only because of the active-track boost |
| `trk.decision` | u8 | [N] | topk | `decision_codes` |
| `m.assign` | i32 | [L,N] | matching | Hungarian GT row per layer or −1 |
| `m.cost` | f16 | [L,T+1,N,G] or [L,T+1,N,R] | matching | weighted terms (order of `cost_terms`) + total incl. bias; sparse form with `m.cost_sparse_idx` i32 [N,R] (−1 = none) |
| `m.bias` | f32 | [N] | matching | memory-query cost bias |
| `m.gt_rows` | i32 | [G] | matching | loss GT row → frame `gt[].id` (−1 unmapped) |
| `q.layer.contrib` | f32 | [L,N,M] | contrib | signed share of map m in the cross-attn update (Σ = 1 − `contrib_bias`) |
| `q.layer.contrib_bias` | f32 | [L,N] | contrib | bias share |
| `q.layer.contrib_norm` | f32 | [L,N,M] | contrib | ‖W·R(f_m)‖ |
| `q.layer.xattn_delta` / `q.layer.sattn_delta` | f32 | [L,N] | contrib | ‖update‖ / ‖query before‖ for cross- / self-attention |
| `q.layer.sample_oob` | u8 | [L,N,M] | contrib | sampling points of the map outside it (0..P) |
| `q.layer.sample_feat_stats` | f16 | [L,N,M,3] | contrib | mean, std, max-abs of the sampled vector |
| `dn.gt_row` / `dn.group` / `dn.is_negative` / `dn.noisy_label` | i32 / i32 / u8 / i32 | [D] | dn | DN query bookkeeping (label: raw id, −1 negative) |
| `dn.noisy_center` | f32 | [D,3] | dn | noisy reference point (metric) |
| `dn.layer.center` / `.size` / `.yaw` / `.score` / `.cls` | f32 / f32 / f32 / f32 / i32 | [L,D,3] / [L,D,3] / [L,D] / [L,D] / [L,D] | dn | DN predictions |
| `x.slots` | i32 | [S] | attrib | selected slots |
| `x.base_score` / `x.base_center` | f32 | [S] / [S,3] | attrib | un-ablated replay |
| `x.ablate_score` / `x.ablate_center` | f32 | [S,A] / [S,A,3] | attrib | under each ablation (`ablate_names` order; NaN = not applicable) |
| `x.grad_contrib` | f32 | [S,L,M] | attrib | gradient×input of the final max logit per layer and map contribution |
| `x.grad_query_init` | f32 | [S,2] | attrib | gradient×input of initial content / positional embedding |
| `x.rollout_idx` / `x.rollout_w` | i32 / f32 | [S,16] | attrib | top-16 self-attention rollout (−1 / 0 padding) |

Readers must treat every tensor as optional and check the capability flag.

## Schema 1.4: flight recorder, feature patches, ego motion, live following

All additions are **optional** (minor bump). Contract and rationale: `docs/architecture/RECORDER_PATCHES_DESIGN.md`.
Producer: `run_capture --recorder ...` / `--patches ...` (`adapters/capture/gtdebug_capture/recorder/`, `patches/`,
`egomotion.py`); writers that use the recorder or patches set `schema_version: "1.4.0"`. Bundle checks:
`python -B -m gtdebug_capture.explain.report <run>` (block `schema_1_4`, code `gtdebug_capture/schema14.py`).
1.0–1.3 readers ignore everything below.

### Flight recorder
- `manifest.source.recorder`: `{enabled, pre, post, background: "standard"|"none", max_mb, triggers: [{id, params}],
  dropped_frames, windows: [{seq_id, start, end, events: [event_id]}], num_events, stats: {frames_seen, frames_full,
  frames_background, dropped_frames, pre_truncated, max_buffer_bytes, max_buffer_frames}, unavailable_triggers:
  {id: reason}, events_file: "events.jsonl"}`. Windows are inclusive frame-index ranges, sorted and merged (no two
  windows of a sequence overlap or touch), clipped to the sequence start/end and to the oldest frame still in the
  ring buffer (`pre_truncated` > 0 means the memory cap shortened some pre-windows).
- `events.jsonl` (run root): one JSON line per event `{event_id, trigger, seq_id, index, slot?, track_id?, value,
  threshold, summary}` (`event_id` = `ev<6 digits>`, run-unique; `index` = the frame where it fired, always written
  at full level). Appended as events fire; a trailing line without `\n` is still being written.
- Frame `recorder: {level: "full"|"background", events: [event_id]}` (`events` = events fired **at** this frame).
  `full` frames carry every tensor of the capture level; `background` frames only the standard-level tensors
  (`q.slot_type, q.track_id, q.num_misses, q.ref_point, q.layer.score/cls/center/size/yaw`) and no
  `capture_checks.explain`. Frames keep the capture's per-sequence counter as `index`, so with `background = "none"`
  `manifest.sequences[].frames` has gaps (memory lineage across a gap is not defined).
- Trigger ids and parameters (`--trigger id:k=v,...`, `--trigger-config file.toml`); all work without GT, with radar
  slots and at any frame rate; common parameters `cooldown` (frames per key), `max_events` (per frame, default 8):

| id | fires when | parameters (default) |
|---|---|---|
| `unsupported_birth` | new track (track id, or proximity for non-tracking configs) with score ≥ `score` and < `min_points` sensor points (any sensor, box + `margin`) | `min_points` 3, `score` (= `score_threshold`), `margin` 0.25, `sensors` (`lidar+radar`), `dist` 2.0 |
| `score_spike` | last-layer score of a slot rises by ≥ `delta` vs its predecessor (memory lineage via `memory_selected_slots`, else same track id), ≥ `min_score`, no same-class GT within `gt_dist` (or no GT) | `delta` 0.3, `min_score`, `gt_dist` 2.0 |
| `sensor_disagreement` | share of the dominant sensor group (`q.layer.contrib`, else normalised `q.layer.sensor_norm`, last layer, maps grouped camera/lidar/radar) ≥ `share` while every other point sensor has < `min_points` in the box | `share` 0.8, `min_points` 3, `min_score`, `margin` 0.5 |
| `kept_by_boost_fp` | `mem.kept_by_boost` and no same-class GT within `gt_dist` (GT) or score < `score` for `k` frames (no GT) | `k` 3, `score`, `gt_dist` 2.0, `cooldown` 10 |
| `ego_yaw_spike` | \|`ego_motion.yaw_rate`\| (else −yaw(`rel_ego`)/dt) ≥ `deg_s` | `deg_s` 15, `cooldown` 5 |
| `track_flicker` | a track id appears/disappears (score ≥ `score`) ≥ `n` times within `w` frames (or `w_s` seconds) | `n` 3, `w` 10, `w_s`, `score` |
| `fp_burst` | FPs (greedy same-class BEV match, `gt_dist`) or, without GT, new tracks in a frame ≥ `thr` | `thr` 5, `score`, `gt_dist` 2.0 |
| `custom` | `path=pkg.module:function` returns truthy / a number / event dicts; arbitrary code in the capture process | `path` + free parameters |

### Live following (optional; `--recorder` or `--live-progress`)
- All bundle files are written to `<name>.part` and renamed; per frame tensors first, frame JSON last.
- `progress.json` (run root, replaced atomically after every frame): `{schema: "gtdebug.progress", run_id, state:
  "running"|"finished"|"failed", schema_version, frames_written, events, last: {seq_id, index}, updated}`.
- `frames.jsonl` (run root, appended): `{n, seq_id, index, level, t}` per written frame in write order, `n` = 0-based
  counter (the `since` of `GET /api/x/recorder/runs/{run}/tail?since=<n>`). `manifest.json` is flushed every 10 frames
  and at the end, so a follower uses `frames.jsonl` for the newest frames.

### Feature patches (`manifest.model.capabilities.feature_patches`)
`manifest.model.patches = {max_slots, cam_px, R, r, bev_m, radar_k, score_thr, fields (radar field names = F axis),
lidar_sensors, radar_sensors, rgb_conversion, image_source, image_type: {color, bit_depth}, sampling_point_index,
orientation, max_bytes_per_frame}`. S slots (`p.slots`), L layers, C cameras (`model.cameras` order), M feature maps
(`model.feature_maps` order), K = `radar_k`, F = `len(fields)`. Slot selection: explain-selected slots (`x.slots`)
first, then output detections with score ≥ threshold by score; S ≤ `max_slots` in total. For P > 1 sampling points
the patches use point 0.

| Name | dtype | Shape | Meaning |
|---|---|---|---|
| `p.slots` | i32 | [S] | slots with patches (ascending) |
| `p.cam.rgb` | u8 | [S,L,C,R,R,3] | RGB crop: `cam_px` × `cam_px` image pixels centred on the projected sample, bilinear to R×R, zeros outside the image / when invalid |
| `p.cam.valid` | u8 | [S,L,C] | z > 0.5, inside the image and an input image exists |
| `p.cam.box` | f32 | [S,L,C,4] | crop rectangle [x0,y0,x1,y1] in `image_size` pixels (same coordinates as `q.layer.cam_uv`); NaN when invalid |
| `p.fm.norm` | u8 | [S,L,M,r,r] | channel-L2-norm of map m around the sample cell (native map rows/cols), min-max scaled per patch; 0 outside the map / when invalid |
| `p.fm.scale` | f32 | [S,L,M,2] | min / max of that patch (NaN when invalid) |
| `p.fm.center_val` | f16 | [S,L,M] | bilinear of the norm map at the exact sample location (zero padding) |
| `p.fm.valid` | u8 | [S,L,M] | sample inside map m (cameras: also z-valid) |
| `p.bev.lidar` | u8 | [S,L,r,r] | lidar point count per cell (all lidar sensors, all z, clipped 255) in a `bev_m` window; row = +x, col = +y ascending |
| `p.bev.radar` | f32 | [S,L,K,F] | up to K radar points of the window, nearest to the sample first, all fields; NaN rows beyond `radar_n` |
| `p.bev.radar_n` | i32 | [S,L] | stored radar rows (≤ K) |

Size bound per frame = `manifest.model.patches.max_bytes_per_frame` (defaults S = 16, R = 48, r = 9, K = 32: 1.9 MB
for 4 cameras / 7 maps / 4 layers, 0.52 MB for one camera + radar (1v5r); dominated by the crops). Background frames of a
recorder run carry no patches.

### Ego motion (any capture; from the data interface, never entered by hand)
- Source: `EgoMotionData` of the batch (`batch["odometry"][DATA]`; key discovered: the head's ego-motion key, then
  `InputDataId.ODOM`, then `"odometry"`, then any value with `ego_poses`). Measurement: index 0 (one measurement per
  frame after the dataset synchronisation), else the latest with timestamp ≤ the frame timestamp.
- Frame `ego_pose`: world_from_ego, world = ego frame of the first frame of the sequence (as before). Without
  EgoMotionData model captures chain the model's `rel_odometry` (the 1.0 behaviour), sensor exports keep identity.
- Frame `ego_motion`: `{velocity: [vx, vy, vz] (m/s, rear axle, ego axes), yaw_rate (rad/s), angular_rates: [roll,
  pitch, yaw], speed, source: the odometry source name of the dataset, timestamp_ns, measurement_index}` (extends the 1.2 field; readers that
  expect `[vx, vy]` read the first two components).
- Frame `rel_ego`: `{curr_T_prev: 4x4, dt_s, source: "model_input" | "derived"}` (the model's input when a model
  runs, else derived as inv(T_curr)·T_prev; identity / 0 s on the first frame of a sequence).
- `capture_checks.ego` (model captures with EgoMotionData): `{source, translation_err_m, yaw_err_deg, max_abs_diff,
  dt_err_s}` of the pose-derived curr_T_prev vs the model input (checked ≤ 1 mm / 0.01° / 1 ms).
- When the frame has no GT timestamp (no-GT runs) `timestamp_ns` is the ego-motion timestamp.
- The `--no-model` sensor export writes these frame fields but keeps `schema_version: "1.2.0"`.

## Schema 1.5: radar-aware model fields (1v5r; namespace `integ.ref`)

All additions are **optional** (minor bump), all in `manifest.model`; 1.0-1.4 readers ignore them and every reader
treats them as absent when missing. A lidar GT capture carries `label_stream` only (no FOV sectors, no radar range), so
new GT bundles are `1.5.0` as well; the additions are additive and every reader accepts 1.1-1.5. Producer: `run_capture`
(`model_fields`, helpers in `gtdebug_capture/profiles.py`); the writer sets `schema_version: "1.5.0"` when any is present
(`BundleWriter._schema_for_model`).

| field | type | meaning | reference |
|---|---|---|---|
| `fov_metric_ranges_deg` | `{name: [from_deg, to_deg]}` | the per-sector metrics the reference evaluates: a sector is swept **counter-clockwise from `from` to `to`** over the ego azimuth `atan2(y, x)`, edges inclusive; `[55.8, -55.8]` is the whole rear arc. 1v5r: `fc1: [-55.8, 55.8]`, `radar-only: [55.8, -55.8]`. A sector is a camera sector when the capture lists cameras for it in `fov_sector_cameras` or, absent that, when its name is a whole `_`-token run of a camera id (`fc1` matches `camera_fc1_0`, `fc1_trifocal_cnn_wide`; the capture ids are `<sensor>_<index>`); their edges drive the FOV-border rule. Names starting with `radar` are radar-only sectors. The edge (+-55.8 deg) is the metric sector edge, not the physical FOV (the loader masks at +-60 deg, CF-R-9) | `SD/task.py:241`, `V5 model.py:400-403`, `detection_metric._centers_in_fov` |
| `fov_sector_cameras` | `{sector: [camera id]}` | optional explicit mapping of the camera sectors to the model's camera ids (written by the capture from `model.cameras`; readers prefer it over name matching) | `gtdebug_capture/profiles.py` |
| `label_stream` | string | dataset stream the GT boxes come from (`LABEL_DYO` for GT and 1v5r) | `TC/task_config.py:117` |
| `radar_detection_range` | `[[x_min, x_max], [y_min, y_max]]` | range the radar features are sampled with (= the head detection range) | `SD/head.py:480-483` |
| `radar_proposals` | `{num_queries, score_threshold, heatmap_hw}` | the radar head's proposals were captured per radar slot (tensors below): number of radar queries (32), the parking threshold (0.01), shape of the optional heatmap (`null` without it) | `SD/head.py:241-319,451-473` |

Radar proposal tensors (capture level standard, 1v5r with radar queries; slots `0..R-1` are the radar slot group;
`gtdebug_capture/radar_proposals.py`): `r.prop.score` f32 `[R]` proposal score **before** parking (the reference
overwrites it with 0), `r.prop.center` f32 `[R,3]` proposal centre before parking (ego, m), `r.prop.parked` u8 `[R]`
1 = the reference moved the slot to the origin (score below the threshold, or fewer peaks than queries),
`r.prop.ref_err` f32 `[R]` distance (m) between `q.ref_point` of the slot and where the reference puts it (origin when
parked, else the centre; a check that the capture repeats the reference's selection, expected 0 within float error),
and at level full `r.prop.heatmap` f16 `[X,Y]` (the radar head's objectness map of the batch element, **logits** (the decoder applies the sigmoid, `box3d/head.py:94`; `r.prop.score` is a probability), 144 x 48 on the
1v5r layout; only when the head runs in evaluation mode). Readers tolerate their absence (no radar queries, radar dropped).

Workbench use: study `qs.radar_proposals` and the radar-slot detail of the Queries tab (proposal vs final score, parked slots); `profile.fov_metric_ranges_deg` / `label_stream` / `radar_detection_range` (`GET /profile`), breakdown
dimension `fov_sector`, `per_sector` rows (TP / FP / FN, precision, recall; they add up to the totals) in the run summary
and the Overview, study `rc.per_sector_delta` for run B, and the single-camera FOV-border rule (`fov.py`).

### Top-level `reference_metrics` (schema 1.5, optional)
`run_capture --reference-metrics` writes the reference evaluator's numbers: `{evaluator, forwards, score_threshold,
sectors: {all | <fov sector>: {<evaluation subset>: {<metric>: number}}}, errors?: {sector: message}, notes}`. `all` is the
full circle, the other keys are the manifest's `fov_metric_ranges_deg` names. Values are the reference's own metric names
(mAP, NDS, error terms, per class); NaN becomes null. The workbench shows them labelled "reference evaluator"; they are
not produced by the workbench's matcher. A parallel merge drops the section (a part covers a share of the sequences).

## Workbench HTTP API (backend v1)

Base `http://127.0.0.1:8765`. JSON unless noted. Query params in brackets.

| Method & path | Returns |
|---|---|
| `GET /api/health` | `{"ok": true, "version": ...}` |
| `GET /api/runs` | `[{run_id, created, source_kind, num_sequences, num_frames, radar_frames_per_sensor, radar_frames_overridden}]` |
| `GET /api/runs/{run}/manifest` | manifest.json |
| `GET /api/runs/{run}/summary [dist_thr=2.0, score_thr=0.3]` | `{per_class: [{cls, tp, fp, fn, precision, recall}], totals, calibration: [{bin_lo, bin_hi, count, precision}], fp_hypotheses: {code: count}, worst_frames: [{seq_id, index, fp, fn}]}` |
| `GET /api/runs/{run}/frames/{seq}/{index} [dist_thr, score_thr]` | frame JSON plus `analysis`: `{det: [{id, status: TP/FP/BELOW, gt_id, dist, iou_bev, hypotheses: [{code, label, evidence}]}], gt: [{id, status: TP/FN/IGNORED, det_id, nearest_det_dist}], duplicates: [[det_a, det_b, dist]]}` |
| `GET /api/runs/{run}/frames/{seq}/{index}/tensors` | the idx JSON |
| `GET /api/runs/{run}/frames/{seq}/{index}/blob` | raw `.bin` (`application/octet-stream`, supports `Range`) |
| `GET /api/runs/{run}/queries/{seq}/{index}/{slot}` | `{slot, slot_type, track_id, ref_point, layers: [{score, cls, center, size, yaw, sample_point, cam_uv, cam_valid, sensor_norm, attn_topk: [[slot, w]]}], detection_id or null, lineage: {back: [{seq_id, index, slot}], forward: [{seq_id, index, slot}]}}` |
| `GET /api/runs/{run}/tracks/{seq}` | `[{track_id, frames: [index], slots, scores, birth, end, end_reason: explicit/evicted/sequence_end, gt_track_id, id_switch_frames}]` |
| `GET /api/compare/{runA}/{runB}/frames/{seq}/{index} [dist_thr, score_thr]` | `{pairs: [{a, b, change: improved/regressed/same_tp/same_fp/moved}], only_a: [...], only_b: [...], gt_changes: [{gt_id, a_status, b_status}]}` |
| `GET /api/sessions` / `GET /api/sessions/{id}` / `PUT /api/sessions/{id}` / `DELETE /api/sessions/{id}` | investigation JSON stored in `sessions/` |
| `GET /artifacts/{run}/...` | static files from the run dir (images) |
| `GET /` and `/static/...` | frontend |

### FP hypothesis codes (labelled as hypotheses in the UI)

| Code | Rule (default thresholds) |
|---|---|
| `duplicate` | another detection above score_thr within 1.0 m, same class, that is TP |
| `localization` | nearest same-class GT within (dist_thr, 4.0] m |
| `class_confusion` | nearest GT of another class within dist_thr |
| `background` | no GT of any class within 4.0 m |
| `temporal_carryover` | detection from a memory slot whose track had no matching GT in the previous frame |
| `fov_border` | sample point valid in at most one camera at the last layer (needs detailed capture) |
| `late_layer_rise` | score at layer 0 < score_thr and last-layer score ≥ score_thr |
| `ignore_region` | centre inside an ignore GT box |
