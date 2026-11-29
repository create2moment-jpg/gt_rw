# gtdebug artifact schema v1 and workbench API

This is the contract between capture (`adapters/capture`), analysis (`backend/`) and UI (`frontend/`). A change that breaks it bumps `schema_version` (semver: a major bump means old readers must refuse; a minor bump only adds optional fields).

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
  images/<seq_id>/<frame_index:06d>/<camera_id>.png      (optional)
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
    "config_name": "sparse_detection_temporal_ground_truth_loomy",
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

All additions are **optional**. Writers set `schema_version: "1.1.0"`. Readers accept 1.0.x and 1.1.x and apply the defaults below when a field is missing.

### `manifest.model` additions
```json
{
  "config_name": "sparse_detection_temporal_ground_truth_loomy",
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

All additions are **optional** (minor bump). Writers that add sensor points set `schema_version: "1.2.0"`; 1.0/1.1 readers ignore the new fields and tensors. Producers: `run_capture --no-model` (sensor export through the config's Loomy data module, `adapters/capture/gtdebug_capture/sensor_export.py`), model captures (later), and `tools/synth/make_synthetic_run.py --sensors`. Reader: the sensor player (`backend/gtdebug_backend/ext/player.py`).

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
| `s0.<sensor>.points` | f32 (or f16) | [K, F] | K real points (loader padding removed), F = `len(fields)`; NaN = missing value (e.g. the Loomy lidar `delta_t`, F-58) |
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

## Workbench HTTP API (backend v1)

Base `http://127.0.0.1:8765`. JSON unless noted. Query params in brackets.

| Method & path | Returns |
|---|---|
| `GET /api/health` | `{"ok": true, "version": ...}` |
| `GET /api/runs` | `[{run_id, created, source_kind, num_sequences, num_frames}]` |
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
