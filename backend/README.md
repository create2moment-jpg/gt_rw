# gtdebug_backend: workbench analysis backend (v1)

Stdlib-only Python 3.13 backend for the GT Observability Workbench. It indexes artifact bundles
(`schemas/README.md`, schema v1), serves lazy tensor slices, and computes matching, FP hypotheses,
query lineage, track analytics, run summaries and A/B comparisons over HTTP.

All commands run from the workspace root.

## 1. Generate synthetic data

```powershell
py -3.13 -I -B tools\synth\make_synthetic_run.py --out artifacts/runs/synthetic_baseline --seed 7 --variant a
py -3.13 -I -B tools\synth\make_synthetic_run.py --out artifacts/runs/synthetic_improved --seed 7 --variant b
```

Model profiles (decision 0002, schema 1.1): `--profile gt|release|nontemporal` (default `gt`).

```powershell
py -3.13 -I -B tools\synth\make_synthetic_run.py --out artifacts/runs/synthetic_release --seed 7 --profile release --sequences 2 --frames 20
py -3.13 -I -B tools\synth\make_synthetic_run.py --out artifacts/runs/synthetic_nontemporal --seed 7 --profile nontemporal --sequences 2 --frames 20
```

| Profile | Slots (in order) | Layers / embed | P | Extras | config_name |
|---|---|---|---|---|---|
| `gt` | learned 896, memory 256 | 4 / 512 | 1 | GT notes F-10, F-12, F-13, F-32; output identical to the 1.0 generator apart from the manifest | `sparse_detection_temporal_ground_truth_loomy` |
| `release` | radar 32, learned 256, memory 64 (radar first, as the reference prepends radar queries, `fusion_head.py:842-844`) | 4 / 256 | 4 | `q.layer.xattn_w`, `aux_detections` (camera focal), top-256 detections vs top-64 memory | `release_temporal_loomy_trifocal` |
| `nontemporal` | learned 300 | 3 / 256 | 1 | no memory, no tracking (`q.track_id`/`q.num_misses` absent, `memory_selected_slots: null`), top-100 detections | `synthetic_nontemporal_sparse_detection` (placeholder) |

Options: `--sequences 2 --frames 40 --no-images --run-id ID --created ISO8601`. Each run is about
70 MB (2 x 40 frames at capture level `detailed`) and takes about 20 s. Output is deterministic for a given
seed and variant. The scene (GT, ego motion, images) depends only on the seed, so the two variants
compare frame by frame. An existing **synthetic** run at `--out` is replaced; any other run there is refused.

What is simulated: 5 cylindrical cameras (4 TV at 0/90/180/270 deg + FC1 front, 480x270 PNGs), 4 classes,
constant-velocity objects with noise (entering/leaving), one ignore box per sequence, 896 learned slots
(jittered 56x16 grid over the BEV range), 256 memory slots, 4 layers that converge towards the objects,
top-256 detections (= memory selection), track ids with MOTR-style births (score >= 0.4) and misses
(score < 0.3, death at misses > 4). Injected error modes are listed per frame in the extra key
`synthetic_injections` (`duplicate, localization, class_confusion, background, fov_border, ignore_region,
carryover, fn, eviction, explicit_death`, plus `late_layer_rise` flags). Variant `b` has fewer of them.

## 2. Run the server

```powershell
.venv/bin/python -I -B backend/run_backend.py --port 8765          # Linux (uv sync; numpy)
.venv\Scripts\python.exe -I -B backend\run_backend.py --port 8765   # Windows
py -3.13 -I -B backend\run_backend.py --port 8765                  # stdlib only: sensor player fallback (slower)
```

`-I` ignores the cwd and PYTHONPATH, so `-m gtdebug_backend` only works without `-I` from inside `backend/`
(`cd backend; py -3.13 -B -m gtdebug_backend --port 8765`). `run_backend.py` puts `backend/` on `sys.path` itself.
Flags: `--host 127.0.0.1 --runs-dir artifacts/runs --sessions-dir sessions --frontend-dir frontend --verbose`.
The server binds to 127.0.0.1 by default.

## 3. Test

```powershell
py -3.13 -I -B tests\backend\run_tests.py        # add -v for names, or a pattern: test_api.py
```

The tests write only to temporary directories under `artifacts/runs/_tmp_tests/`, which are removed at exit.
They generate a small synthetic run (1 x 24 frames, both variants) themselves. `GeneratedRunTests` also checks
`artifacts/runs/synthetic_*` and is skipped if those runs are missing.

## Module map

| Module | Responsibility |
|---|---|
| `profile.py` | `model_profile(manifest)`: the one place that resolves slot groups, capabilities, notes, config/task/head ids (1.0 defaults); `SlotMap` slot -> group lookups; schema-1.1 validation (`profile_problems`) |
| `store.py` | Run discovery (`artifacts/runs/<dir>/manifest.json`; dirs starting with `_` or `.` are skipped), manifest/frame/idx loading with LRU caches, schema-v1 validation (`SchemaError` lists every `path: problem`), tensor reading (`array` + `memoryview`, f16 via `struct 'e'`), `safe_join` path-traversal guard |
| `geometry.py` | Camera rotation helper, cylindrical projection (`make_projector`), BEV/3D box corners, rotated BEV IoU (Sutherland-Hodgman), point-in-box, poses |
| `matching.py` | Greedy centre-distance matcher that mirrors the reference `_match_boxes`, duplicate pairs |
| `hypotheses.py` | The 8 FP hypothesis rules with evidence dicts, `Params` (thresholds) |
| `analysis.py` | Per-frame analysis (the `analysis` block of the frame route) with caching, query-param parsing |
| `lineage.py` | Back/forward lineage through `memory_selected_slots`, per-query record (queries route) |
| `tracks.py` | Track analytics: frames/slots/scores, end_reason, GT association, ID switches |
| `compare.py` | Run A vs B on one frame |
| `summary.py` | Per-class TP/FP/FN, calibration bins, FP hypothesis counts, worst frames |
| `sessions.py` | Investigation JSON files in `sessions/` |
| `server.py` | `ThreadingHTTPServer`, routes, CORS, Range, static files, JSON errors |
| `writer.py` | Bundle writer helpers (tensor blob + idx, JSON, PNG encoder), used by the generator and the tests |

## Semantics (these choices fill gaps in the contract)

**Schema 1.0 and 1.1** (decision 0002): both are read. Nothing in the backend assumes "896 learned then 256 memory";
every slot question goes through the resolved profile (`profile.py`):
- **1.0 defaults:** learned `[0, num_learned)`, memory `[num_learned, +num_memory)`. Capabilities as in the spec table;
  `radar_queries` = "a radar slot group exists". `self_attention` = "`q.layer.attn_topk_idx` is in the first frame
  with tensors" (probed lazily for the profile route). `task_id` = `model.task_id`, then `source.task_id`, then
  `"sparse_detection"`. `head_type` = `"sparse_fusion"`. `config_name` = `model.config_name`, then
  `source.config_name`. `notes` = `[]`. Each defaulted field is listed in `defaults_applied`.
- **Validation (422 `schema_error`):** slot groups must be contiguous, ordered, start at 0, with kinds `learned|radar|memory|other`
  and at most one memory group. The learned/memory totals must equal `num_learned_queries`/`num_memory_tokens`.
  `capabilities.memory_size` must equal the memory slot count. `temporal_memory` must match "memory slots exist".
  `num_memory_tokens` may be 0. `memory_selected_slots` must have `memory_size` entries, or be null/[] without memory.
- **Slots:** `q.slot_type` codes 0 learned, 1 memory, 2 radar, 3 other; the slot groups are used when the tensor is missing.
  Memory slot j is `memory.start + j` (lineage, carry-over, forward following).
- **Rank rules:** `sample_point`, `cam_uv`, `cam_valid`, `sensor_norm`, `xattn_w` are read by rank. At the base rank
  they use the 1.0 layout (P = 1). At base rank + 1, dim 2 is the point axis P. Other ranks are ignored (value null).
- **Without temporal memory:** lineage is empty, `memory_position` is null, `temporal_carryover` never fires, and the
  tracks route returns an object (below). Frame `analysis` and `summary` carry
  `unavailable_hypotheses: ["temporal_carryover"]` (else `[]`).

**Profile route** `GET /api/runs/{run}/profile`:
`{schema_version, config_name, task_id, head_type, profile, num_slots, num_layers, embed_dim, num_classes, camera_ids,
feature_map_ids, slot_groups: [{id, kind, start, count}], memory_group: {id, kind, start, count} | null,
capabilities: {temporal_memory, memory_size, cross_attn_weights, num_sampling_points, radar_queries, camera_heads,
subclasses, self_attention}, unavailable: [...], notes: [{id, level, text, ref}], unsupported_tasks: [{task_id, reason}],
defaults_applied: [...]}`. `unavailable` lists the views/analyses that cannot apply:
- `tracks`, `lineage`, `temporal_carryover` when there is no temporal memory
- `self_attention` when it is false
- `xattn_w` when `cross_attn_weights` is false

**Matching** (`dist_thr`=2.0, `score_thr`=0.3): per class, detections with `score >= score_thr` in descending score
order (ties: lower detection id first) take the nearest untaken GT by BEV (x, y) centre distance. A detection is TP
iff `dist < dist_thr` (strict, as in the reference). `score < score_thr` gives `BELOW` (not matched). GTs with
`ignore: true` are `IGNORED` and never matched. A detection inside an ignore box stays `FP` and gets the
`ignore_region` hypothesis.

**Frame `analysis` fields:**
- `det[]`: `{id, status, gt_id, matched, dist, iou_bev, hypotheses}`. For a TP, `gt_id`/`dist`/`iou_bev` refer to the
  matched GT (`matched: true`). For FP/BELOW they refer to the **nearest non-ignored GT of any class**
  (`matched: false`; null if the frame has no GT).
- `gt[]`: `{id, status, det_id, nearest_det_dist, nearest_det_id, nearest_any_det_id, nearest_any_det_dist,
  nearest_any_det_score}`. `nearest_det_*` is the nearest **same-class** detection with score >= `score_thr`; `nearest_any_*`
  is the nearest detection of any class or score.
- `duplicates`: `[det_a, det_b, dist]`, same class, both >= `score_thr`, `dist < dup_dist` (1.0). `det_a` has the higher score.
- Also `params`, `counts {tp, fp, below, fn, ignored}`, `has_tensors`.
- Extra query params: `dup_dist`=1.0, `loc_max`=4.0, `bg_dist`=4.0, `fov_max_valid`=1. A value that is not a number or
  is out of range gives a 400 error.

**Hypotheses** (evaluated for FPs only; one FP can have several):

| code | rule as implemented | evidence |
|---|---|---|
| `duplicate` | a TP detection of the same class within `dup_dist` (<=) | `det_id, dist, score, query` |
| `localization` | nearest same-class GT at `dist_thr < d <= loc_max` | `gt_id, dist, gt_status` |
| `class_confusion` | nearest **other-class** GT with `d < dist_thr` | `gt_id, gt_cls, det_cls, dist` |
| `background` | no non-ignored GT within `bg_dist` (<=) | `nearest_gt_id, nearest_gt_dist, radius` |
| `temporal_carryover` | slot is memory and its parent slot (previous frame, via `memory_selected_slots`) was not TP there (FP, BELOW or not decoded) | `prev_index, prev_slot, prev_det_id, prev_status (TP/FP/BELOW/NOT_DETECTED), track_id` |
| `fov_border` | at the last layer, `q.layer.cam_valid` true for <= `fov_max_valid` cameras | `num_valid, valid_cameras, layer` |
| `late_layer_rise` | `q.layer.score[0] < score_thr <= q.layer.score[L-1]` | `layer_scores` |
| `ignore_region` | centre inside an ignore GT box (BEV, rotated) | `gt_id` |

Rules that need tensors or a previous frame do not fire when that data is missing.

**Summary:** `per_class[] {cls, name, tp, fp, fn, precision, recall}` (null when the denominator is 0);
`totals {tp, fp, fn, below, ignored, gt, precision, recall, frames, fp_unexplained}`; `calibration[]` uses 10 bins
`[k/10, (k+1)/10)` (the last bin includes 1.0) over **all** decoded detections, with a separate **un-thresholded** match
(score_thr = 0, same dist_thr): `{bin_lo, bin_hi, count, precision, mean_score}`; `fp_hypotheses` always has all 8
codes; `worst_frames` lists the top 10 frames by fp + fn.

**Queries route:** `{seq_id, index, slot, slot_type: learned|memory|radar|other, slot_group, track_id, num_misses,
ref_point, num_sampling_points, point_axis, temporal_memory, layers[L], detection_id, memory_position, camera_ids,
feature_map_ids, lineage}`. Each layer is `{score, cls, center, size, yaw, sample_point, cam_uv, cam_valid,
sensor_norm, xattn_w, attn_topk: [[slot, w]] x K}`; a value is null when its tensor was not captured.
- **`point_axis: false`** (1.0 layout, P = 1): `sample_point [x,y,z]`, `cam_uv [[u,v]] x C`, `cam_valid [0/1] x C`,
  `sensor_norm [M]`, `xattn_w [M]`.
- **`point_axis: true`** (P > 1): each of these gets one more leading list over the P points:
  `sample_point [P][3]`, `cam_uv [P][C][2]`, `cam_valid [P][C]`, `sensor_norm [P][M]`, `xattn_w [P][M]`.
- `xattn_w` is the head-averaged cross-attention weight per (point, feature map); `feature_map_ids` gives the M order.
- `num_sampling_points` is P from the tensor rank (else the capability).
- `memory_position` is j if this slot becomes memory slot j of the next frame.
- `fov_border` with P > 1: a camera counts as valid when any of the slot's points is valid in it (last layer).
`lineage.back` runs from the previous frame backwards and ends at the birth (learned) slot or at frame 0.
`lineage.forward` runs from the next frame onwards. Neither list includes the starting slot.

**Tracks route** (`[dist_thr, score_thr]`): a track is present wherever some slot has `q.track_id == T` (it falls back to
`detections[].track_id` without tensors). `end_reason`: `sequence_end` if the track is present in the last frame;
otherwise `explicit` if its slot in its last frame **was** in `memory_selected_slots` (the tracker killed it), else
`evicted` (it left the top-256 while still alive, F-32). Extra fields: `num_misses[]`, `last_num_misses`,
`end_reason_source` (`lineage` or `misses_heuristic`), `birth_slot_type`, `gt_votes`, `num_matched`.
`gt_track_id` is the majority GT track over the track's TP frames. An ID switch happens when the pred track matched to a
GT track differs from the one that matched it most recently; that frame is listed in the **new** track's
`id_switch_frames`. Short tracks from duplicates and FPs are included; filter with `num_matched`.
`birth_slot_type` is the slot kind of the first slot (`learned`, `radar`, `memory` or `other`).
**Without temporal memory** (`capabilities.temporal_memory` false) the route returns an object instead of the list:
`{"tracks": [], "unavailable": "no temporal memory in this model", "capability": "temporal_memory"}`.
Clients should check `Array.isArray(body)`. Temporal runs still get the plain list, unchanged.

**Compare route:** only detections with score >= `score_thr`. A/B pairs are matched greedily by ascending distance
(same class, `< dist_thr`). `change`: `improved` (FP->TP), `regressed` (TP->FP), `same_fp`, `same_tp` (same GT),
`moved` (both TP, different GT). A pair is `{a, b, change, dist, a_status, b_status, a_score, b_score, a_gt_id, b_gt_id, cls}`.
`only_a`/`only_b` hold `{id, status, cls, score, center, gt_id, hypotheses}`. GTs are paired by `id` when both frames
have the same GT id list, else by `track_id` (`gt_paired_by`). `gt_changes` lists only GTs whose status differs:
`{gt_id, track_id, cls, a_status, b_status, a_det_id, b_det_id}`. Also `counts`, `a_counts`, `b_counts`.

**Runs route:** `[{run_id, manifest_run_id, created, source_kind, capture_level, schema_version, config_name, task_id,
head_type, num_sequences, num_frames}]`. `config_name`, `task_id` and `head_type` are resolved like the profile, so
1.0 runs get the defaults. `run_id` is the directory name (`manifest_run_id` is also returned). A run with an invalid manifest
appears as `{run_id, error}`. Any route on that run then returns 422 `schema_error`.

**Sessions:** ids are `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$`, and the body must be a JSON object (5 MB max), stored verbatim.
`GET /api/sessions` returns `[{id, title, size, updated}]`, where `title` comes from the body's `title` or `name`.
PUT and DELETE return `{ok, id}`.

**Static:** `/` and `/index.html` serve `frontend/index.html` (or a placeholder page if it is missing). `/static/<p>` serves
`frontend/<p>`. `/artifacts/<run>/<p>` serves files of the run dir. All of them support Range and HEAD. Segments with `..`,
`\`, `:` or NUL (also percent-encoded) give 403, and anything that resolves outside its root is rejected.

**Errors:** `{"error": {status, code, message, details}}`: 400 bad_request, 403 forbidden, 404 not_found,
416 range_not_satisfiable (with `Content-Range: bytes */size`), 422 schema_error, 500 internal_error.
**CORS:** origins `http(s)://localhost|127.0.0.1|[::1][:port]` are echoed, and `OPTIONS` preflight returns 204.
Every JSON response carries `X-Compute-Ms`.

**Synthetic-only manifest extras:** `feature_maps[].fm_shape`. BEV maps also have `fm_cell_m` (the stored `fm.lidar_s4`
is downsampled to a 2 m cell, 144x48) and `fm_layout`: row i is `x = x_min + (i + 0.5)·cell` and col j is
`y = y_min + (j + 0.5)·cell`. Camera `fm.*` maps are `[ceil(H/stride), ceil(W/stride)]`.
