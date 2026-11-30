# Explain capture (schema 1.3): GPU-machine validation checklist

The explain code (`gtdebug_capture/explain/`) has only been unit-tested on the workstation (stdlib bookkeeping,
`tests/capture/test_explain.py`). Every torch path below runs for the first time on the GPU machine. Work through
E0–E7 in order; stop at the first failure and fix before trusting any explain bundle.

Conventions: run from the workspace root with the model environment active and the reference on `PYTHONPATH`
(read-only, see `features/model_capture.md` step 1). `CKPT` = checkpoint, `DATA` = workspace copy of the dataset.
Every command writes only below `artifacts/runs/` (safety layer); verify the reference afterwards with
`py -I -B tools/integrity/integrity.py verify`.

## E0 Prerequisites
```bash
python -B -c "import torch, scipy, hungarian_cuda; print(torch.__version__, torch.cuda.is_available())"
python -B -I tests/capture/run_tests.py          # from the workspace root: 120 stdlib tests must pass
```
Expected: CUDA available; `scipy` and `hungarian_cuda` import (the loss matcher needs them).

## E1 Side-effect freedom (hooks + every explain replay), fp32, bit-identical
```bash
python -B -m gtdebug_capture.equivalence --checkpoint $CKPT --data_root $DATA --level explain \
    --frames 8 --deterministic --no_autocast --out artifacts/runs/equiv_explain_fp32
```
`equivalence_report.json` must have `ok: true`, specifically:
- `V1_hooks_off_vs_on.ok` and `V1_off_vs_off_after_remove.ok`: all head outputs, decoded boxes **and the carried
  memory state** bit-identical with the explain hooks registered and the DN / attribution replays executed every frame
  (`run_pass(..., explain)` finishes each frame before recording outputs and state). With `--explain-attrib` all
  three passes run under `no_grad` instead of `inference_mode` (same numerics).
- `explain.ok`: the per-frame checks of E2 evaluated with fp32 tolerances; plus
  `matching_equals_loss_forward == true` on every frame with GT: the full `FusionHeadLoss.forward` was run on the
  same frame and the assignment its matcher returned equals `m.assign`.
If V1 fails only with `--explain-attrib`/`--explain-dn`: a replay mutated state — check `memory_state_unchanged`
and the parameter guard first.

## E2 Explain capture fp32 + bundle report
```bash
python -B -m gtdebug_capture.run_capture --checkpoint $CKPT --data_root $DATA --level explain \
    --sequences 1 --max_frames 10 --no_autocast --deterministic --out artifacts/runs/explain_fp32
python -B -m gtdebug_capture.explain.report artifacts/runs/explain_fp32
```
The report exits 0 and prints `ok: true`. What it checks (keys in `frame.capture_checks.explain`, tolerances in
`explain/report.py:TOLERANCES`, fp32 column):

| # | Check | Key / rule | Expected |
|---|---|---|---|
| 1 | recomputed top-k scores = decoder output | `topk_score_max_abs_diff` | ≤ 1e-6 (0 expected) |
| 2 | recomputed top-k slots = decoder output | bundle: `post.out_index[det.query] == det.id` for every detection | no problem listed |
| 3 | memory score = `_compute_max_scores` | `mem_scores_equal_compute_max_scores` | true |
| 4 | boost re-implementation = model selection | `mem_boost_verified` (only with `prioritise_tracks`) | true or null |
| 5 | `mem.keep` = `memory_selected_slots` | bundle | no problem listed |
| 6 | track decisions consistent with `q.track_id` | bundle | no problem listed |
| 7 | Hungarian: terms + bias reproduce an optimal assignment | `matching_rel_cost_gap_vs_scipy` | ≤ 1e-5 |
| 8 | BoxCost split = BoxCost | `box_split_max_abs_diff` | ≤ 1e-4 |
| 9 | stored terms + bias = stored total | bundle (f16 storage, rel 2e-2) | no problem listed |
| 10 | contributions reconstruct the projection output | `contrib.reconstruct_rel` (‖W·ΣR(f_m)+b − (out − query)‖ / ‖out − query‖) | ≤ 1e-4 |
| 11 | recomputed reduction = actual `_output_proj` input | `contrib.full_vs_proj_input_max_abs` | ≤ 1e-5 |
| 12 | per-map parts sum to the full reduction | `contrib.sum_parts_vs_full_max_abs` | ≈ 0 (informative) |
| 13 | shares sum to 1 − bias share | bundle (`q.layer.contrib`, `q.layer.contrib_bias`) | ≤ 1e-3 |
| 14 | number of maps = `manifest.model.feature_maps` | `contrib_num_maps` | equal |
| 15 | DN replay leaves clean outputs unchanged | `dn_clean_vs_main_logits_max_abs` | ≤ 1e-3 |
| 16 | attribution baseline = capture | `attrib_base_vs_main_score_max_abs` | ≤ 1e-5 |
| 17 | batched replay rows = B=1 baseline | `attrib_batched_probe_max_abs` (else `attrib_batched_fallback` note) | ≤ 1e-3 |
| 18 | weights/buffers unchanged | per-frame fingerprint (raises), `source.notes`: "sha256 start == end: True" | true |
| 19 | carried memory unchanged by replays | `memory_state_unchanged` | true |
| 20 | no gradients written | `grads_written` | `[]` |
| 21 | head still in EVALUATION | `head_module_state` | `ModuleState.EVALUATION` / "evaluation" |

Also inspect once by hand: `manifest.model.capabilities.explain_*` all true (matching/DN false means no
`SparseDetectionGT` in the predict batches — see E6), `manifest.model.explain.matching.cost_terms` lists
`label:focal_loss_cost` (weight = `class_loss_weight`) and the BoxCost terms, `explain.attrib.ablate_names` match
the feature maps.

## E3 Production precision (bf16 autocast)
```bash
python -B -m gtdebug_capture.run_capture --checkpoint $CKPT --data_root $DATA --level explain \
    --sequences 1 --max_frames 10 --out artifacts/runs/explain_bf16
python -B -m gtdebug_capture.explain.report artifacts/runs/explain_bf16 --autocast
```
Same checks with the autocast column of `TOLERANCES` (contributions are computed in fp32 from bf16 activations, so
`reconstruct_rel` ~1e-2 is expected; 1e-4 is only required in E2).

## E4 Other configs (decision 0002: nothing config-specific)
```bash
python -B -m gtdebug_capture.run_capture --checkpoint $CKPT_1V5R --config_name <a sparse_detection_temporal_1v5r config> \
    --data_root $DATA --level explain --sequences 1 --max_frames 5 --no_autocast --out artifacts/runs/explain_1v5r
python -B -m gtdebug_capture.explain.report artifacts/runs/explain_1v5r
```
Expected additionally: slot groups `[radar | learned | memory(192)]`; `q.layer.contrib` M = camera maps + `radar`;
the weighted path (`cross_attn_compute_weights=True`) passes checks 10–13 (it calls the reference
`_weight_and_sum_up_features` on masked features); ablations contain `drop:radar` once and `drop:radar_global`;
`trk.decision`/`mem.*` use N including radar slots.

## E5 Re-implemented pieces: explicit equivalence
Everything else calls the reference functions. These were re-implemented and need the listed evidence:

| Re-implemented | Reference | Evidence |
|---|---|---|
| boosted memory score (`scoring.boosted_scores`) | `SD/fusion_head.py:1225-1230` (inline) | check 4 on a config with `prioritise_tracks=True` (e.g. `--overrides task_configs.sparse_detection.head_config.fusion_head_params.prioritise_tracks=True` for this check only; the override changes the model's memory policy, do not keep such bundles) |
| per-term cost sum (`matching.compute_matching`) | `hungarian_matcher.py:173-188` (inline) | checks 7, 9 and E1 `matching_equals_loss_forward` |
| reshapes of the reduction (`contrib._reduce`) | `SD/deformable_cross_attention.py:601-610` | checks 10, 11 |
| track decisions (`scoring.track_decisions`) | derived from `TrackIdManager` in/out | check 6 |
| torch rollout (`attrib.rollout_rows`) vs `attrib.rollout_py` | — | snippet below |

```bash
python -B -c "
import random, torch
from gtdebug_capture.explain.attrib import rollout_py, rollout_rows
n, L = 12, 3
A = [torch.rand(n, n + 5).cuda() for _ in range(L)]
py = rollout_py([a.tolist() for a in A], n)
idx, w = rollout_rows(A, [0, 5, 11], n, k=4)
for r, s in enumerate([0, 5, 11]):
    top = sorted(range(n), key=lambda j: -py[s][j])[:4]
    assert idx[r] == top, (idx[r], top); assert max(abs(w[r][k] - py[s][top[k]]) for k in range(4)) < 1e-5
print('rollout ok')"
```

## E6 Known open points to confirm on the first run
1. **Loss GT at predict time.** Matching and DN read `SparseDetectionGT` from the model inputs (data hook output
   `.gt`, `SD/head.py:723`). If the predict split does not run the sparse-detection GT converter
   (`SD/data_converter.py:186-208`), `capture_checks.explain.matching` says so and `explain_matching` stays false.
   Then decide (owner) whether to enable the converter for the capture split.
2. **Batched replays.** `tree_expand` expands every leading-dim-1 tensor of the cached `FusionHeadInput`
   (including camera models via a shallow copy). If `attrib_batched_fallback` appears, replays ran one row each
   (correct, slower); report the message.
3. **Rollout** needs `need_weights` (tracer active): `--attention hooks` is forced for `--explain-attrib`; if
   `attrib_rollout` reports "no self-attention weights", the tracer env did not activate.
4. **`no_memory_input`** passes an `attn_mask` where the model normally passes none; the mask code path may differ
   numerically (~1e-6) from the unmasked one for the other rows. Expected, not a failure.
5. **Cost of attribution:** with S ≈ 80 slots and A ≈ 13 ablations, ~1000 replay rows per frame (`--explain-chunk`
   rows per replay). Record seconds/frame from the final note; reduce with `--explain-top` or `--max_frames`.

## E7 Hand-off
Copy `artifacts/runs/explain_*` to the workstation, run `py -3.13 -I -B -m gtdebug_capture.explain.report <run>`
there too (stdlib), and load the runs in the workbench (Explain / Sparse Internals tabs).

## R Flight recorder and ego motion (schema 1.4) — GPU machine

R0. **Off by default.** A capture without `--recorder/--patches/--live-progress` must produce the same bundle as
before (no `progress.json`, `frames.jsonl`, `events.jsonl`, no `recorder` / `p.*`); ego fields are additive.
Diff the manifest/frames of `--level detailed --max_frames 5` against a run from the previous capture version.

R1. **Ego motion from EgoMotionData.** `--level standard --max_frames 30`: every frame has `ego_motion.source ==
"loomy_odometry"`, `rel_ego.source == "model_input"`; `report` (`schema_1_4`) shows no `ego consistency` problems
(translation ≤ 1 mm, yaw ≤ 0.01°, dt ≤ 1 ms vs the model's rel_odometry). If the note "no EgoMotionData in the
batch" appears, record the batch keys (`python -c "print(list(batch))"` in a debugger) and the head `_em_key`.
Repeat with `--no-model`: `ego_pose` is no longer identity and the first frame of each sequence is identity.
Also compare `ego_motion.yaw_rate` with `-yaw(rel_ego.curr_T_prev)/dt_s` over a turn (should agree to ~1 deg/s).

R2. **Triggers fire and windows merge.** GT config, `--level explain --recorder --recorder-pre 5 --recorder-post 3
--max_frames 200` (all default triggers). Check `manifest.source.recorder.unavailable_triggers` is empty (every
trigger had its inputs), `stats.frames_full + frames_background == frames_seen`, `report` ok. Open three events of
different triggers in the workbench and confirm the summary matches the frame (e.g. `fp_burst` value = FP count of the
backend summary at the same thresholds).

R3. **1v5r / no GT / 15 Hz.** A release (radar-slot) config on a GT-less split: `--level detailed --recorder
--trigger unsupported_birth --trigger score_spike --trigger ego_yaw_spike --trigger fp_burst --trigger
track_flicker:w_s=0.7`. Expected: no exception, `fp_burst` summaries say "new tracks (no GT)", `score_spike` events
on radar slots only via track id (radar/learned slots have no memory predecessor).

R4. **Memory cap.** `--recorder --recorder-pre 50 --recorder-max-mb 50 --level full`: process RSS stays bounded
(`/usr/bin/time -v`), `stats.max_buffer_bytes` ≤ ~50 MB + one frame, `stats.pre_truncated` > 0, `report` ok.

R5. **Following a running capture.** While R2 runs, poll `progress.json` and read `frames.jsonl`
(`tail -f`) and open every listed frame (`python -c` loop with `json.load`): no partial file errors; at the end
`progress.state == "finished"` and `frames_written` equals the manifest frame count. Kill a run with Ctrl-C:
`state == "failed"`, the manifest is still readable.

R6. **Speed.** Note seconds/frame with and without `--recorder` (the point extraction for `unsupported_birth` /
`sensor_disagreement` converts the clouds to Python lists: expect +0.1–0.5 s/frame at 120k lidar points; lower with
`--max_lidar_points` or drop those triggers).

## P Feature patches (schema 1.4) — GPU machine

P0. `--level detailed --patches --max_frames 5` on the GT config: `report` ok (`schema_1_4.patches.frames_checked`
= 5), `manifest.model.patches.image_type` = `{"color": "yuv444", "bit_depth": 10}` for the GT loader (RGB configs:
`rgb`, 8), `rgb_conversion` starts with `reference Yuv2Rgb` (not the BT.601 fallback), `image_source` is set.

P1. **Colours.** Dump the crops of one frame to PNG and look at them:
```bash
python -B -c "
import json, sys, zlib, struct
sys.path.insert(0, 'adapters/capture')
from gtdebug_capture.explain.report import read_tensors
run, seq, i = sys.argv[1], sys.argv[2], int(sys.argv[3])
fr = json.load(open(f'{run}/frames/{seq}/{i:06d}.json'))
idx, t = read_tensors(__import__('pathlib').Path(run), fr['tensors'], ['p.cam.rgb', 'p.cam.valid', 'p.slots'])
def png(rows, path):
    h, w = len(rows), len(rows[0]); raw = b''.join(b'\0' + bytes(v for px in r for v in px) for r in rows)
    c = lambda t, d: struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
    open(path, 'wb').write(b'\x89PNG\r\n\x1a\n' + c(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) + c(b'IDAT', zlib.compress(raw)) + c(b'IEND', b''))
for s, slot in enumerate(t['p.slots']):
    for c, ok in enumerate(t['p.cam.valid'][s][-1]):
        if ok: png(t['p.cam.rgb'][s][-1][c], f'crop_slot{slot}_cam{c}.png')
" <run> <seq> 0
```
Natural colours (no green/magenta cast = YUV handled; no washed-out image = bit depth right).

P2. **Image ↔ camera mapping and crop geometry.** For a frame with a clearly visible GT car: take a TP slot, the
last-layer crop of the camera where `cam_valid` is 1 must show that car near the crop centre. Check one detection per
camera (GT: all `camera_tv_*` ids; a trifocal config: every view). A car in the wrong camera's crop = the
`<sensor>_<idx>` → image order assumption in `patches/torch_glue.py` is wrong (report `image_source` and the
backbone input mapping keys). If `p.cam.valid` is 0 everywhere while `q.layer.cam_valid` is 1, the image tap found
no image (aspect-ratio guard or strategy failure): report the image tensor shapes.

P3. **Feature-map cells.** For P = 1 configs compare `p.fm.center_val` with `q.layer.sensor_norm`: they differ
(bilinear of norms vs norm of the bilinear vector) but must correlate strongly (Spearman > 0.9 over valid samples);
for a sample exactly on a cell centre they agree to 1e-3 relative. A low correlation for BEV maps means the BEV
row/col orientation or the detection range used for the grid is wrong (`lidar_detection_range` from the hooks,
radar: `manifest.model.bev_range`).

P4. **BEV windows.** For a TP slot, `p.bev.lidar` at the last layer shows the object's points around the centre cell;
radar rows (`p.bev.radar_n` > 0 near radar-visible objects) have the fields of `manifest.model.patches.fields`.

P5. **Size and time.** Bundle bytes per frame ≤ `max_bytes_per_frame` + the level's size; note seconds/frame (crops
use `grid_sample` per sample and camera; S·L·C calls per frame).

## C: cameras (images + calibration, `gtdebug_capture/cameras.py`) — GPU machine

Tested on the workstation with fakes only (tests/capture/test_cameras.py: list path, stdlib PNG, fake JPEG). The torch
path (`to_rgb8_torch`, `torchvision.io.encode_jpeg`), the real `MultiViewFrameData` and the real calibration are
unverified until these steps pass.

C0. **Export.** `sh commands/52_sensors_remote_config.sh` (trifocal 1v5r, `--no-model`; the capture version is bumped
to 0.5.0 so the earlier export is not reused, else `FORCE_EXPORT=1`). Expect in `manifest.model.camera_export`:
`format` `jpeg` with `encoder` `torchvision.io.encode_jpeg` (else PIL / `stdlib png`), `views` = `fc1`,
`fc1_trifocal_cnn_far`, `fc1_trifocal_cnn_mid`, `fc1_trifocal_cnn_wide` with `layout` `CHW`, `color.color` `rgb`
(uint8 RGB loaders) and `native_size` fc1 2304×1280, far 1152×640, mid 1408×512, wide 1152×640 (W×H;
loomy/config/input.py:100-183). `bytes_per_frame_mean` ≈ 0.8–1.5 MB. No note `not exported` / `dummy calibration`
except for genuinely missing views. Report the notes if a view is missing.

C1. **Colours and orientation.** Open the run in the Sensor Player: every view shows a natural-colour, upright,
not mirrored image (a mirrored image = HWC/CHW or W/H swapped; green/magenta cast = a YUV tensor treated as RGB, then
report `views[].color` and the tensor dtype / max).

C2. **Projection by eye.** In the Sensor Player, GT boxes and radar points must sit on the objects in every view:
- `fc1`: boxes on the cars across the whole width; the horizon line of the points matches the image.
- `fc1_trifocal_cnn_wide`: same as `fc1` at half resolution.
- `fc1_trifocal_cnn_mid` / `_far`: zoomed crops; a far car must be boxed in `far` at the same object as in `wide`
  (crop offsets are in the loader-adjusted intrinsics; an offset of the whole overlay = the crop principal point).
- A constant ~0.5 px offset is expected at most (loader pixel-centre convention, `scale_crop_intrinsics`).
Take one screenshot per view of a frame with several GT cars.

C3. **Projection check numbers.** Notes `camera projection check <id>: N% of M GT boxes ...`: expect ≥ 80 % for
`fc1` / `wide` / `mid`; `far` may be lower only through few boxes (`few`). A `WARNING ... calibration looks wrong`
note (< 50 %) means the extrinsics convention or intrinsics do not match the image: report
`frames/<seq>/000000.json` `cameras[]` (R, t, intrinsics, image_size, native_size) and the tensor shapes.

C4. **Other inputs** (only if used): GT config `--no-model` (`sparse_detection_temporal_ground_truth_loomy`):
`tv_front|tv_left|tv_right|tv_rear` deformed cylinder (`intrinsics.cut_angle` > 0 rad, 1536×1536) + `fc1`; boxes on the
cars also near the top / bottom of the TV images (deformed part). A YUV444 config: `views[].color` `yuv444`,
`rgb_conversion` `reference Yuv2Rgb(10->8)`. A `*_QC` (NV12) input: the note about the NV12 intrinsics scaling
(multiview_loader.py:332) — check C2 carefully, the loader may scale the intrinsics by 2/3.

C5. **Model capture.** `--level standard --max_frames 5` on the trifocal 1v5r checkpoint: frame cameras start with
the model cameras (unchanged ids / calibration; `image_view` set) followed by the batch views whose calibration
differs; `manifest.model.camera_export.model_camera_links` says which model camera took which image and whether the
calibrations agree (`camera_fc1_0` vs `fc1_trifocal_cnn_wide` or `fc1`). With `--recorder`, background frames have
`image: null` and no files under `images/<seq>/<index>/`. With `--level minimal` no images unless `--images`.

C6. **Size and time.** `du -sh images/` / frames ≈ `bytes_per_frame_mean`; note seconds/frame with and without
`--no-images` (decode + downscale + JPEG runs on the capture device; PNG is much slower and larger).
