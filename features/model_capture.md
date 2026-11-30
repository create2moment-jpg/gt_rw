# Model capture 🟡

## What it answers
How do I record a real model run (predictions plus internals: per-layer predictions, sampling points, sensor contributions, attention, memory selection, track IDs) for the workbench, without modifying the model code?

## How to use (model machine: Linux, CUDA, the model's Python environment)
1. **Make the reference importable read-only** (no `pip install -e`):
   ```bash
   export PYTHONPATH=$REF/xtorch_usecases/src:$REF/xtorch/src:$REF/xtorch_common/src:$REF/xtorch_extensions/src:$REF/xcontract/src:$REF/xusecases/src:$REF/loomy/src:$REF/loomy_usecases/src:$REF/evil/src:~/GT_Research_Workspace/adapters/capture
   ```
2. **Capture:**
   ```bash
   python -B -m gtdebug_capture.run_capture --checkpoint /ckpts/model.ckpt --data_root <copy of the dataset in the workspace> --level detailed --sequences 2 --max_frames 30
   ```
   `--config_name` selects any registered config (default: the GT config).
3. **Copy** `artifacts/runs/<run_id>/` to the workstation; it appears in the run selector.

| Capture level | Content | Size per frame |
|---|---|---|
| `minimal` | Detections and GT | small |
| `standard` | Plus all slots per layer, track IDs, memory selection | small |
| `detailed` | Plus sampling points, camera projections, sensor norms, attention top-K | ~0.9 MB |
| `full` | Plus embeddings and feature-map norms | ~6 MB |

### Speed: timing, workers, parallel captures (W33)
- Every capture logs per-frame timing (data wait, to GPU, forward, capture + write) every few frames, a summary with
  a hint at the end, and writes `_env/timing.json` into the bundle (`gtdebug_capture/timing.py`).
- `--num_workers N`: DataLoader workers. Frames are put back in sequence order before the datamodule hook and the
  model (`ordering.py`): one sequence at a time, frames of later sequences wait in RAM (bounded), and frames of one
  sequence arriving out of order stop the capture with a message instead of producing wrong temporal results. Use
  with `--max_frames`.
- `--shard i/N` keeps only recordings of shard i (stable CRC32 of the recording name).
  `python -B -m gtdebug_capture.run_parallel --parallel N -- <options>` starts N captures with shards 0..N-1 (one
  bundle each, `<run id>_p<i>`, a total `--sequences K` split over them, output prefixed `[p<i>]`, Ctrl-C reaches all).

### Only some Loomy splits
`--split_sha a1b2c3d[,0f1e2d3]` keeps only recordings whose `split_hash` matches (full SHA or a unique prefix of at
least 7 characters). The filter wraps each task iterator's own recording filter (`gtdebug_capture/split_filter.py`),
logs the recording counts before and after, and records the SHAs in the manifest (`source.split_shas`).

## Explain capture (schema 1.3)
`--level explain` (= `detailed` + all flags) or individual flags add the internals needed to trace an FP backwards:
- `--explain-logits`: raw logits, top-k funnel (rank, kept, output index), memory selection (boost, kept-by-boost), track decisions.
- `--explain-matching`: Hungarian assignment per layer with the model's own loss matcher, each cost term separately (needs loss GT in the model inputs).
- `--explain-contrib`: exact per-feature-map shares of every cross-attention update, sampling OOB, feature stats.
- `--explain-dn`: a separate no-grad DN replay of the fusion head (configs with DN enabled).
- `--explain-attrib` (`--explain-top K`, `--explain-chunk C`): head-only replays for the FPs/TPs of each frame: per-map / per-sensor / self-attention / memory ablations, gradient × input, attention rollout. Slow: limit with `--max_frames`.

Weights are never changed (fingerprint per frame, sha256 at start and end). Check a bundle with `python -B -m gtdebug_capture.explain.report <run_dir>`; GPU-machine steps: `adapters/capture/EXPLAIN_VALIDATION.md`. Contract: `docs/architecture/EXPLAIN_DESIGN.md` §2, `schemas/README.md` "Schema 1.3".

## Flight recorder (schema 1.4)
For long runs and GT-less online runs (1v5r at 15 Hz): `--recorder` keeps the last `--recorder-pre` frames in memory
(capped by `--recorder-max-mb`), evaluates triggers every frame and writes `pre` frames before and
`--recorder-post` frames after each event at the chosen level; other frames are written at `standard` level or dropped
(`--recorder-background standard|none`). Triggers: `unsupported_birth`, `score_spike`, `sensor_disagreement`,
`kept_by_boost_fp`, `ego_yaw_spike`, `track_flicker`, `fp_burst`, `custom` (`--trigger id:k=v,...`, repeatable, or
`--trigger-config file.toml`; default: all built-in ones). Events go to `events.jsonl`, windows to
`manifest.source.recorder`. The run can be followed while it is written (`progress.json`, `frames.jsonl`; also without
the recorder via `--live-progress`).
```bash
python -B -m gtdebug_capture.run_capture --checkpoint … --level explain --recorder --recorder-pre 30     --recorder-post 15 --trigger kept_by_boost_fp --trigger ego_yaw_spike:deg_s=12 --trigger fp_burst:thr=4
```
A `custom:path=pkg.module:function` trigger runs your Python inside the capture process: only use your own code.

## Feature patches (schema 1.4)
`--patches` (level `detailed`/`full`/`explain`) stores what each selected slot saw at every layer: camera crops from
the input images (converted from the loader's YUV / RGB format), the feature-map neighbourhood of every map, the lidar
BEV occupancy and the radar points around the sampling point. Caps: `--patch-max-slots` (16), `--patch-cam-px` (96),
`--patch-R` (48), `--patch-r` (9), `--patch-bev-m` (8 m), `--patch-radar-k` (32); about 1.9 MB/frame for 4 cameras.

## Camera images and calibration
Every camera input of the batch (`MultiViewFrameData`: images, loader-adjusted intrinsics, extrinsics, camera model)
is written as its own camera view: `images/<seq>/<index>/<camera>.jpeg` (or `.png`) and a frame camera with
`model`, `intrinsics` (+ `cut_angle` for the deformed-cylinder TV cameras), `R`, `t`, `image_size`, `input_id`,
`view`, `native_size`, `image_scale`. Ids: `tv_front|tv_left|tv_right|tv_rear` (CAMERA_TV, 4 views), `fc1`
(CAMERA_FC1), `fc1_trifocal_cnn_far|_mid|_wide` (the trifocal crops, each with its own calibration). The Sensor Player
draws them with GT boxes and points; nothing changes in the backend or frontend.
- Flags (model capture and `--no-model`): `--images` / `--no-images` (default on for `--no-model`, on for model
  captures at `--level standard` and above), `--image-max-px N` (long side, default 1920, `0` = native; the
  intrinsics are scaled with the loader's convention so projections match the stored image), `--image-format
  auto|jpeg|png` (auto = `torchvision.io.encode_jpeg`, else PIL, else stdlib PNG), `--image-jpeg-quality` (90).
- Model captures keep `model.cameras` (the C axis of the camera tensors) unchanged; a model camera gets the image of
  the batch view with the same input id and index (`image_view`), and the batch view is listed separately when its
  calibration differs from the model's (e.g. the GT head maps the deformed TV cylinder to a plain cylinder).
- Projection check per frame (`capture_checks.cameras`) and per run (`manifest.model.camera_export.projection_check`,
  notes): fraction of GT boxes in a camera's field that land in the image; < 50 % flags the camera as `suspect`.
- Size (JPEG q90, estimate): trifocal 1v5r (fc1 1920×1067 + far/wide 1152×640 + mid 1408×512) ≈ 0.8–1.5 MB/frame;
  GT config (4 TV 1536² + fc1) ≈ 2.5–4 MB/frame; PNG ≈ 5–8× more. The exact mean / max go to
  `manifest.model.camera_export.bytes_per_frame_mean|max`.

## Ego motion
Ego pose, velocity and yaw rate come from the batch's `EgoMotionData` (Loomy odometry) for model captures and
`--no-model` exports (`frame.ego_motion`, `frame.rel_ego`); model captures check it against the model's relative
odometry (`capture_checks.ego`).

## Equivalence check
Run this before trusting captures. It compares outputs with hooks off, on, and off again:
```bash
python -B -m gtdebug_capture.equivalence --checkpoint … --data_root … --level detailed
```
Expect bit-identical outputs. It also checks shapes (V2) and projections (V3).

## Safety
- Forward hooks only; no monkeypatching.
- Bytecode and caches are redirected; output inside the reference is refused.
- Checkpoints are loaded strictly.
- The F-33 geometry guard refuses `--environment local` runs whose BEV layout no longer matches the head's detection range.

## Limits
- **Not yet run on a real model** (no torch/GPU on the workstation); expect a debugging pass on the first run.
- Batch size 1; eval mode only (DN is shown through the explain replay, not a training step).
- The explain capture is also not yet run on a real model (`EXPLAIN_VALIDATION.md` lists the first-run checks).
- Camera images + calibration (`gtdebug_capture/cameras.py`) are tested with fakes only; GPU-machine checks in
  `EXPLAIN_VALIDATION.md` section C.
- Recorder and patches are not yet run on a real model (`EXPLAIN_VALIDATION.md` sections R and P).
- See the "Known limitations" list in `adapters/capture/README.md`.

## Related
- `adapters/capture/README.md`
- `docs/architecture/DEBUGGER_DESIGN.md` §4, §9
- `schemas/README.md`
