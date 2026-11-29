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
- Camera images are not exported as PNGs; only patch crops (schema 1.4) are stored.
- Recorder and patches are not yet run on a real model (`EXPLAIN_VALIDATION.md` sections R and P).
- See the "Known limitations" list in `adapters/capture/README.md`.

## Related
- `adapters/capture/README.md`
- `docs/architecture/DEBUGGER_DESIGN.md` §4, §9
- `schemas/README.md`
