# Training timeline (training probe) 🟡 (W27; workstation side verified on the synthetic run, GPU side pending T0-T5)

## What it answers
How did the detector learn during a (huge, multi-GPU) training run?
- When did this object get learned? Which objects are learned late, never, or flicker between checkpoints?
- When did this FP appear, and when did it go away?
- How do recall / precision, FP / FN, per-class recall, box error, query-slot usage and the per-sensor contribution
  shares move over the training steps, next to the loss curves?
- What changed in the evidence chain of one object between step A and step B (W21 trace diff)?

Design: `docs/architecture/SETTINGS_DIAGNOSTICS_TRAINING_PROBE_DESIGN.md` §W27.

## How it works
**Capture (training machine): `adapters/capture/gtdebug_capture/probe/`, Lightning callback `GtWorkbenchProbe`.**
Every `every_n_steps` optimizer steps and/or at each checkpoint, global rank 0 runs a fixed probe set (a fixed
`(dataset, sequence, frame)` list, or a small reference split: `sequences` x `frames_per_sequence`) through the model in
eval mode and writes one standard-level capture bundle per probe step (explain tensors on the first `explain_frames`
frames) with `manifest.training = {training_run_id, step, epoch, checkpoint_path, wall_time, trigger}`, plus
`<root>/_trainprobe/<training_run_id>/index.json`. Temporal models: each probe window starts `warmup_frames` before
its first probe frame (or at the sequence start with `-1`); warm-up frames go through the model with the probe's own
temporal state but are not written. Optional: `batch_snapshot_every_n_steps` records what the loss saw for one
training batch (Hungarian assignment per decoder layer, DN queries) without an extra forward.
Output root: `output_root`, else the W24 cache resolver (`gtdebug_backend.resources.config.capture_run_dir` ->
`<cache_root>/bundles`), else the capture layout's `artifacts/runs`.

**Workbench: backend `backend/gtdebug_backend/trainprobe/` + `ext/trainprobe.py`, tab `frontend/js/tabs/ext/trainprobe*.js`.**
Training runs come from the index (or, without it, from manifests with a `training` block). Per step one pass over
the bundle: the workbench's own matching (`analysis.match_cached`, same numbers as Overview), per class, box error,
slot usage per slot group, contribution shares of the TP slots (exact `q.layer.contrib`, else normalised
`q.layer.sensor_norm` labelled hypothesis). Objects: GT tracks aligned by id across steps (the probe set is the same
at every step); FPs aligned by world position (`ego_pose`, same class, 2.5 m) into *FP sites*. Classifications:
learned step (recall stays >= 0.5 from there on), early / mid / late / never / flicker (>= 3 crossings) / forgotten;
sites persistent / resolved / appeared_mid / new.

## Numerics safety (why the probe does not change training)
1. **Where it runs:** global rank 0, between two optimizer steps: every-N probes at `on_train_batch_end` right after
   the optimizer step (only when `global_step` advanced, so never between accumulation micro-batches); checkpoint
   probes deferred from `on_save_checkpoint` to the next `on_train_batch_start` (no optimizer step in between, so the
   weights are exactly the checkpointed ones). **No barrier**: other ranks just wait in their next gradient
   all-reduce for the probe duration (keep `max_seconds` far below the NCCL timeout, 30 min by default).
2. **What it calls:** the unwrapped LightningModule's `_model(batch, probe_state)` (Lightning hands callbacks the
   unwrapped module), never the DDP wrapper: no reducer hook, no buffer broadcast, no collective. SyncBatchNorm does
   not synchronise in eval mode. The training temporal state (`_previous_state`, `_sequence_index`) is never used:
   the probe builds its own from `_get_initial_temporal_state(1)` and threads it through its windows.
3. **What it restores** (`probe/state.py`, `TrainingStateGuard`, always, also after an exception): Python / NumPy /
   torch CPU / torch CUDA (all devices) RNG states; the `training` and `_inference` flag of every submodule *by
   assignment* (a frozen encoder kept in eval stays in eval); every buffer (cloned and copied back by name;
   re-assigned buffers put back, added ones removed); the protected training-module attributes; cuDNN flags; grad
   mode. `torch.no_grad()` (not `inference_mode`, whose tensors would break a later backward if a module cached one)
   and autocast as the trainer precision are context managers.
4. **What it verifies:** parameter fingerprint (float64 sum and abs-sum) and gradient identity / `requires_grad`
   before == after; a mismatch raises `ProbeIntegrityError` and the probe disables itself (it cannot be undone).
5. **What it cannot protect:** arbitrary Python-attribute caches of a module (not buffers) that depend on the input
   shape, and the CUDA caching allocator's reserved memory (a batch-1 eval forward is much smaller than a training
   step, so peak memory does not rise in practice). The equivalence tests (T1, T2) are the check.
6. **Failure isolation:** any exception (also `SystemExit` from config helpers, CUDA OOM) is logged with traceback,
   recorded in the index and skipped; partial bundles are deleted; 3 failures disable the probe. `KeyboardInterrupt`
   is not swallowed.

## Cost (one probe; `python -m gtdebug_capture.probe.cost`)
GT dims (1152 slots, 4 layers, 7 maps, 256 detections): standard tensors 176 KB + frame JSON ~105 KB per frame;
explain (logits + top-k + contrib) +0.66 MB per explain frame. 40 probe frames + 40 warm-up + 5 explain:
**~14.6 MB per probe**; 50 kept probes ~0.7 GB. Time (assumed per-frame timings, to be measured: forward 0.15 s,
capture 0.03 s, write 0.05 s, explain +0.5 s, load 0.3 s): **~18 s per probe with cached batches, ~42 s uncached**.
Every 2000 steps at 1.2 s/step that is ~0.7 % of wall time. Every probe records measured `seconds`,
`seconds_load / _forward / _write` and `bytes` in the index; `cost.calibrate()` turns them into per-frame timings.

## How to use
1. Synthetic: `py -3.13 -I -B tools\synth\training_probe_synth.py` (15 probe bundles in `artifacts/runs/`, index in
   `artifacts/runs/_trainprobe/synthetic_train_probe/`, matching log in `artifacts/training/synthetic_train_probe/`).
2. Real: integration change set `training_probe` (`integration_package/changesets/training_probe/INTEGRATION.md`):
   `python -B -m gt_workbench_train_probe <train.py args> --overrides
   trainer.callbacks.GtWorkbenchProbe.config_file=<abs>/gt_workbench/training_probe.toml` with `enabled = true`.
   Copy the bundles and `_trainprobe/<id>/` into the workbench runs folder (or start the backend with
   `--runs-dir <cache_root>/bundles`), the Lightning `csv/` log as `artifacts/training/<id>/`.
3. Open **Training timeline** (`#/trainprobe`):
   - **Scrubber:** slider / step buttons (dashed = checkpoint); summary of the step; **Open in Overview / Detections
     / FP-FN ›** switches the workbench to that probe bundle.
   - **Charts on one step axis** (orange line = selected step, A / B lines when comparing, dashed = checkpoints):
     training loss and LR from the Training & Loss parser, recall / precision, FP / FN, recall per class, box error and
     TP score, slot usage per slot group, contribution shares.
   - **Events:** learned (late / after flickering), never learned, forgotten, FP site appeared / gone; click a step or
     **open ›** (that bundle and frame, object selected).
   - **Per-object table:** GT objects (sort: learned late, never, flicker, lowest final recall; filters: category,
     class, id) with a recall sparkline over the steps (selected step bold); FP sites with a presence sparkline.
     **open** at the selected step, **A↔B** = trace diff of this object between steps A and B.
   - **Compare A ↔ B:** metric / per-class / contribution deltas, objects learned / lost, FP sites gained / removed,
     each with **trace diff ›**; the trace diff shows headline and ranked links inline, **Open in FP Backtrace
     (diff) ›** opens W21's diff mode on the two probe bundles.

**Routes** (GET): `/api/x/trainprobe/runs`, `runs/<id>`, `runs/<id>/timeline`, `runs/<id>/steps/<step>`,
`runs/<id>/objects?kind=tracks|fp&sort=&category=&limit=`, `runs/<id>/events`, `runs/<id>/diff?a=&b=`,
`runs/<id>/trace_diff?a=&b=&seq=&frame=&gt=|det=|slot=`, `runs/<id>/losses`, `runs/<id>/batch[/<step>]`.

## What the synthetic run shows (seed 27; simulated, says nothing about the real model)
- Recall 0.16 -> 0.97, precision 0.44 -> 0.995, FP 93 -> 2 and FN 373 -> 12 over steps 1000-15000; TP centre error
  0.91 -> 0.14 m; memory-slot share of TPs 0.25 -> 0.61; contribution share of TP slots camera 0.64 / lidar 0.36 ->
  camera 0.25 / lidar 0.75 (exact `q.layer.contrib` on the 5 explain frames).
- 42 GT objects: 8 early, 31 mid, 1 **late** (`seq_0001/t0`, learned at step 9000), 1 **never** (`seq_0002/t27`),
  1 **flicker** (`seq_0001/t4`, 13 crossings).
- FP site `#262` (car, seq_0002, frames 6-13): **appeared_mid**, present at steps 6000-10000, from a memory slot;
  events "appeared at step 6000" / "gone from step 11000".
- Diff 1000 ↔ 15000: 33 objects learned, 0 lost; trace diff of `seq_0001/t0` (15000 -> 1000): "A TP (score 0.843,
  top factor lidar_driven) -> B BELOW (score 0.2)", lidar share 0.68 -> 0.38.

## Verified
- `tests/capture/test_probe.py`, `test_probe_controller.py`, `test_probe_changeset.py` (stdlib, fakes): config /
  windows / warm-up, split planner, scheduling (accumulation, deferred checkpoint), rank-0 only, retention (first /
  last / checkpoints kept, only own bundles deleted), failure isolation (RuntimeError, SystemExit, integrity error,
  index failure), batch snapshots, state guard (RNG, per-module modes, buffers in place / re-assigned / added,
  protected attributes, cuDNN, grad leak, fingerprint mode, parameter / gradient change), lazy imports, cost model,
  equivalence helpers, change-set build / check against an empty reference.
- `tests/backend/test_trainprobe.py`: discovery (index and manifest fallback), learning visible, consistency with
  Overview matching, planted late / never / flicker / mid-training FP, events, step diff, trace diff via W21, losses,
  batch snapshots, errors, HTTP routes, registered caches.
- `tests/frontend/test_trainprobe.js`: series, charts, loss split, scrubber, sorting / filtering, sparklines,
  events, navigation patches.
- Manually in the browser (synthetic run): tab renders 8 charts, events, table; compare and trace diff; "Open in
  FP Backtrace (diff)" switches to the two probe bundles.

## GPU / Linux validation (not run: this PC has no torch)
- **T0** import + registration: `python -B -c "from gtdebug_capture.probe import register; print(register())"`.
- **T1** toy equivalence: `python -B -m gtdebug_capture.probe.equivalence toy` (1 GPU) and `--devices 2 --strategy ddp`.
- **T2** real equivalence: two deterministic short runs, probe off / on every 50 steps, `equivalence compare
  --metrics ... --ckpt ...` bit-identical.
- **T3** smoke run 2 GPUs (`max_steps=300`, `every_n_steps=100`): bundles open in the workbench; measured
  seconds / bytes against the cost model.
- **T4** batch snapshot: `batch_snapshot_every_n_steps=100`; compare its last-layer assignment with
  `explain.matching.loss_forward_assignment` on the same batch.
- **T5** failure isolation: wrong `config_name` -> 3 logged failures, "training probe disabled", training finishes.

## Limits
- Probe metrics are on the probe set only (20-50 frames): a trend, not an evaluation.
- Standard level has no contribution tensors: shares come from the explain frames only (or `level = "detailed"`).
- FP sites align by world position; moving-object class confusions chain along the object's path.
- The callback has not run on a GPU yet; the touch points are written against the reference code (INTEGRATION.md).

## Related
`features/training_and_loss.md` (loss curves), `features/trace_diff.md` (W21), `features/model_capture.md`,
`adapters/capture/README.md`, `integration_package/changesets/training_probe/INTEGRATION.md`.
