# 0008: A scans-per-sensor knob for the radar voxelizer (mode 3, instance attribute set in process)

- **Status:** accepted (owner, 2026-12-19: "Approved, add the scans-per-radar setting too")
- **Scope:** one capture option, `--radar-frames-per-sensor K` (`EVAL_RADAR_FRAMES` in `25_eval_capture.sh`, a form field in Run Control), and the record of what ran.
- **Changes to the reference:** none on disk. The reference is imported lazily inside the model environment; one instance attribute is set on the built model.
- **Numbering:** 0004 is used on another branch.

## Context
- The model's radar voxelizer (`RadarPypillarsVoxelizer`) keeps the `k` newest scans of every radar after the latency cut. `k` is the instance attribute `_accumulation_num_frames`, initialised from the constant `RADAR_ACCUMULATION_FRAMES_PER_SENSOR` (6, the training value).
- The data loader may hand the voxelizer more scans than that (a 0.6 s window can hold about 12 Gen7 scans); only the newest 6 per sensor reach the pillars. How much the result depends on `k` (more context, more smear; fewer scans, less density) cannot be answered by the analysis in the Sensor Player alone, it needs the model run with another `k`.
- Rewriting the constant or patching the file would change the reference for every user of the checkout (forbidden, decision 0001).

## Decision
Mode 3 of the platform (adapters that execute reference code in process): after the model is built and before the first frame, `gtdebug_capture.radar_frames.apply` sets `_accumulation_num_frames` on every `RadarPypillarsVoxelizer` instance found by `module.named_modules()`. No code is patched, nothing is written to the reference.

- Range 1..12 (`K_MIN`, `K_MAX`); the option is off by default (the model's own value, no change of behaviour).
- Fail loudly, never a silent no-op: the class cannot be imported, no instance exists, the attribute is missing or not an int, or the instances start with different values -> the capture stops with a message. A forward-pre-hook counter (`install_run_check`) stops a knob run whose first frame carried radar data but never called the voxelizer. Pre-voxelized radar input (the voxelizer's filter does not run) is refused, and `--no-model` is refused.
- Every capture (also without the knob) writes `manifest.source.radar_accumulation = {voxelizer_frames_per_sensor, requested, model_default, overridden, instances, latency_s, window_s, status}`. The Sensor Player's analysis (`radar_scans`) reads `voxelizer_frames_per_sensor`; without a record it labels `k = 6` as assumed.
- The head-inputs meta carries the same record. A head-only re-run never re-applies it (the encoders do not run; it warns and ignores the flag); its manifest copies the full run's record.
- `parallel_plan.merge_parts` refuses parts that disagree on `k`.
- The What-if model server builds the model with the default `k`; for a run captured with another `k` it adds a warning to the session notes and its stderr (its baseline can differ from the stored detections).
- The run picker shows " · radar k=N" for an overridden run, the Overview shows "radar scans/sensor", and the Compare tab warns when A and B differ in `k`.

## Consequences
- A knob run is a what-if: K>6 is outside training, K<6 is a sensitivity probe, a K above the scans left after the latency cut changes nothing. The script prints this warning.
- If the reference renames or removes the attribute, the knob run fails at start (not silently). Guard: `tests/capture/test_radar_frames.py` (fake module trees: all set, none found, attribute missing or not int, disagreement, run check, range, merge, head meta wiring). A check against the real class needs the model machine (open point below).
- Not run on a real model or GPU yet.

## Rollback
Stop passing the flag: nothing is persisted outside the run. To remove the feature delete `radar_frames.py`, its three call sites in `run_capture.py` (`RF.apply`, the run check, the record) and the form field; the manifest key is additive and ignored by readers that do not know it.

## Open points (A6000)
- Run the knob with 6 and compare to a run without it (must be bit-identical detections), then 3 and 8 on the same sequences (A/B in the Compare tab); GPU parity of the voxelizer filter with the `radar_scans` replica at k=3 and 8.
