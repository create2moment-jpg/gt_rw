# Radar attributes (spray / vegetation false positives)

**What it answers:** Which radar attributes separate water spray and vegetation false positives (mostly a false pedestrian) from
real objects, and which of them should go into a new reference dataset?

**Status:** 🟡 built and tested on procedural synthetic runs (W40). Not yet run on a real recording: the real raw field names, the
meaning of the quality fields and the real thresholds are open (see "Limits").

## How to use
1. Record a raw recording with debug fields: `EVAL_DATA=scene` (default `EVAL_RADAR_DEBUG=auto`; `0` turns it off). The capture writes
   `s0.radar.debug` [K, D] beside the points (`schemas/README.md`). `commands/25_eval_capture.sh` prints the disk estimate
   (about 1.8 MB per frame, up to about 6 MB at 100k points). **In the AEB overnight path (`EVAL_AEB_CLIPS=1`) the default is off** and
   an explicit opt-in warns (memory and time of the recorder ring: see "Limits"); with it on, the debug fields are kept on disk only
   inside the flight-recorder windows, like the images.
2. Open the run in the workbench: the **Sensor Player** now colours, filters and inspects the debug fields too (labelled
   "debug fields (not model input)"), and the GT / detection box card shows median / p10 / p90 of each debug field.
3. Open the **Radar attributes** tab (data section, after the Sensor Player). It runs one background job over the whole run
   (`POST /api/x/radar_attrs/runs/{run}/summary`, cached by run content and parameters) and offers five views:
   - **Ranking**: every attribute (model columns, debug fields, per-box features such as `n_pts`, `static_share`, `count_cv`,
     `lead_gap_m`) ordered by separation = max(AUROC, 1 - AUROC) between group A and group B, with a sequence-bootstrap interval
     (needs >= 5 sequences; otherwise "n/a"), KS, direction and the best range bin. The "candidates for a new reference dataset" card
     lists debug fields with a stable separation.
   - (Per-box features `used_share` and `fresh_share`, from the radar scan analysis: the share of the box's radar points that pass the model's radar scan / validity filter (grid crop and voxel caps are not replicated) and the share from the newest scans (`scan_age` <= `radar_scans.fresh_max_age`). They appear in the ranking, the distributions and the track view like the other box features; without `delta_t` / device fields, or with `radar_scans.enabled` off, they are unavailable (empty, with a note), never an error.)
   - **Distributions**: CDF or histogram per group, per box or per point; flags (quality, device role) get one bin per value;
     table per range bin (0-20, 20-40, 40-80, 80+ m by default).
   - **Scatter**: any two attributes; a click opens the Sensor Player at that frame.
   - **Hypotheses**: rule presets (vegetation-like, few points behind a lead vehicle, weak SNR) with the hit rate on the target group
     **next to the hit rate on the control group** (real pedestrians); "apply as filter" reuses the rule as the box filter.
   - **Track**: per-frame features and per-field medians of one track (does it flicker? is SNR low?).
4. Default groups: A = FP pedestrians, B = TP pedestrians. Group ids are `TP:<class>`, `FP:<class>`, `FN:<class>`, `bg`
   (points outside every box near the road). **Without ground truth** the groups are `selection` (tracks you list as
   `seq:first-last:track`), `other` (all other detections) and `bg`.

## What is measured, what is a hypothesis
- Separation, AUROC, KS, intervals, hit rates and the group sizes are **measurements** over the run's boxes.
- The presets are **hypotheses** (labelled "hypothesis (provisional thresholds, not a classifier)"): the thresholds come from
  settings (`radar_attrs.veg_*`, `radar_attrs.spray_*`) or are relative to the TP reference (an SNR percentile), never a fixed dB value.
  Poor angle quality is not used because the quality fields' meaning is not known yet (`docs/sensors/radar.md` 3.14).
- Debug fields are **not model input**; a field that separates well is a candidate for the dataset, not proof that the model
  would use it.
- Attributes that are indices or identifiers are excluded (`radar_attrs.exclude_fields`); integer-valued fields are compared per value.

## Failure behaviour
- The extension is switchable (plugin `sensor.radar_attrs`, setting `plugins.disabled`); without it the workbench is unchanged and the tab's routes answer 404.
- A sequence that cannot be read is an entry under `errors` (shown in the tab), the others are analysed.
- A debug tensor whose row count differs from the points, or that is missing in a frame, adds no columns for that frame and a note
  (`debug_note`); the points load as before. Runs without debug data behave exactly as before.
- Needs numpy (installed in the workbench environment); without it the job fails with a clear message. Radar capture
  processes never import it (`tests/capture/test_safety.py`).
- If the capture ran with `common_transforms`, the radar debug fields are switched off; the manifest note
  "radar debug disabled by common_transforms" appears in the tab.

## Cost
Measured (2026-12-19, Windows dev box, procedural run, 1 sequence x 900 frames x about 30k radar points + 15 debug columns, 1.6 GB on disk): the job finished in 13 s, one worker's peak working set 99 MB (baseline 47 MB), result JSON 1.3 MB. Six sequences of 40 frames: scan 6 s, merge 0.6 s. Real recordings have other point counts and a slower disk; the A6000 / real-data timing is open. Peak memory is bounded by `radar_attrs.points_per_group`,
`radar_attrs.max_box_rows` and one sequence per worker (`radar_attrs.workers`).

## Limits
- **Radar debug fields are opt-in in the overnight run.** `EVAL_RADAR_DEBUG` defaults to off when `EVAL_AEB_CLIPS=1` (`58_aeb_overnight.sh` does not set it): with it on, every frame builds the point clouds and the recorder ring (61 frames for the default 4 s pre-window at 15 Hz) holds them as Python lists, about 14-34 MB per frame, which exceeds the default ring cap (`--recorder-max-mb`, 1024) and truncates the clips' pre-window (`pre_truncated`) at about 1 GB of memory. An explicit `EVAL_RADAR_DEBUG=1` (or a list) still works, prints a warning, and the capture warns up front when the estimated ring exceeds the cap. Packed arrays in the ring would remove the cost (follow-up, BACKLOG W40). For the radar attribute analysis record a separate, short capture without `EVAL_AEB_CLIPS`.
- The merged debug columns are ordinary columns for the derived physics: a debug `radial_velocity` enables `ego_doppler_mps`,
  `ego_comp_residual_mps` and the Doppler fit fallback, SNR enters the box statistics and the interpretation hints (intended and
  labelled "debug fields (not model input)"). A debug name equal to a derived field name is skipped with a note.
- Box-level medians of integer-valued fields (quality flags, roles) are the lower median, so a flag keeps its per-value bins.
- The `where` filter applies to the box tables (ranking, distributions, scatter rows); a point-level comparison (a group without
  boxes, e.g. the background) ignores it and says so. A track is looked up by `kind` (`det` or `gt`): the two id namespaces differ.
- Procedural fixtures only; the planted vegetation / spray cases show that the pipeline recovers what is planted, not how real
  vegetation or spray looks. Real thresholds must be set from the real distributions the tab shows.
- Raw field names of the real radar, the semantics of the quality fields and whether `auto` picks index-like columns on real
  recordings are unverified (check with `18_scene_probe.sh --probe` on the model machine).
- The 15 Hz sequence runner and the 2 Hz relative-ego reference input differ; a field that separates here may be filtered or
  aggregated away in the reference dataset. Enrichment of the reference dataset itself (P5) is not part of this feature.

## Where
Backend `backend/gtdebug_backend/radar_attrs/`, extension `ext/radar_attrs.py`, frontend `frontend/js/tabs/ext/radar_attrs*.js`,
settings group "advanced" (`radar_attrs.*`), synthetic runs `tools/synth/radar_attrs_synth.py`, tests
`tests/backend/test_radar_attrs.py`, `test_radar_attrs_isolation.py`, `tests/frontend/test_radar_attrs.js`.
