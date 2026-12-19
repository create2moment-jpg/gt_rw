# 0007: The AEB simulator is a surrogate that screens model predictions without GT

- **Status:** accepted (owner, 2026-12-19: "run the model even without GT and check whether AEB is activated"; a normal labelling drive "should not trigger AEB", so an activation there means a wrong prediction)
- **Changes to the reference:** none.

## Decision
1. **What it is.** `backend/gtdebug_backend/aeb/` simulates an AEB decision function on the model's predicted boxes
   (a run bundle) and reports whether, when and why it activates. It is a **surrogate**: the production AEB, its
   thresholds, signals and controller are not available here. Every output (JSON, Markdown, CSV, HTML, UI later) carries the label
   `surrogate AEB (gtdebug), not the production AEB`. No result may be quoted as a statement about the production AEB.
2. **Purpose is screening, not validation.** The input is a run without labels (raw `.scene` recording through decision 0005,
   or a Loomy run read without its labels). Sequences of a normal labelling campaign are *known negatives*: the production
   AEB must not fire. Each simulated activation there is a *false activation* and is traced to the responsible prediction
   (evidence card: target track, query origin and birth slot, sector, radar support, gates, yaw flips, counterfactuals, minimal
   suppressor, MI hint labelled "hypothesis", jump links to the Detection / Query / Player / Explain views).
3. **Model of the function.** Ego path at constant speed and yaw rate (straight or arc); circle-overlap TTC mirroring the
   reference's collision scoring (`HM/trajectory_scoring/collision/*`, cited line by line in `aeb/predict.py`); forward
   objects only; stages none / fcw / partial / full from TTC thresholds 2.6 / 1.6 / 0.9 s; 0.5 s hold; an event is a rising
   edge of stage >= partial after 3 consecutive relevant frames of a track with age >= 3. Corridor is the swept path plus a
   margin (default) or the evaluator's fixed corridor (`config/aeb/evaluator_corridor.toml`, `evil` numpyLoader.py:80-111).
4. **Plausibility gates** (doppler, motion, slow_ped_static, radar_support) are modes `off | observe | enforce`. Default profile:
   observe (reported, never suppress). `gated` enforces all four. An unavailable input (no radar) is `passed = null`:
   it never passes a gate and never suppresses. Gates that do not apply are omitted.
5. **Triage** (first rule wins): real_critical (vehicle bus or GT confirms) > likely_real (hard ego braking >= 4 m/s^2 for
   0.2 s, an *ego deceleration proxy*) > prediction_error (a gate fails, or a counterfactual removes the event while the
   motion check does not corroborate, or the GT side does not activate) > surrogate_sensitive > undetermined. All rule outcomes
   are recorded, not only the winner.
6. **Expectations** have a fixed precedence: default `unknown` < campaign rules `config/aeb/expectations/*.toml` < per-run
   setting < per-sequence sidecar CSV. Verdicts: PASS, FALSE_ACTIVATION, MISSED, ACTIVATED, NOT_ACTIVATED, PASS_WITH_EXTRA.
7. **Read-only on runs.** Reports go to `artifacts/aeb/<run>/<profile>_<key8>/`; the writer refuses any path inside a run bundle.
   The key covers the run signature, profile, expectation, GT mode and sequences, so a changed input never reuses a report.
8. **Vehicle-bus signals are not decoded.** No DBC / FIBEX is available; the reference decodes only ego velocity and rates.
   `commands/18_scene_probe.sh --streams [--around t]` lists raw CAN / FlexRay ids, counts, rates and payload changes so the
   owner can identify an AEB / brake signal; until then bus confirmation only works if a frame carries `vehicle_signals`.
9. **1v5r stays the default setup** (decision 0006); the lidar GT config is supported (the same code reads either run).

## Provisional, to verify on the A6000 / with the owner
Ego frame origin and axes; that object velocity is over ground in ego axes (pass B: the mismatch the motion gate showed on the
tiny synthetic fixture was a generator time-base bug, fixed; the gate and the TTC are consistent with this convention, the check
on real data stays open); every threshold in `config/aeb/default.toml`
(they are engineering starting points, not production values); the ego deceleration proxy; track ids across the model's
memory resets.

## Consequences
- The surrogate can be wrong in both directions: it can fire where production does not and stay silent where it fires. The
  report therefore lists limitations and never states a rate without its interval (Garwood; rule of three at zero events).
- Pass B (built): screening job (`jobs.aeb`: one unit per sequence; `jobs.aeb_screen`: one unit per run) and extension
  `/api/x/aeb`, aggregate over runs with rates and Poisson intervals, review queue as CSV and as a workbench session
  (`gtdebug.session` 1.0.0, bookmarks), `tools/aeb/aeb_screen.py`, 57_aeb_report.sh screening mode, and the AEB simulator tab.
  Results stay in the persistent cache and in `artifacts/aeb/`, never in a bundle; cache keys cover the run signature, the profile,
  the resolved expectations, the GT mode and the plugin identity (`surrogate/1`).

## Addendum: pass C, overnight recompute and review (2026-12-19)
- **Owner rules**: keep the tool small and modular so that new components do not weaken it. Dependencies go one way; every part registers
  only through an existing seam (recorder trigger registry, `EXTENSIONS`, job specs, the launcher `Command`); everything is off by default;
  a failing trigger, clip or recording never stops or corrupts a capture or a batch (caught, noted, next).
- **Trigger** `aeb_activation` (recorder): optional registry (`OPTIONAL_TRIGGERS`), not in the defaults. The capture side reaches the stdlib-only
  surrogate core only by path through `recorder/aeb_core.py`; the backend never imports capture (pinned in `test_aeb_isolation.py`). The recorder
  keeps all light per-frame data for the whole run and the heavy payload only in windows (documented in features/aeb_simulator.md).
- **Clips are post-processed from the bundle** (not written during capture): no extra capture code and risk, rebuildable, other durations and profiles.
  Separate artifact under `artifacts/aeb/clips`, never inside a bundle.
- **Review store**: SQLite (stdlib), `PRAGMA user_version` migrations, a newer schema is refused, upsert keeps verdict and note. Own extension
  `aeb_review` so the screening extension and the review extension do not know each other; the review tab view is a lazily imported module.
- **Overnight**: `tools/aeb/aeb_overnight.py` drives subprocesses only (capture command, report CLI); resumable by done markers; no aeb import.
- Not built, deliberately: SQL console, MP4 / ffmpeg, a second server, any new dependency.
- **Sources and frame rate (review follow-up)**: raw recordings (scene / sequence runner, 15 Hz, absolute odometry ego) are the primary screening source;
  a Loomy 15 Hz dataset is for GT-validated calibration of the surrogate; Loomy 2 Hz is not suitable for AEB timing and is flagged. Persistence and
  track age are in seconds (`min_confirm_s`, `min_track_age_s`), the ego speed is signed (reversing never activates), a median frame spacing
  above 0.25 s marks a sequence "coarse (timing approximate)" (own row, not in the headline rate unless `--include-coarse`), and every report carries
  an input-quality block. Scene captures record `ego_motion` with `source: scene_<odometry source>`.
- Still provisional: thresholds, the online trigger is a wider net than the offline report (no radar statistics, no slot origin).

