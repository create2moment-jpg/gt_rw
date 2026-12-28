# AEB simulator (surrogate)

**What it answers:** When I run the model on a recording without ground truth, would an AEB activate on its predictions, and
if it does on a normal drive (where it must not), which prediction is wrong and why?

**Status:** 🟡 core, reports, CLI, Run Control command, probe stream listing, screening over many runs (job, extension, CLI)
and the **AEB simulator** tab are built and tested on synthetic runs (decision 0007). The tab's browser tests
(`tests/frontend/test_aeb.js`) pass; the tab was exercised once against a live backend on synthetic runs. Not yet checked on
real runs.

**The simulator is a surrogate** (`surrogate AEB (gtdebug), not the production AEB`). Read every result as "the model's
predictions would be critical for an AEB-like function", not as "the vehicle AEB fired".

## How to use
1. Get a run: record with `EVAL_DATA=scene` (raw `.scene`, no labels) or any exported run (GT optional).
2. Run `sh commands/57_aeb_report.sh <run>` (Run Control: "AEB simulation report (surrogate)"), or
   `python tools/aeb/aeb_report.py <run> --expect none`. Use `--expect none` / Expectation = none for a normal labelling drive:
   every activation is then a *false activation*.
3. Read `artifacts/aeb/<run>/<profile>_<key8>/report.md` (verdict table first). Also `report.json`, `events.csv`, `sequences.csv`, `report.html`.

### Screening many runs (the key report)
`sh commands/57_aeb_report.sh <run> <run> ...` or `AEB_FOLDER=<dir of runs> AEB_EXPECT=none sh commands/57_aeb_report.sh`
(Run Control: field "Folder of runs (screening)"), or `python tools/aeb/aeb_screen.py <runs...> [--folder <dir>] --expect none`.
One aggregate over all runs: hours and km, activations by stage, **false activations per hour and per km on the known-negative
sequences with a Poisson interval** (rule of three at zero events), counts by triage category, class, birth slot, FOV sector,
range, minimal suppressor and MI hint, a table per run, and the **review queue** (full brake first, then the lowest TTC; matched
activations of an `activation` expectation are not queued). Written to `artifacts/aeb/_screen/<name>_<key8>/`: `screen.json`,
`screen.md`, `screen.html`, `review_queue.csv` and `review_session.json` (a workbench session: open it in the Sessions tab, one
bookmark per queue item). A run that cannot be simulated is listed under `errors`; the others are still screened.

### The AEB simulator tab (frontend, section Investigate)
- **Screening:** pick runs (or paste ids), Profile and Expectation in the toolbar, "Screen the selected runs" (one background job,
  cached). KPI card with the surrogate label, cause breakdown bars, runs table, review queue with a **tag and a note per item**
  (stored as session bookmarks of tab `aeb`, so the Sessions tab saves them; exports: queue CSV, session JSON, Markdown, HTML).
- **Run:** verdict per sequence (missed activations and tested time have their own columns), the card **Missed activations** (click a row to open
  the frame; expected activations that could not be judged are below, with the reason), the timeline of a sequence (lanes: activation, full / partial brake, FCW, hard ego braking, bus
  signals; click a lane to open the frame), the activations table (double-click opens the event).
- **Event / frame:** the evidence card (target, origin, radar support, gates, minimal suppressor, counterfactuals, MI hint,
  triage rules, jump links to Detections, Queries at the event and at track birth, Sensor Player, FP Backtrace) and the BEV
  with the corridor, the sampled ego path and every object's predicted path with its TTC at the frame (step with -5 / -1 / +1 / +5).
- A link `#/aeb?run=..&seq=..&frame=..` (in exported reports) opens the tab with that run / sequence / frame; press "Event / frame".
- API: `/api/x/aeb/` (`ext/aeb.py`): `profiles`, `runs/{run}/report?profile=&expect=&gt=&format=json|md|csv|html`,
  `runs/{run}/events/{event_id}`, `runs/{run}/timeline/{seq}`, `runs/{run}/frames/{seq}/{i}`, `POST screen`. Report and screen are
  background jobs (202 + job, polled like the other jobs); results live in the persistent cache, never in the bundle.

Options: `--profile default|gated|evaluator_corridor` (`config/aeb/*.toml`, `extends` supported); `--expect none|unknown|activation[:t0-t1]`;
`--sidecar file.csv` (columns sequence, expect, t0_s, t1_s, note); campaign rules in `config/aeb/expectations/*.toml`
(precedence: default < campaign rules < run setting < sidecar); `--gt auto|on|off`; `--fail-on-false` (exit 1 on a false activation).

## What a report contains
Verdict per sequence; summary with false activations per hour and per km (Garwood interval); by category, class, birth slot type,
sector, range, minimal suppressor and MI hint; per activation an **evidence card**: target and history, yaw flips, origin
(slot, birth slot, sector), radar support, gate values against thresholds, counterfactuals (v = 0, yaw = heading, smoothed v;
each re-simulated on a +-3 s window), the minimal suppressor (the first gate that removes the event when enforced alone), MI hint
(hypothesis: MI-01 yaw, MI-03/04 velocity, MI-02 spray / ghost) and deep links. Hard ego braking (proxy from the ego speed
derivative) is listed, including braking without any simulated activation. Limitations are printed in every report.

Triage categories: real_critical, likely_real, ignore_region, not_judged, prediction_error, surrogate_sensitive, undetermined (rules in decision 0007).

### How an activation is judged (report version 2, `aeb/judge.py`, `aeb/classify.py`)
- **One table.** For every frame and labelled object the decision core says `critical` (the function has to brake for it now), `not_critical` or
  `unknown` with the reason: no speed, no track id, no ego motion, ignore region, or the label is missing in this frame. Every verdict is read from it.
- **Activation.** *true*: a critical label is at the place of an object that causes the activation, in a frame in which it is active (so a late
  activation is true and late). *not judged*: no such label, but one that is unknown, or no labels in these frames. Else *false*. Same place =
  centres within `classify.assoc_dist_m`, or one centre inside the other box (long trucks). All objects that cause the activation count, frame by
  frame, so a new track id or a second critical car does not change the result.
- **Expected activation.** One critical stretch of one label is one real event. It is *answered* when a true activation is active during it,
  *missed* when the function had to react and could, else *not judged* with the reason (for example the clip ends within the allowed delay
  `classify.late_tol_s`). Bus signals and an expected window for the same event are listed as its sources, not counted again.
- **Time only.** A bus signal or an expected window names no object. Without labels the activation is compared by its start time
  (`classify.match_window_s`) and marked "time"; with labels its place must be right too, also for the verdict PASS.
- **Short gaps.** One lost frame of a 15 Hz recording is no problem: a gap whose two neighbour frames are at most the persistence time apart
  (0.2 s), have nothing critical in them and leave nothing that could become critical inside the gap, counts as tested. The report says how many.
- **Coverage.** A longer gap is not tested. The verdict is for the rest and always has its tested time beside it: "PASS, tested 26.1 of 28.0 s".
  Exposure and rates count the tested time only. PASS and zeros are green only with full coverage.
- **Not testable.** NOT_TESTABLE, never PASS, and no exposure, when no stretch is long enough to react (also standing or reversing all the time),
  when a gap has something critical in the frame before or after it, when a critical object waits for its persistence because of a lost frame, or
  when an activation is expected in untested time (without a given time: anywhere in the sequence).
- **Objects without an id or a speed.** An object without a track id makes the sequence not testable when it is critical in at least one frame; an
  object that never has a speed does so when it is in the ego corridor and would be critical if it came at the highest speed of the profile
  (`ego_speed.max_m_s`).
- **Rates.** False activations per hour and km come from the known-negative sequences only, divided by their own unbroken tested time (stretches
  at least as long as the persistence). Unexpected activations next to an expected one are counted apart.
- **Missed activations** are given with the judged time: "0 in the judged 26.1 of 28.0 s". A frame without any label is not judged (an empty road
  looks the same as a gap in the labels), short gaps as above. Nor is a frame in which an ignore box could be critical (in the corridor, rule as for
  objects without a speed), or a label that has ended would be critical at its moved position (up to `classify.match_window_s` after it). "not known" means that nothing was judged. Labels at 2 Hz in a 15 Hz run are such a
  case: between them no miss could be seen. Fix: capture the run at the frame rate of the labels.
- **Bus against labels.** When a bus signal makes an activation `real_critical` and the labels make its check false, both stay and one line says it:
  "the bus braked, the labels show no reason" ("warned" for a warning only).
- **Direction of travel.** Reversing never activates. If a run has only the amount of the speed, it is not used and the report says so.
- Reports of version 1 can still be read; they carry the note "Judged by the old rule". Run the report again to get the new verdicts.

## Which data to screen with (sources and frame rate)
- **Raw recordings (scene / sequence runner) are the PRIMARY screening source**: 15 Hz, every frame (`every_n = 1`; the overnight command sets
  `EVAL_SCENE_EVERY_N=1` for `.scene` files and folders), and the ego motion is the recording's own odometry: `ego_motion` (velocity, yaw rate)
  from the reader's odometry source (`source: scene_getk`, `scene_flexray`, `scene_auto`, ...; the same EgoMotionData path as the reference loader, so no schema change).
- **Reference 15 Hz dataset**: ground-truth-validated calibration of the surrogate (true / false / missed activations with timing).
- **Reference 2 Hz**: NOT suitable for AEB timing (TTC staging and persistence need frames that are close in time). A sequence whose median frame
  spacing is above 0.25 s is flagged "coarse (timing approximate)", reported in its own row and left out of the headline false-activations per hour
  (also in the screening aggregate, the batch report and the per-night chart) unless `--include-coarse` / `include_coarse`.
- Persistence is counted in **seconds** (`persistence.min_confirm_s` 0.2: relevant for that long in consecutive frames; `min_track_age_s` 0.2), so the
  decision does not depend on the frame rate (the same motion at 15 Hz and 2 Hz activates within one frame). The old `min_frames` /
  `min_track_age_frames` keys are gone (refused by name).
- Every report has an **input quality** block (also per run in a screening): data source (scene / reference loader), ego source counts (ego_motion / rel_ego /
  ego_pose / none), median frame spacing, radar points available, and warnings (coarse frames; a reference-loader run with relative ego only). The first frame of a
  sequence in `rel_ego` (dt 0) takes the next frame's relative motion (forward difference).

## Frame and velocity convention (checked in pass B)
Object positions are in the *current* ego frame of each frame; velocities are over ground in the ego axes. The motion gate
therefore compares the position change in a dead-reckoned inertial frame (ego displacement and rotation from the ego speed and
yaw rate integrated per frame) with the reported velocity; the TTC treats the ego frame of the frame as inertial for the
horizon and uses the closing speed `(v_ego - v_obj) . line of sight`. The "23.8 vs 12.6 m/s" mismatch seen in pass A was a bug of the
synthetic generator (scene motion integrated with 0.1 s while 1v5r frames are 1/15 s apart), fixed in
`tools/synth/make_synthetic_run.py`; tests: a static and a moving object seen from a moving / turning ego pass the gate,
the same mover reported with a relative velocity fails, and the fixture's centre changes equal `(v - v_ego) * dt`. The real
convention is still to be confirmed on the A6000 (static objects must show |v| ~ 0).

## Overnight recompute and morning review (pass C)
> **Radar debug fields are opt-in here.** `EVAL_RADAR_DEBUG` defaults to off when `EVAL_AEB_CLIPS=1` (`58_aeb_overnight.sh` does not set it): with it on, every frame builds the point clouds and the recorder ring (61 frames for the default 4 s pre-window at 15 Hz) holds them as Python lists, about 14-34 MB per frame, which exceeds the default ring cap (`--recorder-max-mb`, 1024) and truncates the clips' pre-window (`pre_truncated`) at about 1 GB of memory. An explicit `EVAL_RADAR_DEBUG=1` (or a list) still works, prints a warning, and the capture warns up front when the estimated ring exceeds the cap. Packed arrays in the ring would remove the cost (follow-up, BACKLOG W40). For the radar attribute analysis record a separate, short capture without `EVAL_AEB_CLIPS`.

Goal: recompute many recordings overnight (usually raw `.scene` without GT; reference-loader runs work too), then in the morning look at every AEB
event yourself: a table across nights, a short clip per row, a verdict per event. Everything is off by default and each part works alone.

```sh
# a folder of .scene files (or a text list, one path per line; "env:K=V,...,name=x" lines add per-recording variables)
AEB_DRY_RUN=1 sh commands/58_aeb_overnight.sh /data/night_1          # list + run-time estimate, runs nothing
EVAL_CHECKPOINT_PATH=... AEB_BATCH=night_1 AEB_EXPECT=none sh commands/58_aeb_overnight.sh /data/night_1
```
- Per recording: `25_eval_capture.sh` with `EVAL_AEB_CLIPS=1` (a capture, run id `aeb_<batch>_<name>`), then `tools/aeb/aeb_report.py --review`
  (surrogate report, events into the review store, one clip per event). Failure of a recording (capture, report or a timeout,
  `AEB_TIMEOUT_MIN`; default 3 x the estimate, at least 30 min; every step runs in its own process group and a timeout kills the whole tree, so the
  GPU capture cannot outlive it) is recorded (`.failed` marker, failed row in the store) and the next one starts. A finished recording leaves
  `<out>/overnight/<batch>/state/<name>.done`; run the same command again and it resumes (`AEB_REDO=1` redoes). Progress goes to a log
  and a heartbeat line. The up-front estimate uses the measured seconds per frame of earlier batches, else `--sec-per-frame`.
- At the end: `artifacts/aeb/batches/<batch>/batch.html|csv|json` (events, false activations per hour / km of known-negative recordings,
  failed recordings). Exit code 0 = all recordings ok, 1 = some failed, 2 = bad input. Prints `GTDEBUG_AEB_OVERNIGHT {json}`.
- Needs `chmod +x` / `git update-index --chmod=+x` once for `commands/58_aeb_overnight.sh`.

### What the recorder keeps, and the trigger `aeb_activation`
The recorder (`--recorder`) keeps, for EVERY frame, the light data: frame JSON (detections, ego motion), standard tensors, no images. Only
inside trigger windows `[j - pre, j + post]` it keeps the heavy payload (camera images, full tensors). So an offline re-screening of the
whole run always works; a window only decides where there are pictures. `--trigger aeb_activation[:profile=,stage=,pre_s=,post_s=,fps=,min_score=]`
(default stage `fcw`, pre 4.0 s, post 1.5 s) runs the surrogate on the capture's own detections and ego motion and opens a window at the
first frame of a stage and at each escalation. It is opt-in (`OPTIONAL_TRIGGERS`, never in the default set); `EVAL_AEB_CLIPS=1` in
`25_eval_capture.sh` switches it on with `--image-max-px 480 --image-jpeg-quality 60`. The online trigger has no radar statistics and no
slot origin, so it is a wider net than the offline report: that is intended (it only decides where pictures are kept).
A failing trigger is caught (3 errors disable it, noted as `unavailable` in the manifest); the capture continues.

### Clips
- **Sanity clips (opt-in, off by default).** `--sanity-clips` on `tools/aeb/aeb_report.py` (Run Control: "Sanity clips of sequences without activation", `AEB_SANITY_CLIPS=1` for `57_aeb_report.sh`, one run) also builds a clip of every sequence the surrogate did NOT activate on, centred on its closest call (lowest TTC; else the highest raw stage; else the middle of the sequence), in `artifacts/aeb/clips/<run>/<key8>_sanity_<seq>/clip.html`, to see what the surrogate saw there. `--sanity-clips all` does every sequence. They are not events: never in the review store, never counted. Camera images exist only where the capture kept them (trigger windows), so a quiet sequence is usually BEV + the TTC / stage plot only.
`artifacts/aeb/clips/<run>/<key8>_<event>/clip.html` (+ `clip.json`, `thumb.jpg|png`): front camera (FC1 where present, else the first
camera) at low resolution, boxes in a top view and a 3D view, ego past and predicted path, corridor, highlighted target, and a signal strip
(ego speed / acceleration / yaw rate, target range / closing speed / TTC). One self-contained HTML file: data is JSON in a
`<script type="application/json">` (escaped), a meta CSP forbids everything but inline script / style and `data:` images, all text is set via
`textContent`. Keys: space play, arrows step, V toggles 3D. The workbench shows it in `<iframe sandbox="allow-scripts">` (no access to the workbench).
- **Capture or post-process?** Post-process from the bundle. The recorder already keeps the images in the window and the detections / ego for
  every frame; building the clip later needs no extra capture code, can be rebuilt with other durations (`--clip-pre/--clip-post/--clip-fps`)
  and for any profile, and a clip bug cannot touch a capture. There is no image library in the environment, so the stored JPEG/PNG bytes are
  embedded as they are (images over 150 KB are skipped and noted); the thumbnail is a copy of the peak frame image.
- **Import direction.** Capture never imports the backend normally. Its trigger loads the stdlib-only core of the surrogate BY PATH through one
  loader (`recorder/aeb_core.py`, alias package `gtwb_aeb`; same idea as `gtdebug_live/timing.py`; `GTDEBUG_AEB_DIR` overrides the folder). The backend
  never imports capture. `tests/backend/test_aeb_isolation.py` pins both.
- **Storage estimate.** About 1.5 - 2 MB per clip (480 px, quality 60, 10 fps, about 50 - 150 frames, base64 included); 100 events about 150 - 200 MB,
  plus the bundle images kept in windows. Clips live outside the bundle and can be deleted or rebuilt.

### Review view (AEB tab, "Review")
Reads `artifacts/aeb/review.sqlite` (stdlib `sqlite3`, versioned schema via `user_version`, upsert keyed by run + profile + event: a re-run
refreshes machine columns and keeps verdict and note). Extension `aeb_review` (`/api/x/aeb_review/`: `events`, `facets`, `keys`, `nights`, `export`,
POST `verdict`, GET `clips/<run>/<event>/<file>` only below `artifacts/aeb/clips`, traversal refused). Table with thumbnails, facet filters
with counts (night, batch, triage, target, suppressor, MI hint, run, verdict), ranges, search, sort, paging; side panel with the clip, the numbers
and verdict buttons (real / false / unsure, keys r f u, c clears) plus a note; j / k or the arrow keys step through the filtered table; CSV
export of the filtered rows; charts for false activations per hour per night and the cause breakdown. Without a store it shows an empty state.
The root is `artifacts/aeb` next to the runs folder (or `GTDEBUG_AEB_ROOT`). Disabling the extension (`aeb_review` in the extension list)
leaves everything else untouched.

### Safety and retries (review of passes A-C)
- **List files** (`env:` lines) accept only `EVAL_*` and `SPLIT_SHA`, `LOCAL_DATA_ROOT`, `MIRROR_DIR`, `MIRROR_ROOT`; `PATH`, `PYTHONPATH`, `LD_PRELOAD`, ... are refused with an
  error. A list that includes itself is refused.
- **Steps are resumable separately.** `<name>.captured` marks a complete capture: if the report failed, the next start re-runs only the report. A capture without
  that marker may have left a partial bundle (`25_eval_capture.sh` refuses an existing bundle directory), so the orchestrator removes the run directory
  `aeb_<batch>_<name>` (its own run id) before it retries; `AEB_REDO=1` redoes both steps the same way.
- **Re-reporting** a run with the same profile reconciles only the sequences that report covers (`--sequences` never touches the others and never shrinks
  the recording's exposure). An event the new report no longer finds is deleted when unreviewed; with a verdict or note it is kept as **stale** (hidden from
  the default view and all counts, facet "Stale"); an unreviewed new event of the same run, sequence, track and overlapping time window inherits its verdict
  (the stale row keeps a pointer). Review store schema 4.
  The per-night false-activation rate counts one profile at a time (the latest ingest unless `?profile=<key8>`; the chart names the profile and has a picker) and counts a recording that is in two batches
  of the same night once (its latest ingest). The review store schema is version 2 (recordings got `profile_key8`); a migration is one transaction.
- **POST routes** of `aeb` (screen) and `aeb_review` (verdict) refuse a browser request whose `Origin` is not the server's own, a non-loopback Host on a loopback
  bind and `Sec-Fetch-Site: cross-site`; requests without Origin (curl, scripts) work. "Open clip in a tab" loads the clip as a normal page of the workbench origin:
  the iframe sandbox does not apply there (an extension cannot set response headers), so the clip's meta CSP (`default-src 'none'`: no network at all) is the barrier.

## Deliberate deviations from the reference scorer
- The "centre in front of the ego" filter IS applied (a forward AEB cannot brake for what is beside or behind it); the reference's collision scorer is called with
  `filter_not_in_front=False` (`MM/.../collision/scoring.py:129`).
- A pedestrian is one circle of radius `max(length, width) / 2`; the reference uses `width / 2` (`detection.py:410`): the larger radius is the more conservative.
- The ego speed is signed (`vx`): a reversing ego (negative speed) is outside every forward speed window, so there is no forward AEB while reversing.
- A stage is held for `min_hold_s` after its last frame at that level or higher: a lower stage seen while a higher one is held gets its own hold afterwards.
- Counterfactuals: an event counts as removed only if no activation overlaps it in the variant (any target); `target_changed` says when the activation that remains is on another object.

## Limits
- Known limits of the judging:
  - an object that is on the way before a long gap and gone after it can have activated inside; only the tested time shows it;
  - an ignore box counts by its centre: a region whose centre is behind the car does not block, even if it reaches ahead;
  - an ended label is followed for `classify.match_window_s` only; later it is unknown whether the object is still there;
  - a bus signal answered by an activation that the labels refute also counts as missed;
  - an expected window that starts less than `classify.match_window_s` after the end of the recording gives MISSED, not NOT_TESTABLE;
  - new track ids in almost every frame give a warning, not NOT_TESTABLE;
  - a run whose only label boxes are ignore boxes counts as a run without labels.
- Labels are searched in all frames until the first one. Only a run without labels is read completely, once; a manifest that says "no labels" saves it.
- All thresholds are provisional; the ego frame and the velocity convention are unconfirmed on real data.
- The capture trigger `aeb_activation` still reads a detection without a velocity as standing: it is a wide net for recording, not a verdict.
- Stored review rows of older nights keep the triage and hours of the old rule until their report is built again.
- Constant speed and yaw rate over the horizon; forward objects only; no braking model.
- Vehicle-bus signals are not decoded. Find candidates with `EVAL_SCENE=<file> sh commands/18_scene_probe.sh --streams [--around <s>]`.
- Camera-versus-radar attribution of an event is not in this pass (use the What-if `drop_radar` / `radar_off` presets).
- Screening runs one unit per run; a per-sequence cache of single-run reports is not shared with it. The tab keeps tag / note in the
  open session only until it is saved in the Sessions tab. Per-sequence sidecar CSVs are CLI-only (never a UI path).
- Synthetic scenarios: `python tools/synth/aeb_scenarios.py --scenario all` (known negatives: clean, spray ghost, vegetation pedestrian,
  yaw flip, hard braking without object; positives: cut-in, stationary lead, crossing pedestrian, and the same pedestrian with lost velocity).

## Related
Decision [0007](../docs/decisions/0007-aeb-surrogate-simulator.md) (addendum: pass C), [0005](../docs/decisions/0005-raw-recording-source.md), [0006](../docs/decisions/0006-1v5r-default-setup.md);
[model improvement](../docs/model_improvement/README.md) (MI-T-07); backlog W39 / W37.
