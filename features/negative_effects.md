# Regression check (negative effects)

**What it answers:** Does a variant run B (an AEB gate, a radar filter, a retrained model) hurt anything that the baseline run A got right?
Before anyone believes a gain on the issue KPI (W37, false AEB activations), this report shows what got worse elsewhere, per class, range,
static / moving and FOV sector, which objects were lost, whether the first detection came later, and whether other false-positive types grew.

**Status:** 🟡 built and tested on crafted synthetic runs (MI-T-06, object level of `docs/model_improvement/05_study_protocol.md` Phase E).
Not yet run on real recordings. Not built: mATE / mAVE, ID switches, the L-POST gates' acceptance delay and the point-level filter statistics (later).

## How to use
1. Choose **run A** (baseline) and **run B** (variant) in the header, the same pickers the Compare tab uses. Both must be runs of the same
   sequences with ground truth.
2. Open the **Regression check** tab (Results section, after Compare). It first runs a cheap check and says how many sequences and frames the
   two runs share, or why they cannot be compared (see "Refused runs").
3. Optionally type the **control set**: sequences where B must not lose a single GT track that A detects (for example the clips of normal
   pedestrians and stopped vehicles). Then press **Run check**. The report is a background job (progress shown); the result is cached by
   both runs, the thresholds, the parameters and the control set, so a repeat is instant. **Recompute** ignores the cache. **Export (Markdown)**
   writes the decision tables. A failed report shows its error and leaves **Run check** usable.
4. Read the tab top to bottom: verdict, recall table, new misses (with the control-set line), new hits, first detection, false positives.

The score threshold and match distance are the header's values (the tab sends them; the verdict card and the export print them). Backend:
`POST /api/x/negative_effects/report` `{a, b, control?, dist_thr?, score_thr?}` and `GET /api/x/negative_effects/check?a=&b=[&dist_thr=&score_thr=]`
(`backend/gtdebug_backend/ext/negative_effects.py`, package `backend/gtdebug_backend/negative_effects/`).

## What each part means
Matching is the workbench's own: `analysis.match_cached` (the greedy centre-distance matching behind `analyze_frame` and every other tab), with
the same match distance and score threshold for A and B (settings `eval.match_dist`, `eval.score_thr`, or `dist_thr` / `score_thr` in the
request). A GT object is *detected* when it is a TP in that frame. GT boxes flagged `ignore` are left out.

- **Verdict.**
  - `fail`: a class, priority-group or overall recall row is **worse**; or a single judged cell is **worse** by its Bonferroni-adjusted
    interval (below); or a **control-set GT track** is lost, degraded or late (below); or a control
    sequence could not be scanned.
  - `inconclusive` (never a pass): any other sequence failed to scan (the reason names it; **Recompute** retries, a result with errors is not
    stored in the persistent cache); control ids that are not among the compared sequences (named in the reason); a control set without any
    track to judge; no intervals (fewer than `min_sequences` common sequences); no row judgeable; an **unjudged row** ("too few" or "no
    interval") that hides a loss, named in the reason: a class / group / overall row with a drop of at least `margin` and a new miss, or a
    single cell with a real loss (net misses of at least `control_min_frames` object-frames and a drop of at least `margin`, or any drop
    in a class that has a lost or degraded GT track). Small cells with two stray misses do not block, so real runs are not inconclusive
    by default;
    more than `max_dropped_share` (0.2) of the frames of A and B not in both runs.
  - `pass`: otherwise, with the line "pass on N of M rows; K not judged (largest drop X)", the number of cells under review, and whether the
    control rule was checked (it is not when no control set was given). False-positive growth is shown beside the verdict, not part of it.
- **Recall table.** One row per cell of class x range bin x static / moving x sector (only cells with GT), plus roll-up rows per class, per
  priority group (**moving pedestrian**, **stopped in-lane vehicle**: speed below the moving threshold, in the ego-lane corridor
  `corridor_half_width_m` at its first appearance) and overall. Columns: GT objects (object-frames), recall in A and B, difference in
  percentage points, **paired 95 % bootstrap interval** of the difference (whole sequences resampled, same draw for A and B, fixed seed
  `bootstrap_seed`: same runs, same intervals; memory is capped by resampling rows in blocks). A row gets an interval only when it has at
  least `min_n` GT objects and occurs in at least `min_sequences` sequences. Status: **worse** = the whole interval is below `-margin`
  (`margin`, default 2 percentage points), **better** = above `+margin`, **within noise**, **too few** (no interval, not judged), **no
  interval**. Class, group and overall rows fail with this
  plain interval. A single cell is **worse** (fails) only when its **Bonferroni-adjusted** interval (level 1 - alpha/m, m = number of judged
  cells, shown as `ci_adj`) is also entirely below `-margin`, so a severe drop in one cell cannot be watered down in its class row; a cell
  whose plain interval is below `-margin` but whose adjusted one is not is **review** (screened, not tested: one borderline cell of dozens
  can be chance).
  - Range: bins by `negative_effects.range_bins` (default 0 / 30 / 50 / 80 / 120 m, the last is open), BEV distance of the GT centre.
  - Motion: stored GT speed at least `moving_speed_mps` (0.5) is `moving`. A label without velocity gets a speed **derived** from the track's
    centres: finite differences of the world positions (centre moved by the frame's `ego_pose`) over `timestamp_ns` (the manifest's timestamps
    when frames carry none), as the **median of differences over a window of about 1 s** (positions 0.5 to 2 s apart), so label jitter does not make static objects
    move; the track speed for the groups is the 80th percentile of these. With no pose, no timestamps, no track id, a track shorter than
    0.5 s, or a sequence whose poses are **all identity** (a placeholder, not a pose) the speed is `unknown` and no group row is built. The tab and the Markdown say how many objects used stored, derived or unknown speed.
  - Sector: `negative_effects.sector_mode` = `manifest` (the run's metric FOV sectors, e.g. `fc1`, `radar-only`; one sector `all` if none are
    declared), `quadrant` (front / left / rear / right) or `none`. Run A's sectors are used.
- **New misses / new hits.** GT objects detected in A and missed in B (and the reverse), per object-frame, with sequence, frame, class, range,
  track and links to the frame in **Compare** or **Detections** (selecting the GT object). They are information, and the lists are capped
  (`max_list`; counts complete). The **control rule counts GT tracks, not frames**: a control-set track fails when A detects it in at least
  `control_min_frames` frames (3) within `control_max_range_m` (80 m) and B never does (**lost**), when B detects it in fewer than `control_keep_share` (0.5)
  of the frames A detects it in (**degraded**: detected once is not kept), or when B first detects it more than `later_frames` (5) frames
  after A (**late**). Single-frame flicker does not fail the rule (it shows under information). The failing tracks
  are listed above the frame list. No control ids given: not checked, never a pass of that rule.
- **First detection** (only where the GT has track ids). Per GT track and run: the first frame in which the track is a TP, the delay from the
  track's first common frame (frames, and seconds when frames carry timestamps) and the range at first detection. The summary gives, per
  priority group (moving pedestrians, stopped in-lane vehicles) and per
  class: tracks, detected in A / B, lost in B, B later, median delay and range. The list shows every track B detects later or not at all.
- **False positives.** Count of FP per class over the common frames in A and B, per frame, the difference, and the flag **more FP** (at least
  `negative_effects.fp_min_delta` more and more than `fp_rel_tol` above A) or **fewer FP**.

## Refused runs
The report is refused with a message (HTTP 400) when: A and B are the same run, either run has no ground truth, the class lists differ, they
share no sequence with common frames, the two runs have different **per-run** `eval.score_thr` / `eval.match_dist` settings (one threshold must apply to both; pass it explicitly or align the settings), or the GT differs (class, ignore flag or position of any GT box in a common frame; the quick check
looks at the first common frame of up to 8 sequences, the job at every frame). Only frames both runs have are compared; the tab reports how
many were common and how many were dropped (frames or whole sequences present in one run only).

## Settings
`negative_effects.enabled` (the switch), `range_bins` (the first edge is always 0), `moving_speed_mps`, `sector_mode`, `min_n`, `min_sequences`,
`margin`, `control_min_frames`, `control_keep_share`, `later_frames`, `control_max_range_m`, `max_dropped_share`, `bootstrap_n`, `bootstrap_seed`, `ci_level`,
`corridor_half_width_m`, `max_list`, `fp_rel_tol`, `fp_min_delta` (Settings tab, group Advanced). Off:
the routes answer 404 (the root route still says `enabled: false`), the tab says so, every other tab is unchanged. A change of any setting is
a new cache key.

## Limits
- Many rows are judged at once at 95 %: one borderline "worse" row among dozens can be chance. Repeat on the held-out set before acting
  on it, and read roll-up rows next to the cells. A spread-out loss can hide in cells that are all "too few": the class and overall rows catch it.
- Recall counts object-frames; consecutive frames of one object are correlated, which is why the interval resamples sequences, not frames.
  With few sequences the interval is wide or absent.
- Speed comes from the label or is derived from track positions (needs `ego_pose` and timestamps); a noisy label track can read as moving.
  Derived speed is a magnitude only, smoothed by the 80th percentile.
- Score threshold: one threshold for both runs (the header's); a variant with a different calibration needs a separate decision.
- The control rule is a heuristic on tracks (k frames, range cap, delay limit are settings); it does not replace a look at the listed tracks.
- The row set is fixed by the cells that exist in A or B: a class absent from the GT has no row.
- First detection counts from the first common frame of the track, not from the real first appearance when a sequence starts mid-track.
- Not covered (later): mATE / mAVE, ID switches and track breaks, the acceptance delay of the L-POST gates for pedestrians who start walking,
  and the point-level view (share of GT points the filter would remove).
- Verified on crafted synthetic runs only. The tab was checked in the built-in browser on those runs; real recordings are pending.

## Tests
`tests/backend/test_negative_effects.py` (synthetic runs `tests/backend/negative_effects_helpers.py`: injected regression reviewed in exactly
one cell and failing through its roll-ups, noisy runs without a regression do not fail, identical runs pass, lost / late / short / far control
tracks, errored sequences never pass, missing control ids, unjudged drops, derived speed, per-run threshold refusal, first-detection delay, refusals, too-few cells, determinism, routes, switch),
`tests/backend/test_negative_effects_isolation.py` (one-way imports by AST, no numpy at import, fault isolation),
`tests/frontend/test_negative_effects.js` (logic, API client, mounted tab).
