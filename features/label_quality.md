# Label review ✅ (Insights tab, W8 step 1)

Status: available on synthetic runs with planted label defects (all suites green); not yet validated on real labels.

## What it answers
Which ground-truth boxes are probably wrong? Double labels, a class that flips inside one track, a box that suddenly grows, an object that gets a new track id mid-way, a box with nothing inside it. The review lists the suspicious boxes of a run in one table, worst first, so a person can step through them instead of hunting through frames.

## How to use
1. Open **Insights & AI**, choose a run, switch to the **Label review** view (the first load computes every check, then the table is cached per run content; the sensor-evidence check dominates on real-size data: about 5 s for 60 frames of the 370k-point `synth_real` lidar with numpy, about 33 s without numpy, about 4 s / 19 s on 3 worker processes; the study run shares the same counts).
2. The summary line says how many GT boxes fail a check and in how many frames. The reason chips show how many boxes each check flags; click chips to keep only boxes with one of those reasons. *min score* hides weak candidates (a box's score is the sum of its reason weights).
3. Click a row to read why it was flagged (the detail of every reason). Double-click or press Enter to open the box in the workbench (`#/investigation?...&gt=<id>`). *Download CSV* saves the filtered rows.
4. The same checks run as studies in **Studies > Data and label sanity** (`ds.track_class_flips`, `ds.track_size_jumps`, `ds.gt_track_breaks`, `ds.gt_no_sensor_evidence`, and `ds.suspicious_labels` for the combined table: top 5 as examples, the table in the evidence; its severity follows the boxes with a reason of weight 2 or more).

## Reading it
| Reason | Weight | Flagged box |
|---|---|---|
| `duplicate_gt` | 3 | both boxes of a same-class pair with BEV IoU > 0.5 in one frame (existing `ds.duplicate_gt` flags only the first) |
| `no_sensor_evidence` | 3 | within 60 m, at most 0 points from every raw sensor that observed it. Points count inside the box footprint (+0.2 m margin) at a height from 0.3 m above the box bottom to 0.2 m above its top, so ground returns do not count; every frame with a box in range is read (up to 120, evenly spaced beyond; the counts are computed once per run context and spread over the studies workers). Needs `s0.<sensor>.points` of a sensor in the ego / vehicle frame |
| `class_flip` | 2 | a box of a track (3+ frames) whose class differs from the track's unique majority class |
| `size_jump` | 2 | length or width changes by more than 30 % (relative to the smaller value, so growth and shrink count alike) and by more than 0.3 m against the adjacent frame of its track; the box farther from the track's median size is the one flagged |
| `size_outlier` | 1 | size more than 4 robust SDs (MAD) from the class median (existing `ds.box_size_outliers`) |
| `track_break` | 1 | first box of a track that starts 1 frame after a same-class track ended within 1.5 m. With ego poses: world frame, and the ended box is also advanced with its labelled velocity over the summed frame dts (the smaller distance counts). Without poses: the ego-frame positions as they are, no advance |
| `track_id_collision` | 1 | two boxes of one frame share a track id; class and size checks skip such tracks |
| `track_gap` | 1 | first box after missing frames inside a track (existing `ds.track_id_gaps`) |
| `velocity_inconsistent` | 1 | labelled speed differs from the position change by more than 3 m/s (existing `ds.gt_velocity_consistency`) |
| `outside_bev` | 1 | box centre outside the BEV range (existing `ds.gt_outside_bev`) |

Rows are sorted by score, then by range (nearest first). A flagged box is a candidate, not a proven error: far, small or occluded objects can legitimately have no sensor point, and `size_outlier` is noisy on classes with few boxes (it flags 5-7 % of the boxes of the clean 16-frame synthetic runs of seeds 11, 4 and 5 and 14.7 % of `synth_real`). Weight 3 and 2 reasons are the ones worth reading first; the study `ds.suspicious_labels` rates its severity by the boxes with such a strong reason and reports weak-only boxes as context.

## Limits
- Checks use only labels, ego poses and raw sensor points; no detection is used. Checks that need data the run lacks are listed as "Not checked" (`unavailable`), for example no track ids (`class_flip`, `size_jump`, `track_break`, `track_gap`, `velocity_inconsistent`) or no sensor tensors (`no_sensor_evidence`).
- Sensor evidence reads the raw points of every frame with a box in range (up to 120 frames; a longer run is sampled evenly, which can skip a short-lived ghost; parameter `max_frames`) and needs a sensor in the ego / vehicle frame with x, y (z is used when present; a sensor without z is counted by footprint only). Real objects with no point (far, small, occluded) are flagged too.
- A class flip is only reported when the track has a unique majority class; a 2-frame track cannot be judged. A track id used by two boxes of one frame is reported as `track_id_collision` and not judged.
- Track checks assume track ids are meant to be stable. With real manual labels (no velocities, ids per object) review the first rows before trusting the counts.
- The table is computed on demand and cached per run content; the study evidence keeps at most 500 rows (the route returns all).
- Not validated on real labels (no real GT with known defects is available).

## Planted defects (synthetic)
`make_synthetic_run.py --label-defects` plants one of each kind per sequence into the written `gt` only (class flip: 2-3 frames; size jump: length and width x1.6 for 2 frames; double label: 0.3 m beside a car / truck / cyclist for 2 frames; ghost box: 3 frames at a spot with no object within 8 m and no above-ground simulated sensor return (static structures, poles, radar clutter) in its footprint, checked against the simulated points of those frames; track break: one track continues under a new id). They are listed in `manifest.synthetic.label_defects` with the sequence, frame indices and GT ids. Measured on seeds 11, 4 and 5 (1 sequence, 16 frames, sensors on; 32 planted boxes) and seed 2 (2 sequences, 40 frames; 22 planted boxes): recall 100 % (every planted box is flagged with its reason, ghost boxes included), and precision of the top N rows (N = planted boxes) 100 % once rows that the clean twin run (same seed, flag off) already has are dropped. Without that drop the generator's own overlapping trucks (seed 4: 10 double-label rows in the clean twin; seed 5 has boxes without a sensor point instead) dilute the top rows. On seeds 1-5 with 2 sequences x 40 frames (10 ghosts, 30 ghost boxes) every ghost box is flagged. The tests assert recall 100 % and precision >= 80 % on those seeds.

## API
`GET /api/x/insights/labels/{run}[?limit=500&min_score=1&format=csv]` (no matching thresholds: no check uses a detection; the table is cached per run content). JSON: `{run, n_gt, n_flagged, share, n_strong, share_strong, frames_affected, by_reason, unavailable, params, min_score, limit, n_rows, truncated, rows[{seq, index, gt_id, track_id, cls, cls_name, range_m, score, reasons[{code, detail, weight}], link}]}`; `limit=0` returns all rows. `format=csv`: `text/csv` with columns `score,seq,index,gt_id,track_id,cls,range_m,reasons` (reason codes joined by `;`; all rows unless `limit` is given; text cells starting with `=`, `+`, `-`, `@`, tab or CR get a leading `'` against spreadsheet formulas, numbers are untouched; the frontend CSV does the same). Unknown run 404; bad `format`, `limit` or `min_score` 400 (checked before anything is computed).

## Tests
`tests/backend/test_label_quality.py` (planted recall and precision on 3 seeds against the clean twin, studies and severity, id collision, size-jump symmetry, runs without tracks or ego-frame sensors, CSV formula guard, route JSON / CSV / errors), `tests/synth/test_label_defects.py` (flag off byte-identical, flag on changes only `gt`, planted ids exist), `tests/frontend/test_insights.js` (row filter, CSV quoting, chips, summary, API URL), `RefactorEquivalenceTests` in `test_label_quality.py` (the four refactored studies against copies of their previous bodies on four runs), `tests/backend/test_studies.py` (all studies run on every kind of run).

## Related
- `insights_and_ai.md` (studies, findings, API of the extension), `synthetic_runs.md` (`--label-defects`)
- `backend/gtdebug_backend/studies/labels.py` (the checks), `backend/gtdebug_backend/ext/insights.py` (route), `tools/synth/label_defects_synth.py`
