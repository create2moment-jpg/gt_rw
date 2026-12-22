# Improvements after the concept review (2026-12-22)

An external review criticised the concept, three independent checks tried to refute it on the code, the real sample and
synthetic scenes, and this plan is what remained. Status: adopted with the defaults of the last table (owner: "go with the
defaults"); every default can be changed later.

**Changed against the plan below:** `confirmed_by_points` STAYS (owner request 2026-12-22: points in the box although no
camera sees it); so `object_visibility` keeps `object_lidar` and `object_radar` in its needs. Everything said below about removing
it does not apply.

**Evidence tags**
- [S] = I ran it on the 2-recording sample.
- [Sim] = my own synthetic check.
- [R] = taken from the review, not re-checked.
- [30s?] = open for real 30 s recordings.


**Five corrections to the review**
1. **Half of the "unknown lane" is a query problem.** `lane_rel=0 AND x_m BETWEEN 0 AND 60` gives 54 unknown. With `road_place='lane' AND` in front it gives 27, with the same 8 hits [S]. No new column is needed. With the path extension it falls to 18 unknown and 16 hits [S, prototype].
2. **Feeding the entry logic "whatever the heading" (P7) would report every crossing car as a cut-in.** Fix: the state follows the offset, but True is reported only while `road_place='lane'`.
3. **A fixed "NULL below 15-20 m or abeam" (V7) is not safe.** At 35 m/s, 20 m away and 20 deg bearing the error is still 3.9 m/s [Sim]. Use an error bound instead (A3).
4. **`pred_lane_rel` in table `prediction` contradicts DR-08.** The ego path belongs to the dataset version, so path facts of predictions belong to the match set.
5. **One match at the lowest score is enough for all thresholds.** Filtering its pairs by score gave the same pairs as matching again in 3000 of 3000 random frames [Sim, highest score first, no equal scores]. This makes D6 cheap.

---

## A. Stored facts: change now

### A1. Split `object_motion` (v3 -> v4) and new group `object_path` (v1)
- Keep the name `object_motion` for the speed part, so `object_radar` and all speed queries stay valid.
- **`object_motion` keeps:** `motion_status, vx_m_s, vy_m_s, speed_m_s, turn_rate_deg_s`, parameter `max_gap_s`.
- **`object_path`:** needs `("object","object_motion")`, sensors `("ego",)`. It takes all other columns and parameters. The joined view `objects` keeps the same column names.
- **Effect:** a lane rule change no longer recomputes radar.

New columns:

| Column | Type | Definition | Unknown |
|---|---|---|---|
| `path_beyond_m` | real, m, trust C | 0 = foot point on the driven path; > 0 = metres beyond its end, on the extension | no path value |
| `path_distance_m` | real, m, trust B | arc length of the object minus arc length of ego at this frame; negative = behind. Ego's arc must include the rest since the last kept point | same |

**Extension (replaces "never extended"):**
- Project onto the driven path first, exactly as today. Only if that returns None, try the extension at the end, then the one at the start. So no existing value can change.
- Shape: from the last pose, along ego yaw, with constant curvature = yaw change divided by distance to the nearest earlier pose at least 1 m away.
- Length: `max(12, min(60, 1.5 s * v, 10 deg / |curvature|))` metres.
- `v` comes from the last two **positions**, not from `ego.speed_m_s` (0 in the synthetic test scenes).
- `v < 0.5 m/s`, or ego never moved: straight, 12 m both ways.
- Start of the recording: the same, mirrored.
- `path_status` is `ok` on the extension and `out_of_path` beyond it.
- Parameters: `extend_time_s=1.5, extend_min_m=12, extend_max_m=60, extend_turn_deg=10`. All four 0 = off (old behaviour).

Why these numbers:
- The 10 deg limit replaces the review's special case for R < 100 m.
- Wrong lane among covered objects [Sim, assumed road mix]: motorway 0 %, rural 0.1 %, urban 4.0 % (3.3 % with a 10 m minimum, within noise).
- Standing ego, straight line of 10 / 12 / 15 m: 3.5 / 3.8 / 4.6 % wrong. 12 m is chosen because the centre of a standing lead car is about 8-10.5 m from the rear axle (estimate). A standing truck ahead would stay unknown, so the near end of the box decides and not its centre (changed at the review of the code).
- Sample: 58 rows driven (unchanged), 48 newly known, 131 still unknown [S].

**`entered_ego_lane(_s)`, new rule:**
- State follows `path_offset_m` of the driven path only, for every heading.
- True only if the row has `road_place='lane'` and the state says "came from the next lane".
- `across` or `beside` with a known path: False (known no; was NULL).
- `path_beyond_m > 0`: NULL.

**`direction`, hysteresis per track:** `standing_stop_m_s=0.3`, `standing_start_m_s=0.7`; first frame of a track: below 0.5 is standing. A frame without speed keeps the state and gives NULL. The numbers rest on 6 tracks [R].

**Tests by hand** (`STRAIGHT`: ego 0-50 m, 10 m/s, so the extension is 15 m):

| Case | Expected |
|---|---|
| Object x=55, y=3.5 at frame 8 | ok, lane 1, beyond 5, distance 15 |
| Object x=-10 | ok, lane 0, beyond 10 |
| Object x=70 | out_of_path |
| Frame 2 (ego x=10), object x=25 | `path_distance_m` 15 |
| Existing curve R=50, frame 0, inner object | `path_distance_m` 39.26 ±0.2 while `x_m` is 32.88 |
| Same curve cut at frame 9, object 10 m of arc further, 3.5 m left | length 12, offset 3.50 ±0.01, beyond 10 ±0.05 |
| Ego stands 5 frames, lead x=10 / x=14 | lane 0, beyond 10 / out_of_path |
| Pull-out, y = 4, 3.5, 2.5, 1.2, 0.4, 0, 0, 0 at 0.5 s, turned > 30 deg in frames 0-4 | False x5, then True with 1.0, 1.5, 2.0 s |
| Crossing car, y = -8, -4, -1, 1, 4, 8, 12, 16 | never True |
| Speeds .59 .67 .58 .40 .32 .61 | never standing |
| Speeds 0 .4 .6 .8 .6 .35 .25 .6 | standing in frames 0-2 and 6-7 |
| Any scene, extension off or on | rows with `path_beyond_m=0` identical |

Old expectations to change: `test_lane.py` tests `test_straight_road…` (55 m, -10 m and -5 m rows) and `test_ego_standing_gives_no_path`.

### A2. `object_history` v2 -> v3, `object_visibility` v1 -> v2
**Visibility**
- Remove the class value `hidden_by_other` with its parameters. The 15 affected rows (2 tracks) become `visible` [S]; the review shows the signal is always "blocked" at long range.
- `lidar_blocked_share` stays in `object_lidar` for whoever wants it.
- Document: `visible` = "not hidden by a **labelled** box".
- Remove `confirmed_by_points`. In SQL: `lidar_points>=5 OR radar_points_moved>=3`.
- The group then needs only `object` and `object_camera`.

**History**
- Remove `seen_again(_s)`: one stray point decides it.
- Keep `seen_by`, because M-30 (MUST) asks for it.
- Add, needs `object_visibility`:

| Column | Type | Definition |
|---|---|---|
| `camera_again` | bool | camera sees it now, after it was seen before and then hidden by traffic |
| `camera_again_s` | real, s | time since it became visible again; empty if not |
| `camera_gap_s` | real, s | first hidden frame to first visible frame; empty if not |

- States: hidden = `hidden_by_traffic_share >= 0.8`; seen = `<= 0.5`; in between = no change.
- `outside_image_share >= 0.9` or NULL: skipped, neither starts nor ends a gap. `camera_again` is NULL in frames with unknown camera view.
- No minimum gap in the fact; the query filters `camera_gap_s`.
- Test: share 0, 0, 1, 1, 1, .7, 0, 0 at 0.5 s gives True in frames 6 and 7, `camera_again_s` 0 / 0.5, gap 2.0. A track that starts hidden: never True. A gap outside the view: never True.
- Sample: 0 such events [S], so usefulness is unproven [30s?].

### A3. `object_radar` v2 -> v3
- `radar_speed_diff_m_s` is NULL when `|vx*y - vy*x| / d * radar_offset_m / d > max_view_error_m_s`, with `d` = distance. Defaults 6.0 m and 1.0 m/s.
- The bound was at or above the true error in most checked cases for 15 and 35 m/s; at 45 deg it is about 10 % too low, straight ahead below 1 m/s [Sim].
- Sample: all 210 values stay [S].
- Test: truck at (0, 3.5), 25 m/s: NULL. Car at (30, 0), 25 m/s: value.

### A4. Queries and documents
- **Rule for questions:** never use `lane_rel` without `road_place='lane' AND`. Applies to starter questions 1, 2, 3, 9 and README query 1.
- **Question 5** (crossing pedestrians): use `speed_m_s>=0.5 AND abs(vy_m_s)>abs(vx_m_s)`. Same 45/135 deg rule in car axes, needs no path, works while ego stands.
- **Question 8:** `camera_again AND camera_gap_s>=0.5`.
- **Question 3:** `path_distance_m BETWEEN 0 AND 80` instead of `x_m`.
- **Far, small objects:** `height_m/distance_m*57.3` (degrees).
- **Doubtful `label_occlusion`:** README query 4 already does it (1 track, 5 rows [S]).
- **New decision records:** DR-26 (extension, replaces that part of DR-23), DR-27 (visibility and history, changes DR-24), DR-28 (path facts of predictions), DR-29 (statistics, changes DR-12).
- Old and new dataset versions cannot be combined (DR-25), so rebuild stores.

---

## B. Predictions and matching (contract S2.1)

**`prediction`:** as drafted, but **without** `pred_lane_rel`. No label or path information in it.

**New table `prediction_path`** (part of the match set, key `match_set_id` + `prediction_key`):

`pred_path_status` (ok, out_of_path, no_sensor, not_computed when no frame is linked), `pred_path_offset_m`, `pred_path_distance_m`, `pred_path_beyond_m`, `pred_road_place`, `pred_lane_rel`, `pred_in_ego_path`

- Same pure function in `_path.py` as `object_path`, fed from the stored `frame` table (`ego_x_m, ego_y_m, ego_yaw_deg`). No raw data needed: offsets differ by at most 0.07 m from the stored ones [S].
- Test: a prediction equal to a label gives the same values within 0.1 m.

**`match`**
- Match **once** at the run's `score_min` and keep the pairs. `rule_score_min` only sets `result`. Any other threshold is a filter: pair with score >= t = hit; label with a pair below t = `below_score`; no pair = miss.
- Add `vx_error_m_s`. `yaw_error_deg` becomes signed, prediction minus label, in [-180, 180); measures use `abs()`. Keep `speed_error_m_s` and `vy_error_m_s`.
- Test: label +10, prediction -10 m/s gives `vx_error` -20, `speed_error` 0. Label 170 deg, prediction -170 deg gives +20.
- History (previous result, frames since last hit, track switch) is a **view** over evaluated frames only, not a table.

**Question 7:** `pred_in_ego_path AND pred_path_distance_m BETWEEN 0 AND 60`. It also finds false pedestrians.

**`answer`:** add `value_if_unknown_low`, `value_if_unknown_high`, `extended_share`.
- Low for recall: unknown misses counted in, unknown hits left out. High: the reverse.
- Test: 8 hits, 2 misses, unknown 1 hit and 1 miss: 0.80, low 8/11 = 0.727, high 9/11 = 0.818.

**Smallest slice**
- Reader `project_parquet`, matcher `greedy_center_bev`, commands `add-run`, `match`, `ask`.
- `ask` runs fixed SQL files for questions 3, 2, 7.
- Synthetic predictions first; real ones only on the target (no checkpoint here [R]).

---

## C. Statistics rules
1. Intervals and gates: paired bootstrap over **recordings** only, same draws for both runs, seed stored.
2. Fewer than 20 recordings **with matching objects**: `enough_data=false`, no interval, no gate. The 2-recording sample never gives an interval.
3. Wilson and McNemar only in the parity test against `evidence/`, never in an answer.
4. Always report two operating points: (a) release threshold per class = "is this release good"; (b) equal false alarms per hour = "is the model better". Recompute (b) inside every draw.
5. `false_per_hour` = false **episodes** per evaluated hour.
   - Episode: same `pred_track_id`, gaps up to 1.0 s bridged, counted in its first frame. Without track id: NULL.
   - Hours: evaluated labelled frames x median `gap_s` of the recording.
   - Show false frames and longest duration beside it.
   - Test: one id false in frames 1, 2, 4, 9 at 0.5 s = 2 episodes.
6. Every answer shows `unknown_share` and `extended_share`. Lane answers are also split by distance and ego speed.
7. Gates use only `path_beyond_m=0` until the extension is checked on 30 s recordings.
8. Never quote 75 % unknown as an expected rate; it comes from 4.2 s recordings. Expected for full recordings: about 10 % within 40 m at 15 m/s [R, 30s?].

---

## D. Delete or postpone

| Delete now | Postpone |
|---|---|
| `hidden_by_other`, `confirmed_by_points`, `seen_again(_s)` | derived runs (leave the 2 nullable columns, build nothing) |
| `pred_lane_rel` in `prediction` | answer cache (M-53), question grammar, more matchers |
| | radar speed per point: needs radar positions |
| | points in false boxes: on demand after the first slice, port the `evidence/` columns |
| | `radar_again`: decide on 30 s data |

- Mark Spark views "untested on Spark" in README.
- Archive `concept/` except `PLAN_W47.md` and `ERROR_BUDGET.md`. Four documents link there; fix the links.

---

## E. Not adopted

| Review point | Why not |
|---|---|
| Direction fallback with source column (P4) | `vx_m_s, vy_m_s` already answer it in SQL; the extension covers 15 of 22 near moving rows [S] |
| `path_source` text column | `path_beyond_m` says it with one column |
| `ego_reaches_in_s` (V9) | `path_distance_m / ego_speed_m_s` is enough for a filter |
| Box height in pixels (V5) | same information as height/distance for one camera; revisit when the 1v5r crops are known (S1.6) |
| `lidar_confirmed`, `radar_confirmed` (V6) | one comparison in SQL |
| Smaller occluder boxes (V3) | review refuted it |
| One box per radar point, class margins (V8) | affects about 2 % of points, mostly one pedestrian pair [R]; document as a limit |
| Ray counts for `hidden_by_other` (V2) | class removed |
| Removing level registry and API ranges (D7) | removal costs more than it saves |
| Stored match history (D5) | view is enough |

---

## F. Order of work

| Step | What | Size | Only these files | Parallel |
|---|---|---|---|---|
| 0 | Owner answers 1-3 below | - | - | first |
| 1a | A1 path split and extension | L | `facts/_path.py, object_motion.py, object_path.py`; `tests/test_lane.py, helpers.py` | yes |
| 1b | A3 radar | S | `facts/object_radar.py`; `tests/test_facts.py` | yes |
| 1c | A2 visibility, then history | M | `facts/object_visibility.py, object_history.py`; `tests/test_visibility.py, test_history.py` | yes |
| 1d | S2.1 contract text (B, C) | M | new page `design/RUNS_AND_MATCH.md` | yes |
| 2 | Integration by **one** person | M | see below | no |
| 3 | Rebuild sample, compare | S | none | after 2 |
| 4a | Reader `project_parquet` | M | new reader file and test | after 2 |
| 4b | Matcher and match core | M | new files | parallel to 4a |
| 4c | `add-run`, `match`, `ask` with 3 SQL files | M | `app.py, cli.py`, JSON schemas | after 4a and 4b |
| 5 | Bootstrap, operating points | M | new file | parallel to 4c |

**Step 2 files:** `default.toml`, `MODULE_INTERFACE.md`, `DECISIONS.md`, `DESIGN.md` (diagram), `README.md`, `IMPLEMENTATION_CARDS.md`, `tests/fact_sources.py` and `.json` (`_path.py` now belongs to `object_path`), group lists in `test_schema, test_store, test_storage, test_combine, test_objects_view`, and `sensor_state_loomy/tests/test_loomy_real.py`.

**Rule for 1a-1c:** `default.toml` must list every parameter (`test_config.py`). Each part changes its own section only locally and hands the text to step 2.

**Danger zones:** 1d, 4b, 4c and 5 need review before merge.

**Acceptance of step 3 on the sample**
- 237 objects; path rows 58 driven / 48 extended / 131 out_of_path.
- The 58 driven rows: offset, `lane_rel`, `road_place`, `in_ego_path` identical to before.
- Radar and lidar counts identical.
- Changing `lane_width_m` recomputes only `object_path`.

**On the target (30 s recordings), before gates may use extended rows:** cut long recordings in the middle, extend, compare with the real path. Accept at most 2 % wrong lane per ego speed band (proposed limit).

---

## Only the owner can decide

| # | Question | Default |
|---|---|---|
| 1 | DR-23 says the path is never extended. Allow it, marked by `path_beyond_m`? | yes, but not for gates |
| 2 | Remove `hidden_by_other`, `confirmed_by_points`, `seen_again` (changes DR-24 and question 8)? | yes |
| 3 | M-52 (MUST) asks for McNemar and M-50 for Wilson. Replace both by the bootstrap over recordings? | yes |
| 4 | `MATCHING.md` calls "2 m, per class" the judge of a release. The official score averages AP over 0.5, 1, 2 and 4 m (checked in the config) and adds attributes and tracking. Keep 2 m only as our question rule? | yes; M-35 then needs the full definition |
| 5 | Release score threshold per class. The configs hold none [R] | no gate until given |
| 6 | Which false-alarm rate is "equal"? | rate of the baseline at its release threshold |
| 7 | Save predictions down to score 0.05 instead of 0.3 [R]; larger files | yes |
| 8 | Conclusions from manual labels only? | yes, automatic labels shown separately |
| 9 | Archive `concept/`? | yes |

**To ask other teams:** real radar mounting positions; what `label_occlusion = 0` means and from which sensor it is judged (today's assumption: lidar view).
