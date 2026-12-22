# sensor_state: implementation cards

**How work is split (owner, 2026-12-21):** Opus writes the design, the contracts and the tests that pin them; **GitHub Copilot implements the cards on the target**
and adapts them to what it finds there. Same rules as gt_rw's [PLUGIN_MIGRATION_PLAN](../../roadmap/PLUGIN_MIGRATION_PLAN.md):

- **Copilot**: the card is the spec. Follow it, add the listed tests, keep every suite green.
- **Copilot + review**: Copilot implements; Opus or the owner reviews the diff line by line before merge.
- **Opus**: contracts and danger zones (below). Copilot may prepare, not merge.

**Danger zones of the module** (always Opus or review): keys (`core/keys`), the fact contract and level registry, the store layout and manifests, the plug-in API,
the CLI contract and its JSON Schemas, the question SQL guard, statistics. Changing any of them needs a new decision record in
[DECISIONS.md](../../modules/sensor_state/docs/DECISIONS.md).

**Every card** names its spec, touches only the files it lists, adds the tests it lists, and keeps these rules: unknown is NULL, never 0; no location, street, city
or vehicle number anywhere; no machine paths; supplier names only in the supplier plug-in packages; a changed calculation raises the fact group's version.

**Order:** phases in order; cards inside a phase are independent unless "after" says otherwise. **Status:** ✅ done · 🟡 in progress · ⬜ to do · ⛔ blocked

## Phase S0: contract skeleton (Opus)

| Card | What | Spec | Status |
|---|---|---|---|
| S0.1 | Part 1: facts from Loomy and synthetic data, config layers, CLI | MODULE_INTERFACE §4, DESIGN §2-5 | ✅ `86d39ef` |
| S0.2 | Configurable storage, review fixes | DESIGN §5a | ✅ WIP `5c5ed94` |
| S0.3 | **Part 1b:** layout per (fact group, recording), resume, workers, 128-bit keys with label set and clock, `compute(ctx)`, level registry, spine in the core, separate versions, plug-in API + Loomy plug-in package, CLI contract (`capabilities`, `--result-file`, JSON Schemas) | DR-01 to DR-07, DR-14, DR-16 to DR-18 | ✅ 2026-12-21: 152 + 24 tests, real-sample numbers unchanged; open: mirror read only tested on a synthetic layout, `--workers` not tested through the CLI, fact-source hash covers only the fact module and its two helpers |
| S0.4 | Module agent instructions (`modules/sensor_state/AGENTS.md`) and the agents and skills ([agents and skills](../../docs/runbooks/AGENTS_AND_SKILLS.md)) updated to the final names of S0.3 | this page | ✅ agents and skills for all of gt_rw (`docs/runbooks/AGENTS_AND_SKILLS.md`); module instructions in `modules/sensor_state/AGENTS.md` |

## Phase S1: the facts of version 1

| Card | Who | What | Acceptance |
|---|---|---|---|
| S1.1 | Copilot + review | **Lane and direction** (M-30a): driven path from ego motion, `path_offset_m`, `heading_to_path_deg`, `lane_rel`, `direction`, `entered_ego_lane(_s)`; `out_of_path` beyond the end of the path and its extension (group `object_path`, since DR-27 / improvements A1) | synthetic scenes with hand values (straight, curve, oncoming, cut-in); 20 real scenes checked by eye, list in `status/` <br>**Status:** ✅ 2026-12-22 the group `object_path` v1 (split from `object_motion` v4) with the path extension, `path_distance_m`, `path_beyond_m`, the new entry rule and the standing hysteresis, DR-27, hand values of IMPROVEMENTS A1 pinned in `tests/test_lane.py`; the geometry is one pure function `facts/_path.py: path_facts` that predicted boxes use as well. Before that: built on synthetic scenes with hand values (straight, curve, oncoming, crossing, standing, cut-in with jitter, behind ego, beyond the path end, ego standing, loop/U-turn, missing ego samples), DR-23. ⬜ open: the 20 real scenes by eye (needs real data on the target) |
| S1.2 | Copilot | **History** (`object_history`): track age, gap, `seen_by`, `camera_again`, `camera_again_s`, `camera_gap_s` | synthetic track with a gap; unknown when one sensor is missing <br>**Status:** ✅ 2026-12-22 (`object_history` v3, DR-28: `seen_again(_s)` removed; `camera_again` from `hidden_by_traffic_share`, needs `object_camera` and `object_visibility`; hand values of improvements A2 tested; zero such events on the 2-recording sample, so usefulness is open for 30 s recordings) |
| S1.3 | Copilot + review | **Camera view** (`object_camera`): cameras whose image holds the centre, share outside the image; reader delivers calibration | synthetic camera; real sample: front objects seen by the front camera <br>**Status:** ✅ 2026-12-22 pinhole, cylinder and deformed cylinder; the Loomy reader delivers the calibration of 5 cameras (same values as gt_rw's direct reader; 48,131 points projected, no difference in "inside the image"). Real sample: front objects are seen by the front camera, boxes sit on the cars in one frame checked by eye |
| S1.8 | Copilot + review | **Visibility** (`object_visibility`, experimental): outside the view vs hidden by a labelled box, `confirmed_by_points`, comparison with the labellers' `label_occlusion`; camera choice and field-of-view fallback | hand-value scenes (behind a truck, half, truck behind car, two occluders, farther occluder, outside view with and without points, no lidar, no camera, automatic labels). **Status:** ✅ 2026-12-22 on synthetic data, DR-24; in the default list. v2 (DR-28): the class `hidden_by_other` is removed, `visible` means "not hidden by a labelled box", `confirmed_by_points` stays. Real sample: a car behind the lead car and one of two pedestrians side by side are found hidden, one frame checked by eye. ⬜ open: more scenes by eye; the exact view of the 1v5r image crops (S1.6)
| S1.9 | Copilot + review | **Appendable state** (`combine`, `build --append`, `--from-store`): union of dataset versions as a new manifest, same id as one build of everything, refusals that name the difference, `--prefer`, copy with hash check | hand-value tests (union equals one build in every table row and id, any order, crash before the manifest, damaged source file, DuckDB views, gc, validate, failed recordings). Also `views` writes the ready-joined view `objects` (every object-level group and frame, recording, track, from the manifest and the level registry; README has 5 executed example queries). **Status:** ✅ 2026-12-22, DR-25, CLI contract 1.1 |
| S1.10 | Copilot + review | **Scale: 1000 recordings (about 40 frames, 50 objects) and a layout for more** (M-40, M-40a, M-41): `compact` (read-optimised copy, derived, `views` uses it when complete), workers that can be ended (timeout, crash, retry once alone, Ctrl+C, recycle, thread budget, `--workers auto`), `build --shard I/N`, catalog and combine without per-recording calls, decode and lidar/radar speed with unchanged values, `tests/scale.py` | views with and without compact give the same rows; a recording that dies or hangs does not stop the build; N shards combined equal one build; every stored value of the real sample unchanged. **Status:** ✅ 2026-12-22, DR-26, CLI contract 1.2 (numbers: DESIGN 5b, M-40/M-41). ⬜ open: run on Linux (spawn, SIGINT, free memory), full test set on the target |
| S1.4 | Copilot | Recording metadata complete (all allowed Loomy fields, `mixed` rule); per-second metadata as level `second` when the stream exists | field list test; privacy test still clean | <br>**Status:** per-second part ✅ 2026-12-22 (slice 3, part 8): group `frame_scene` v1 (DR-33), reader method `scene_seconds` (Loomy: stream `scene_metadata` when `streams_info` lists it; no level `second`, one row per frame instead), clock check Unix against TAI, `*_in_s` / `*_ago_s` for roundabout, intersection, ramp, tunnel. Tested with a made-up table in the documented schema and with the synthetic scene `--data roundabout`; the real sample has no such stream and builds without it. Open until real data: whether the clock check decides, how long the stream really is [S]
| S1.5 | Copilot + review | Speed: decoded point cache in the Loomy plug-in; measure seconds per frame with 1, 4, 8 workers | M-40 on the full test set on the target: one night |
| S1.6 | Copilot | Data check I-2 on 1v5r data: label set, track ids, clock; profile `1v5r` filled with real values. *GT sample: label time = lidar time within 4.3 ms, camera/radar/ego 8-12.5 ms earlier; default clock stays the label stream* | report in `status/` |
| S1.7 | Copilot | **Target trial** ([TARGET_TRIAL.md](TARGET_TRIAL.md)): build on a mirrored subset of the test set, `--workers 8`, unknown shares, 20 objects by eye, timing for the full set | status note with the numbers |

## Phase S2: runs and matching

| Card | Who | What | Acceptance |
|---|---|---|---|
| S2.1 | **Opus** (built, [RUNS_AND_MATCH.md](design/RUNS_AND_MATCH.md)) | Run, match set and rule contract: tables of interface §5, commit units, rule TOML, matching strategy plug-in API, `add-run`, `match` | contract tests; DR-08 to DR-11 <br>**Appendable like the facts (DR-25):** a prediction run = the set of recordings with the same model, settings and limits; a run must be extendable with more recordings and combinable by the same rules |
| S2.2 | Copilot (built, tests in `test_runs.py`) | Prediction reader `project_parquet` (the project's prediction saver: quaternion to yaw, empty frames, limits from its manifest) | fixture written with the saver's schema; refuses recording names |
| S2.3 | Copilot | Prediction reader `gt_rw_bundle` (looks `split_hash` up) | gt_rw synthetic bundle |
| S2.4 | Copilot + review (built: numpy `greedy_center_bev`, parity with `_match_boxes` on 10 000 random frames; `evidence/` parity still open) | Strategy `greedy_center_bev` with **parity to gt_rw `evidence/`** (strict `<`, score limit, ignore regions, `below_score`) | same results as `evidence/` on synthetic data, status by status |
| S2.6 | built | Matcher port with shared contract tests, adapter package `sensor_state_project_match` (off by default, skips with a reason where the project's function cannot be loaded) | `check_matcher` passes for `greedy_center_bev` and the adapter with a stand-in |
| S2.5 | Opus | Official score reproduced (M-35) | ⛔ I-4: which score |

## Phase S3: questions and answers

| Card | Who | What | Acceptance |
|---|---|---|---|
| S3.1 | **Opus** | Question file, SQL guard (DR-13), three-valued "who", views per question | guard tests incl. injections; same answers on DuckDB and the Spark dialect text |
| S3.2 | **Opus** | Measure API (statistics per recording + `combine`), bootstrap by recording, paired comparison, McNemar, seed (DR-12) | known examples; Wilson and McNemar equal to `evidence/` |
| S3.3 | Copilot | Built-in measures of interface §6, one file each | a hand-calculated test per measure |
| S3.4 | Copilot + review (`ask` for q1, q2, q3, q7 built; answer units with `--save`; example scenes and links open) | `ask`, answer tables, example scenes, scene links by template (IF-13: gt_rw Player, Loomy Browser) | second ask does no matching (M-53) |
| S3.5 | Copilot + owner | The 10 starter questions as files | hand count on 2 sequences gives the same numbers |

## Phase S4: hosts

| Card | Who | What | Acceptance |
|---|---|---|---|
| S4.1 | Opus (design) + Copilot | gt_rw plug-in: decision record, manifest in `integrations/`, process bridge like Model Forensic, tab with answers and scene links | gt_rw contract test against the module's JSON Schemas; gt_rw suites green |
| S4.2 | Copilot + review | Project host: one call after an evaluation, as a change set in `integration_package/changesets/` | dry run on the target |
| S4.3 | Copilot | `views` + a small notebook helper | DuckDB example notebook on the synthetic store |

## Phase S5: takeover of gt_rw `evidence/` (M-63)

| Card | Who | What | Acceptance |
|---|---|---|---|
| S5.1 | **Opus** | Parity harness: every `evidence/` function (materialize, query, cohort-eval, forensics, validate, schema, list, routes, tab) against its replacement on synthetic data | harness runs in gt_rw |
| S5.2… | Copilot + review | One card per function, switched only when its parity test passes | parity green; old function removed in the same card |

## Later (interfaces reserved in [BIG_PICTURE.md](BIG_PICTURE.md))

| Card | Interface | First step (who) |
|---|---|---|
| L1 | IF-02 external facts (behaviour team scenarios) | interface spec (Opus), then importer (Copilot) |
| L2 | IF-04 human judgements | annotation file spec (Opus) |
| L3 | IF-14 hand-over to Model Forensic | spec with the MF owner (Opus) |
| L4 | IF-15 data selection export | format agreed with Loomy dataset creation (Opus) |
| L5 | IF-16 Databricks, IF-17 shared service | ⛔ U-02, U-05 |
| L6 | IF-18 into the standard evaluation | after release gates (D7) |
| L7 | Pain-point report, what-if, improvement finder, gates (D3, D3b, D3c, D7) | design per item (Opus), measures and reports (Copilot) |

## What Copilot gets with every card
1. The card, and the documents it names as spec.
2. `modules/sensor_state/AGENTS.md` (S0.4) and the agent `gtrw-implementer` with its skills (`gtrw-implement-card`, `gtrw-verify`, `sensor-state-*`): rules, danger zones, how to run tests.
3. Executable contracts: the architecture test, JSON Schemas, contract tests, the synthetic reader with hand-calculated scenes. **When prose and a test disagree,
   the test wins; when a test seems wrong, ask instead of changing it.**
