# sensor_state

Computes, once per dataset, **facts about every labelled object**: what was there and what each sensor could see
(radar points, lidar points, speed from the track, ...). The result is a folder of Parquet tables with a manifest.
Unknown values stay empty; they are never written as 0 or "no".

Part 1 of the module: the fact groups `recording`, `frame`, `object`, `track` (the spine, made by the core),
`object_motion` (speed), `object_path` (lane estimate, direction), `object_radar`, `object_lidar`, `object_camera`, `object_history`,
the experimental `object_visibility`, `frame_scene` (facts per second of the scene: highway, ramp, tunnel, intersection, roundabout and "seconds until / since the next roundabout", DR-33), the facts per sensor `object_camera_part`, `object_radar_point`, `recording_sensors`, `frame_radar`, `frame_camera` (DR-34), the object store, and the commands below. The core knows no dataset format: a dataset reader comes
from a plug-in package (see "Plug-ins"); the reader `synthetic` (small scenes made in code) is built in.
Predictions and matching (`add-run`, `match`, `ask`; see "Predictions, matching, questions" below) are built; the generic question files and all ten starter questions are not.
  The clock check needs changes of speed. When most recordings agree on one `clock_shift_s`, set it for all: `--set 'facts.frame_scene.clock_shift="37"'` (then steady motorway driving is covered too).

Needs Python 3.12 or newer, `numpy`, `pyarrow`, `duckdb`. Nothing else, no network.

## Use

```
python -m sensor_state capabilities --json
python -m sensor_state doctor   --json [--plugin NAME] [--reader NAME --data <folder> [--recordings]]
python -m sensor_state build    --reader NAME --data <folder> --out <store> [--plugin NAME] [--profile P] [--workers 4|auto] [--shard I/N] [--set facts.object_radar.margin_m=0.3] [--dry-run]
python -m sensor_state list     --store <store> [--version ID] [--item ID] [--readme] [--json]
python -m sensor_state schema   --json
python -m sensor_state validate --store <store> [--version ID] --json
python -m sensor_state combine  --store <store> --versions A B ...
python -m sensor_state link     --store <results folder> --base <store> [--dataset-version ID|latest]
python -m sensor_state take-run --from <store> --run RUN --store <results folder> [--base <store>]
python -m sensor_state label    --store <store> --run RUN [--training-run ID --checkpoint-name FILE] [--tag TEXT ...] [--remark TEXT]
python -m sensor_state match    --store <store> --run RUN --evaluation-range 100 [--evaluation-range Pedestrian=60 ...]   # judge a run only up to this distance, as its project does (DR-45); no GPU
python -m sensor_state match    --store <store> --run RUN --evaluation-grid -96 192 -48 48   # and only with the labels its project loads (x min max, y min max, m)
python -m sensor_state match    --store <store> --to-compare MATCH_SET --evaluation-range 40   # only to compare it with a run of a smaller range; a refused comparison prints this command
python -m sensor_state compact  --store <store> [--version ID] [--target-mb 256]
python -m sensor_state views    --store <store> --dialect duckdb|spark [--per-recording] [--sensor-set NAME [--run R] [--recording KEY]]
python -m sensor_state gc       --store <store> [--dry-run] [--drop-compact]
python -m sensor_state config   --profile 1v5r --json
python -m sensor_state metrics  --store <store> [NAME ...] [--where TEXT] [--run NAME] [--distance 0.5|1|2|4] [--relax] [--by FACT]
python -m sensor_state metrics  --store <store> --run A --run B --run C [--run D] [NAME ...] [--where TEXT] [--json]   # one table, one row per model, all on what every one of them covers; differences to the first
python -m sensor_state export   --store <store> [--out DIR] [--run NAME] [--distance 2] [--any-class] [--filters DIR ...] [--version ID] --json
python -m sensor_state weakspots --store <store> [--run A [--run B]] [--kind misses|false|both] [--top 10] [--min-labels 30] [--min-recordings 10] [--bands FILE.toml]
python -m sensor_state why     --store <store> [NAME ...] [--where TEXT] [--run A [--run B]] [--kind misses|false|both] [--list CAUSE] [--limits FILE.toml] [--json]
python -m sensor_state budget  --store <store> [NAME ...] [--where TEXT] [--run A] [--distance M] [--any-class] [--label-kind K] [--json]   # which one or two errors cost the most
python -m sensor_state gt-quality --store <store> [--json]   # is the ground truth right: labels that contradict themselves, and their time against our pose (no model needed)
python -m sensor_state missing-labels --store <store> --model MATCH_SET=NAME --model MATCH_SET=NAME [--json]   # objects without a label that several models see (two checkpoints of one config are one model)
python -m sensor_state turning  --store <store> [--run NAME] [--label-kind K] [--json]   # do the boxes lag while our car turns: parked vehicles against our turn rate, in ms
python -m sensor_state scenarios --store <store> --run A [--run B ... up to 4] [--where TEXT] [--split distance|target_speed|closing_speed|target_turn|our_turn|our_speed] [--edges 0,5,10] [--at own|equal] [--case-run N] [--json]   # how well each run follows the objects of one situation
python -m sensor_state ap-check --store <store> [--run NAME] --areas off|boxes|labels|boxes_and_labels --json   # AP as the model's own project counts it, beside ours
python -m sensor_state report  --store <store> [--run NAME] [--baseline NAME|auto|none] [--out FILE|--no-file] [--weakspots-file F.json] [--why-file F.json] [--top 5] [--timeout 800]   # one HTML page for a colleague
python -m sensor_state trial    --reader NAME --data <folder> --work <folder> [-n 20] [--predictions <saver folder>]
```

Every command prints exactly one JSON object with `--json` (also to a file with `--result-file PATH`). Exit codes: 0
done, 1 done with problems, 2 wrong use or input, 3 versions do not fit (e.g. a store of an older layout: build it
again), 4 stopped or failed (run again). `--plugin NAME` works on every command.

The same commands exist as Python functions (`sensor_state.build(...)`, ...) and return a `Result`;
`sensor_state.read_table(store, "object")` reads one table of the newest dataset version (a results folder: `base="..."` says where its scene facts are, as `--base`).

## Export for other tools, and the recording list

`export` writes `objects.parquet` (every label with the facts, plus `match_*` and `run_*` columns: the result of the newest match set, or of `--run`, at the strict rule with `--distance` 2 m; with `--any-class` a box of any class counts as found), `boxes.parquet` (boxes with path facts and result), `frames.parquet`, `recordings.parquet`, `metrics.csv` (every condition query, shipped and in `--filters`, overall and by class and by distance band) and `README.txt` (columns and DuckDB examples). Files are written under a temporary name and renamed, so a stopped export leaves the older files whole. One failing query is a `QUERY_FAILED` row with `error` in `metrics.csv` and a problem (exit 1); the other files are still written. A store without a run gives facts only: no `boxes.parquet`, no `match_*` columns, and `metrics.csv` has object counts only. The default folder is `<store>/export`: `gc`, `validate`, `list`, `views` and `compact` read named folders only and leave it alone.

`list --store <store>` describes the store in plain words: scene facts, models with their imports, matching, sizes (from the manifests). `--json` has the same as `result.contents`, beside the keys that were there before. `--item ID` shows one of them by its id (or the first characters of it), `--readme` also writes the text as `README.txt` at the top of the store; a README of your own is kept, and nothing else is written.

`doctor --reader NAME --data <folder> --recordings` adds `data.recording_keys` (the sorted recording keys the reader sees) to the result, to split a dataset into shards by key without reading it.

A complete SELECT on facts alone (the `stats_*.sql` files of `commands/queries`) runs with `metrics --file` on a store without a run; it reads `label_v` and `frame_v`. A query that reads `match_v` or `box_v` says it needs a run.

## Sensor sets

A sensor set says which cameras, radars and lidar count when an object is asked about
(`docs/architecture/SENSOR_SETS.md`). It is a small TOML file: `cameras` and `radars` ("all" or a list), `lidar`, optional
`camera_range_m` and `radar_max_age_ms`, and the `thresholds` of the visibility classes. Packaged: `all`, `1v5r`,
`gt_offline` (`src/sensor_state/config/sensor_sets/`). Your own sets are files in `<store>/sets/NAME.toml`
(names: `a-z 0-9 _ -`, at most 40 characters; a packaged name cannot be reused).

```
python -m sensor_state sets list [--store S]          # sets, and per run: its set and where that came from
python -m sensor_state sets show NAME [--store S]
python -m sensor_state sets new --store S --from 1v5r --name front_only   # copy to edit by hand; never overwrites
python -m sensor_state sets assign --store S --run R --set NAME           # latest assignment wins
```

A run's set is, in this order: the one assigned (an append-only catalog entry; the run and its `run_id` do not change),
the one its config name points to (`1v5r` in the name: `1v5r`; `ground_truth`: `gt_offline`; table in `sets/resolve.py`),
else `all` with a note. `sets list` and `show` only read. A set says what the sensors could see; it never changes what the
model computed.

**Asking with a set.** `metrics`, `ask`, `why`, `budget`, `weakspots`, `export` and `views` take `--sensor-set NAME|own|as-built` (default `own`: the run's set).
The camera, radar and lidar columns of `objects` and `label_v` then follow the set; the build is not repeated. Every answer has the field `sensor_set`.

```
python -m sensor_state metrics --store S --run R --sensor-set 1v5r --where "camera_visibility = 'outside_view'"
python -m sensor_state why     --store S --run A --run B      # A's set chooses the objects, each run is explained with its own
```

A sensor that is not in the set is unknown, never 0. Two runs are compared on the same objects, chosen by one set (default: the first run's). An older store without the
tables per sensor answers "as built" and refuses a named set until the build is run again (it adds only the missing tables). Details: DR-36, `docs/architecture/SENSOR_SETS.md`.

## Predictions, matching, questions

```
python -m sensor_state build   --reader <dataset reader> --plugin <its plug-in> --data <dataset folder> --out <store>
python -m sensor_state add-run --store <store> --reader project_parquet --data <saver folder> --limit max_boxes=224 --run-name m1
python -m sensor_state match   --store <store> --workers 8
python -m sensor_state ask     --store <store> --question q3 --json
python -m sensor_state ask     --store <store> --question q3 --match-set A --match-set B --operating-point equal_false_alarms
python -m sensor_state ask     --store <store> --question q7 --match-set A --match-set B
```

`add-run` imports the saved predictions of a model (the project's saver folder). Limits the files do not tell (most boxes, supported range) stay unknown and are shown; give them with `--limit`. `--append latest` adds recordings to a run of the same model and is refused when no fact names the model (give `--checkpoint-sha256`, `--config-name` or `--model-family`, or name the run to append to by its id: then the run carries a `MODEL_UNKNOWN` problem and every answer from it a note). `match` pairs boxes with labels once per distance and class setting; a labelled frame the model did not evaluate is no miss. `ask` answers question q1, q2, q3 or q7 with `value`, bounds for the objects whose membership is unknown, `n_objects`, `n_tracks`, `n_recordings`, `extended_share`, distance bands and a bootstrap over recordings (`enough_data` is false below 20 recordings). Two match sets made within different evaluation ranges are not compared: the refusal names the `match --to-compare` command that is needed first (DR-45). Known gap: ignore regions are not used in the matching, so false boxes and AP can differ from a project evaluation that sets `filter_predictions_in_ignore_regions: true`. Two match sets are compared over the recordings and labels both runs were evaluated on (what only one saw is counted as `n_recordings_only_a/b`, `n_objects_not_in_both` and left out; match sets of different dataset versions are refused); `p_a_better` is the share of draws in which A is better (fewer false episodes for q7, a tie counts half). `equal_false_alarms` is for a recall question and two match sets: the false-episode rate (q7) is over every recording both runs evaluated, B's value and interval are at the same searched `threshold`, and it is refused when `match` computed path facts only from a score above the lowest one needed (match again with `--path-score-min`). `--bands` edges that do not cover everything leave the rest in no band (`n_outside_bands`); a recording without a known frame gap is out of episodes and hours (`n_recordings_unknown_hours`); recordings that failed in `match` are named in a note and in `n_recordings_failed`. The reader `synthetic` (predictions from labels plus known noise) is for tests and demos and is marked synthetic. Details: `feature_development/.../design/RUNS_AND_MATCH.md`.

## What a build does

* The unit of work is one fact group of one recording. Each result is an object file `objects/<fingerprint>.parquet`
  with a small file `objects/<fingerprint>.json` that is written last; the name is a hash of the group, its version and
  settings, the objects it needs, the reader and its settings, and the content of the recording. An object is never
  rewritten. Reader settings that only say where the data is or which version of it (`place_params`, `version_params`
  of a `ReaderSpec`) are not in the name (DR-39).
* A build writes a dataset version `datasets/<id>/manifest.json` (the list of objects per group and recording) last,
  then one entry in `catalog/`. Without that entry the build is not visible. A stopped build continues where it
  stopped (finished objects are reused); a second identical build does nothing; one added recording computes only that
  recording; changing one group computes that group and the groups that need it.
* `build.workers = N` (or `--workers N`, `--workers auto`) computes recordings in N worker processes (see "Scale" below). Only
  the coordinator writes the manifest and the catalog; the result is the same with 1 and with 4 workers. A sensor sample
  is decoded once per frame and only for groups that declare the sensor.
* Nothing is deleted by a build. `gc` deletes the objects that no dataset version lists (`--dry-run` shows them).
* Readers of the data use the manifest or the generated views (`views`), never a path pattern.

## Metrics for a selection, and the trial

`metrics` gives recall, precision, false boxes, F1 and AP for any selection of objects (named filters such as `my_lane`, `highway`, `night`, `near`, or your own SQL in `commands/queries/*.sql`, run with `commands/62_metrics.sh` or the Run Control entry `metrics`), with the range "if unknown counted", and `--relax` shows how the numbers change at 0.5, 1, 2 and 4 m (`docs/CONCEPT.md`, interface: `MODULE_INTERFACE.md` section 9a). A complete SELECT is accepted by `--file`, so no separate `query` command exists. `build --limit-recordings N` (stable by key, mixed over road type and time of day) and `build --recordings FILE` (one split hash per line) build a part of a dataset.

**Facts per second (`frame_scene`, DR-33).** If the reader has a scene stream (`scene_seconds`), every frame gets the flags of its nearest second (at most 0.6 s away) and `roundabout_in_s` / `roundabout_ago_s` (the same for `intersection`, `ramp`, `tunnel`): seconds until the next / since the last second where the flag is true, 0 now, 60 = "60 s or more, or none inside this recording". A second without value on the way, or a gap above 1.5 s, makes the value unknown. If the stream's clock differs from the frames (Unix against TAI), the ego speeds are compared at shifts of -40 to +40 s and the shift is stored in `clock_shift_s`; if it cannot be decided, the values per second stay unknown (`scene_reason`). Without the stream the group still exists: the flags come from the recording (as before), the `*_in_s` columns are unknown. Then `metrics approaching_roundabout` says why in words, and every `metrics` answer that uses such a column says how many frames are less than 10 s before the end of the recording (a roundabout just after the end counts as "not approaching"). `doctor` and `trial` say whether facts per second are available. `--data roundabout` is a synthetic recording with a roundabout (by hand: 20 of 40 frames are 0 to 10 s before it, 20 are in the last 10 s). Stores built before this group exist have no `frame_scene`: build again.

**Ignore areas** count nowhere: labels and boxes in them are in no number, whatever the settings (DR-48). A match set from before this rule says so; match it again (CPU only).

**Found, then named right.** Every answer has `detection`: `found_share` (objects with a box at their place, whatever its class), `right_class_share` (of the found ones, the share with the right class) and `on_object_share` (boxes at an object). Recall and precision need the right class.

`weakspots` ranks the situations that cost the most without a query: a class plus one or two facts (distance, lane, in our way, visibility, radar and lidar points, speeds, turning, length, direction, track age, road type, time of day, precipitation, intersection), misses and false boxes. The cost is the misses above what objects of the same class and distance band have outside the situation. The recordings are split by a hash: the ranking uses one half, the value shown, its bootstrap interval and "confirmed" come from the other half; near duplicates are grouped; with fewer recordings than `--min-recordings` the list is only a hint. With two runs it also shows what got better or worse (paired interval) and the lists FIXED and BROKEN. Every band edge and limit is in one table, `metrics/weakspots_config.py`, or in your own TOML file (`--bands`). Every row has a `condition` that gives exactly its objects in `metrics --where`.

`why` splits every missed object and every false box of a selection into the step where it was lost, one cause each, in a fixed order, so the owner knows whether to look at the label, the sensor, the model or the tracking. Next to each cause: its share, its share among all misses of the same classes, up to 5 examples, and one sentence on what to look at next (a suggestion). With two runs: the change per cause. What is not known gives "cannot be said", never a guess. The causes, their order, the reasons and every limit: [docs/WHY.md](docs/WHY.md). Boxes carry no points yet, so two false-box causes ("real but unlabelled", "nothing there") stay empty until `box_v` has them. The weak spot rows carry their two largest causes, the workbench shows the finer split under "Why missed", and the night run writes `export/why.csv`.

`budget` answers which one or two errors cost the most: what would F1 be if the boxes were in the right place, had the right class or a score that is high enough, if there were no double boxes, no boxes on nothing, or if every object were found at all. Each line starts from today's numbers (those of `metrics`; otherwise it stops with `BUDGET_MISMATCH`). The gains are upper limits and do not add up. "In the top two" says how sure the order is when other sequences are drawn: 95 % or more is clear, otherwise the text says "not separated"; it does not say which of the two is first, and the text tells when both are about the same objects. "Scores high enough" is no advice to lower the score limit: the best F1 with a lower limit for all boxes stands beside it. False boxes that are in no line are counted by what stands beside them. Two more lines change the measurement and not the model: objects the sensors do not see, and boxes in ignore regions. With fewer than 20 sequences there are counts only. The same per class, distance band and both is in `--json`; the night run writes `export/budget.csv` at 1 m and 2 m. Decision: DR-46.

`scenarios` answers how well one to four runs follow the objects of one driving situation (`--where "direction = 'oncoming'"`), for the whole and per band of a fact (`--split our_turn --edges 0,2,6,inf`; units m, m/s, deg/s). It says what a tracker behind the model gets: objects seen in every frame, with holes or never, how far off the box is along and across the travel, the speed, the heading, and false boxes that stay at their place. Each run is compared with the first. `late` is the delay in ms behind a turn and behind the motion, from the whole situation only. `--case-run 0` lists the worst episodes of the first run with their paths. Compare runs within a band, not bands with each other. If every run is late, look at the labels first. The runs must be matched with the packaged rules (2 m, 4 m and any class). Decision: DR-54.

`trial` is the kit for a new machine (doctor, small build, validate, runs, metrics, one report without names or paths): `trial/README.md`, script `trial/run_trial.sh`. It is a folder of this repository; change it here and copy again, never edit the copy.

## Where the store is

`--out` (or `store.location` in a config file) is a folder or a URI such as `file:///data/ss/v1`,
`abfs://container@account.dfs.core.windows.net/ss/v1` or `s3://bucket/ss/v1`, opened with `pyarrow.fs`. One commit
approach everywhere: objects are written once; the small files (manifest, catalog entry, `store.json`) are written to a
temporary name and renamed on a local folder, with a plain put on object storage. Choose with `[store]`:

* `format = "parquet"`, options in `[store.parquet]` (`compression`, `compression_level`, `row_group_rows`).
* No credentials in config files (such a key is refused). Log in through the environment or the machine identity, as
  pyarrow does; the user info and query string of a URI are never printed or stored.
* A store of the earlier layout is refused with exit code 3 and the text "build it again".

## Plug-ins

A plug-in is a package that adds dataset readers, fact groups and profiles through the public API (`ReaderSpec`,
`FactSpec`, `DatasetReader`). Nothing is switched on because it is installed: name it in `[plugins] enabled = [...]` or
with `--plugin NAME` (an entry-point name of the groups `sensor_state.readers` / `sensor_state.facts`, or a module). A
plug-in declares the plug-in API range it supports (`PLUGIN_API = (low, high)`); one that fails to load or does not fit is
left out and shown by `doctor`; the others still work. `build.facts` lists the fact groups to build (the spine is always
built); fact groups of a plug-in must be listed there or in a profile of the plug-in.

## Versions

Six numbers (see `sensor_state.core.versions`, `capabilities`): store layout, core tables, each fact group, CLI
contract, plug-in API and the package version. `tests/fact_sources.json` holds a hash of the source of every fact group;
a change of the code fails `test_a_changed_fact_source_must_be_acknowledged` until the version is bumped (when results
change) and `python tests/fact_sources.py` is run on purpose.

## CLI contract

Result files: `src/sensor_state/contract/schemas/<command>.schema.json` (JSON Schema, one per command and one for the
envelope). `sensor_state.contract.check(value, schema)` is a small validator for the subset they use.

## Privacy

No position on earth, street, city, vehicle number or recording name is read or stored. Metadata comes from an
allow-list; the country code may stay. Car position is relative to the first frame.

## More

* Design and diagrams: [docs/DESIGN.md](docs/DESIGN.md)
* Requirements and interface: `feature_development/sensor_state_evaluation_platform/` in the gt_rw repository
  (`MODULE_REQUIREMENTS.md`, `MODULE_INTERFACE.md`).

## Tests

```
python -m pytest -p no:cacheprovider tests
```

Real-data tests live in the plug-in packages. `tests/test_independence.py` runs a copy of this folder alone and a scan for
supplier names (skipped when `tools/dev/supplier_scan.py` is not found above the module).

## Lane, direction, history, cameras, visibility

*Plug-in API note:* `Calibration` gained the optional field `cameras` (a reader that does not fill it keeps working). The plug-in API number is a single major integer (no minor step exists), so it stays 1; an optional field is not a break.

* **Lane and direction are an estimate** (`object_path`, DR-23 and DR-27; the speed stays in `object_motion`, so a lane rule never recomputes the radar facts). No component delivers lane information: there is no map and no lane detector.
  The path is the polyline of the ego positions of the whole recording (past and future); the object centre is projected onto it
  (`path_offset_m`, left positive) and `lane_rel` is the nearest lane for a fixed width (`lane_width_m`, 3.5 m; recorded widths are a later
  refinement). `path_distance_m` is the arc length from ego to the object (negative = behind). Where the path crosses itself (loop, U-turn) the part that continues from ego's own position wins.
  **The path is extended** at both ends (DR-27): when the foot point is not on the driven path, a continuation along ego's heading with constant
  curvature, `max(12, min(60, 1.5 s * v, 10 deg / curvature))` m long (`extend_*` parameters, all 0 = off), is tried. Such rows have `path_beyond_m > 0` (metres
  beyond the end), rows on the driven path have 0; **gates use `path_beyond_m = 0` only** until the extension is checked on 30 s recordings. Beyond the extension, or when
  the path is unknown, the values are empty with `path_status = out_of_path`. Only objects along our road have a lane
  (`road_place = lane`); a car on a crossing road is `across`, a pedestrian `beside`; `in_ego_path` says whether the box is in our way. **Never use `lane_rel`
  without `road_place = 'lane' AND`.** `entered_ego_lane` follows the offset of the driven path for every heading but is true only while `road_place = lane`
  (a crossing car is not a cut-in); it is false for `across` and `beside`, unknown on the extension, and says something about the object only while ego keeps its lane.
  `direction` has a hysteresis per track (standing below 0.3 m/s, moving from 0.7 m/s). `motion_status` is about the speed, `path_status` about the path values.
  The geometry is one pure function, `facts/_path.py: path_facts`, which predicted boxes use as well.
* **History** (`object_history`): track age and gap, `seen_by` from the point counts of `object_radar` and `object_lidar` (not counted again; a missing sensor
  makes `seen_by` unknown), and `camera_again(_s)`, `camera_gap_s`: the camera sees the object again after traffic hid it (`hidden_by_traffic_share` of
  `object_visibility`; hidden at 0.8, seen at 0.5; frames outside the image change nothing; under a sensor set: for the cameras of the set). The fact has no minimum gap: filter `camera_gap_s`. The first label of a track has no gap (empty: does not apply).
* **Cameras** (`object_camera`): the box is projected into every camera that has calibration (`Calibration.cameras`, an optional field: image
  size, focal lengths, principal point, pose and the model: pinhole, cylinder or deformed cylinder). **Geometry only: a box inside an image can still be hidden.**
  `outside_image_share` samples the box on an n x n x n grid (`samples_per_axis`). `cameras` chooses the cameras that count (empty = all with
  calibration). The dataset plug-in next to this module delivers the calibration of the front and the four surround cameras; the profile `1v5r` counts only the
  front camera (`fc1`). A dataset without calibration can give one
  stand-in camera by field of view (`fallback_*` parameters, no built-in values); it is named `fov:<name>` in `best_camera`.
* **Visibility** (`object_visibility`, **experimental**, trust C; less than 1 % of the build time on real data). It keeps the causes apart: `outside_view` (from `object_camera`), `hidden_by_traffic` (segment camera to box sample
  against nearer labelled boxes, union, height counted), `partly_visible`, `visible`; the
  order of the checks and all thresholds are parameters. **`visible` means "not hidden by a labelled box"**: a wall, vegetation or an unlabelled car can still hide the object (the class `hidden_by_other` was removed in v2, DR-28). `confirmed_by_points` says that lidar or radar points are in the box although no camera may see it. Limits: lidar and camera sit at different places (near objects can have lidar points and still be hidden from
  the camera); boxes are bigger than the objects; unlabelled things hide too; label and sensor times differ by some ms. The labellers' value `object.label_occlusion`
  (unknown for automatic labels) is **not** merged into the computed value: compare them.
* **Facts per sensor** (DR-34): `object_camera_part` has one row per object and camera that sees a part of it, `object_radar_point` one row per radar point in the box,
  `recording_sensors` one row per recording with the cameras, radars and lidar it has, `frame_radar` and `frame_camera` which radars gave points and which cameras have an image in each frame. They always hold every sensor, so another choice of sensors needs no new build. Several rows
  per object: they are tables of their own and not in the view `objects`. Join cameras with `bit_or(in_lo)`, `bit_or(in_hi)` and count with `bit_count` (125 samples).
  **No row is 0 only when the sensor was there**: look in `recording_sensors`, `frame_radar` and `frame_camera`; otherwise it is unknown.
  When you change `margin_m`, `samples_per_axis`, `near_m` or the stand-in camera of the totals, change them for these groups too (a build with different values is refused).
* **Radar speed difference** (`object_radar.radar_speed_diff_m_s`) is empty where the unknown mounting position of the radars (`radar_offset_m`, 6 m) could change the expected value by more than `max_view_error_m_s` (1 m/s): objects moving across the line of sight.

## Queries: the view `objects`

`python -m sensor_state views --store S` also writes **`objects`**: one row per row of the object table, with every other object-level fact group
(LEFT JOIN on `object_key`) and the frame, recording and track columns (LEFT JOIN on their keys), so questions need no joins. It is made from the
manifest and the level registry: a new object-level fact group appears by itself, a group that was not built is simply not there. Key columns appear once;
when a later table has a column name that is already taken it becomes `<level>_<column>` (e.g. `track_label_set`) or `<group>_<column>`; nothing is dropped.
Five example queries (each one is run in `tests/test_objects_view.py`):

```sql
-- 1. lane and direction (estimate)
SELECT * FROM objects WHERE class = 'PassengerCar' AND direction = 'oncoming' AND road_place = 'lane' AND lane_rel = 1 AND distance_m < 40;
-- 2. outside the camera view, but there are points in the GT box
SELECT * FROM objects WHERE camera_visibility = 'outside_view' AND confirmed_by_points;
-- 3. hidden by traffic
SELECT object_key, hidden_by_object_key, hidden_by_traffic_share FROM objects WHERE camera_visibility = 'hidden_by_traffic';
-- 4. label occlusion against the computed value (labeller says free, computed says hidden)
SELECT * FROM objects WHERE label_occlusion < 0.2 AND hidden_by_traffic_share > 0.8;
-- 5. the camera sees it again after traffic hid it
SELECT track_id, camera_again_s, camera_gap_s FROM objects WHERE camera_again AND camera_gap_s >= 0.5;
```

## Appending and combining (10 recordings today, 10 more later)

```
python -m sensor_state build --reader NAME --data <folder1> --out S           # version A
python -m sensor_state build --reader NAME --data <folder2> --out S --append  # builds B, then writes C = A + B (A and B stay)
python -m sensor_state combine --store S --versions A B --json                # the same, by hand
python -m sensor_state combine --store S --from-store OTHER --versions A B    # B is a version of another store: its missing files are copied in
```

`combine` writes only a manifest: fact files are shared, nothing is recomputed. It refuses (exit 2) unless the versions are alike (layout, label set, clock,
reader and settings, fact group versions and parameters) and names the difference and the fix. A recording that is in both with the same content is taken once;
with different content (corrected labels) it is refused unless `--prefer VERSION` is given. `combine(A, B)` equals `combine(B, A)` and has the id of a build of
all recordings at once. A version used for comparing models never changes: appending makes a new version. `list` shows the number of recordings and `combined_from`
of each version; `gc` keeps the files of every version; `validate` and `views` work on a combined version.

## One results folder per model

The scene facts are built once in a base store and then only read. Every model gets a folder of its own for its runs, match sets, sensor sets and exports;
deleting a model is deleting its folder.

```
python -m sensor_state link     --store R/model_a --base S                          # once: makes the folder, pinned to the newest dataset version of S
python -m sensor_state add-run  --store R/model_a --data <predictions> --run-name model_a
python -m sensor_state match    --store R/model_a                                   # the newest run, or --run ID
python -m sensor_state metrics  --store R/model_a                                   # every reading command works on the folder
python -m sensor_state take-run --from OLD --run model_b --store R/model_b          # a run that is in another store: same ids, no GPU
python -m sensor_state link     --store R/model_a --dataset-version latest          # S has newer scene facts: move, then match again (no GPU)
```

* `link.json` in the folder notes the dataset version (what decides) and the path of the base (a hint, relative to the folder). When the base has moved, give
  `--base` (it wins for that command) or run `link` again with it. A base without the noted version is refused. Local folders only. A base on a network
  share is not opened from `link.json` alone, unless the folder is on the same share: give `--base` with every command.
* Numbers come from the newest match set on the noted version. When a run has none, its newest one answers and a note names both versions. A match set named
  by its id is used as asked.
* `link` on a folder whose `link.json` is lost or damaged takes the version of its newest match set; when that is not possible it says so (`note`, `match_again`).
* A results folder shows its own runs only; two runs are compared when both are in it. Sensor sets of the base can be used, a set of the folder wins.
* Nothing is written into the base: `views` only returns its text, an incomplete `compact` copy of the base is not used and not repaired (its owner runs
  `compact`), and `--out` inside the base is refused. `build`, `combine` and `compact` refuse a results folder; `gc` cleans the folder only.
  A store whose `objects/` (or another folder of it) is a link to a place outside is refused by `gc`, and by everything in a results folder.
* `take-run` checks the hash of every file. The run comes first, then each match set on its own: one that is damaged, or whose dataset version the base lacks,
  stays behind. Exit 1 only when the folder then has none on its version (run `match`, no GPU), else a note. A second call does nothing; a stopped one goes on.
  A sensor set of the same name with other values is refused, so no other run changes; the message has the commands that rename it.
* Known limit: `sets list` reads the catalog again for every run, so it gets slow in a store with very many runs (not only in results folders).

## A new version of the dataset

Build again with the new version number into the same store: only recordings whose content changed are computed (`recordings_computed`; `taken_over` in the
result: how many were found through the older version, and how many older versions are not in the data folder any more). Leave the old version of the dataset
in its place for the first build with the new number, or build once more on the old version before it goes: after that it is not needed.

```
python -m sensor_state versions --store S                    # the versions that differ in their data
python -m sensor_state versions --store S --changes          # what changed between the two newest: sequences and labels per class, in words
python -m sensor_state versions --store S --changes OLD NEW  # between two you name
python -m sensor_state versions --store S --use VERSION      # this one is used when none is named (default: the last one built)
```

A label "moved" from 0.1 m, 0.1 m in size or 2 degrees on. The older one is the one with the lower dataset number (build time where a number is missing or
equal). Labels are compared in the frames both versions have; `frames` counts the others. `other_frame_times`: sequences without a common frame, not compared.
`sensor_data_compared: false`: a change of sensor data would not be seen; sequences with equal labels are then `same_labels_only`, not `same`. Runs are compared only on one dataset version; `match` connects a run with the new labels.

## Scale (1000 recordings and more)

Design for 1000 test recordings of about 40 frames with 50 objects each, and a layout that does not change for more (DR-26).

* **Workers that can be ended.** `--workers N` (`build.workers`; `auto` or 0 = min(cores - 1, free memory / 2 GiB, 16)). A recording that
  kills its worker, or runs longer than `build.recording_timeout_s` (default 7200 s; 0 = no limit), gets only its worker killed, is tried once more
  alone, and is then reported (`WORKER_DIED`, `WORKER_TIMEOUT`, `WORKER_ERROR`; exit code 1, group incomplete); the other recordings finish and the next
  build tries it again. At most N recordings are in flight; `build.recycle_after` (default 50) replaces a worker after that many recordings; every worker
  gets `cores / N` library threads. Ctrl+C ends all workers (also when the coordinator is killed). `workers = 1` computes in the coordinator process
  (no isolation); `build.isolate = true` uses one worker process anyway. Workers are started with `spawn`: a script that calls `build` with
  workers needs the usual `if __name__ == "__main__":` guard.
* **Several machines.** `build --shard I/N` (I from 0) builds the recordings whose key falls into part I of N (hash of the key, stable when recordings are added).
  Each part is a dataset version; `combine` joins them (`--from-store` copies the files of another machine's store): the result equals one build of everything.
* **A read-optimised copy.** `compact --store S [--version V] [--target-mb 256]` writes `compact/<version>/` with a few big files per table, sorted by recording
  key, streamed (memory does not grow with the number of recordings). It is derived data: the per-recording files stay the truth. `views` reads the copy when it
  is complete (same rows; a missing, stopped or damaged copy is ignored), `views --per-recording` reads the originals, `gc` removes incomplete copies
  (`gc --drop-compact` all of them). The copy's manifest notes the sha256 of every part; `validate` checks them (`HASH_MISMATCH`, or `COMPACT_UNVERIFIED` for a copy
  written without hashes) and `compact` writes such a copy again without `--force`. `compact` itself checks every source file against the dataset manifest and
  refuses (exit 2, nothing copied from it) a file that differs, so a damaged recording never ends up in a copy that looks complete.
* **Path facts of boxes.** `match` makes them for every stored box from the lowest stored score (DR-32); `python bench/bench_match.py match STORE 2 0.3` against `... match STORE 2` on 100 synthetic recordings (896000 boxes): 56.6 s and 55.4 s, so no extra cost with the packaged rules (their `low_score` rule asks for the lowest score anyway).
* **Measuring.** `python tests/scale.py [--n 100 1000] [--workers auto]` builds a synthetic store in two shards, combines, compacts and prints the time and peak
  memory of every step and of one question with 5 joins (not part of the test run). Numbers: `docs/DESIGN.md` section 5b.
