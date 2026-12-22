# sensor_state

Computes, once per dataset, **facts about every labelled object**: what was there and what each sensor could see
(radar points, lidar points, speed from the track, ...). The result is a folder of Parquet tables with a manifest.
Unknown values stay empty; they are never written as 0 or "no".

Part 1 of the module: the fact groups `recording`, `frame`, `object`, `track` (the spine, made by the core),
`object_motion` (speed), `object_path` (lane estimate, direction), `object_radar`, `object_lidar`, `object_camera`, `object_history`,
and the experimental `object_visibility`, the object store, and the commands below. The core knows no dataset format: a dataset reader comes
from a plug-in package (see "Plug-ins"); the reader `synthetic` (small scenes made in code) is built in.
Matching, questions and answers are not part of this step; the layout has places for them (`runs/`, `matches/`,
`answers/`).

Needs Python 3.12 or newer, `numpy`, `pyarrow`, `duckdb`. Nothing else, no network.

## Use

```
python -m sensor_state capabilities --json
python -m sensor_state doctor   --json [--plugin NAME] [--reader NAME --data <folder>]
python -m sensor_state build    --reader NAME --data <folder> --out <store> [--plugin NAME] [--profile P] [--workers 4] [--set facts.object_radar.margin_m=0.3] [--dry-run]
python -m sensor_state list     --store <store> [--version ID] --json
python -m sensor_state schema   --json
python -m sensor_state validate --store <store> [--version ID] --json
python -m sensor_state views    --store <store> --dialect duckdb|spark
python -m sensor_state gc       --store <store> [--dry-run]
python -m sensor_state config   --profile 1v5r --json
```

Every command prints exactly one JSON object with `--json` (also to a file with `--result-file PATH`). Exit codes: 0
done, 1 done with problems, 2 wrong use or input, 3 versions do not fit (e.g. a store of an older layout: build it
again), 4 stopped or failed (run again). `--plugin NAME` works on every command.

The same commands exist as Python functions (`sensor_state.build(...)`, ...) and return a `Result`;
`sensor_state.read_table(store, "object")` reads one table of the newest dataset version.

## What a build does

* The unit of work is one fact group of one recording. Each result is an object file `objects/<fingerprint>.parquet`
  with a small file `objects/<fingerprint>.json` that is written last; the name is a hash of the group, its version and
  settings, the objects it needs, the reader and its settings, and the content of the recording. An object is never
  rewritten.
* A build writes a dataset version `datasets/<id>/manifest.json` (the list of objects per group and recording) last,
  then one entry in `catalog/`. Without that entry the build is not visible. A stopped build continues where it
  stopped (finished objects are reused); a second identical build does nothing; one added recording computes only that
  recording; changing one group computes that group and the groups that need it.
* `build.workers = N` computes recordings in N processes. Only the coordinator writes the manifest and the catalog;
  the result is the same with 1 and with 4 workers. A sensor sample is decoded once per frame and only for groups that
  declare the sensor.
* Nothing is deleted by a build. `gc` deletes the objects that no dataset version lists (`--dry-run` shows them).
* Readers of the data use the manifest or the generated views (`views`), never a path pattern.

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
  `object_visibility`; hidden at 0.8, seen at 0.5; frames outside the image change nothing). The fact has no minimum gap: filter `camera_gap_s`. The first label of a track has no gap (empty: does not apply).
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
