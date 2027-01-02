# Sensor player 🟡 (synthetic data verified; real captures pending)

## What it answers
- What did each sensor deliver in this frame, with **all** loaded point fields (radar `radial_velocity_over_ground`, `rcs`, `delta_t`, `device_role`, ...; lidar `intensity`, `delta_t`)?
- What do the values mean? For a clicked point: range, azimuth, elevation, height above ground, expected static Doppler, ego-compensation residual, the box it belongs to, and **interpretation hints** with the physics behind them.
- For a box: how many radar / lidar points, RCS and intensity distribution, expected lidar points, and is the radar Doppler consistent with the box velocity?
- How do car, pedestrian, guard rail, ghost and bridge differ in the data? (Doppler vs azimuth with the static-world curve, RCS vs range by class, intensity vs range, ...)

Hints are **hypotheses** (labelled so everywhere), never classifications.

## How to use
1. Get a schema-1.2 bundle:
   - synthetic (any PC):
     ```powershell
     py -3.13 -I -B tools\synth\make_synthetic_run.py --out artifacts/runs/synthetic_sensors --seed 11 --sequences 2 --frames 15 --sensors
     py -3.13 -I -B tools\synth\make_synthetic_run.py --out artifacts/runs/synthetic_sensors_nogt --seed 12 --sequences 1 --frames 15 --sensors --no-gt --lidar-dtype f16
     ```
   - real data (model machine, no checkpoint, no GPU needed; set up as in `adapters/capture/README.md`):
     ```bash
     python -B -m gtdebug_capture.run_capture --no-model --data_root ~/GT_Research_Workspace/artifacts/data/dyo_ground_truth \
         --split TINY_VAL --max_frames 20 [--max_lidar_points 120000] [--lidar_dtype f16|f32] [--config_name ...]
     ```
     It reads batches through the config's data module (same `build_config` / `iterate_batches` as model captures), takes `InputDataId.REF_LIDAR`, `FRONT_LIDAR` and `RADAR` point clouds, drops the loader's NaN padding, and writes every loaded field with the loader's names (`RADAR_FEATURES_TO_LOAD` / `LIDAR_FEATURES_TO_LOAD`) plus the GT boxes.
2. Start the backend (`py -3.13 -I -B backend\run_backend.py`) and open the **Sensor Player** tab (`#/player?run=synthetic_sensors`).
3. In the tab:
   - **Toolbar:** sensor toggles, colour-by per sensor (any raw or derived field; legend with editable range, "auto" = 2nd-98th percentile), size-by, point size, BEV + 3D / BEV / 3D, camera overlay.
   - **What is drawn:** `lidar` and `radar` in the toolbar switch the points; with **Models** on, **GT** and **Predictions** in the bar below it switch the
     labels (white, or black on a light background) and the boxes of the ticked models (in their colours). One ticked model: all its boxes are drawn.
     Several: where all agree only the label is drawn, or their boxes when GT is off. A single model: its tick in the *Models* list.
     A sensor button says `(none in this frame)` when the frame has no points of it, and `(…)` while they load.
   - **Front camera of a trifocal recording:** with `fc1` chosen, **full / wide / mid / far** beside it switch between the whole image and the three crops
     a trifocal model gets. Boxes and points are drawn with the calibration of the crop. `auto` never picks a crop.
   - **Not detected, wrong class, false box:** a box of another class within the match distance of a label nobody found means the object was detected but
     named wrong. The label then has a ring with a dot and the words "model: … · GT: …", instead of "missed" and a cross. **Differences** compares several
     models with each other, or a single model with the labels; the list beside the count shows and steps through one kind only. In the table *missed*,
     *class* and *false* are kept apart. P, R and F1 do not change: a wrong class still is one label not found and one false box. A box with the wrong class
     goes before "score too low" here; the Scorecard names the low score first, so its "wrong class" count can be smaller.
   - **Models table** (beside the views): one line per model with its number, F1, missed and false. The tick box only shows or hides its boxes. **⋯** opens the
     rest: score limit, Solo, precision, recall, wrong class, range, checkpoint, name, colour. A limit that was moved is written behind the name (`≥ 0.45`).
     Long names lose their front, never their end. Up to 8 models; rank more candidates on the Scorecard first.
   - **Only objects of** (boxes above the views): one for GT and one per shown model, from 4 models on with their number only. Tick = it has the object,
     **not** = it does not (no box, a score under the limit, or the wrong class), neither = it does not matter. GT and A ticked, B on "not" = A found it, B did
     not; all ticked = the overlap; GT on "not" = false boxes. A model that cannot judge an object (out of range, not evaluated) matters only when it has a
     tick or a "not". Beside the boxes: how many objects fit / how many there are (labelled
     ones with GT ticked). **All objects** or **Clear** ends it.
   - **Labelled objects found** by all / by some / by none of the shown models, counted in every frame; click a number to see only these. The objects are listed
     below it, a click goes there. The views, the step arrows, `n` and the blue row of the strip follow.
   - **Analyse 1 and 2 in all sequences** (below the models): opens Weak spots & queries with these two models and shows what changed between them, over every
     sequence. Three or four shown: **Analyse these 3 in all sequences**, one table with a row per model; the one with a tick comes first and the others are compared
     with it. More than four shown: the button names the four it takes. One model shown: its weak spots.
   - **Bicycles, motorbikes, trucks and buses of an older import:** they counted as wrong class. The note under the models has the button that corrects it,
     without the GPU (also on the Scorecard); the old result stays in the store.
   - **Filters:** value ranges on any field (`+ filter`, presets such as "moving radar"); they also apply to the statistics.
   - **Views:** BEV (wheel zoom after a click), 3D orbit (drag orbit, shift-drag pan, double-click reset; the ego is a shaded premium coupé-SUV model that shrinks to a dot when far away; it hides the points behind it (a depth pre-pass in the GL and the Canvas 2D point paths, with a 4 cm bias so returns on its skin stay visible), boxes are drawn over it), cameras with projected points and boxes. Frame scrubbing uses the normal timeline / arrow keys.
   - **Size of every pane (sensor state on):** drag the small bars between camera and bird's-eye view, between camera and 3D view, and between the views
     and the facts. The picture keeps its shape, so a wider camera column also makes it taller. Double-click a bar for the usual size; with the keyboard the
     arrow keys. The sizes stay in this browser. **3D** or **BEV** alone stands beside the camera in full height.
   - **Bigger views:** drag the bottom edge of the BEV / 3D area to make it taller (kept while the tab is open). The
     ⛶ button on BEV, 3D and each camera maximises that view to the whole browser window; Esc or ✕ restores it. With
     the browser's own full screen (F11) the view then fills the screen. Arrow keys still step frames while maximised.
   - **Primary camera large:** by default fc1 sits on the left and the other cameras as a 2 x 2 block on the right;
     the column widths follow the image shapes, so fc1 is as tall as the block (about twice the area of four TV
     cameras). Switch "fc1 large" in the camera bar; another primary camera: setting `player.camera.primary`. Further
     cameras (e.g. trifocal views) go to a normal grid below; a narrow dock shows the usual grid.
   - **Any camera any size** (like Rerun): drag a camera's bottom-right corner to make it wider or narrower; the other
     cameras keep their size and wrap around it (the first drag keeps every camera's current size). Double-click the
     corner for that camera's default size; **Reset sizes** in the camera bar returns to the automatic layout.
   - **Camera bar** (below the views): camera size S / M / L, what is drawn on the images (**lidar**, **radar**,
     **boxes**; saved as settings `camera.overlay.lidar / .radar / .boxes`), and back to all cameras after a focus.
   - **Lidar for a run without lidar** (1v5r): the button **+ lidar (not used by the model)** shows the lidar of the same recording from the
     original data, only for looking. Off (the default, setting `player.ref_lidar`) nothing is loaded. It needs the dataset folder and split in the
     Sensor state settings, and a capture that carries the split hash of its recording; the button says what is missing.
     In "Original data" the lidar has its usual button, also with the boxes of a night drawn over it.
   - **Each camera:** zoom with Ctrl + wheel (or click the image, then wheel), `+` / `-`; drag to pan; double-click
     or `0` resets. The image is drawn again at the zoomed resolution, so boxes and points stay sharp, and the zoom
     stays while you step frames. ⤢ shows that camera alone at full width (for example fc1), ⛶ maximises it.
   - **Sequences:** the sequence select numbers them (#1, #2, ...); ‹ › next to it step to the previous / next
     sequence, 🎲 jumps to a random other one (another scene each click). **Find** builds a question about the sequences (road, place, what our car does: turns left / right by 30° within 5 s, straight, stands): type a word ("night",
     "no rain", "5 pedestrians", "truck", "speed under 60") and choose what it means, or click a value; each says how many sequences it leaves. Values
     of one line are "or", lines are "and"; "is" can be changed to "is not". While there are conditions, the list, ‹ › and 🎲 offer only the
     matches. It uses the scene facts of the sensor state (road, place, light, weather, speed, objects per class counted as different objects); a value the
     data does not have never matches. Another run or night starts without the conditions.
     **GT objects at once** in Find: the most labelled objects in one frame, so dense scenes. Click "20+" or type "20 objects" or "dense"; the list then
     begins with the fullest. **GT objects in total** counts the different ones of the whole sequence. Both count only the four scored classes.
     **Model errors** in Find: missed, wrong class, false boxes, recall and precision of the first ticked model, in every sequence, with the match distance
     and the score limit of the player. A click takes about the worst tenth; the list then begins with the worst. Typed: "wrong class", "missed over 50",
     "recall under 60".
   - **Which view is on screen:** the tag beside the title says **Sensor state view** (stored facts and models) or **Raw sensor view** (points, cameras and
     labels only). The button *Sensor state* changes between them. When the sequence before had facts, the player opens in the sensor state view at once
     and says "opening" until the facts are there.
   - **Click a point** (any view) → inspector: raw fields, derived quantities, context (lidar support, static boundary, blooming neighbours, ...), GT box, hints with physics, how to distinguish, evidence values and the cited doc section. Synthetic runs also show the simulated "truth" of the point.
   - **Click a box** (view or table) → point statistics per sensor, Doppler consistency (e = v_r_og − v_box·u), expected vs observed lidar points, box hints.
   - **Statistics:** histogram of any field and scatter of any two (presets: Doppler vs azimuth with the static-world curve per radar, v_r_og vs azimuth, RCS vs range by class, SNR vs range, ego residual vs sensor azimuth, radar z vs range, lidar intensity / height vs range); group by class, radar id or synthetic tag; scope frame or sequence. Click a scatter point to inspect it (jumps to its frame).
   - **Boxes table:** per GT box or per detection (toggle on the card; default: detections when a detection is selected or the frame has no GT). Status column (TP / FP / below; GT: TP / FN), sortable, FP first, status filter, a compare row (the selected detection against the median of the TP boxes of its class in the frame; clearly lower values are marked) and a note under the table when a column is empty and why (GT of real runs carries no velocity: speed and Doppler ok need it; the lidar spec has no `resolution` in the manifest: expected and obs/exp need it).
   - **Radar scans** (derived radar fields `scan_age` and `model_used`, package `backend/gtdebug_backend/radar_scans`): `scan_age` is 0 for the newest scan of the point's radar, 1 for the next older one, ... (rank of its `delta_t` among the distinct `delta_t` of that radar in the frame, exact float32 equality, the latency cut is ignored); `model_used` is 1 when the point **passes the model's radar scan / validity filter** (no NaN, per radar the `k` newest scans that are not newer than the generation's latency, |v_r_og| <= 50 m/s, `delta_t` inside [-0.6, 0] s). It is an exact replica of that one filter; the grid crop and the per-voxel point caps are **not** replicated, so a used point can still be dropped later. Both fields colour (discrete legend) and filter like any other field; the filter row has **hide points the model does not use** (adds `model_used` 1..1 to the filters and so also to the statistics). The box card of a radar sensor shows "model uses n of m points", the fresh / old shares, `k` with its source (the voxelizer's newest-k scans kept per sensor, not the number of scans the data loader accumulated into the cloud, which can be larger: the manifest entry `source.radar_accumulation.voxelizer_frames_per_sensor`, else "assumed (model default)" = 6; a malformed entry falls back with a note), the generation and latency, and a table of used / unused points per scan age and radar role, and a note when the filter reports a state (`no_valid_points`: the cloud has points but none is valid, columns stay 0; `model_asserts_delta_t_units`: the model's own delta_t unit / span assertion would fire, columns NaN) (tooltips: scans available per radar and eligible after the latency cut). The boxes table has the columns **used** and **used %**, and the compare row compares them with the TP median; track history rows carry `radar_used_pts` / `used_share`. Hint `R-B-OLD-SCAN-SUPPORT` (a hypothesis, low confidence) fires when at least 3 radar points are in the box and at least 60 % have scan age >= 3 (setting `radar_scans.old_min_age`, default 3). The hide-unused checkbox is disabled, with the reason, when the filter could not be evaluated for the sensors shown. Settings: `radar_scans.enabled` (default on; off removes the two fields, the scan table, the used columns and the hint inputs and changes nothing else), `radar_scans.fresh_max_age` (1), `radar_scans.old_min_age` (3). If the analysis cannot be evaluated the columns are NaN and the box card says why (missing `delta_t` / `device_role` / `device_model` field, 5 and 7 generations in one cloud, unknown generation, kernel error); nothing else is affected. Only the analysis side is built: the capture does not record `k`, so the value is the model default unless a manifest says otherwise.
   - **Analysing a specific false positive** (see below): Focus, FP navigation, "Why might this be FP?", track history.
   - **Queries on the sensor data** (toolbar *queries*: off / decoded / Queries filter / all; model captures): the
     query slots drawn above the points in BEV, in 3D and projected into the camera images, coloured by slot group
     (learned / memory / radar). *decoded* = the slots that became detections; *Queries filter* = exactly the slots the
     Queries tab shows (its groups, state and min score; with its position "centre @ layer" the predicted centres at
     the header layer, else the reference points). Click a query to select it in every tab (layer evolution in
     Queries / Sampling Microscope). The camera bar has a *queries* switch for the images.
     A model capture without point clouds still opens here (cameras, boxes, queries); for the real points capture
     with *Keep point clouds* (Evaluate a checkpoint, `EVAL_POINTS=1`, `run_capture --sensor-points`).

## Analysing a specific false positive
- **Focus** (toolbar; setting `player.focus.auto`, default on): selecting a det / GT box (click, table row, or a link with `det=` / `gt=`) centres and zooms BEV and 3D on it (view = 3x the longer box side, at least 15 m); the camera views outline the selected box with a halo. While focused, stepping frames keeps the box centred. **Fit**, or clearing the selection (Esc), returns to the full view.
- **FP navigation** (bar above the views): previous / next frame of the sequence with a detection FP (then the following sequences, up to 8 per click), and a strip with FP marks per frame (click to jump). The class chips, minimum score and status chips of the filter bar apply; the score threshold and match distance are the global ones. Needs labelled GT (no FP status without it). Backend: `runs/{run}/fp/{seq}`.
- **Why might this be FP?** (box card of an FP detection): the detection hypotheses of the frame analysis (localisation, temporal carry-over, ...) and the sensor hints of the knowledge base in one card; no new taxonomy. Hints added for weakly supported detections: `B-DET-WEAK-SUPPORT` (observed / expected lidar below 0.3 with at most 2 radar points, and at least 1 lidar point; with no lidar points `R-B-DET-GHOST-FP` / `L-B-DET-NO-LIDAR` already say it) and `R-B-DOPPLER-INCONSISTENT-FEW` (1-2 radar points whose Doppler disagrees with the box velocity by more than 3 m/s). The older rules stay strict (`B-DET-NO-SUPPORT` needs 0 radar and 0 lidar points, `R-B-DET-GHOST-FP` 0 lidar points, `R-B-DOPPLER-INCONSISTENT` at least 3 radar points). Thresholds live in the knowledge base; the hit rates (see the test for the current numbers) were measured **on the synthetic run only, whose FPs are planted phantoms: this is a regression guard against false hits on TPs, not a validation of the rules on real data**. `tests/backend/test_player_fp.py` keeps the TP false-hit rate below 2 %. Note that `doppler_*` in the box context comes from the **first radar** only, so `R-B-DOPPLER-INCONSISTENT-FEW` (and the existing Doppler box rules) judge that radar
- **Track history** (box card of a tracked detection): per frame of the sequence for its `track_id`: status, score, lidar and radar points, obs/exp, Doppler ok; click a frame to jump (the selection follows the track); a link opens the radar attributes tab (track view). Backend: `runs/{run}/track/{seq}?track=&frame=&max_frames=60` (window of at most 200 frames around the current one, one cached row per frame, guard pacing).
- Known findings in the sensor health: an item that cites a known finding (F-58, lidar `delta_t` all-NaN) stays listed with a "known" mark but does not count in the health badge. This applies to every lidar run, not only reference-loaded ones: a capture that newly breaks lidar `delta_t` would also show only as "known" (the item stays listed).

## What it needs
- Schema 1.2 sensor tensors `s0.<sensor>.points` and `manifest.model.sensors` (`schemas/README.md`, "Schema 1.2: sensor data"). Runs without sensors show an explanation; mock mode (`?mock=1`) has no player routes.
- Radar mounts (`devices`) for the sensor line of sight; without them the vehicle origin is used (flagged in the inspector).
- Ego motion: `frame.ego_motion`, else ego poses, else a radar Doppler fit (needs the raw `radial_velocity` field).
- Works without GT (no-GT runs: statistics group "no GT", boxes table uses detections).

## Pieces
| Piece | Path |
|---|---|
| Backend extension (routes) | `backend/gtdebug_backend/ext/player.py` (+ `det3d_track_history.py`: track history and FP frames) |
| Points, derived quantities, statistics, hint engine | `backend/gtdebug_backend/sensors/` |
| Radar scan columns (scan age, model scan filter replica; leaf package) | `backend/gtdebug_backend/radar_scans/` (`kernel.py` numpy + pure Python, `params.py`, `boxes.py`, `settings.py`); hooks in `sensors/derived.py`, `sensors/stats.py`, `det3d_track_history.py`; frontend `player_scans_logic.js`, `player_scans.js` |
| Hint knowledge base (86 cited entries) | `knowledge/sensor_hints.json` (sources: `docs/sensors/radar.md`, `lidar.md`, `camera.md`, `IDEAS.md`, `docs/architecture/SENSOR_EXPLORER_DESIGN.md`) |
| Frontend tab and components | `frontend/js/tabs/ext/player.js`, `player_logic.js`, FP analysis `player_fp.js` / `player_fp_logic.js` / `player_fp_table.js`, `frontend/js/components/ext/` (OrbitView, SensorCamera, ScatterPlot, pointSplat) |
| Synthetic sensor simulation | `tools/synth/make_synthetic_run.py` (`--sensors`, `--no-gt`, `--lidar-dtype`) |
| Capture `--no-model` | `adapters/capture/gtdebug_capture/sensor_export.py` (+ flag in `run_capture.py`) |
| Tests | `tests/backend/test_player.py`, `tests/backend/test_player_fp.py`, `tests/capture/test_sensor_export.py`, `tests/frontend/test_player.js`, `tests/frontend/test_player_fp.js`, `tests/backend/test_radar_scans_kernel.py` (incl. a read-only guard of the reference voxelizer anchors), `test_radar_scans_player.py`, `test_radar_scans_isolation.py`, `tests/frontend/test_player_scans.js` |

## Limits
- **Real data not yet seen.** `export_main` (torch, reference batches) is written against the reference code and has not run; batch layout (`InputDataId.RADAR` → `RadarPointCloudData(point_cloud, point_features)`) is from `check_lidar_nan.py` / the loaders. The integration patch (`integration_package/`) has not been rebuilt with the new module.
- `--no-model` exports no ego pose (identity) and no camera calibration/images, and the reference loader loads no raw `radial_velocity` by default: the static-world curve, ego residual and expected static Doppler are then unavailable on real exports (they work on synthetic data). **Exception:** a raw-recording run captured with radar debug fields (`EVAL_RADAR_DEBUG=auto`, the default for scenes) carries the raw `radial_velocity` and the other debug fields as columns labelled "debug fields (not model input)"; they can be coloured, filtered, plotted and read in the point and box inspectors. See [radar_attributes.md](radar_attributes.md).
- The synthetic sensor physics is simplified (no occlusion for radar, flat ground, few hundred radar points per frame instead of 20-100k); numbers say nothing about real sensors. Overlapping synthetic GT boxes (e.g. a parked car inside a truck) occur.
- `model_used` replicates the radar scan / validity filter only (see Radar scans above). A run captured with the experimental radar point filter (`manifest.source.radar_point_filter`, decision 0012) also applies the recorded rules: the points it removed show `model_used` = 0. `k` is not recorded by the capture yet; the default 6 is labelled as assumed. Validity (no NaN) is checked over exactly the model's point tensor `x, y, z, radial_velocity_over_ground, rcs, delta_t, device_role, device_model` (`radar_scans.params.MODEL_POINT_FIELDS`, pinned against the reference by a guard test); other manifest fields (SNR, quality flags, fields NaN on the other generation) are ignored. Aliases (`vr_og`, `sensor_id`) are resolved.
- Hint thresholds are starting values, not calibrated on real sensors. The static boundary (guard-rail line) is a simple lateral histogram of static radar points; without GT a parked-car row can form the "boundary".
- Sequence-scope statistics on dense lidar are slow (~3 s for 15 frames); frame scope is the default.

## Related
- `docs/architecture/EVIDENCE_PLATFORM_DESIGN.md` §1, `docs/architecture/SENSOR_EXPLORER_DESIGN.md`
- `docs/sensors/` (the physics behind every hint)
- [sensor_state.md](sensor_state.md): stored facts as box colours, original recordings without an export, the player on its own
- [sensor_data_explorer.md](sensor_data_explorer.md), [gt_only_capture.md](gt_only_capture.md), [synthetic_runs.md](synthetic_runs.md)
