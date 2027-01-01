# Sensor state in the Sensor Player 🟡 (seen on two real recordings of 10 frames; larger stores pending)

## What it answers
- Could the camera see this object, and if not, what hid it? Which sensors have points on it, and does the stored count fit what is drawn?
- Where is it on the road (our lane, across, beside), which way does it go, is it in our way?
- Which objects of all recordings have a given set of facts ("hidden by traffic, closer than 40 m"), and what does such a scene look like?

The facts come from a **sensor state store** (`modules/sensor_state`: one row per labelled object, Parquet). The player shows them as
stored; it computes no fact. What it counts itself (points in the drawn box) is shown next to the stored value as a check.

## How to use
1. Build a store once: `python -m sensor_state build --plugin NAME --reader NAME --data <dataset folder> --out <store folder>`.
2. Open the **Sensor Player**, click **Sensor state** in its toolbar, enter the store folder, the dataset folder and the split.
   The feature is off until then (`sensor_state.enabled`).
3. Choose the run **Original data · <split>** (its sequences are the recordings), or any run bundle of the same recordings. Press Space.

| Control | What it does |
|---|---|
| Colour boxes by | visibility, road place / lane, direction, seen by, in our way, or any number of the store. The same colours in camera, 3D, bird's-eye view and table |
| Legend | counts of this frame; click an entry to show only these objects, click again for all. Grey dotted = unknown: the store could not know the value |
| Our path | the path we really drove and a band one lane wide. Both are **estimates** (no map, no lane detector); the solid band ends where the recording ends. A newer store extends the path a little: dotted and fading; boxes placed on it are dashed and marked "on the extension" |
| Quiet points | points in grey by height and none in the image, so that the boxes stand out |
| Camera | auto = the camera that shows the selected object best. **all around** (data with tv cameras): front above, left and right at the sides, rear below, fc1 or one of its crops in the middle; ⤢ on a picture shows that camera alone, again goes back. The stored visibility was judged for the cameras named in the tooltip only |
| ⇄ (top right of the bird's-eye and the 3D view) | the two change places; the choice is remembered. ⛶ next to it fills the window |
| Click a box | facts card: verdict, the box in front, stored and counted points, the track over the recording (click = jump), every fact by group. Meaning on hover, the reason next to each unknown value |
| Objects | table of this frame, this recording or **all recordings** (filtered, sorted and paged by the backend). A click selects the object and jumps to its frame, also in another recording |
| Section below the views | all cameras, statistics, sensor health, boxes table, as before; computed only while it is open and the player is paused |

**Metrics for this selection** (bar): the filters become a condition in [Query & Cohorts](query_and_cohorts.md), with precision, recall and false boxes over
all recordings. The other way round, a missed object or a false box clicked there opens here: the object is selected, the predicted box is drawn dashed in the
camera, 3D and bird's-eye view with its score (red: false box), and the camera that sees it best is on the stage. "Back to the metrics" stays in the bar, also while **Models** is on.

Keys: `o` table, `v` next colours, `,` `.` previous / next object by distance, `i` the box in front; the player's own keys are unchanged.

**Hidden by traffic:** the selected box and the box that covers most of it carry a tag, an arrow leads from one to the other, and a dotted
line shows the sight line from the camera. In the image a hidden box is dashed, whatever the colours mean.

**Points inside:** *stored* is the value of the store, *in the box* is counted in the box as drawn, *same rule* with the store's enlarged box
(for lidar without the ground). "Same rule" must agree on original data; the reasons for a difference are listed under the table.

## Building the scene facts without a model
Run Control: "Build scene facts (no model)" (`commands/64_scene_facts.sh`), also reached by the button "Build scene facts ..." in the card "Results
store" and in the folder form of the player. Check (writes nothing), Try (a few sequences into `<folder>_rehearsal`), then Build; starting it again
computes only what is missing. Scene facts depend on the data only: no checkpoint, no GPU, no torch. Which sensors a model has is chosen when asking (`docs/architecture/SENSOR_SETS.md`, coming next); until then "the camera sees it" means the front camera (`NIGHT_CAMERAS`, default `fc1`, read by the night and by this command alike, so both give the same facts and a later night finds them and computes none again). A finished check offers "Build now", a try "Build all"; a finished try or build offers "Open in player", which sets the results store, the original data folder and the split and opens the first sequence that has facts. Beside it, "Add a model" fills the form of a model run on
these facts (Rehearse first); after it, "Show results" opens the weak spots in Query & Cohorts ([run_control.md](run_control.md)). On a sequence without facts the bar of the player has the button "Go to a sequence with facts".

## Several models on one recording
**Models** in the toolbar draws the stored results of several models into the same views (plugin `task.result_layers`; contract and reasons:
[docs/architecture/RESULT_LAYERS.md](../docs/architecture/RESULT_LAYERS.md)). A model has one colour and one line style on every recording; the shape says
what happened:

**Your other runs:** every night and rehearsal has a results folder of its own, and the player shows the one that is open. **+ Add other runs …** below the list of models (also in **Choose …**) lists them all:
tick the ones to see together, and the player draws them on the same recording and frame, each in its colour. A run that cannot be ticked says why.

**n more of your runs have this sequence**, below the list of models (click to open): your other runs that have the sequence on screen. **+ Add** draws one beside the models shown now. The first time its results are copied into one folder
with the others, which takes a few minutes for a large night.

What is ticked in the list stays drawn when you add a run; an unticked model is offered below again. Older nights that hold the scene facts and the results in one folder can be added too.
A run that was judged with other scene facts is matched with the labels of the first ticked run first (CPU only, once); its own folder is not changed.

**A night that ran on another computer:** copy its whole results folder (named by date and time) to this one, then **+ Add other runs …**, **Add a results folder …**, and choose it, or a folder that holds
several. It is only read, can be anywhere, and stays on the list until you click ✕, which deletes no file. If this computer does not have the scene facts it was judged with, tick a run that has them too: its labels are used for both.

**Choose …** opens the list of all sequences: each with road type, time of day, weather and labelled time as far as the scene facts have them (search by these words
or by a pasted key), and beside it the models with role, date, config, checkpoint and your own note. *full* = the model ran on every frame, *not ready* = its
boxes are in the store but not connected with the labels (**Prepare** does that). What is not recorded about a model is said once, under *Details*.

| On screen | Means |
|---|---|
| white box | label. Thin and quiet: every shown model found it, so the boxes of the models are not drawn. A stroke through it: nobody found it |
| label in dashes | no shown model evaluated this frame or covers the object: nobody missed it |
| pips above a label | one per model, always in the order of the list: filled = found, half = its score is under the limit, ring = nothing there, bar = the model did not evaluate this frame or does not cover it |
| box in the colour of a model | drawn only where the models differ, for the model on **Solo** and for the selected object |
| cross at the corner | false box (no label within the match distance). Pips on it: these models have it too, so the label is worth a look |

**Differences** (`d`) hides what the models agree on, `n` / `Shift n` goes to the next / previous difference, `Alt 1` ... `Alt 8` shows or hides a model. A click on an
object opens its card, also when no model found it (a second click on it takes the lidar or radar point under the mouse): a close-up from above, score, distance and heading error of every model, and the distance between the models. *Score from* is the
limit of one model; it changes only what counts, the pairs stay as the store matched them. The **Models** table counts on common ground (frames and labels
that every shown model covers) and says what was left out; an offline model is marked, because it sees more than an online one. A recording without
labels has *agree* and *differ*, never found or missed.
**Same track or new detection**, in the card of a labelled object: for every shown model, whether its box still belongs to the track it had before. The bar is the whole time the object is
labelled; another shade is another track, a striped part is the same track with its box too far from the label to count, an empty part has no box, a frame around a part is a box without a track yet. Click a part to go there. A model keeps the number of a
track while the same memory query follows the object, so a new number means the old track was lost and the object was detected afresh.
 **Choose** lists the recordings with the models computed for them, **Add results** imports a saver folder.
**⋯** of a model shows its config and checkpoint, the range it was judged in and its number of classes (point at it for their names). The name is the
one of its latest run, unless you typed one. **Colours**: every model gets its own, and the first row, *Ground truth*, has one too. Click **⋯** to change either; the
colour of the ground truth holds in every view (setting `appearance.gt_color`). Green is not given by itself, as the ego lane is green.
**Range** draws the area each ticked model is judged in, in its colour: what lies outside is neither found nor missed, and the card of an object says why it was not
judged (range, ignore area or unknown class). **Out of range** puts a tag under such an object, with a dot in the colour of each model that is not judged there; click it to hide the
tags. *What was left out?* under the table counts them per model. **Point counts** writes the lidar (L) and radar (R) points inside every labelled box. **Brightness** lifts the grey points.

## The original dataset as a run
Nothing is converted or copied. `original.<split>` is a read-only run with the manifest, frames, point tensors and images of a bundle, made on
demand (`backend/gtdebug_backend/store_virtual.py`). So the player, camera views, 3D and playback need no second path.

- One run per split; its sequences are the recordings, `split_sha` is the recording key. The frame clock is the label time, as in the store.
- Not the same as an exported bundle: every label is kept (the bundle drops boxes outside the training range), lidar has x, y, z, intensity.
- Memory only: points up to `sensor_state.cache_mb` (about 13 MB per frame). The persistent cache is skipped for these runs.
- Freshness: the state of the dataset's table logs is looked at every 5 s; a change opens the run anew. Images carry an ETag of their content.
- Analyses over a whole run (summary, studies, evidence) need a bundle and say so.

**On run bundles** the facts are matched by the split hash of the sequence (`sequences[].split_sha`), the label time (within 50 ms) and the
original track number. A bundle without the hash cannot be matched, and the bar says so: captures carry it when a recording filter was
used, exports of the direct reader since 2026-12-22.

## Playback
A frame is unpacked once (lidar and radar together) and the frames ahead are loaded in the background. When playing starts, the player first loads
as many frames as it needs to reach the end without a stop, judged by the measured pace ("Buffering 3 of 6 frames"). All points are drawn
unless the memory guard or the point limit of the player thins them; then the toolbar says "decimated".

Measured on the development PC (4 cores, all of them busy with other work the whole time), 380 000 lidar + 30 000 to 110 000 radar points:
first access 1.1 to 2.1 s per frame, from memory 0.05 s; 5 to 14 s of buffering for a recording of 10 frames never seen before, then a steady 2.1
frames per second, the recorded rate (430 to 500 ms between frames, 467 recorded). Not measured on an idle machine.

## The player on its own
`python -I -B backend/run_player.py` (installed: `gtwb-player`) starts the same code with the solution `solutions/player.toml`: only the Sensor Player,
no sidebar, settings behind the gear, this computer only (127.0.0.1, port 8770). The first start asks for the folders.

To take it elsewhere without the repository: `python tools/dev/product_export.py DEST --set player` copies the smallest set of folders:

| Folder | Why |
|---|---|
| `backend/`, `frontend/`, `config/`, `solutions/player.toml`, `knowledge/sensor_hints.json` | server, player, defaults |
| the reference integration (`integrations/`) and its direct dataset reader (`adapters/`) | the dataset as recordings (another dataset: another integration with a `scene_source`) |
| `modules/sensor_state/` and the dataset plug-in next to it | only to build a store; the player reads a store without them |

It needs Python 3.12 or newer with numpy, pyarrow, duckdb and deltalake (`uv sync` in the copy).

The exact paths are in `tools/dev/product_export.toml` (`[sets.player]`).

## Pieces
| Piece | Path |
|---|---|
| Store reader, routes `/api/x/sensor_state/...`, run provider | `backend/gtdebug_backend/sensor_state_view/`, `ext/sensor_state.py` |
| Contracts `RecordingSource`, `RunProvider` | `backend/gtdebug_backend/api/protocols.py` |
| Run without a bundle | `backend/gtdebug_backend/store_virtual.py`, hooks in `store.py`, `server.py` |
| Metrics for a selection (routes `metrics/...`, the module as a process) | `backend/gtdebug_backend/sensor_state_view/metrics*.py`, `query_files.py`, `results.py`; view: [query_and_cohorts.md](query_and_cohorts.md) |
| Dataset adapter, fast point reader | `integrations/gtwb_integ_ref/scene_source.py`; `scene.py`, `pcd_np.py` of the direct dataset reader |
| Player layer | `frontend/js/tabs/ext/sensor_state_*.js` (`layer` hooks, `model` pure logic, `card`, `table`, `setup`, `facts` names and meanings), `player_stage.js` (arrangement), `player_buffer.js` (buffering), `components/ext/boxDraw.js` |
| Tests | `tests/backend/test_sensor_state_view.py`, `test_store_virtual.py`, `test_pcd_np.py` of the direct reader, `tests/integration/test_scene_source.py`, `test_player_export.py`, `tests/frontend/test_sensor_state.js` |

## Limits
- Stores of different age work: a fact or group that is missing is not offered. The player draws the extension of the path from the stored
  poses and settings with the rule of the store (compared on two recordings: at most 0.2 m apart for 49 objects).
- The store gives no meaning per column yet; names and meanings of the known facts are in `sensor_state_facts.js`. A meaning in the manifest wins.
- "Visible" means not hidden by a labelled box. Visibility is experimental: boxes are bigger than the objects, and what is not labelled hides too.
- A recording with more than 50 000 stored objects gets colours for its first frames only (a message says so).
- The dataset run holds the whole split as one manifest and has no bound on its size. Measured with a fake source: about 0.3 KB of memory
  and 50 bytes of manifest JSON per frame (100 000 frames: 29 MB and 4.9 MB; 1 million frames: 293 MB and 49 MB, linear). The cached rows of the
  integration come on top (not measured), and after a dataset change the old and the new run exist together for a while. Fine at the sizes
  tried; a split near a million frames would need the frame list per sequence on request (a separate change, not planned).
- The interface follows the workbench theme; the colours were checked for colour blindness on both (unit test), not with people.

## Related
[sensor_player.md](sensor_player.md), [solutions.md](solutions.md), `modules/sensor_state/README.md` (what each fact means),
`feature_development/sensor_state_evaluation_platform/design/SCENE_VIEW.md` (design)
