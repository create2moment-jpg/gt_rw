# Comparing N model results on one sequence: design and build plan


Status: adopted 2026-12-22 with the defaults of section 7; steps 1 to 3 are built (player, differences, import, picker). Frozen contract of step 1: section 8.

## 1. Where we are

The workbench has two unrelated "run" concepts and two unrelated comparisons. Neither comparison can show two saver runs in the player.

| Today | Evidence | Verdict |
|---|---|---|
| A workbench run is a bundle: scene and predictions fused in one folder, with `frame.detections` | `backend/gtdebug_backend/store.py`; `compare.py:25` | Blocks N models: every model drags its own copy of the scene |
| The original dataset is one virtual run per split, with `detections: []` hard-coded | `store_virtual.py:113`, `sensor_state_view/runs.py:34` | This is already the right Scene: one source, no copy |
| A store run is Parquet `prediction` + `prediction_frame`; a match set is `run_frame` + `match` + `prediction_path`; keys survive appends | `modules/sensor_state/src/sensor_state/runs/tables.py:34-97`, `run_store.py:27-35` | This is already the right Result Layer data |
| The player draws one predicted box, fetched per click | `sensor_state_view/results.py:154`, `frontend/js/tabs/ext/sensor_state_layer.js:83,428-433` | A single `shown` variable, not a layer; the player has no hit/miss/false colouring for store runs |
| A/B is hard-wired in the top bar | `frontend/js/main.js:194,298,398`; `runB` appears in 16 frontend files | Global state for a per-view concern |
| Compare tab pairs bundles by sequence id + frame index, not time | `compare.py:118-121`, `server.py:530-536` | Fails for different frame rates and for saver runs |
| run_diff is a second A/B comparison without labels, with its own job | `run_diff/diff.py:28-53` | Its semantics are useful; it is a duplicate surface |
| Metrics accept 1 or 2 runs | `sensor_state_view/metrics.py:77`, `metrics/engine.py:433`, `frontend/js/tabs/ext/metrics_view.js:255,353` | Paired statistics stay at 2; N needs N single calls |
| Import is command line only | `metrics_view.js:135-136` | Violates "everything from the GUI" |
| A bundle reader for the store was never built | `feature_development/sensor_state_evaluation_platform/design/RUNS_AND_MATCH.md:48` | Bundles cannot become layers yet |
| Two implementations of the same greedy rule | `backend/gtdebug_backend/matching.py:1-12`, `modules/.../matching/greedy_center_bev.py` | Forced by "modules/ is not imported"; do not add a third in JS |

What already fits:
- Recording identity by split hash and frame link by time within 50 ms: `sensor_state_view/service.py:24,210-225`.
- The provider and source ports: `api/protocols.py:104-137`.
- One match pass per distance at the lowest stored score, so a score limit is a pure re-labelling: `RUNS_AND_MATCH.md:34`.
- Match-again as a GUI job: `metrics.py:201-262`.
- A server-side folder browser with allowed roots: `backend/gtdebug_backend/launcher_browse.py:1-11`.

## 2. Target model

One Scene, N Result Layers. The Scene never knows a model; a layer never carries sensor data.

```
 original dataset --RecordingSource--> SCENE (time axis, sensors, labels)     one, read-only
                                          |  recording_key + frame_key + object_key
 saver folder (A6000 / Azure) --add-run--+
 gt_rw bundle (detections) ---reader-----+--> sensor state store: run + match set   (home of boxes and statuses)
 later sources ----------------reader----+            |
                                          ResultLayerProvider (port, workbench, DuckDB read-only)
                                                      |  LayerRecording (columns, one recording)
                         player: LayerSet (pure JS) --> merged BEV / 3D / camera, strips, score table
                                                      |  detail_ref (optional)
                                          bundle tabs (queries, decoder layers) for layers that have them
```

| Element | Owner | Contract |
|---|---|---|
| Scene | `RecordingSource` via `VirtualRun` (exists) | frames by `(recording_key, frame_time_ns)`; labels carry `object_key` |
| `PredictionReader` (adapter, exists) | module | `describe`, `recordings`, `frames`, `boxes`; new readers only here |
| Layer = one match set of one run | store | identity `match_set_id`; display identity = model |
| `ResultLayerProvider` (new port) | workbench `result_layers/` | `layers(recording_key) -> [LayerInfo]`; `recording(layer_id, recording_key, distance) -> LayerRecording` |
| `LayerRecording` | port data shape | `frames[time_ns, frame_key, link_status]`; `boxes[prediction_key, frame, class, score, x, y, z, l, w, h, yaw, object_key or null]`; `labels[object_key, frame_key, pair_score or null, supported]`; `limits`; `detail_ref` or null |
| `LayerSet` (pure JS) | frontend | status per layer under its score limit, found-by mask, agreement clusters, disagreement frames, sequence counts |
| Display registry | workbench settings | name, colour slot, line style, role (online / offline / reference) per model |

- **Identity.** Labels join layers by `object_key`. Unlabelled boxes are joined by an agreement cluster (section 3). Frames join by the dataset `frame_key` from `run_frame`.
- **Time alignment.** A layer without an evaluated frame near the scene frame shows "not evaluated": a gap on its strip, never misses. This matches `tables.py:66-68`.
- **Model key.** `run_family_id` hashes reader settings and limits (`run_store.py:27-31`), so the same checkpoint imported with another score floor becomes a new family. Key the display registry on `(checkpoint_sha256, config_name)` and fall back to the family id.
- **Where matching and scores live.** Only in the module. The workbench reads stored results and counts them. Split scores come from the existing `metrics` route, one call per layer.
- **Richer layers.** A bundle-backed layer sets `detail_ref = {run_key, seq, index, det_id}`. The player offers "open in Queries / Internals" for it. Nothing else reads that field, and slots are never paired across models.
- **Bundles as layers.** A `gt_rw_bundle` reader imports their boxes into the store. This is a small rebuildable derivative carrying the bundle's fingerprint; the bundle stays the home of everything else. I prefer that over a live adapter, which would bring a second matcher and a second metric path (open question 1).

## 3. Comparison semantics

| Case | Per object or box | Shown |
|---|---|---|
| Label, all layers hit | found-by mask is full | label only, plus one pip per model; no model boxes |
| Label, some hit | mask is partial | label, the hitting models' boxes, hollow pips for the missing ones |
| Label, none hit | mask is empty | label with a "missed by all" mark |
| Label with a false box of another class within the match distance | `LayerStatus.other` (nearest pairs first, one box per label) | ring with a dot and both classes in words; no cross on the box. Counts as before |
| False box, clustered across layers | shared false box (labels become suspect) | one box per model, same cross marker, count tag |
| False box, one layer | only that model | that model's box with cross marker |
| No labels | clusters only: agree / partial / single | wording is "agree" and "differ", never hit or miss |
| Position | pairwise centre distance and yaw difference inside a cluster; to the label when one exists | in the selection card, not on the canvas |

- **Agreement cluster.** Per frame and class, take all layers' boxes above their limits in descending score. Each box joins the nearest cluster within the match distance that has no member of its layer; otherwise it opens a new cluster. This is deterministic and needs no anchor layer. It is computed in the backend with the existing `matching.py` rule, not in JS.
- **Fairness.** The default scores use the common ground: frames all selected layers evaluated, labels all support (range and classes), cut at the highest of the lowest stored scores. The engine already does this for two runs (`engine.py:501-529`). The header states what was left out. A toggle shows each model on its own range. Scores are never compared across models as numbers; the fair operating points are "each at its release limit" and "equal false boxes" (`RUNS_AND_MATCH.md:39`).
- **Offline model sees more.** Its role label is always visible, and the score table marks it "not a like-for-like competitor".
- **N > 2.** Collapse agreement as in the table above, and draw model boxes only where layers disagree, or for the solo or selected layer. Paired statistics with intervals stay pairwise against a chosen baseline; there is no N-way statistic.
- **Offline as reference.** This is useful on unlabelled sequences and for label-quality suspicion. Its table is separate and titled "against reference: <model> (not ground truth)". Its columns are "agrees with reference / not in reference / reference only", never P, R, TP or FP. On labelled sequences the reference's own P and R against labels stand beside it. It is view-only at first (section 6, step 7).

## 4. The view

It is a layer panel inside the existing Sensor player, not a new tab.

- **Channels.** Model = hue (Okabe-Ito slots, fixed per model) plus line style (solid, dashed, dotted, dash-dot), so hue is never the only cue. Status = shape: hit plain, false with a corner cross and hatch, below limit thin and faint. Label = neutral grey or white, thicker, with pips. Facts colouring ("colour boxes by") keeps owning the label colour.
- **Layer list.** Per row: visibility, solo, score limit slider (floor = stored lowest score), name, role, line swatch, "not evaluated here".
- **Difference mode.** Hides everything all layers agree on.
- **Only the objects that fit** (`result_layers_filter.js`). One wish per model and one for the label (has, has not, any) plus the groups found by all / some / none; linear in the number of models. They replace the differences for the views, the steps and the strip. Design: `docs/improvement_plans/topics/designs/UI-1_compare_many_models.md`.
- **Timeline.** One strip per model (hit / miss / false density, gaps where not evaluated) plus one disagreement strip; click to seek.
- **Score table beside the player.** Rows are models. Columns are P, R, F1 and FP for this sequence (counted from stored results) and for the split (metrics route), with the common-ground note. Clicking a number opens that list.
- **Side by side.** An alternative for exactly two layers, reusing the camera layout; no N-grid.
- **Keyboard (proposal).** `d` difference mode, `n` / `Shift+n` next / previous disagreement, `s` solo, `v` side by side, `Alt+1..9` toggle layer. Check these against `core/keyboard.js` and the player first: plain digits switch tabs (`tabs/registry.js:110`).

Absorption, so nothing exists twice:

| Old | Becomes |
|---|---|
| Compare tab (`tabs/compare.js`, `compare.py`) | two layers plus difference mode; its change labels become found-by transitions |
| run_diff ranking | the disagreement strip plus a "most different frames / recordings" list over clusters |
| Top bar run B | removed last; the layer selection lives in the player's tab state |
| Metrics a/b selector | stays, for paired statistics; fed from the same layer registry |

## 5. Import path

A form in the layer panel, "Add results":
1. Pick the folder with the server-side browser, restricted to allowed roots as in `launcher_browse.py`. No free path comes from the page.
2. Enter a name and role.
3. **Check** (dry run): reader `describe`, number of recordings, overlap with the dataset version, limits known or unknown, checkpoint hash.
4. **Import** (`add-run --append`) and **Match** (four distances) as one background job, on the `MatchJob` pattern.
5. The layer appears with the colour and style of its model. A new model takes the next free slot and keeps it.

An Azure download is the same saver folder. Attaching a whole second store waits.

## 6. Steps

| # | What | Files | Size | Who | Test |
|---|---|---|---|---|---|
| 1a | Port, store provider, route `layers` and `recording`, agreement clusters | new `backend/gtdebug_backend/result_layers/{__init__,port,store_provider,merge,settings}.py`, `ext/result_layers.py` | ~450 lines | Opus (critical: this is the contract) | synthetic store with 2 runs: statuses equal the `match` rows; path containment |
| 1b | `LayerSet` pure logic: status under limit, masks, sequence counts | new `frontend/js/tabs/ext/result_layers_logic.js` | ~250 | Sonnet, parallel to 1a on a frozen JSON fixture | counts equal `metrics --where recording_key=...` on the fixture |
| 1c | Panel, drawing in BEV / 3D / camera, sequence score table; one hook in `player.js` | new `result_layers.js`, `result_layers_style.js`; `player.js` (hook only) | ~500 | Sonnet, after 1a | two synthetic runs visible; solo; limit slider |
| 2 | Difference mode, strips, jump keys, label-free agreement view | `result_layers_logic.js`, new `result_layers_strip.js` | ~350 | Sonnet | disagreement frames on the fixture |
| 3 | GUI import job | new `result_layers/import_job.py`, `result_layers_import.js` | ~350 | Sonnet; Opus reviews the path gate | refused outside roots; second import appends |
| 4 | Split scores for N layers, baseline deltas | `result_layers.js`; reuses `metrics` route | ~150 | Sonnet | N single calls, cached |
| 5 | `gt_rw_bundle` reader plus `detail_ref` | `modules/sensor_state/.../runs/readers/gt_rw_bundle.py`, provider | ~250 | Sonnet | bundle boxes equal layer boxes |
| 6 | Retire Compare, run_diff, run B after parity | `compare.js`, `compare.py`, `run_diff/`, `main.js` and 15 more files | large | Sonnet, alone | suites green |
| 7 | Reference scoring in the module (labels taken from a run) | module `match` | wait | Opus | wait |

- Step 1 is the one-day value: two or more saver runs merged in the player with status marks and the sequence scores.
- Steps 2, 3 and 5 can run in parallel after step 1; they touch disjoint files, except that step 2 owns `result_layers_logic.js`.
- Step 4 follows step 2. Steps 6 and 7 can wait.

Do not build:
- N-way paired statistics.
- A matcher or metric in JS.
- A new store format.
- Multi-store federation.
- Slot or query pairing across models.
- N-grid side by side.
- Track association across models.
- Score calibration.

## 7. Risks and open questions

1. **Bundles as layers copy their boxes into the store.** Megabytes, rebuildable, one matcher. The alternative is a live adapter with zero copy but a second status path. Default: import.
2. **Which numbers lead the score table.** Common ground (all selected models' shared frames, range and classes) or each model's own range. Default: common ground, with the toggle and the left-out counts shown.
3. **When the old Compare tab and run B go.** Default: they stay until step 6 shows parity, then are removed in one change. Until then the Compare tab carries a link "open as layers" so there is no dead end.

Technical risks to watch:
- The per-layer limit slider relies on `RUNS_AND_MATCH.md:34`; I did not read `matching/classify.py` in full, so 1a's test must prove it.
- Layers must share a matched distance, otherwise `metrics.py:108-110` refuses; offer match-again in place.
- The payload for one recording must be capped and columnar.
- Models imported without a checkpoint hash cannot keep a stable colour until named in the import form.


## 8. Contract of step 1 (frozen, version 1)

`GET /api/x/result_layers/layers?recording_key=K` ->
`{"version":1,"recording_key":K,"dataset_version":D,"layers":[{"id":match_set_id,"run_id","name","model_key","role":"online|offline|reference|","slot":0..7,"line":"solid|dashed|dotted|dashdot","score_floor":0.05,"release_score":0.3 or {class:score},"distances":[0.5,1,2,4],"limits":{...},"evaluated_frames":n,"synthetic":bool}]}`

`GET /api/x/result_layers/recording?recording_key=K&layers=id1,id2,...&distance=2` ->
```
{"version":1,"recording_key":K,"distance":2,"frames":[{"frame_key","index","time_ns"}],            one row per dataset frame, in time order
 "labels":{"object_key":[],"frame":[],"class":[],"track":[],"ignore":[]},                          columns; frame = position in frames
 "layers":{id:{"evaluated":[0|1 per frame],
    "boxes":{"key":[],"frame":[],"class":[],"score":[],"x":[],"y":[],"z":[],"l":[],"w":[],"h":[],"yaw":[],"track":[],"label":[index in labels or -1],"cluster":[id],"supported":[0|1]},
    "label_state":{"supported":[0|1 per label]}}},
 "truncated":false}
```
Rules: a box with label >= 0 is the pair of that label in this layer at this distance (one matching pass at the lowest stored score); it is a HIT when its
score >= the limit of the layer, else the label is a MISS "score too low". A label without a pair is a MISS. A box with label -1 and
score >= limit is FALSE. A frame that is not evaluated has no misses. `cluster` joins boxes of different layers that mean the same thing (section 3),
also without labels; clusters are formed at the lowest stored scores and stay when limits move. Car coordinates of the frame as in the player.

Additions to version 1 (only new fields and routes, the fields above are unchanged):
- `labels` also has `x, y, z, l, w, h, yaw`: the box of the label, in the axes and units of the layer boxes (metres, yaw in radians).
- `layers` also has `saved` (the look of the model is stored, not only proposed) and `meta` (what is known about the model and the run).
- `layers` also has `family` (the run family: the identity of a layer, it stays when a run grows; `model_key` is only for name, colour, line and role) and
  `release_base` (the limit of the classes a per-class `release_score` does not name). Of a family the newest run that covers the recording counts, and of
  that run the newest match set, here and in `catalogue`.
- Common ground is also a common range and common classes: a false box where another chosen model could not have one is left out and reported. The
  paired comparison of the module (`metrics/engine.py`, two runs) cuts only the labels so; its false boxes are not cut to the shared range yet.
- Not counted: a box with `supported` 0, a label with `label_state.supported` 0 or `ignore` 1 together with its box, a frame with `evaluated` 0.
- A chosen layer that was not matched at `distance` gives 409 `distance_missing` with its distances. With more than 120,000 boxes the later frames are
  given as not evaluated and `truncated` is true.
- `POST display {models: {model_key: {name, slot, line, role, about}}}` keeps the look of a model. Send only the fields that changed: the rest stays as
  stored, or as proposed while nothing is stored, so neither a new colour nor an old page erases `about` (at most 300 characters, kept on this computer). `layers` and `catalogue` give `about` back. `import/...` belongs to "Add results".
- `GET catalogue` lists which models were computed for which recording, one row per import (the newest run of an append chain; two separate imports of one
  family are two rows, and per recording only the newest counts, as above). It answers also before there are scene facts (`dataset_version` null, every
  model `not_matched`). Added for docs/architecture/STORAGE.md: per model `about`, `family`, `limits`, `imported`, `waiting`, `not_in_facts`, `bytes`, `matching_bytes`; per recording
  `waiting` (imports whose boxes are not matched yet; only recordings of the scene facts), `replaced` (imports that a newer one of their family takes over) and `words`, `labelled_s`, `labelled_frames` (road type, time of day, weather, labelled time; never
  a place, a street or a vehicle); at the top `words` (`ready`, `reading`: ask again in a moment, `failed`, `none`) and `store` (name, path, scene facts in use,
  sizes from the manifests). The full shape is in the header of `result_layers/catalogue.py`. No data file is opened in the request: `evaluated frames`
  are the rows of `run_frame` with a frame key, from its manifest; the words are read once per dataset version on a thread of their own.
- `GET errors?family&distance&score` gives the errors of every sequence of one model (missed, wrong class, false), counted as the player counts them; for "search by model errors".
- Labels and boxes in ignore areas (`ignored`) are "not counted", like those outside the range.
- An error of these routes names in `details.fix` the setting that is missing (`set sensor_state.enabled`, `set sensor_state.store_folder`).
