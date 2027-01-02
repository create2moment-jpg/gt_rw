# The night on the A6000: facts, model, matches, tables

Block diagrams of all steps and options: [How the runs work](HOW_THE_RUNS_WORK.md).

One command, from a local Loomy test set (about 350 recordings) to a store you can ask questions the next morning. It never
writes into the dataset or the project and sends nothing anywhere.

## 1. Set (once, in `commands/env.local.sh`)
```sh
export NIGHT_DATA="/path/to/the/loomy/test/folder"        # read only
export NIGHT_STORE="/path/to/a/NEW/result/folder"         # state and chunks: <NIGHT_STORE>.night
export NIGHT_CHECKPOINT="/path/to/model.ckpt"             # or TRIFOCAL_CHECKPOINT_PATH as for 25_eval_capture.sh
export NIGHT_DATASET_VERSION="14"                         # a number (your dataset version); NIGHT_DATASET_NAME defaults to dyo_ground_truth
export NIGHT_BATCH="auto"                                 # as Tune found, else 8; or a number
```
From the GUI: Run Control, "Overnight: facts, model, matches, tables". After a finished scene facts build the button **Add a model** fills that form; choose
config and checkpoint, Start (Rehearse), then **Show results** or **Run the night** at the end of the log. In the morning **Show results** again, or **Continue**.

Everything else has a default (`commands/README.md`, section "The night"). For the GT config set `NIGHT_CONFIG=sparse_detection_temporal_ground_truth_loomy`.

### The release config
Dataset folder: the one with the usage folders of `release_multitask`. In the form: Config `release_temporal_1v5r_trifocal`, Dataset name `release_multitask`,
Dataset version `1` (yours), Checkpoint = the **release** checkpoint. In the shell:
```sh
export NIGHT_CONFIG="release_temporal_1v5r_trifocal"
export NIGHT_DATASET_NAME="release_multitask"
export NIGHT_DATASET_VERSION="1"
export NIGHT_CHECKPOINT="/path/to/release.ckpt"           # set it: the default (TRIFOCAL_CHECKPOINT_PATH) is the detection-only model
```
Only the detection runs: the occupancy task is switched off (`task_configs.occupancy=null`), its weights in the checkpoint are ignored. Only recordings that belong to the
detection task are used. Rehearse first and look at:
- no line "the checkpoint does not fit the config". It means that weights were missing: the numbers are not those of the trained model.
- no line "holds N of M recordings twice". It means that another task of the config still runs: `NIGHT_OVERRIDES="task_configs.<task>=null"`, then start again.
- "RECORDINGS ... complete" for all of them, and evaluated frames that link to the facts.
- the peak GPU memory: it is higher than for the detection-only config.
- `ended as soon as the predictions were written`: this is right. The project's evaluator would go on with its own metrics, 10 minutes and more on the CPU for
  every part while the GPU waits; nothing here reads them. `NIGHT_PROJECT_METRICS=1` (*The project's own metrics too* in the form) keeps them.
- no line "the evaluator failed ... after all predictions were written". The predictions are good, only the project's own metrics are missing; the reason is in the chunk's `log.txt`.

Update the workbench before a night starts or after it has ended, not in between. If a started night says "belongs to another setting" after an update, give it a new
`NIGHT_RUN_NAME`; what is in the store stays.

### Facts first, without the model (optional)
The facts of the 350 sequences do not need the checkpoint or the GPU: `sh commands/64_scene_facts.sh` (Run Control: "Build scene facts (no model)")
can build them days before, on any CPU machine, with the same data folder, store, split, dataset name and version as the night. Scene facts depend on the data only: no checkpoint, no GPU, no torch. Which sensors a model has is chosen when asking (`docs/architecture/SENSOR_SETS.md`, coming next); until then "the camera sees it" means the front camera (`NIGHT_CAMERAS`, default `fc1`, read by the night and by this command alike, so both give the same facts and a later night finds them and computes none again).

## 2. Rehearse (10-15 minutes), then start in the evening
```sh
sh commands/63_overnight.sh --rehearse     # NIGHT_BATCH recordings, own folders <store>_rehearsal; read its last lines
sh commands/63_overnight.sh --check        # paths, GPU, disk, dataset readable, split hashes found, estimate from the rehearsal
sh commands/63_overnight.sh                # the night (detached over SSH; a dropped connection does not stop it)
```
The rehearsal prints the settings the evaluator resolved (bev layout, run mode): look at the bev layout and detection ranges once and
compare with a cloud run's `composed_config.yaml`; if they differ, set `NIGHT_ENVIRONMENT` / `NIGHT_OVERRIDES` (see the end), and ask.
Labels and boxes beyond the evaluation range count nowhere. The night reads the range (`map_detection_ranges`) and the grid labels are loaded from (`bev_layout` of the box label
loader) from the same settings and says them: `judged within 100 m, x -96 to 192 m, 48 m to each side of the car`. The grid cuts labels only, as in the project.
`grid not known` means labels far to the side count as missed: the warning names the command that sets it (no GPU).
`evaluation range unknown` means far labels count as missed: fill in "Evaluation range (m)" (`NIGHT_EVAL_RANGE`) and start the night again. After a finished night this only
matches again, without the GPU; "Set the evaluation range" beside the numbers in Metrics does the same for one run.
A range set there stays when the night goes on; only the form field replaces it. If chunks were evaluated with different ranges, none is used and the warning names both.
It also prints the peak GPU memory, frames per second and the facts time. Rehearse with `NIGHT_BATCH=1` once in another `NIGHT_STORE` if you
want to see that a batch does not change the boxes (compare the two with `62_metrics.sh`).

## 3. In the night and in the morning
```sh
sh commands/63_overnight.sh --status       # one line; also <NIGHT_STORE>.night/status.txt
sh commands/70_session.sh list             # the detached job; attach <name> | stop <name>
```
Stop it any time (Ctrl-C or `stop`); the same command again continues. A chunk that fails (crash, out of GPU memory: retried at once
with half the batch, longer than `NIGHT_CHUNK_TIMEOUT_S`, saver wrote fewer recordings than asked) is logged, retried once at the end (not when the same
data came twice: the same settings give the same) and named in `<NIGHT_STORE>.night/summary.txt`. Read that file first, including every WARNING (for example "frames do not link to facts by time").
**How a run ended** stands in the last lines of its log: `RESULT`, `WHAT WENT WRONG` (only what still holds), `SOLVED BY THE RUN ITSELF`, `WHAT TO DO` and
what the exit code means. 0 = no open problem. 1 = finished with a warning, or some parts have no result (`RESULT` says which). 2 = a setting is wrong, nothing was
evaluated. 130 = stopped. The Runs table shows the same words.

**Run name:** in Run Control it is the name of the config plus your addition (the line under *Config*). In a terminal it is `NIGHT_RUN_NAME`, default `night`.
A name that was given gets the type of the run in front in every list, table and export folder: `rehearse_<name>` or `nightly_<name>`. Work folders keep the bare name.

**When the evaluator fails**, the log says the reason in words, with the exit code, the last lines of its log and the path of the full one. Its options and config are
tried before the scene facts are built (half a minute, no GPU): a wrong one ends the start with `CHECK FAILED`. When three parts in a row fail for the same reason and
none ever gave a result, the evaluation ends with `NOTHING WAS EVALUATED: <reason>`. Correct the cause and start again: finished scene facts are used again.
While a part runs, a `progress: part 3 of 15 ...` line comes every minute. The evaluator's own output is in the log as `DEBUG evaluator | ...` lines (Run Control: level
*Debug*): the first 40 of each part, then about one a minute.

**What limits the speed:** after each part a `time:` line says how long start-up, first data, predictions and writing took and how busy GPU and CPU were; the summary has a table and
`WHAT LIMITS IT: ...`. It only reports, it changes nothing. **Batch:** with a batch above 1 the project's loader drops the ends of some recordings, and these are evaluated a second time with
batch 1. With `NIGHT_BATCH=1` every recording is complete at once. Which is faster on the A6000 is not measured yet: Tune shows both rates.

**Tune, once per machine:** *What to do: Tune* in Run Control, or `sh commands/63_overnight.sh --tune`, tries speed settings on the same 96 recordings (only the first minutes of each trial): large values first, and what the results before have answered is left out (batch 16 only when 24 does not fit; two evaluators only when disk and GPU have room). It says first what holds
the evaluation up (disk, processor, GPU) and saves the fastest number of loader processes for this machine, config and dataset. The next rehearsal or night uses it when *Loader processes*
(`NIGHT_WORKERS`) is on auto, and says so in its log. It takes at most `NIGHT_TUNE_MINUTES` (90; with 40 the most important trials are done), needs no results folder and works in a temporary one.
It never changes the model, its thresholds or the batch; batch 24, batch 1, copying ahead (`NIGHT_COPY_AHEAD=1`) and two evaluators at once are only advice. The table is `report/tuning.txt` in the run folder.
Its last step looks inside the evaluator with the best setting: the page **Performance** (`features/performance.md`) then names the code that takes the time and what to change next.

**Lighter main process** (`NIGHT_LEAN`, on by default): the evaluator's main process was the limit on the A6000. The boxes of a batch are now copied from the GPU at once instead of value by value, and
the project's metrics are not updated in every batch when nobody wants them. The boxes are the same (tested with the project's own saver). `LEAN:` lines in the evaluator log say what is on. Off = exactly as
the project has it, to compare. **Fewer starts:** for a new night *Recordings per evaluator run* = 100 needs 4 starts for 340 recordings instead of 14.

**Read ahead into RAM** (`NIGHT_READ_AHEAD`: auto, 1, 0): while the GPU computes one part, the files of the next one are read into free memory; 30 GB stay free. Only speed, the predictions
stay the same. auto = on when Tune (this version or later) measured that the disk is the limit. The log says per part how much was read, how fast, and how much was ready when the part began. If something
is missing it switches itself off with the reason, and the night goes on.

**Which stage costs the time:** the line *Profiling* of the form: always on for Tune; for a rehearsal or night Basic (speed, GPU use, start-ups; always there), Short (`RUN_PROFILER=short`: 2 minutes of the first part) or Full (`full`: the whole first part and the facts): `profile_<part>.txt` with the report files of the run in Run Control lists
the time per batch of each stage (waiting for data, moving to the GPU, model, metrics, decoding the boxes) and of the blocks of the model. The predictions stay the same.
Logs: `<NIGHT_STORE>.night/chunks/<chunk>/log.txt`, `logs/`, `night.log`. Redo only compact and export: `sh commands/63_overnight.sh --export`.

## 4. Analyse: read the page first, then three ways
**`NIGHT_STORE/export/report.html`** (a second model: `export/nightly_<NIGHT_RUN_NAME>/report.html`) is one page for a colleague: what was evaluated, the numbers
with their intervals, weak spots, causes, the difference to the other model, and what the page cannot tell. Open it in a browser, print it or send it on; it
holds no recording names. Again, or with another model beside it: the button **Report** in Query & Cohorts, or `python -m sensor_state report`.

**`NIGHT_STORE/export/budget.csv`**: which error costs the most, at a match distance of 1 m and 2 m. The same in words, with the answer in the last lines:
`python -m sensor_state budget --store $NIGHT_STORE --distance 1`. The gains are upper limits and do not add up; "not separated" means that the order is
open. When it says "correct the measurement first", do that before you choose a training.
"Scores high enough" is no advice to lower the score limit: the text shows what a lower limit really gives. When an export makes no complete new
table, the earlier one is kept as `budget_old.csv`.

1. **Query & Cohorts tab** (`sh commands/60_workbench.sh`; **Show results** of the run in Run Control sets the store, by hand: sensor state store = `NIGHT_STORE`): pick a query, the match distance, the score limit.
2. **`62_metrics.sh`**: `SENSOR_STATE_STORE=$NIGHT_STORE METRICS_QUERY=night sh commands/62_metrics.sh --relax` (how the numbers change with the
   match distance); `sh commands/62_metrics.sh --list`. The statistics of the sensor state itself (no model needed): `METRICS_QUERY=stats_unknown_share`,
   `stats_objects_by_class_distance`, `stats_visibility_by_class_distance`, `stats_points_by_class_distance`, `stats_confirmed_by_points`,
   `stats_recordings_overview`, `stats_label_occlusion_vs_computed`. Your own `.sql` file in `commands/queries/` shows up everywhere.
3. **DuckDB or a notebook on `NIGHT_STORE/export/`** (the "Databricks-like" way): `objects.parquet`, `boxes.parquet`, `frames.parquet`,
   `recordings.parquet`, `metrics.csv`, and `README.txt` with the columns and five example queries.
   ```sh
   pip install duckdb   # once, if you use it outside the workspace
   duckdb -c "SELECT class, count(*) n, avg(match_hit::int) recall FROM 'export/objects.parquet' GROUP BY 1 ORDER BY n DESC"
   ```
   DuckDB's own local web UI (`duckdb -ui`) loads an extension from the internet at its first start; use the plain shell or a notebook if the
   machine must stay offline.

## How the numbers count

- **Object found** comes first: the share of the labelled objects with a box at their place, whatever its class. **Right class** is the share of those with the right class. Recall, precision and AP need the right class.
- **Ignore areas count nowhere**: labels and boxes in them are neither found, missed nor false. A night matched before this rule says "ignore areas still count" on the Scorecard; press **Match again** there (CPU only, no new inference).
- **Is our AP the project's mAP?** Run Control, **Compare our AP with the project's mAP** (`67_compare_ap.sh`).

## What the evaluator is asked (one chunk)
`evaluate.py --config_name C --run_mode long --environment AZURE --output_folder <chunk>/out --overrides ...`, started with the chunk folder as working
directory (it writes `outputs/composed_config.yaml` there, never into the project). Overrides: `runtime_environment=LOCAL` (no cloud logging; the
`--environment LOCAL` of the owner's script would also shrink the GT config's BEV layout and images, `environment.py:100-137`), the local
dataset keys, `loomy_data_config.recordings={Usage.TEST: [hashes]}` (the chunk; always `TEST`, another split is named by `loomy_data_config.predict_usage`),
`task_configs.occupancy=null` (detection only), `enable_debug_data_logging=false` (it would upload), `batch_size_val`, `num_workers_val`, `trainer.devices=1`,
`visualization_config.enable_writer=False`, `eval_config.eval_run_info_databricks_sync=False`, `eval_config.enable_databricks_views=False`, and
the saver (`prediction_saver_callback_config.enabled/confidence_threshold/dump_dir`). Extra overrides: `NIGHT_OVERRIDES="key=value;key=value"`
(they come last and win).

## One folder per run
From Run Control every start has a folder of its own below the chosen **Results folder**, named by date and time. The line above Start says which one it will be.
```
results/scene_facts/       computed once, shared by all runs
results/2026_12_29_213204/ one run: boxes, matches, tables (export/), logs (night/)
```
- **Earlier runs: "Go on with a stopped run of the same settings"** (default): the newest run that is not finished goes on when checkpoint (its content), data and
  options are the same. Else a new folder is made, and the log says what is different.
- **"Start from the beginning"**: always a new folder; everything is evaluated again, the scene facts are not.
- A folder from before this version (facts and results together): a stopped run in it goes on there as before; new runs use its facts and go to `<folder>_results`.
- **Sensor state, read-only** set: that store holds the facts and is never written.
- In a terminal: `export NIGHT_RUNS=resume` (or `new`). Without it `NIGHT_STORE` is the folder of the run itself, as described below.

## Several models on the same scene facts: one folder per model
Build the scene facts once (Run Control: "Build scene facts", or `64_scene_facts.sh`). Then every model gets its own results folder, and the store with the
scene facts is only read:
```sh
export NIGHT_BASE="/data/store"                    # the scene facts, never written
export NIGHT_STORE="/data/store_results/model_b"   # this model: boxes, matches, tables, logs. The folder name is the run name
```
**Add a model** (after a finished build) fills both. The state and logs are in `<NIGHT_STORE>/night`, the rehearsal is in `<NIGHT_STORE>_rehearsal`. Deleting a
model = deleting its folder. **Show results** opens the folder in the GUI. Before the GPU starts, the night checks the scene facts, and says what is wrong and what to do:
- They must be of the same dataset (`NIGHT_DATASET_NAME`), dataset version (`NIGHT_DATASET_VERSION`) and labels. When one of these is not known, the check says
  which version of the scene facts is used.
- They must have every sequence in every fact group that a night would build. A few sequences that failed in the build (up to 5 % of a group) are
  accepted and named; more, or sequences that were never built, stop the night. When another version of the
  scene facts in this store is complete, the folder moves to it and says so.
- Nothing in the results folder may be a link into the store with the scene facts.

An earlier model that is in a shared store: **Own folder ...** beside it (Storage > Results store), or Run Control > "Take over an earlier model run"
(`65_take_run.sh`). It copies the run, no GPU. If it was matched to other scene facts, the end of the log offers **Match again (CPU)**.

## Which training is it: the training run id
Run Control > Overnight > Checkpoint: type the **Training run id**; the form takes its `last.ckpt` (or the one you choose) and downloads it when you press the button.
In a terminal give both, the file must already be here:
```sh
export NIGHT_TRAINING_RUN="workspace:run_id"       # noted with the results, nothing is downloaded
export NIGHT_CHECKPOINT="/path/to/last.ckpt"
```
The results, the report and the exports then name the training and the file beside the hash. If another file of the same name of this training was evaluated before
(in this folder, in a results folder beside it, or in the base), the check says so before the GPU starts. It is a note, not a stop: read it, then decide.
The id is noted **as given, not checked**: only the form in Run Control makes sure that the file is from that training. In a terminal, check it yourself.

**The checkpoint file must stay the same during the night** (with and without `NIGHT_BASE`). A training that is still going writes `last.ckpt` again: copy the file
first and use the copy. Before and after every part the night compares the file; when it is another one, that part is not imported and the night stops and names
both hashes. The parts before are valid. Put the first file back and start again (only what is missing is evaluated), or evaluate the new file in a new results folder.

An earlier run without a note: `python -m sensor_state label --store <folder> --run <run> --training-run <id> --checkpoint-name last.ckpt` (add `--base <store>` for a
results folder).

## Compare several nights
Scorecard, **Compare nights …** (also in the details of a night in the run menu): tick 2 to 8 nights, press **Compare**. Their results are copied into
`<results folder>/_compare/<dataset version>` beside the nights (no GPU; the nights are only read; what was copied before is not copied again). That folder is then the
open results folder. The Scorecard shows all of them in one table, each against the one chosen in "compared with", and a click on a row shows that pair in detail.
**Play … models together** draws their boxes in the player, on the sequences all of them have.

- Together: nights that were judged with the same scene facts (same dataset version). Others cannot be ticked, and the list says why.
- Another range, or matched by an older version: the row says "Must be matched again first"; click it and press the button (CPU only).
- The same checkpoint with the same settings is one model: it is listed once, and the page says so.
- `_compare` holds copies only. It can be deleted at any time, the next Compare makes it again.

## A second model in the same store (without `NIGHT_BASE`)
Keep `NIGHT_STORE`, change `NIGHT_CHECKPOINT` and give the run a new name: `export NIGHT_RUN_NAME="model_b"`. Both models then lie in one store and can be
compared. State and logs: `<NIGHT_STORE>.night_model_b`, tables: `<NIGHT_STORE>/export/model_b`. With the same name the night stops and says so.
The facts are not computed again.

More recordings of the same model later: also a new run name. Recordings with stored results of the same checkpoint, config and box limit are kept and not
evaluated again. Another batch size alone changes nothing in the store; try batch sizes with `--rehearse`, which starts clean when a setting changes.

## Which xflow version made the results

Switch the branch in the xflow folder before the start, for example for the yaw model. The run writes the branch, the commit and the number of changed files into its log,
`summary.txt` and the details of the model ("What changed" in Storage, "note" in the Sensor Player), for example `xflow branch feature/yaw at 3f9a12c`.
New files that git does not track are not counted.

- **Do not switch the branch while a run is going on.** Each part starts the evaluator again and would use the other code; only the version at the start is noted.
- A run that goes on after the xflow code changed says so and names both versions. For a clean comparison start a new run.
- A rehearsal after a change of the xflow code starts clean.
