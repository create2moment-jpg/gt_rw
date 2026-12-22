# Sensor state trial kit

Runs the sensor state idea on a dataset you have, in one script, and writes **one report file** you can send back. It builds facts on a few recordings, checks them, and (if you give saved predictions) matches them and prints recall and precision for named selections. It never writes into the dataset, never changes the project, never sends data.

**This folder is part of gt_rw (`modules/sensor_state/trial/`). Change it in gt_rw and copy again; do not edit the copy.** The report names the version it ran with (package version and a content hash of each copied folder) so it can be matched to a gt_rw state.

## What to copy
The two folders `modules/sensor_state` and `modules/sensor_state_loomy`, side by side, nothing else. Needs Python 3.12 with numpy, pyarrow, duckdb >= 1.2.2 (the script says what is missing; tested here only with Python 3.13 and duckdb 2.0).

## Run
```
sh sensor_state/trial/run_trial.sh DATA_FOLDER WORK_FOLDER
TRIAL_N=50 TRIAL_PREDICTIONS=<dump_dir> TRIAL_LIMITS="score_min=0.05 max_boxes=224" sh sensor_state/trial/run_trial.sh DATA_FOLDER WORK_FOLDER
```
`DATA_FOLDER` is a Loomy folder that has been copied or converted for offline use (a usage folder such as `train/` or `test/`, with `dataset/`, `dataset_index/`, `data_lake/`); set `TRIAL_SPLIT=test` for another usage folder. If its data lake is somewhere else or its stored paths point to another machine, give `TRIAL_SET="reader.loomy.lake_dir=/mnt/lake reader.loomy.path_map=/old/root=/new/root"`. Run again with the same folder: finished steps are skipped, an interrupted build continues. `--only metrics` repeats one step.

## Predictions (optional)
Run the usual evaluation of the model with the saver switched on, on the same recordings:
```
task_configs.sparse_detection.prediction_saver_callback_config.enabled=true
task_configs.sparse_detection.prediction_saver_callback_config.confidence_threshold=0.05
task_configs.sparse_detection.prediction_saver_callback_config.dump_dir=<dir>
task_configs.sparse_detection.prediction_saver_callback_config.dump_ground_truth=true
```
(names taken from the configuration code, not from a run). The saver keeps at most 224 boxes per frame; pass that as `max_boxes=224` in `TRIAL_LIMITS`. Without predictions the report holds facts only.

## What comes out
`WORK_FOLDER/report.txt` (read it) and `report.json`; the store stays in `WORK_FOLDER/store` for later questions. Sections: verdict, version, checks of the machine and data, time per frame and an estimate for the whole set, share of unknown values per column, recall / precision / false boxes per selection (highway, my lane, in our way, near, night, rain) with the range "if unknown were counted", and how the result changes with the match distance. Any number made from synthetic predictions is labelled so.

**Send back `report.txt` only.** It holds no recording names, keys, folders or file names (a check withholds the report if it finds one). Add a line on what you saw if it stopped.

## As a CPU job on Azure
Mount or copy the converted dataset (read only) and a work folder, then call the script as the job command. The standard 1v5r set is streamed from the remote catalog and is not mounted; convert it once for offline use with the project's offline-conversion tool, or mount a datastore that holds the converted folder. No GPU is needed; use `TRIAL_WORKERS=auto`.
