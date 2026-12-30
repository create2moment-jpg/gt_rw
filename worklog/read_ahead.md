# Read-ahead into free memory (Overnight)

**Goal (owner, 2026-12-30):** while the GPU computes one part (about 25 recordings), read the files of the next part into free memory, so that the next part does not wait for the
spinning disk. Speed only: same evaluator, same predictions. The A6000 machine: 10 threads, 124 GB free memory, spinning disk, 340 recordings, split 308 GB.

## Facts (read in the code)
- A recording has many streams (sample: 14; three uncropped and three cropped views of the front camera, four top views, lidar, radar, labels); a config reads a few. Files are one per image,
  in a flat `data_lake`, named by digest. `modules/sensor_state_loomy/.../catalog.py` maps recording -> stream -> samples -> file.
- The evaluator writes `outputs/composed_config.yaml` before it predicts (`xtorch/training/runner.py`, `_store_config`); `loomy_data_config.input_stream_configs[*].data_loader_config.input_columns`
  holds the stream names. `tools/sensor_state/eval_range.py` reads the same file already.
- Parts run one after the other (`overnight.py`, `do_job` / `run_chunk`). Linux keeps read files in free memory; `MemAvailable` counts them as available.

## Review of the first plan (2026-12-30, before building): build with changes
- The settings call the front camera `image_fc1` (an alias), name no stream for the radar, and keep the labels in another block: a plain comparison of names would have missed about half of the files.
- `Catalog.datum_path` does not know images. The files are found by digest in one listing of the data lake instead.
- What is left of the running part is read before the next part, not dropped.
- Ask only from the main loop, not for retries and catch-up. Settings are read once per night. The evaluator's data folder counts (`NIGHT_EVAL_DATA`).
- Files of the running and the next part are never forgotten. Automatic = only when Tune measured that the disk is the limit.

## Design (built)
- `tools/sensor_state/read_ahead.py`: `ReadAhead` (driver side, standard library) and `main` (helper, one process per night, JSON lines on stdin, events into `logs/read_ahead.jsonl`, errors into `logs/read_ahead.log`).
- `streams_of(config)` -> stream names, with the project's aliases; `Index` -> files per recording, in the order of their place on the disk; `Reader` -> reads, makes room, stops between two files for a new request.
- An image or lidar stream the dataset does not list, or more than 5 % of the files not in the lake: off, with the reason in the log. Never a guess.
- Bounds: one part ahead, 30 GB stay free (`READ_AHEAD_RESERVE_GB`), lowest priority for processor and disk (`nice`, `ionice` where they exist).
- `NIGHT_READ_AHEAD` = auto | 1 | 0, form field "Read ahead into RAM". Not in `signature` / `asked_key`: a night can go on with another value.
- It ends with the night: `finish()` in a `finally`; when the driver is killed its stdin ends and it leaves at once.

## Known limits
- The first part is not read ahead, and shares the disk with the reading for part 2.
- When the disk needs longer for a part than the GPU, the GPU still waits; the log says how much was ready.
- Not checked here: the settings file of a real evaluator (only its code was read), and the gain on the A6000 machine.
