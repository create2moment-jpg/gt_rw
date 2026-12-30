# Overnight: where the time of a part goes, and why recordings are evaluated twice

**Goal (owner, 2026-12-30):** "make use of gpu and cpu (study the bottle neck)". **Step that gets better:** after a rehearsal, read one line and know which setting to change
(recordings per part, loader workers, batch), instead of guessing. No profiler, no automatic tuning.

## Facts read in the project's code
- **Marks in the evaluator's log, also when it prints no batch lines** (main process, INFO/WARNING): `Starting new iterator` (`loomy/dataset.py`, `__iter__`) when a data stream begins. With
  `do_initial_batch_summary_logging` the setup starts one for a summary, the predictions start another: the **last** one counts. `Generator exhausted` only says that the last frames were handed out.
- The saver writes `predictions.parquet` first and `dataset_manifest.json` last, after the last batch.
- The evaluator runs in its own process group (`start_new_session`); its loader workers are processes of that group.
- **Lost ends of recordings.** `MetaBatchConstructionIterator` fills a table of batch x workers frames, one recording per column. When no recording is left for a free place, the whole table is
  dropped (`drop_last=True`), and with it the ends of the recordings in all other columns. Simulated with the project's own class on made-up lengths (40 to 75 frames, 24 recordings, batch 8,
  12 workers): 9 of 24 recordings come short; these are evaluated again with batch 1 and ONE worker. With `drop_last=False`: none short, all in order, 308 dummy frames beside 1324 real ones.
- **Is filling safe?** Dummy frames have `start_of_sequence`, their own sequence name `dummyrecording_dummyid`, an identity ego pose (invertible), plausible camera values and random
  images; the project's tests cover the loading side. Our folder check and the reader leave that sequence out. NOT proven: the model on such frames, with these sensors. So: an option, default off.

## Design
1. **`tools/sensor_state/part_timing.py`** (standard library, no import of the driver).
   `PartTiming(log, dump, *, sample_gpu, cpu_of, clock)`; `tick(pid)` is called by `run_proc` in its wait loop, about every 2 s; every 5 s it takes one GPU sample (one `nvidia-smi` call for
   memory and utilisation, in place of today's call for memory) and one CPU sample (`/proc/*/stat` with the process group of the evaluator: ticks used since the last sample; also
   the main process alone). It reads only the new bytes of the log. Sums, no lists: a new start mark sets them to zero, the first file of the saver ends them. `result(end) -> dict`:
   `startup_s, predict_s, write_s, rest_s` (None = not seen), `gpu_pct, cpu_cores, main_cores` (None = not measured), `samples`.
   Not Linux or no nvidia-smi: None, never 0. An error while sampling never touches the run.
2. **Driver:** `rec["timing"]` in `state.json`; line after each part:
   `night_c003: time: start-up 2m04s, predictions 3m10s (7.4 frames/s), writing 5s, rest 8s; while predicting: GPU 31 %, CPU 10.8 of 12 cores`. Without the mark: `phases not known (its log did not say when it began to read)`.
3. **Summary:** small table, one row per part (at most 20, then the rest as one row) and a row for all; then `WHAT LIMITS IT: ...`. Same numbers under `timing` in `measure.json`.
4. **`limit_text(parts, cores)`**, only from the numbers, sentences in this order:
   - GPU >= 70 %: the GPU is busy while predicting: fine.
   - GPU < 50 % and CPU >= 80 % of the cores: the GPU waits for the CPU, which reads and decodes the data; more loader workers do not help.
   - GPU < 50 % and the main process alone >= 0.9 core: it waits for one thread of the evaluator; more workers do not help.
   - GPU < 50 % and neither: CPU and GPU both have room: more loader workers (NIGHT_WORKERS) or a larger batch may help, or the disk is slow; these numbers cannot tell which.
   - otherwise: no clear limit.
   - start-up >= 25 % of all time: larger parts (NIGHT_CHUNK) would save start-ups.
   - catch-up parts (`_catch`) >= 10 % of all time: their time, and the option of 5.
   - fewer than 60 s of predictions measured in total: says that this is little to judge from.
5. *(replaced after the review, see the log)* **`NIGHT_FILL_LAST=1`** (default 0): adds `loomy_data_config.drop_last=false`. Only then part of the overrides and of the signature, so that a run already begun goes on. The dummy frames are
   then expected: said, not a warning. A rehearsal with it shows in the RECORDINGS line whether nothing had to be caught up.

## Must be proven
Fake evaluator with the marks and a delay: phases within a second, in a silent config too; no mark = "not known"; sampling that fails does not stop a part; CPU of a child process is counted
(Linux); a run begun before goes on; default overrides unchanged to the letter; fill with foreign frames ends with exit 0.

## Log
- 2026-12-30: independent review (Opus): 4 P1, 3 P2, 1 P3, all taken in. What changed:
  - Phase `first data` between the mark and the first GPU work: without it short parts show a GPU that idles. A rehearsal gives no shares; second tries do not decide the sentence.
  - The words claim less: "rarely idle", not "fine"; loader workers are compared with their number, room with the CPU use of the whole machine.
  - **Fewer recordings than the batch = no result at all** (200 of 200 simulated runs), also on the second try. 340 recordings in parts of 24 end with a part of 4. Such parts now run with batch 1.
  - No NIGHT_FILL_LAST. **With batch 1 the driver fills up by itself**: fill frames then never share a batch with real ones, and a batch of them alone ends the stream before the model
    (`dataset.py`, `_is_invalid_batch`). Simulated: 300 of 300 runs complete and in order with 12 workers. So the second pass runs with all loader workers, not one, and a night with
    batch 1 needs no second pass. Outside `asked_key`: a run already begun goes on. If the first part that fills up fails while reading data, it is tried once without.
  - For larger batches filling stays a trial: `NIGHT_OVERRIDES="loomy_data_config.drop_last=false"`; the fill frames are not reported as foreign.
- Not proven here: loading fill frames with the sensors of the real config (the project's tests cover it for theirs), any GPU or CPU figure of the A6000.
