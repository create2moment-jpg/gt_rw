# Make use of the A6000: measure which setting is fastest, and the architecture page

**Goal (owner, 2026-12-30):** "did you think of making the best use of a6000 for speed up", and "Sure" to rewriting page 01 with a proper picture of the whole model.
**Step that gets better:** (A) before a night, one start shows which settings are fastest on *that* machine, instead of guessing; (B) a new reader understands the model in five minutes.

## What was read in the code
- Overnight evaluates one part at a time (`overnight.py`, `while open_jobs`): during start-up, writing and adding boxes the GPU does nothing. The owner saw 804 MB of 48 GB in use.
- Loader workers of the evaluator: `min(12, cores / 2)` (`loader_workers`); batch 8.
- **Prediction copies batches to the GPU in the main loop.** `transfer_to_gpu` is None, which means only training copies ahead in a thread of its own
  (`xtorch_common/datasets/loomy/data_module.py:325`; `xtorch_extensions/datasets/loomy/dataset.py:389`). The override `loomy_data_config.transfer_to_gpu=true` exists already. Untested by us.
- `cudnn.benchmark=True`, bf16 are on already. `use_activation_checkpointing` is on for every GPU but the H200 (`GT/model.py:257`), it matters for training only.
- No GPU or CPU figure of the A6000 exists yet (the `time:` line came with v5.375). So: measure first, build "two evaluators at once" in the driver only if the trial shows a gain.

## A. Speed check (new command), as corrected by the review
`commands/debug/03_which_settings_are_fastest.sh` -> `tools/sensor_state/speed_check.py`; Debug tab and Run Control entry "Which settings are fastest?". Uses NIGHT_DATA, NIGHT_CHECKPOINT, NIGHT_CONFIG,
dataset name / version / split, NIGHT_BATCH and Model Python as Overnight does. The shell part of 63_overnight.sh that chooses checkpoint and Python moves into a sourced file; no copy. Writes only into its
run folder (`chunks/<trial>/{out,dump,log.txt}`); keeps no predictions; needs no store and no scene facts.
- **What is timed:** batches, not phases. `tools/sensor_state/batch_marks.py` starts the evaluator (as `profile_run.py` does: `runpy`, wraps the Trainer) and appends a time at each request for a batch. It adds no
  GPU waits. The first `2 x workers` batches are not counted (they were loaded before the clock ran); then a whole multiple of `workers` batches, for at least 120 s. Then the trial is ended
  (`run_proc(enough=...)`). `trainer.limit_predict_batches` (960 frames) is only a cap. Too few batches for that: the row says "too short to judge", no rate.
- **Same start for all:** before each trial the raw files of the split are dropped from the disk cache (`os.posix_fadvise DONTNEED`, read only, no root; where that is missing: said in the result).
- **Trials,** 32 recordings: 1 as now; 2 more loader workers (threads - 2, at most 18; left out when not more than now); 3 copy ahead (`loomy_data_config.transfer_to_gpu=true`); 4 twice the batch; 5 two evaluators
  at once, 16 recordings and half of the workers of trial 2 each: only the time in which both are past their skipped batches counts, both rates are added, compared with trial 2 as well; 6 as now once more.
- The difference of 1 and 6 is the noise. A setting is "faster" only when it gains more than that and more than 5 %.
- Refuses: an evaluator is running, paths missing, fewer recordings than a trial needs. Warns: the GPU is busy already. Time limit per trial 20 min. A failed or late trial is a row with its reason, the next goes on. Nothing measured: exit 1.
- **Result:** table (frames/s, against "as now", start-up, GPU %, CPU cores, peak GPU memory), `FASTEST: ...` with the fields to set in Overnight, and what it does not say: start-ups and second passes are not in
  the rate; more workers or a larger batch lose more recording ends, which Overnight evaluates again. Copy ahead: "compare the boxes of one part first". Trial 5 wins: "Overnight cannot do that yet". `speed.json`.
- Also: NIGHT_WORKERS becomes a field of the Overnight form (advanced, "Loader processes", auto or a number).
- Left out: a last trial with the winners combined (P3); a second start does that by hand.

## B. `docs/ground_truth/01_architecture_overview.md`, rewritten
Order: what it does in three sentences; the picture; follow one car through one frame (numbered steps, plain words); where the size and the computing go (chart: lidar 78 %, cameras 20 %, head 2 %; DD-05); how it
remembers; what it cannot do by design, each with link to the finding and the improvement plan; key numbers; facts table with sources (`path:line`) last.
Picture `docs/figures/gt_model.svg`, made by `tools/docs_figures` as the others: left the sensors, then encoders, the 7 feature maps, in the middle one query point projected into cameras and the top view,
4 layers, right the boxes; the memory loop below. A second one, `gt_compute.svg`: bars. Facts stay those of the old page; nothing is dropped, only moved.

## C. `docs/improvement_plans/topics/speed.md`
What is on already, what the speed check decides, and what is left for training, each with source, size of the gain if known, risk to the result, and how to check. No promised gains without a measurement.

## Must be proven
Fake evaluator: six rows, fastest named, noise rule, two at once, time limit, failed trial, refusal while another evaluator runs, stop ends all children. Docs: figure build test, links, both themes seen in the browser.

## Log
- 2026-12-30, owner: the machine has an i9-10900X (10 cores, 20 threads), 128 GB RAM, 48 GB GPU memory. So Overnight uses `min(12, 20 / 2)` = 10 loader processes today: one per real core. The CPU is
  the likely limit (inferred, not measured). Trials: 18 loader processes; two evaluators share 18. More than two at once is not worth a trial on this CPU. If the CPU is full in all trials: prepared images on disk come next.
- 2026-12-30, independent review (Opus): 4 P1, 4 P2, 3 P3. All taken in but the combined trial. Main point: the first version would have declared a larger batch 25 % faster with no real gain, because the batches loaded
  before the first GPU work were counted. `transfer_to_gpu=true` should work in evaluation (read, not run).
- 2026-12-30, owner: the dataset lies on a local HDD. Added to A: a trial "as now, data already in memory" (no cache drop) shows what an SSD could bring at most; per trial the wait for the disk and MB/s; kind of disk in the head.
- 2026-12-30, owner: "tries different combinations (defined set) to understand the bottleneck so that it tunes the parameters that works best for the target ... along with night and rehearsal". So A becomes the mode
  **Tune** of Overnight (`NIGHT_MODE=tune`), not a debug command. Loader processes 6 / 14 / 18, copy ahead, twice the batch, two evaluators, data in memory; then one trial with the winners combined. The best
  loader count and copy ahead (only with equal boxes) are saved for this machine, config and dataset; a night uses them where its field is "auto". Batch and two evaluators: advice only.
- 2026-12-30: commit b58939d (docs) is local. Its push was blocked by auto mode; the owner is asked.
- 2026-12-30, owner: must not run forever, output in a temporary folder by itself. Limit for the whole tuning 90 min (12 per trial), most important trials first; temporary folder removed at the end, report stays in the run folder.
- 2026-12-30, first real numbers, read from a photo of the owner's log (run of 10:01, code about 11 commits old, before a83e406): the catch-up part 000 took 29m19s for 1419 frames. The model part of the next one
  (1532 frames, batch 1, one loader process) was through after about 5 minutes, near 5 frames/s; the remaining 23 minutes or so were the project's own metrics on the CPU. So the 1 frame/s was mostly metrics,
  not loading. Since a83e406 the evaluator is ended when the predictions are written. Not measured yet: the same run with the new version.
- 2026-12-30, bug found while reading that log: after a stop between two catch-up parts the numbering started at 000 again, so up to 25 open recordings were taken for done and kept their missing frames
  ("fewer"). Fixed: new numbers for new parts; tests/night/test_catchup_resume.py. Tune gets a batch 1 trial in place of twice the batch.
- 2026-12-30, owner: height of the panes in Run Control adjustable. Divider between command / log and runs, kept like the width; nested dividers fixed in SplitPane.
- 2026-12-30, Tune built (Opus) and read by me. Changed after that: 96 recordings instead of 32 (a fast machine would have run out of frames before 120 s: no result at all), a time limit for listing the dataset's
  files, the form is drawn again when a mode hides fields (it still asked for a results folder in Tune), class of the new divider renamed (the form had `lc-rows` already).
  Tested with a fake evaluator only. Open: everything on the A6000 (rates, duration, batch timing with the project's Trainer, copy ahead, batch 1, two evaluators in memory).
- 2026-12-30, first Tune on the A6000 (v5.385): no result, "it never asked its Trainer for one". Cause: `release_temporal_1v5r/model.py:774` sets `PassThroughProfilerConfig()`, and `profile_run.install`
  only gave a Trainer ours when it had none. The same fault kept the run time profiler silent with these configs. Fixed: a PassThroughProfiler counts as none; another one stays and the log says so.
  Seen in the log: 10 processor threads (not 20), so 5 loader processes; spinning disk; 265871 files, 308 GB in the split; 123 GB memory free. The trial with 96 recordings ended by itself after about
  8 minutes, start-up included: roughly 12 frames/s or more. Loader counts now follow the machine (3, 8, 6 there).
- 2026-12-30, owner's ideas: automatic batch, more work when the GPU is free, use the free memory. Written into speed.md (steps 2b, 5 and the note on the batch). Decision: build none of them before Tune's
  table from the A6000 names the limit.
- 2026-12-30, owner: Tune need not test everything. Now each result decides the next trial (`tune.needless`): most loader processes first, fewer only when that is slower; batch 24, then 16 only when 24 does not fit; batch 1
  not when a larger one is faster; copy ahead and two evaluators not when the disk is the limit. "As now" is measured twice before anything is left out: that gives the noise the rules use. Fitting into memory is not
  taken as faster. Usually about 7 of at most 11 trials.
- 2026-12-30, owner likes the formatted debug lines and wants more: a line every 30 s inside a trial of Tune (batches, frames/s, GPU, CPU, disk), and for a night "THIS RUN", "PART n", "RESULT" (`debug_text.py`,
  shared). The log view shows the time once. Tune with v5.393 runs on the A6000 since 19:33.
- Loader, read in the project (dataset.py, subscriber.py): the processes load while the GPU computes; each has 4 reading threads, up to 12 samples in work and 2 finished ones waiting. JPEGs are decoded by OpenCV, one by one.

## Tune on the A6000, and what follows (2026-12-31)
Measured (batch 8, 5 loaders): about 15 frames/s; data in memory -2 %; 8 loaders 0 %; copy ahead 0 %; batch 24 16.3 frames/s (+8 %); two evaluators -20 %. GPU 27 % busy. The disk is not the limit: read-ahead stays off.
From batch 8 and 24 (two points, an estimate): about 59 ms per frame and 64 ms per batch, so at most about 17 frames/s with any batch. The main process works frame by frame.

Read in the project, NOT measured yet:
1. `bbox3d_prediction_saver.py`, `_decode_tracked_box3d_decoding`: a loop over every box, with one `.float().item()` per value. On a GPU tensor each is a wait for the GPU. We keep boxes from score 0.05 on, so there are many.
2. `inference_module.py:97`: the project's metrics are updated in every batch, also when nobody reads them (`NIGHT_PROJECT_METRICS=0` only skips the calculation at the end).
3. `multimodal_dataset.py`, `transfer_batch_to_device`: pins every tensor anew in the main process.
Start-ups: 14 parts x 1m45s, about as long as all predictions (340 x about 60 frames).

Order: profile (rehearsal, batch 8 and 24) -> fix the largest row from our side, switchable -> same boxes proven -> measure again -> then larger batch, larger parts, model precision.
