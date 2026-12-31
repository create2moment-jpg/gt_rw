# Profiling a capture (where does the time go?)

**What it answers:** A capture takes seconds per frame on the A6000: is the time spent waiting for data, writing the bundle,
post-processing on the CPU, or in the model forward, and which code should be looked at first?

**Status:** 🟡 level L0 built and tested with fake stages (P0 / P1a, decision 0009 is still a proposal); the batch-size bench (P4, below) is built and fake-tested. Not yet run on the A6000
(see "Open points"). L1 / L2 (hooks, modules, GPU) are not built.

## One switch for every command
Open the line **Profiling** in the form of Run Control (short commands: *Run time profiler* under the advanced options), or set `RUN_PROFILER=1` in a terminal. Off by default; then nothing changes.
The log says at the start which profiler is used. The report is in the run folder under `report/`; Run Control lists it above the log ("report (n files)").

| Command | Profiler | Report | It answers |
|---|---|---|---|
| Evaluate a checkpoint, AEB overnight (each of its captures) | the capture's own (L0, rest of this page) | `report.html`, `report.md` | data, forward, CPU work or writing, per forward |
| Overnight: Short or Full | the evaluator's own, first part of a start: 2 minutes (`RUN_PROFILER=short`) or the whole part (`full`, or `1`); Basic measures without it | page **Performance**, `performance.json`, `profile_<part>.txt` | stages, functions, blocks of the model |
| Overnight, Tune | the same, always, as its last step | page **Performance**, `performance.json` | the same, beside the trials |
| Scene facts, and the facts of an overnight run with Full | `tools/profiling/sampler.py` in front of the build | `facts/profile.txt` | which function in the workers the time goes to |
| every other Python command, and sensor exports | `tools/profiling/sampler.py` (and `sampler_watch.py`) | `profile.txt`, `profile.json` | which function of ours the time goes to, and what it waits for |

- The first line of `profile.txt` is the answer, e.g. `Most time: reading files (os.read called from lidar.py:load_points), 62 % of 14 min`. It is written again every minute, so a stopped run has a report too.
- **Worker processes** of multiprocessing (spawn) are looked into too, for example those of the dataset check: section WORKERS. The first line then names their largest work.
- **Not looked into:** workers made with fork, and child processes that are programs of their own. A validation and a parallel sensor export start such programs: the report then says "waiting for a child process".
- A profile that is set explicitly (`EVAL_PROFILE`, `--profile`, `GTDEBUG_PROFILE`, the setting perf.mode) wins for a capture. The batch-size bench has its own field.
- No option: the workbench itself, update, lists, dry runs and the debug scripts.

## How to turn on L0 alone
One switch, **off by default**. The first of these that is set wins:
1. the capture option `--profile off|L0` (`EVAL_PROFILE=L0` in `commands/25_eval_capture.sh`);
2. the environment variable `GTDEBUG_PROFILE`;
3. the workbench setting **perf.mode** (Settings, group Advanced). Run Control exports it as `GTDEBUG_PROFILE` to the commands it starts;
4. off.

`L1` and `L2` are accepted, measured as L0, and the report says so. An invalid value stops the run before anything loads and names the valid ones.
`--no-model` sensor exports keep their own timing line (the option is ignored with a note).

Off means **nothing changes**: the `perf` package and `perfkit` are not even imported, `manifest.json` has no `source.profile` key, and every bundle file is byte-identical to a run without the feature.

## What you get
When the mode is not off, a run writes `<bundle>/profile/report.html` (open it in any browser, it is one offline file), `report.md`, `summary.json` and the raw
`records.jsonl` + `meta.json` (`schemas/profile.md`) and prints 5 to 8 lines at the very end of the run (after the teardown: the final drains and `finalize` are the phase `teardown`). The report is built after the bundle is finalised, so profiler messages (a report error, "profiling stopped") go to stderr and the profile's own `notes`, **not** into the bundle's manifest. The only manifest change is `source.profile = {mode, origin}` (and for a merged parallel run one `PERF` note):
```
perf L0: 40 forward(s), 212.4 s wall, 0.19 fwd/s; verdict: data (62% of steady-state time, confidence high)
  steady-state split: data 62%, forward 18%, write 9%, cpu_postproc 7%
  closure: 98.9% of the wall time is attributed
  1. data 58% (123.0 s): adapters/capture/gtdebug_capture/run_capture.py:iterate_batches / ordering.py:ordered_by_sequence
  ...
```
The report has: the **verdict** with its confidence and runners-up; the **top bottlenecks** by share of the whole run's wall time, each with the **file:function to look at**
and the headroom (wall / (wall - item), the speed-up if that item cost nothing); the per-forward stage table (mean, p50, p95, share, warm-up excluded);
the setup phases (config, model build, checkpoint load and hash, data setup per scene, ...); the bundle writes (files, bytes, time, `os.replace` retries); the
discard counters; the **closure** (how much of the wall time the phases and stages explain; the rest is unmeasured glue, finalisation, Python start-up); the profiler's own
overhead; and the list of measurement sources that were **not** collected (never shown as zero).

Parallel runs (`run_parallel`, side-by-side captures): every part writes its own profile, the merge moves them to `profile/parts/p<i>` (a failed part too), and the
parent writes one merged report (frame-weighted; the parts are listed with their state). A model batch (`--batch`) is one process: one report.

## What L0 can and cannot tell
- It is **host-side wall time** of the capture's own code, with no hooks on the model, no CUDA events, no extra GPU synchronisation, no profiler. The capture's existing
  `timing.json` / FrameTimer line is untouched.
- It names `data`, `write` and `cpu_postproc` bottlenecks with a file:function. It **cannot** say why the forward is slow: a dominant forward is reported as
  **forward_undetermined** (GPU compute, hook copies to the CPU, syncs and compile time look the same from the host). `gpu` and `sync` verdicts need the later levels.
- `forward` here is the model call; `decode` (head decoder + reference metrics) is its own stage and counts with the forward in the verdict.
- Shares in the verdict are of the **steady state** (the first 3 forwards are warm-up); the ranked list is of the **whole run**, so a slow start (checkpoint hash, dataset index) shows up there.
- Writes: the `sink` stage is the per-frame file writes (tensor blob, index, frame JSON, recorder / head-input saver); camera encoding is the `cameras` stage. The observer counts files, bytes, time and replace retries of the bundle writer only (one bucket, no per-kind split).
- Parallel parts share GPU, disk and CPU: their times are contended.
- Not collected on this machine class: GPU utilisation, memory, `/proc` counters (no `/proc` on Windows); the report lists them under "Measurement sources not collected".

## Batch-size bench (which batch size and how many workers?)
`commands/28_capture_bench.sh` runs the capture for every cell of a matrix (batch x data workers, optionally level and profile), a few repeats each, reads each run's L0 profile and writes **one table and a recommendation**. Nothing about the capture changes: each cell is a normal `run_capture` process (`--batch`, `--num_workers`, `--profile L0`), started like `capture()` does.

```sh
# on the A6000, local data, quiet GPU (backlog W42): batch 1/2/4/8 x workers 0/6, 3 repeats; 8 sequences (default = the largest batch) x 40 frames
BENCH_BATCH=1,2,4,8 BENCH_WORKERS=0,6 BENCH_FRAMES=40 BENCH_REPEATS=3 sh commands/28_capture_bench.sh
# a quick plumbing check on a laptop, no checkpoint
BENCH_RANDOM_WEIGHTS=1 BENCH_DEVICE=cpu BENCH_BATCH=1,2 BENCH_WORKERS=0 BENCH_FRAMES=12 sh commands/28_capture_bench.sh
# the tool itself (matrix file, dry run, options after -- go to every capture)
python tools/bench/capture_bench.py --matrix my_matrix.toml --dry-run
```
Also in Run Control (Model evaluation, "Batch-size bench"). Variables: `BENCH_BATCH`, `BENCH_WORKERS`, `BENCH_FRAMES`, `BENCH_REPEATS`, `BENCH_WARMUP`, `BENCH_LEVEL`, `BENCH_PROFILE` (`L0`, `off`, `off,L0`), `BENCH_CONFIG`, `BENCH_CHECKPOINT_PATH` / `BENCH_RANDOM_WEIGHTS`, `BENCH_SEQUENCES`, `BENCH_SPLIT`, `BENCH_DATA` (local default | remote), `BENCH_DEVICE`, `BENCH_TIMEOUT_S` (default 60 + 15 x sequences x frames seconds, at least 1800), `BENCH_TAG`, `BENCH_KEEP_BUNDLES` (header of the script). A matrix file (`--matrix`, TOML, the option names; lists for the axes; the command line wins) is the same thing for the tool.

**What a batch is: one sequence per slot.** With `--batch B` the model runs B recordings side by side, one per slot; `--sequences N` keeps only the first N recordings, and the other slots still go through the model but are not written (`frames.discarded.not_kept`). So with fewer sequences than the batch the big batch pays for slots that deliver nothing and looks slow. The bench therefore **defaults `--sequences` to the largest batch** and refuses a smaller number (`--allow-underfilled` measures it anyway; those cells are flagged and never recommended). Prefer a sequence count that is a multiple of every batch you test (8 for 1/2/4/8): with 8 sequences batch 3 or 6 has a partly filled last wave, which is normal and only noted. **Frames are per sequence**: a run reads sequences x `max_frames` frames (8 x 40 = 320 for the default matrix), and the run time grows with it: `--dry-run` prints the frames per run and the worst case (cells x repeats x timeout). At most 64 cells / 400 runs, workers at most 2 x CPUs. The output folder must be new or empty (`--force`), is never inside the reference, and a bundle folder that is a symbolic link is never deleted into. Stopping the bench (Ctrl-C, Run Control stop, SIGTERM) kills the running capture's process group.

**Output** in `artifacts/bench/<tag>/` (git-ignored): `bench.md`, `bench.html` (one offline file: inline CSS and SVG bars), `results/capture_<tag>.json` (environment, settings, every repeat and cell, the recommendation) and `cells/<cell>/r<n>/profile/` with each run's `report.html`. After every run the bundle's heavy data (frames, tensors, images) is deleted and only `profile/` and `manifest.json` stay (`--keep-bundles` turns that off), so a bench of many cells costs megabytes, not tens of gigabytes. A cell that fails (error, out of memory) or exceeds the timeout (`BENCH_TIMEOUT_S`, the process tree is killed) is recorded with its reason and the matrix goes on; a cell the capture cannot batch (`batch_blockers`: explain, recorder, patches, head inputs, scene, reference metrics) is skipped with that reason. Repeats run round-robin over the cells, so slow drift hits every cell alike.

**Reading the table** (medians over the repeats, steady state: the first `warmup` forwards and the setup phases are left out):
- `fill (best possible)` = frames / (forwards x batch): the share of batch slots that held a kept frame, next to what n sequences allow at best (n / (batch x ceil(n / batch))). It is **information**: a partly filled last wave, short recordings and tails lower it for every batch above 1 (batch 1 is always 100%), so a fill below the best possible is not a flaw. Only a cell with **fewer sequences than the batch** (certain underfill), fewer than 5 steady forwards (`steady fwds`; raise `BENCH_FRAMES`) or a failed repeat is **never recommended** ("not recommended" in the table, the reason in the recommendation notes). `not kept` = frames read and discarded (`not_kept`, `sequence_not_selected`, `over_max_frames`).
- **Skip**: reading frames that are never kept (the tails of recordings beyond `--max_frames`, recordings that are not selected) is charged by an older capture to the `data` stage of the next kept forward, which makes small batches look slower. A capture with the `skip` stage records it separately; the bench then leaves it out of ms/frame, the stage tables and `fps excl. skip` (the one the recommendation uses) and shows `fps incl. skip` and `reading not-kept ms/frame` next to it. Without that stage, forwards whose data wait is over 3x the median are counted and noted ("no skip stage"). The profiler writes the stage only for forwards that followed skipped reads, so the bench asks the capture's profiler whether it has `skip()` (`--skip-stage auto|yes|no`) and then counts a missing stage as 0 (no outlier note, e.g. batch = sequences, where the tails are read after the last forward). **Caveats**: with workers > 0 the loader reads ahead during skipped reads, so the next data waits can look optimistic (too short); and for the wall time of a selective run (few sequences of many, short `max_frames`) use `fps incl. skip`, the time you actually wait.
- `fps` = frames / steady wall time; `ms/frame` is its inverse: what one frame costs when the pipeline is full. This is what batching improves.
- `ms/forward`: how long one forward (a whole batch) takes from data wait to the end of its writes. A sample waits for it, so **it grows with the batch** (with data workers it is the steady interval between results, the loader works ahead, not the latency of one isolated request): batching amortises the per-frame cost but raises the per-sample latency. Pick the batch by what you need: throughput for an overnight recompute, latency for anything interactive.
- The next two tables split the time by stage (`data`, `transfer`, `forward`, `decode`, `extract`, `frame_record`, `cameras`, `sink`, `manifest_flush`, ...): **cost per frame (amortised)**, ms of each stage per frame (what batching improves; the sum is the ms/frame), and **time per forward** (the latency view: what one forward spends where). `forward share` = forward / sum: when it is large, batching and workers have little left to win; when `data` is large, add workers (or look at the data source), when `sink` is large, look at the writes. `verdict` is the profile's bottleneck class of the cell, `closure %` how much of the wall time the stages explain (about 95 or more is trustworthy).
- **Recommendation** (per level): the best throughput (highest median fps), the best latency (lowest ms/forward), and a **suggestion**: among the cells whose fps is within the noise band of the best (the repeats' range, at least 3% of the median) the one with the lowest latency, then the fewest workers. Cells inside the band are listed as "cannot be told apart"; a cell whose repeats differ by more than 10% is flagged as noisy. With one repeat there is no noise estimate (the report says so).
- `--profile off,L0` adds the same cell without a profile: only the process time is compared, a rough cross-check of the profiler's own cost (it includes start-up and setup).

**Caveats.**
- **Warm-up and repeats matter**: the first forwards pay for CUDA kernels, caches and the loader's start; 3 warm-up forwards and 3 repeats are the minimum, 5 for a decision. Each cell needs at least 5 steady forwards: a run has about sequences x frames / batch forwards, so with 8 sequences x 40 frames even batch 8 has 40.
- **Local data, quiet machine**: remote reads, other jobs on the GPU, disk or CPU, a cold page cache and thermal throttling change the numbers. Compare cells of one bench run only; a remote bench is informational (design section 7).
- Workers share the CPU with the capture's own post-processing; more workers than cores do not help. Memory grows with the batch: a cell that runs out of memory is a recorded failure, not a result.
- L0 is host-side wall time (no CUDA events): a large `forward` says the model is the cost, not why.
- Real GPU numbers are still **pending** (W42); the tests use a fake capture with scaled sleeps.

## Test the report itself (fault injection)
`GTDEBUG_PERF_INJECT="write=50"` sleeps 50 ms inside the write stage (`data=200` inside the data wait, any stage name works); the verdict must name it.
For benchmarks and tests only; the report prints the injection. A malformed value is ignored with a message. `GTDEBUG_PERF_STRICT=1` makes profiler errors raise (tests).

## Errors never fail a run
A profiler or report error disables the profiler and prints one stderr line (`profiling stopped: ...` / `performance report failed: ...`); in a merged parallel run it is also a `PERF` note in the merged manifest. If `finalize` itself raises, the report is skipped (the run is failing anyway).

## Limits and open points
- **A6000 checks pending** (backlog W42): closure on a real run, the L0 overhead against the off-vs-off noise band (the profiler's own estimate is in the report), and byte identity of an off run
  with a build without the feature, on a real model.
- Deferred until measurements show a need: per-stage CPU time, allocator statistics, per-kind IO breakdown, the ordering-buffer depth, an A/B compare of two reports (with the Profile tab), CUDA events,
  hooks, modules, samplers (decision 0009).
- Start-up before `main` (interpreter, imports of the capture package) is outside the wall time.

Design: `docs/architecture/PROFILING_DESIGN.md`. Decision: `docs/decisions/0009-profiling-instrumentation.md`. Data: `schemas/profile.md`.
