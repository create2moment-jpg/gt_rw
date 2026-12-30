# Overnight: run time profiler of one part (option, default off)

**Goal (owner, 2026-12-30):** "add enable run time profiler option too". **Step that gets better:** the `time:` line says *that* the GPU waits; this says *which stage* costs the time, so that the
next change (workers, batch, a callback switched off) is chosen from numbers. Used with a rehearsal.

## What exists, and why it is not enough
- Capture profiler (`features/profiling.md`, perfkit): stages and file pointers of our capture tool, not of the project's evaluator. Its verdicts would name the wrong files. Not reused.
- The project has `config.profiler` (Lightning's Simple/Advanced/PyTorch profiler). Not usable from the command line (the field is typed as the base class, which has no profiler), and Lightning
  writes the report at the end of the run, which we no longer wait for.
- Lightning itself calls `profiler.start/stop` with a name around every stage of `predict` (tried with 2.6.1): `[_PredictionLoop].predict_next` (waiting for the loader),
  `[Strategy]...batch_to_device`, `[Strategy]...predict_step`, `[Callback]<class>.on_predict_batch_end`, `[Callback]<class>.on_predict_epoch_end` (the saver's writing).

## Design
1. **`RUN_PROFILER=1`**, one switch for all commands (owner: "should not be restricted to overnight"; the form and the other commands: other session). Not in the overrides, `asked_key` or `signature`. Form: "Run time profiler", advanced, off.
2. **`tools/sensor_state/profile_run.py <evaluate.py> <options>`**, run by the evaluator's python, only for the first part of a start. Runs the script with `runpy` as `__main__`. Before that it wraps
   `pytorch_lightning.Trainer.__init__` so that a trainer without a profiler gets ours. Cannot do that = one line `PROFILER: not possible: <why>`, and the evaluator runs as always.
3. **`StageProfiler(lightning Profiler)`**: `start(name)` / `stop(name)` with a clock. GPU work is asynchronous, so the saver's first `.item()` would be charged with the model's time: at the end of
   `batch_to_device` and at both ends of `predict_step` it waits for the GPU (`torch.cuda.synchronize`). Batches 1 to 5 are warm-up and not counted.
   **Blocks of the model:** for batches 6 to 45, forward hooks on the modules of the inference backends down to depth 4, each waiting for the GPU at its start and end; then removed. A hook
   does nothing while torch compiles. Step minus backend = the project's own metrics per batch.
   Start-up: program start -> trainer made (imports, config, model) -> first batch asked for (weights, data index).
   Any error in it: it switches itself off, one line, the run goes on.
   It writes `profile.json` (atomically) every 50 batches, after the last batch, and after the saver has written.
   Names: class and module names only; what a callback adds in `{...}` is cut (may hold paths). No recording names.
4. **Driver:** reads `profile.json`, writes `report/profile_<part>.txt` in Run Control's run folder and beside the part: stages with ms per batch and share, blocks of the model with share of the step, start-up,
   what is not covered (inside the loader workers; the extra waiting makes this part a little slower). One line in the log: `profile: most time per batch: waiting for data, 61 % (412 of 675 ms); report: <file>`.
   The part fails with the profiler: it is evaluated once more without. In the sentence WHAT LIMITS IT a profiled part counts only when there is no other.
5. Rejected: py-spy (not installed), `torch.profiler` (hundreds of MB of trace, its report needs a viewer), cProfile (slows Python code by a multiple, cannot see the GPU).

## Must be proven
Here: real Lightning and torch on the CPU (a small model with a slow stage, the slowest is named; a compiled block; an error in the profiler; a spawned loader worker), the driver with the fake
evaluator (report file, line, no signature change, fall back). Only on the A6000: the project's own modules and callbacks, the GPU waits, the numbers.

## Log
- 2026-12-30: independent review (Opus): 3 P1, 5 P2, 2 P3, all taken in. What is built differs from the design above:
  - Stages count their **self time** (Lightning nests them), per batch from one request for data to the next; what no stage explains is a row. The last request (it holds the loader's shutdown) is left out.
  - Blocks: depth 2, batches 6 to 15 only; stage shares only from batch 17 on, without block hooks. Blocks that never fired (compiled) are listed as not measured.
  - The model and the project's metrics are stages of their own; what is left is "rest of the predict step".
  - One write, before the saver writes: the driver ends the evaluator soon after. Errors are shown by type only (their text may hold paths).
  - Once more without the profiler only when the part failed before it wrote predictions, never for refused options, memory, time limit or a stop. The estimate of a profiled rehearsal says so.
- Tried here with the real torch 2.15 and Lightning 2.6.1 on the CPU (`tests/night/lightning_evaluator.py`): slowest stage and block named, predictions the same to the last digit, also compiled and
  with spawned workers. Not tried: the project itself, a GPU, the A6000.
