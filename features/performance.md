# Performance: where the time of an evaluation goes

**What it answers:** what holds a night, a rehearsal or a Tune up, which code it is, and what to change next.

**Where:** sidebar, *Run > Performance*, or the button **Performance report** under the log of a run in Run Control.

**Status:** built 2026-12-31. Tested with example reports and with the real Lightning on a processor; not yet run with the real model on a GPU.

## How to get a report
| Run | The report has |
|---|---|
| **Tune** | everything: its trials, then a look inside the evaluator with the best setting (about 2 minutes of measuring and one start; **Profiling** is always on for Tune) |
| Rehearsal or night with **Profiling** on Short (2 minutes) or Full (the whole first part) | the look inside, from its first part, and the times of all parts |
| Any other night or rehearsal (**Basic**, the default) | speed, how busy the GPU was, start-ups against predictions |
| A Tune of a version before this one | its table of trials |

**A report is always written.** The line *Profiling* only sets how much is in it: Basic, Short or Full.

## Best speed of every config
The table at the top: each config with its best and its last speed on this machine, the fastest first. Tune and every night above 2000 frames
add to it. A last speed in red is more than 10 % below the best: something made it slower. **Use in the night run** fills the Overnight form with
that config and its best settings and starts nothing; the same button stands under the log of a finished Tune. It counts the predictions only,
and says nothing about how good a model is. File: `overnight_speed.json` beside the settings file, one per machine and user.

## How to read it
1. **The answer** in one sentence, with "Measured" or "Likely" and the reason for a doubt. Below it what to change next; **Set in the form** fills the Overnight form and starts nothing.
2. **Where the time of a batch goes:** the model, other work of the main process, the copy to the GPU, waiting for data.
3. **How fast each part could be:** the slowest one sets the speed. Making another one faster brings nothing. Striped = the loaders keep up, so their own limit is not known.
4. **Which code it is:** each row is called by the row above it, the width is the time. Click to go in. The table beside it counts only the time in the function itself.
5. **Over time:** a GPU that falls to zero again and again, or single slow batches, are hangs and not a steady limit.
6. **Compare with** another run: the stages before and after, per frame, so different batches can be compared.
7. **Copy for an AI assistant:** the report as text, for Copilot or Claude.

## What it cannot tell
- What the loader processes do inside, only how long the evaluator waits for them.
- Why the GPU itself is slow. The blocks of the model show where, not why.
- The profiler waits for the GPU after each stage, so a measured run is a little slower. The speed shown for a Tune is that of its trial without the profiler.
- C code that keeps Python to itself hides from the samples. The page says how much of the time that was; the times of the stages stay exact.

## For developers
Document `gtwb.performance/1`: `tools/sensor_state/performance.py`. Functions per stage: `stage_functions.py`; stages: `profile_run.py`. Page: `frontend/js/tabs/ext/performance*.js`, plugin `task.performance`. Decisions: `worklog/performance_report.md`.
