# Profiling a capture (where does the time go?)

**What it answers:** A capture takes seconds per frame on the A6000: is the time spent waiting for data, writing the bundle,
post-processing on the CPU, or in the model forward, and which code should be looked at first?

**Status:** 🟡 level L0 built and tested with fake stages (P0 / P1a, decision 0009 is still a proposal). Not yet run on the A6000
(see "Open points"). L1 / L2 (hooks, modules, GPU, sampler) are not built.

## How to turn it on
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
