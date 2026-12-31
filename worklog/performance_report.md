# Performance report: where the time goes, as a page of the workbench

**Goal (owner, 2026-12-31):** "check the performance bottleneck and can we generate a nice performance report visualisable in the workbench regarding run time profiling to know the bottlenecks?"
**Step that gets better:** after a Tune or a night the owner opens one page and knows what to change next. Today: a table in the log, a text file, and a photo for me.

## What exists, and the gap
| Exists | Says | Gap |
|---|---|---|
| Tune (`tune.py`, `report/tuning.json`) | which setting is faster; "the main process is the limit" | not which function in it |
| Stage profiler (`profile_run.py`, `RUN_PROFILER=1`) | ms per batch of each stage, blocks of the model | text only; not which function; off in Tune |
| Part timing (`part_timing.py`) | start-up / predictions / writing, GPU % | text only |
| Function sampler (`tools/profiling/sampler.py`, `sampler_watch.look`) | functions, for other commands | never used on the evaluator |
| Run Control | lists and serves files in `report/` of each run (`runs`, `file` routes) | shows them as text |

## Design
**One document per run**, `report/performance.json`, schema `gtwb.performance/1`. Every section is optional; the page draws what is there. Written by `tools/sensor_state/performance.py` (stdlib only, imported by night and Tune).
```
{schema, made, version, kind: "night"|"rehearsal"|"tune", settings: {batch, workers, lean, copy_ahead, config, cores},
 answer: {limit, sentence, confidence: "measured"|"likely"|"unknown"}, next: [{text, field?, value?}],
 speed: {frames_s, batch_ms, frame_ms, gpu_pct, gpu_only_frames_s},
 batch: {counted, frames, stages: [{name, kind: wait|copy|gpu|main, ms, share, without_frames_s}]},
 functions: {seconds, samples, tree: {name, ms, children}, top: [{name, stage, ms, share, waits}]},
 blocks: [{name, ms}], series: {batches: [[t, total_ms, wait_ms, gpu_ms]], load: [[t, gpu_pct, main_cores, cpu_cores, disk_mb_s]]},
 trials: [...rows of tuning.json], noise, parts: [{id, startup_s, warmup_s, predict_s, write_s, rest_s, frames}]}
```
No recording names, no absolute paths: file names as `sampler_watch.place` gives them; settings hold names, not folders.

1. **Functions (new, the main point):** `profile_run.py` starts a sampler thread in the evaluator when the counted batches begin (after warm-up and block hooks) and stops it at the end. About 50 looks a second at the
   MAIN thread only. Each look: current stage (top of `Stages._stack`) + stack reduced to our / the project's functions, plus the innermost library call. Kept as a tree of sums: depth <= 14, <= 3000 nodes, the rest in "(other)".
   Reuses `sampler_watch.place/called`. Time inside the profiler's own GPU waits is given to "waiting for the GPU" under its stage. An error switches it off, the evaluator goes on.
2. **Tune ends with a look inside:** one more run with the profiler and the best setting; it ends itself after 60 counted batches (`GTWB_PROFILE_BATCHES`, then `profile.json` is written and the driver stops the evaluator as in a trial).
   About 3 minutes; left out when the time is short. So one click on Tune gives the whole report. In a night only with "Run time profiler" on, as today.
3. **Load over time:** `load_meter.Meter` beside the profiled run: its looks become the series.
4. **What would it bring:** per stage "without it": batch / (whole - stage) frames/s, marked as an upper bound. `gpu_only_frames_s` = batch / (model + copy).
5. **Next steps** come from rules on the numbers (largest kind: wait -> loaders/disk by Tune's trials; main -> name the function, larger batch only if per-batch; gpu -> batch, precision), each naming the form field. No rule fits: say so.

**Page:** new tab "Performance" in section Run (`tabs/ext/performance.js` + `performance_logic.js` pure + `performance_charts.js`), plugin manifest `task.performance.toml`, only a tab, no backend route: it uses Run Control's `runs` and `file`.
Top to bottom: run picker + "compare with"; the answer in one sentence with 4 tiles (frames/s, GPU busy, ms per frame, at most with this GPU); "Do next"; one batch as a stacked bar with its table; functions as an icicle
(click = zoom, search, table view); GPU / main process / disk over time; blocks of the model; trials of Tune with the noise band; parts of the night (start-ups against predictions). Compare: the same stages before and after, in ms, with the difference.
Old runs: `tuning.json` alone (his Tune of 2026-12-30) and `profile.json` of `sampler.py` (other commands) are read by small adapters in the page. Empty state: what to start, with a button that opens Tune.
Run Control: a run with a report gets the button "Performance report". SVG by hand, no library; both themes; keyboard; colours by kind, checked for colour-blindness.

## Rejected
- py-spy, torch.profiler, Perfetto: to install, or hundreds of MB and an external viewer. Later, for one question about the GPU, if this report ends at "the model".
- A static HTML file: cannot compare runs, no theme, second design.
- cProfile: slows Python by a multiple.

## Must be proven
Real Lightning (WSL): the slow function in the saver is named under its stage; predictions the same; sampler error harmless; sampler overhead on batch time; bounded tree. Tune with the fake evaluator: last run happens, is left out when short, never changes the
rows or what is saved. Page: every section missing alone; the three kinds of files; two runs compared; both themes seen. Only on the A6000: the numbers.

## Changed after the independent review (Fable, 2026-12-31; 5 P1, 6 P2, 1 P3). This part wins over the text above
1. **No "without it" per stage.** Loaders work while the rest works, so the page shows capacities: loaders (measured only when the main process waits for them, else "at least"), main process with the model = frames / (batch - wait),
   GPU alone = rate / GPU busy (coarse). The lowest one is the limit. A gain is given only for stages on the limiting side, capped by the others.
2. **By time, not by batches:** the look lasts 120 s, after 2 batches per loader process. The wait of its second half is compared with the first: rising = the stock of loaded batches was still being used up, so "likely", not "measured".
3. The look of Tune **takes the files out of memory first**, like the trials.
4. No `batch_marks` in that run (only one profiler fits into a Trainer). `profile_run.py` ends it itself by writing `profile.json`. The rate shown is that of the trial without the profiler; the difference is the profiler's cost.
5. **A look that comes late** (C code kept the interpreter) charges at most two intervals to what it sees, the rest to "not seen". Stage totals come from the exact clock, the functions are scaled to them.
6. The model stage is wall time, not GPU time: the GPU's own share stands beside it.
7. The main thread's own processor time is noted. 8. Fields say `self_ms` / `total_ms`; project code is known by package name too; the profiler's frames are left out.
9. Tune saves its result first, then looks inside; a failed look changes nothing. Its time is reserved: optional trials yield to it.
10. Run Control's row says itself which report it has (`performance`); the page fetches once, no polling. 11. A night always writes the document, also without the profiler. New trial in Tune: without the lighter main process.
12. Cut: reports of `sampler.py`, search, noise band. Kept against the review: the clickable chart of the functions (the owner asked for a visual report; a table stands beside it).
Invariant: the sampler starts after the loader processes were forked and ends before the document is written.

## Log
- 2026-12-31: built and tested. Windows 87 passed / 17 skipped (7 night test files), backend plugin / layer / launcher tests 267 passed. Linux: 40 passed with the real Lightning (functions named under their stage, ends by time, predictions
  complete), then test_profile_run 9 passed with the sample dataset. Browser: 93 passed (page, registry, launcher, plugins, solution, reload, debug); of the full browser suite no complete result: it hangs at `docs.figure` while the window is hidden.
  Looked at in dark, light and phone width with example reports.
- NOT checked: the real model on a GPU, the share of time the samples miss there, the cost of the profiler there, whether the project's functions are recognised as such.
- Next: the owner runs Tune on the A6000 and opens the page. The function it names is the next change.
- 2026-12-31, Tune of the owner on the A6000 (release_temporal_1v5r_trifocal, batch 8, 5 loaders): 28.2 / 28.4 frames/s, in memory 30.2 (+7 %), 8 loaders +1 %, batch 24 -8 % (25.9), batch 1 8.2; GPU 36 % busy, start-up 1m48s.
  The disk was named as the limit at 7 %: wrong, corrected (from 25 %). The look inside ran; its functions are on the page, not seen by us yet.
- 2026-12-31, owner: the best config is the default of the nights, a step from Tune to the night, a board of all configs. Done: `NIGHT_BATCH` and `NIGHT_CHUNK` are "auto" (batch: the best single trial Tune measured, saved with its loaders; part size 100);
  a run that goes on keeps its own numbers (`as_begun`). Saved forms keep an old 8 / 25 until they are set to Automatic. "Use in the night run" after Tune fills the form. Board: `overnight_speed.json` (`night_tuning.note_speed`), shown on Performance.
  Loaders and batch are not tried together; copy ahead stays unsaved (boxes not compared).
