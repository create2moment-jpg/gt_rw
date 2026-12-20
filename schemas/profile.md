# Profile data: raw v1.0.0 (`perf`, written by the capture)

Written next to a bundle when the profiling mode is not off (`features/profiling.md`). **Additive**: a reader that does not know
`profile/` ignores it; the bundle schema (`schemas/README.md`) is unchanged except for one optional key,
`manifest.source.profile = {"mode", "origin"}` (written only when the mode is not off; absent = off).

```
<bundle>/profile/
  meta.json        run facts and anchors (rewritten at the end: state, wall_ms, io_total, overhead)
  records.jsonl    one JSON object per line (below); appended every 20 forwards and at the end
  summary.json     written by perfkit: the analysis (below, "summary")
  report.md        the same, readable
  report.html      the same, one self-contained page (inline CSS and SVG, no script, no external URL)
  parts/p<i>/      parallel runs only: each part's meta.json + records.jsonl (a failed part has at least a stub meta.json)
```

## meta.json
| Key | Meaning |
|---|---|
| `schema`, `schema_version` | `gtdebug.perf.raw`, `1.0.0` |
| `run_id`, `part`, `shard` | the run; `part` is null in a part's own file and set to the folder label `p<i>` (i = shard number) when a parallel run is read; `shard` is the capture's `"i/N"` |
| `mode`, `origin` | `L0` (L1 / L2 are accepted and measured as L0, a note says so); `cli` / `env` / `setting` |
| `state` | `running` (not finished: crashed or still going), `finished`, `failed` (the capture raised) |
| `t0_wall_ns`, `t0_mono_ns` | anchors to align processes |
| `warmup_forwards` | forwards left out of the steady-state statistics (3) |
| `wall_ms` | profiler start to just before the report is built: setup, the loop and the **teardown** phase (final drains, manifest fields, `finalize`). Not Python start-up before `main`, not the report itself |
| `io_total` | `[files, bytes, ms, retries]` of every bundle file written by this process |
| `overhead` | the profiler's own cost: `mark_us`, `io_us` (measured on a scratch profiler), `marks`, `io_calls`, `est_ms`, `flush_ms` |
| `env` | python, platform, pid, cpu_count, torch / GPU name when torch is loaded, batch, workers, capture level, config name, data source |
| `inject` | the fault injection in force (`{"sink": 50}`), empty normally |
| `sources` | measurement sources **not collected**, each `{"available": false, "reason"}`: `cuda_events`, `proc`, `nvml`, `nvidia_smi`, `cupti`. Missing data is never written as zero |
| `notes` | e.g. the L1/L2 "not built yet" note, or "profiling stopped: ..." after an internal error |

## records.jsonl
Every line has `t` (type) and `ts_ns` (monotonic ns since `t0_mono_ns`).
- **`f`**, one per forward: `i` (index), `slots` (frames in the forward), `ms` {stage: ms}, `wall_ms` (data wait + the forward's own span), `io` `[files, bytes, ms, retries]` written during it.
  Stages (L0 vocabulary): `data` (waiting for the loader, minus generator phases and minus `skip`), `skip` (the part of that wait spent reading batches / frames that keep nothing: tails beyond `--max_frames`, recordings not selected; written only when > 0; counts toward the `data` verdict class), `transfer`, `forward`, `decode` (head decoder + reference metrics), `extract` (GT, sensor clouds), `frame_record` (hook pop, ego, record), `explain` (explain + patches), `cameras`, `sink` (head-input saver, recorder / sink: the per-frame writes), `manifest_flush`, `other` (time not covered by a mark).
  With `--batch B` one record per forward; a stage that runs per slot or per task is summed.
- **`p`**, a phase: `name`, `ms`, `tags`. Setup phases: `import_torch`, `config`, `scene_plan`, `model_build`, `checkpoint_load`, `checkpoint_hash`, `to_device`, `hooks_setup`, `extras_setup`, and at the end `teardown`. Inside the data generators: `data_module_create`, `dm_setup`, `scene_setup` (tag `scene`), and `data_tail` (the wait for the loader to report its end).
- **`c`**, a counter at the end: `k`, `n`. `frames.read`, `frames.discarded.<reason>` (`sequence_not_selected`, `over_max_frames`, `after_last_selected_sequence`, and with `--batch`: `padded_dummy` (loader padding), `not_kept`).

The L0 time is host wall time. It contains GPU time only where the host waits for it (a forward that ends in a synchronising copy), and it cannot separate them.

## summary.json (perfkit)
`schema` `gtdebug.perf.summary`, `schema_version` `1.0.0`; `run_id`, `mode`, `origin`, `state`, `incomplete`; `frames`, `slots`, `warmup`, `steady_frames`, `steady_wall_ms`, `wall_ms`, `fps`;
`stages{name: {n, total_ms, steady_ms, mean_ms, p50_ms, p95_ms, share, wall_share}}` (`share` of steady-state forward time, `wall_share` of the run's wall time);
`phases[{name, ms, n, tags, wall_share}]`; `io{files, bytes, ms, retries}`; `counters`;
`closure{attributed_ms, wall_ms, pct, unattributed_ms}` (phases, including `teardown`, + forwards against the wall time; the rest is loop glue between forwards);
`overhead{total_ms, share, ...}`; `env`, `sources`, `inject`, `notes`;
`verdict{class, share, confidence, runners_up[], top_shares[], detail, headroom_x, thresholds, shares}`; `actions[{kind, name, ms, share, headroom_x, where, hint}]` (top 5 by share of wall time, `where` = file:function); `console` (the lines printed at the end).

Verdict classes at L0: `data`, `write`, `cpu_postproc`, `forward_undetermined`, `balanced`. Thresholds (share of steady-state time, adjustable): data 0.35 (data + skip + transfer), write 0.30 (sink + manifest_flush), cpu_postproc 0.30 (extract + frame_record + explain + cameras), forward 0.50 (forward + decode). The class with the largest share wins; the others are listed as runners-up; no candidate is `balanced`. `gpu` and `sync` do not exist at L0.

### Parallel runs
`profile/parts/p<i>/` hold the parts; `profile/meta.json` (written by the parent: `run_id`, `wall_ms` = the parent's elapsed time) and the merged `summary.json` are built after `merge_parts`. Merging: totals add up, means are weighted by the parts' steady frame counts, percentiles are the frame-weighted mean of the parts' percentiles (approximate, stated in `percentiles`), `wall_ms` is the summed work time, `elapsed_ms` the parent's. `parts[{part, state, incomplete, frames, wall_ms, fps}]` lists every part, also a failed one; the numbers cover what was recorded. Parts ran side by side: times are contended (a note says so).
