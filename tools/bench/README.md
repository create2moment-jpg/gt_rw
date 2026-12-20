# Scale benchmark (tools/bench)

Finds which part of the workbench stack breaks first at production scale (GT: 60-frame sequences at 2 Hz, 5 cameras +
~400k-point lidar + radar; online 1v5r: 450-frame sequences at 15 Hz). Results and the analysis are in
`docs/research/scale_benchmark.md`. W32 in `roadmap/BACKLOG.md` lists the upgrades that follow from them.

Nothing here is wired into the product. `bench.py` drives the product over HTTP (its own backend instances) or imports
it read-only in a child process. The `proto_*.py` files are prototypes of alternatives, and they only measure.

## Files
| File | What |
|---|---|
| `bench.py` | scenarios B1-B6 (below); one JSON per run in `results/<scenario>_<tag>.json` (tag `win` / `wsl` / `linux`) |
| `benchlib.py` | backend instances (own port and cache root, killed at the end), process-tree RSS sampler (Windows Toolhelp / Linux `/proc`), keep-alive HTTP client that parses `Server-Timing`, percentiles |
| `proto_formats.py` | B6: frame JSON parse, point blobs (`.bin`) vs Arrow IPC (none / lz4 / zstd) and Parquet, JSON encoding of points |
| `proto_hot_loops.py` | product's pure-Python study loops (`_fp_box_counts`, `_sensor_frame_partial`, `TensorArray` decode) vs numpy (stand-in for numba). Results are checked to be identical |
| `proto_http.py` | stdlib threaded HTTP/1.1 server vs a minimal asyncio server, GIL contention (CPU job in a server thread vs in a process), wire sizes of points (zlib, byte-shuffle, int16) |
| `proto_columnar_evidence.py` | evidence store: SQLite vs Parquet + pyarrow (Acero) for four Query & Cohorts queries at 2^k-times replicated scale |
| `capture_bench.py` | the batch-size bench of the model capture (`commands/28_capture_bench.sh`, `features/profiling.md`); aggregation in `adapters/perfkit/perfkit/bench.py`; output in `artifacts/bench/<tag>/` |
| `summarize.py` | prints the result JSONs as the Markdown tables used in the doc |
| `results/` | the JSON outputs that `docs/research/scale_benchmark.md` quotes |

## Scenarios
```powershell
# Windows dev box (from the workspace root)
.venv\Scripts\python.exe -I -B tools\bench\bench.py b1 --runs ::synth_real ::synth_real_1v5r_slice artifacts/bench_runs::bench_1v5r_450
.venv\Scripts\python.exe -I -B tools\bench\bench.py b2 --runs ::synth_real --workers 1 3 --tier --trainprobe
.venv\Scripts\python.exe -I -B tools\bench\bench.py b3 --runs ::synth_real --workers 1 3 --scaleup 5
.venv\Scripts\python.exe -I -B tools\bench\bench.py b4 --runs ::synth_real --counts 10 100 1000 3000
.venv\Scripts\python.exe -I -B tools\bench\bench.py b5          # prints how to run the browser probe (--hold keeps a backend up)
.venv\Scripts\python.exe -I -B tools\bench\bench.py b6 --runs ::synth_real::20 artifacts/bench_runs::bench_1v5r_450::20
.venv\Scripts\python.exe -I -B tools\bench\proto_http.py --port 8810
.venv\Scripts\python.exe -I -B tools\bench\proto_hot_loops.py artifacts\runs\synth_real --frames 3
.venv\Scripts\python.exe -I -B tools\bench\proto_columnar_evidence.py <evidence.sqlite> --steps 5
```
```bash
# Linux / WSL clone: run this folder's scripts against another workspace with --ws
cd ~/gt_rw && .venv/bin/python -I -B /mnt/c/.../tools/bench/bench.py b1 --ws ~/gt_rw --runs ::synth_real
```
Run specs: `<run>` (in `--runs-dir`, default `<ws>/artifacts/runs`), `<runs_dir>::<run>`, `<runs_dir>::<run>::<max_frames>`
(an empty runs dir means the default).

| | What is measured |
|---|---|
| **B1** frame switching | the Sensor Player's requests per switch (`tests/loomy_direct/perf_frame_switch.py` `frame_requests`, player mode: frame + analysis, lidar / radar points, boxes, radar histogram + scatter, 5 images, next-frame prefetch; 6 keep-alive connections). Passes: **cold** (new backend, empty cache root), **warm** (same process again), **restart_tier** (new process, same cache root = W30 persistent tier). Switch p50 / p95 / max, per route p50 / p95 + mean `Server-Timing` stages, MB, errors, RSS peak of the backend tree, guard level |
| **B2** sequence-wide ops | `GET summary`, `GET tracks/<seq>` (all sequences), `POST insights/run` (all studies; slowest studies by their own `ms`), explain internals / signatures / fp-clusters; `--workers 1 3` = `GTWB_SERVER_PROCESS_WORKERS` / `GTWB_STUDIES_WORKERS` / `GTWB_EVIDENCE_WORKERS` (W31 pool); cold = `GTWB_DERIVED_PERSIST=0`; `--tier` adds a run after a restart from the persistent tier; `--trainprobe` the in-process `trainprobe.aggregate.step_summary` |
| **B3** evidence store | `evidence materialize` per run (wall, RSS of the process tree, SQLite bytes, stage rows); then on a copy, every example query of `evidence/examples.py` + `cohort_eval` for the examples with a cohort predicate, after 0..k row doublings (per-sequence tables copied with suffixed keys: same distributions, 2^k frames) |
| **B4** many runs | N run folders holding a copy of one real manifest; backend startup, `/api/runs` cold (first parse of all manifests) / warm, `/api/x/resources/status`, RSS |
| **B5** browser | `tests/loomy_direct/browser_frame_switch.js` in the workbench page (Sensor Player switch to fully rendered, JS heap, aborted fetches) |
| **B6** formats | see `proto_formats.py` |

## Rules it follows
- Ports 8808+ only (refuses 8765). Every backend is killed with its process tree at the end of its scenario.
- Cache roots under `%LOCALAPPDATA%\gt_workbench_bench` (Linux `~/.cache/gt_workbench_bench`), wiped per scenario.
  The cache refuses roots inside the repo.
- Generated data: `artifacts/bench_runs/` (synthetic runs made with `tools/synth`), `artifacts/bench_scratch/`
  (evidence DBs, many-runs folders, logs). Both are git-ignored (`artifacts/*`). Delete them when you are done.
- Stdlib only. numpy and pyarrow are used when they can be imported. Nothing is installed.
