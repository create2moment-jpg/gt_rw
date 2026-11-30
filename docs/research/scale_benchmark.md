# Scale benchmark: what breaks first at production scale, and which upgrades fix it (W32)

Owner request (2026-11-30): "see if the tools and frameworks we use are modern/advanced enough for the use case, then
upgrade the setup for a hassle-free experience". This study measures the workbench stack on real-scale synthetic data,
finds the first part that breaks and the scale where it breaks, and ranks upgrade options using measurements.
Tooling: `tools/bench/` (README there). Raw numbers: `tools/bench/results/*.json`. Backlog: W32 in `roadmap/BACKLOG.md`.

## 0. Key results

1. **The first thing that breaks is pure-Python per-point and per-frame loops.** The HTTP server, the file formats,
   SQLite and the disk are not the first problem. One 60-frame GT sequence takes **96 s for all studies**
   (serial). That misses the 1-minute batch target at the very first sequence. 94 % of the 96 s is two sensor studies
   (`sd.point_counts` 60 s, `sd.fp_sensor_support` 30 s) that loop over ~400k lidar points per frame in Python.
   The numpy version of the same loops is **15-18x faster for box counts and 60-90x faster for field statistics**,
   with identical results (`proto_hot_loops.py`).
2. **Explain FP signatures and clusters hit the 120 s deadline (HTTP 504) at 10 GT sequences (600 frames)**, both
   serially and with 3 workers. Cost is linear in frames. On this box the limit is about 500 frames. On the A6000
   host it is estimated at 2,500-5,000 frames.
3. **The cold frame switch on GT lidar (400k points) misses the 300 ms p95 interactive target**: p50 395 ms,
   p95 1.5 s (WSL ext4: 288 / 526 ms). The cost is numpy derive (box owners, histograms, scatter, ~300-375 ms per route), not I/O. 1v5r
   (radar only) stays at p95 ~150 ms for any run length (30 or 450 frames). After a restart the persistent tier
   brings GT to p50 214 / p95 328 ms. On this box the RAM-warm pass does not help (p50 330 ms) because the light-tier
   RAM budget cannot hold 60 frames of derived columns.
4. **The evidence store (SQLite) scales linearly. Interactive queries break at ~1-2k frames.** The slowest example
   query takes ~0.85-0.96 ms per frame and cohort-eval ~0.35-0.38 ms per frame. Cohort-eval crosses 300 ms at
   ~800 frames. At 19,200 frames (the real 10-sequence store, row-doubled): example p95 8.3 s, slowest 18.4 s (above
   the 10 s query timeout), cohort-eval 6.6 s. Materialising 600 frames takes 623 s with 3 workers. A columnar store
   (Parquet + pyarrow prototype) answers the same queries 3-400x faster from 10x smaller files (§2 Prototypes).
5. **Sequence-wide aggregates are serial and linear, ~15-19 ms per frame**: run summary 0.9 s (60 frames) → 6.7 s
   (450) → 11.2 s (600). Fine as batch work. Too slow for a tab that waits on them without a persistent result.
6. **A CPU-bound job in a server thread makes interactive requests ~150x slower** (GIL): a 1 ms request becomes
   126 ms p50. A job in another process leaves it at 0.8 ms (`proto_http.py`). The stdlib threaded HTTP/1.1 server is
   *not* a bottleneck: it beats a stdlib asyncio server (2,100 vs 1,570 small requests/s, 131 vs 78 point payloads/s).
7. **Run listing:** on Windows the first `/api/runs` costs ~22 ms per run with the memory guard on and ~2 ms with
   it off (1,000 runs: 21.9 s). On Linux (WSL ext4) it costs 0.65 ms per run (1,000 runs: 0.65 s). **On Linux,
   every small response on a reused keep-alive connection waits ~44 ms** (Nagle + delayed ACK: the server does not
   set `TCP_NODELAY`). That is a one-line fix and it matters on the Linux target.
8. Formats are not the bottleneck at this scale. Frame JSON (~44 kB) parses in 1.5 ms. Reading the 9.5 MB lidar blob
   takes 9 ms. Arrow IPC + lz4 would halve the size (5.4 MB) at 5 ms per read. JSON for points would be 1.2 s +
   0.8 s per frame (the binary wire format is right).

**Top-5 upgrades (§6):** (1) numpy (later numba) kernels for the studies / explain per-point and per-frame loops;
(2) DuckDB + Parquet for the evidence store; (3) persist and precompute sequence-wide results (summary, explain
signatures) in background jobs with chunked deadlines instead of synchronous requests; (4) keep CPU work out of the
server process (process pool everywhere, a free-threaded build later), set `TCP_NODELAY` and fix the guard's
per-run overhead on Windows;
(5) Arrow IPC (lz4) + a shuffled / quantised wire format for point blobs and derived columns. An ASGI server, HTTP/2,
Pillow / JPEG and Web Workers are "later": none of them is on the critical path the benchmark found.

## 1. Method

### Machine
| | Dev box (all numbers here) | Target (extrapolated) |
|---|---|---|
| CPU | Intel N95 (4 cores, Alder Lake-N, 15 W) | ~24 cores workstation CPU |
| RAM | 15.8 GB (hardware tier `light`: RAM budget ~2-3 GB, 1 process worker unless set) | 128 GB (tier `workstation_gpu`: RAM budget 64 GB, 8+ process workers) |
| Disk | internal SSD (Windows 11, NTFS, antivirus on; disk class "unknown" to the hardware probe) | NVMe, ext4 |
| OS / Python | Windows 11 + Python 3.13.0 (`.venv`); WSL 2 Ubuntu 24.04 + Python 3.13.18 (`~/gt_rw`, ext4 vhdx, 4 cores, 7 GB) | Ubuntu, Python 3.13 |
| GPU | none | A6000 48 GB (not used by anything measured here; the workbench backend is CPU only) |

### Data (`tools/synth`, profiles in `config/synth_profiles.toml`)
| Run | Content | Frames | Size |
|---|---|---|---|
| `synth_real` (existing) | 1 GT sequence, 5 native cameras, lidar ~395k points, radar gen5 | 60 | 759 MB |
| `synth_real_1v5r_slice` (existing) | 1v5r: FC1 + 5 gen7 radars (~65k points), no GT | 30 | 121 MB |
| `bench_1v5r_450` (new, `--scale real_1v5r`) | one full online sequence | 450 | 1.8 GB (79 s to generate, 3 workers) |
| `bench_gt_10x60` (new, `--scale real --set sequences=10`) | 10 GT sequences, gen5 / gen7 radar alternating, lidar mean 347k | 600 | 7.8 GB (421 s, 1.43 frames/s) |
| B3 scale-up | evidence DB rows replicated 2^k times (same distributions, suffixed keys) | up to 3,840 / 19,200 | 0.5 / 2.4 GB SQLite |
| B4 | N folders with a copy of one real manifest (19 kB GT, 38 kB 1v5r-450) | 10 … 3,000 runs | ≤ 60 MB |

The total generated data stayed under 11 GB, within the 25 GB light-tier limit.

### Scenarios
See `tools/bench/README.md`. In short: **B1** the Sensor Player's requests per frame switch (the existing probe's
`frame_requests`, 6 keep-alive connections) cold / RAM-warm / after a restart from the persistent tier; **B2**
summary, tracks, all studies, explain internals / signatures / clusters, trainprobe step summary, serial vs process
pool (`GTWB_SERVER_PROCESS_WORKERS` etc.), with the persistent tier off, plus a restart-from-tier run; **B3** evidence
materialise + every example query + cohort-eval, then row doubling; **B4** many runs; **B5** browser probe; **B6**
formats. RSS = sum over the backend process tree (pool workers included), sampled every 250 ms. Stages =
`Server-Timing` (W31, exclusive durations). The guard level was sampled at the end of every pass and was `ok`
everywhere.

Acceptance thresholds (owner): **interactive < 300 ms p95; batch < 1 min per sequence.**

## 2. Results

### B1 frame switching (Windows)
| run | frames | pass | switch p50 / p95 / max ms | dominant routes (cold, mean stages) | RSS peak MB |
|---|---|---|---|---|---|
| synth_real (GT, lidar 395k) | 60 | cold | **395 / 1,505** / 2,319 | scatter / hist / boxes: derive 326-375 ms each; prefetch.points compute 313 | 707 |
| | | RAM warm | 330 / 461 / 549 | hist derive 271 (RAM cache evicted: light-tier budget) | 725 |
| | | restart (tier) | **214 / 328** / 1,925 | scatter derive 151, ssd_read 14 | 685 |
| synth_real_1v5r_slice | 30 | cold | 118 / 148 / 2,012 | scatter derive 126 | 494 |
| | | RAM warm | 41 / 79 / 134 | radar points | 504 |
| | | restart (tier) | 105 / 150 / 1,013 | | 342 |
| bench_1v5r_450 | 450 | cold | 120 / 155 / 2,025 | scatter derive 88, hist derive 94 | 655 |
| | | RAM warm | 110 / 135 / 453 | | 658 |
| | | restart (tier) | 111 / 143 / 2,200 | | 644 |

Per route on GT (cold p50 / p95 ms): frame + analysis 6 / 10; lidar points (4 fields) 42 / 57; radar points 16 / 38;
boxes 304 / 471; hist 344 / 603; scatter 360 / 622; images 24 / 334 (first read); prefetch of the next frame's
points 144 / 1,156. The 1v5r runs answer 404 for the probe's lidar requests (no lidar; expected, excluded from
switch times). The first switch after start (max ~2 s) is import + warm-up. Persistent tier after one cold pass:
40 MB for 60 GT frames, 143 MB for 450 1v5r frames.

**Scaling:** switch cost is constant in run length (30 vs 450 frames: same p50 / p95). It is linear in points per
frame: ~0.9 ms per 1k lidar points cold for the derive routes. GT's 400k points are the problem, not the frame count.

### B2 sequence-wide operations (Windows; cold = persistent tier off)
| run | op | serial (w1) s | pool w3 s | RSS MB (w1 / w3) | dominant stage |
|---|---|---|---|---|---|
| synth_real (60) | summary | 0.90 | 0.90 | 62 | compute (serial) |
| | tracks | 1.74 | 0.15 | 65 | compute |
| | **studies (all)** | **95.8** | **45.4** | 450 / 1,086 | derive: `sd.point_counts` 60.5 s, `sd.fp_sensor_support` 29.5 s |
| | explain internals | 2.9 | 2.8 | 451 | derive (serial by design) |
| | explain signatures | 14.2 | 8.4 | 747 / **2,241** | derive |
| | explain clusters | 1.3 | 1.8 | 743 | compute |
| | after restart (tier): studies / internals / signatures | 9.4 / 0.10 / 0.06 | | 178 | tier read (5.9 MB on disk) |
| | trainprobe step summary | 0.48 | | 51 | |
| bench_1v5r_450 (450) | summary | 6.7 | 6.6 | 151 | compute |
| | tracks | 4.3 | 4.7 | 152 | compute |
| | **studies (all)** | **78.7** | **64.1** | 973 / 1,113 | `sd.point_counts` 21.6, `ld.late_layer_rise` 19.4, `du.dist_sweep` 9.2 s |
| | explain internals / signatures / clusters | 1.8 / 2.1 / 0.1 | 1.3 / 1.4 / 0.1 | 972 | |
| | trainprobe step summary | 1.8 | | 111 | |
| bench_gt_10x60 (600) | summary | 11.2 | 11.2 | 167 | compute |
| | tracks (10 seqs) | 9.4 | 6.5 | 168 | compute |
| | **studies (all)** | **355.6** | **226.5** | 1,702 / 2,458 | `sd.point_counts` 91.5, `sc.best_threshold` 50.5, `ld.late_layer_rise` 38.4 s |
| | explain internals | 21.1 | 20.5 | 2,486 | derive (serial) |
| | **explain signatures** | **504 at 120 s** | **504 at 120 s** | 2,033 / 3,055 | derive 106 s + ssd_read 14 s at the deadline |
| | **explain clusters** | **504 at 120 s** | **504 at 120 s** | | recomputes the signatures |

**Scaling laws:**
- summary and tracks: linear in frames, ~15-19 ms per frame, serial;
- explain internals: linear, ~34-48 ms per GT frame, serial;
- explain signatures: linear in FPs (~0.24 s per GT frame serial, 0.14 s with 3 workers);
- studies: per-point studies are linear in frames × points. The fixed per-study costs and frame-sampled studies make
  the total sub-linear: 60 → 600 frames is 96 → 356 s serial (3.7x for 10x frames).
- With 3 workers on 4 cores, studies speed up 2.1x on one GT sequence (the two sensor studies are pooled; the rest
  is serial: Amdahl estimate serial 20 s + parallel 76 s), 1.6x on 600 frames and 1.2x on 1v5r (its slow studies are
  not pooled).
- The pool costs memory: ~700 MB per worker for signatures (RSS 0.75 → 2.2 GB with 3 workers).

### B3 evidence store (Windows)
| run | workers | materialise s | SQLite MB | RSS MB | rows: objects / predictions / eval records |
|---|---|---|---|---|---|
| synth_real (60) | 1 | 111.0 | 7.2 | 449 | 732 / 15,360 / 965 |
| synth_real (60) | 3 | 47.0 | 7.2 | 1,247 | same |
| bench_gt_10x60 (600) | 3 | **623.2** (dataset 216.9, predictions 316.9, evaluation 17.9) | 74.2 | 3,060 | 6,211 / 153,600 / 8,534 |

Materialise per stage (synth_real, w3): dataset (scene / frame / object / track state incl. sensor point counts)
18.9 s, predictions 20.9 s, evaluation 1.6 s. The cost is extraction (per-point counting in Python), not SQLite
writes. ~0.12 MB SQLite per GT frame.

Query latency after row doubling (31 example queries of `evidence/examples.py`, cohort-eval of the first 6 examples
with a cohort predicate):

| factor | frames | SQLite MB | example query p50 / p95 / max ms | cohort-eval p50 / p95 ms | doubling s |
|---|---|---|---|---|---|
| 1 | 60 | 7 | 3.7 / 7.9 / 45 | 43 / 52 | |
| 4 | 240 | 29 | 5.0 / 15 / 145 | 79 / 106 | 0.8 |
| 16 | 960 | 119 | 18 / 86 / 805 | 254 / **368** | 3.5 |
| 32 | 1,920 | 241 | 24 / **404** / 1,709 | 507 / 806 | 6.2 |
| 64 | 3,840 | 489 | 48 / 1,088 / 3,236 | 949 / 1,466 | 12.8 |

The same on the real 10-sequence store (600 frames, 74 MB), doubled up to 19,200 frames:

| factor | frames | SQLite MB | example query p50 / p95 / max ms | cohort-eval p50 / p95 ms | doubling s |
|---|---|---|---|---|---|
| 1 | 600 | 74 | 11 / 64 / 510 | 213 / 240 | |
| 2 | 1,200 | 149 | 18 / 114 / 1,030 | 354 / **642** | 3.9 |
| 4 | 2,400 | 302 | 29 / **1,083** / 2,155 | 649 / 1,000 | 8.6 |
| 8 | 4,800 | 612 | 53 / 2,238 / 4,172 | 1,334 / 2,021 | 16.8 |
| 16 | 9,600 | 1,240 | 130 / 3,885 / 8,930 | 2,570 / 4,105 | 33.2 |
| 32 | 19,200 | 2,510 | 220 / **8,256 / 18,389** | 4,157 / **6,636** | 70.6 |

The slowest query at every scale is `matches_cost` (GROUP BY over the `match` table, ~256 rows per frame).
**Scaling law:** linear in frames, the same on both stores: example p95 ≈ 0.28-0.45 ms per frame, slowest example
≈ 0.85-0.96 ms per frame, cohort-eval ≈ 0.35-0.38 ms per frame. Materialise is linear too: ~1.0 s per GT frame with
3 workers, ~1.85 s serial, so 600 frames take 623 s (~62 s per sequence, at the 1-minute limit). Interactive
(300 ms) is lost at ~800 frames for cohort-eval, ~1,000-2,400 frames for the p95 of the examples and ~350-600 frames
for the slowest example. At 19,200 frames the slowest example takes 18 s, above the 10 s default query timeout.
Extrapolated to 48k frames (the documented design point): query p95 ~13-21 s, max ~40-46 s, cohort-eval ~17-18 s
(query timeout 10 s, analysis 30 s).

### B4 many runs (Windows; manifest-only run folders)
| runs | startup s | `/api/runs` cold ms | warm p50 ms | `resources/status` ms | RSS MB |
|---|---|---|---|---|---|
| 10 | 3.3 | 222 | 2.3 | 197 | 43 |
| 100 | 2.7 | 2,159 | 13 | 207 | 46 |
| 1,000 | 3.6 | **21,901** | 131 | 291 | 118 |
| 3,000 | 3.6 | **45,389** | 596 (p95 12.5 s) | 511 | 277 |
| 1,000 (38 kB 1v5r manifest) | 3.8 | 23,512 | 125 | 257 | 222 |

Startup is constant, because runs are opened lazily. The first `/api/runs` parses and validates every manifest:
~22 ms per run in the server against ~2 ms in a bare process (cProfile: `realpath`, `json.loads`,
`validate_manifest`). Diagnosis with 300 runs: guard on 6,735 ms, **`GTWB_GUARD=0` 636 ms**, guard + hardware layer
off 635 ms. The memory guard's watchdog makes the cold listing 10x slower. A likely cause is GIL contention with its
per-tick walk over the registry's caches (5 LRUs per run), but this is not isolated. Warm listing is linear, ~0.13 ms
per run, and passes 300 ms at ~2,300 runs. RSS grows ~0.1 MB per run (per-run LRU objects). **On Linux (WSL
ext4, §4) the guard effect is absent: 1,000 runs list cold in 651 ms (0.65 ms per run).** The 22 ms per run is a
Windows problem (the guard's Windows code path, NTFS / antivirus on first opens). What Linux shows instead is a
~44 ms floor on every warm small response (Nagle, §4).

### B5 browser
`tests/loomy_direct/browser_frame_switch.js` ran in the desktop app's browser pane (Chrome 156, WebGL2 on ANGLE /
Intel UHD), against an own backend on 8808 with a fresh cache root. Run synth_real, frames 0-19
(`tools/bench/results/b5_win.json`). **Caveat:** the pane was hidden (viewport 0×0), so the WebGL draw cost is
underestimated. Network, decode, the frame buffer and the JS heap are real.

| scenario | p50 / p95 / max ms (to a complete render) |
|---|---|
| forward, cold (first visit of each frame) | 125 / **607** / 900 |
| forward again (frame buffer warm) | 79 / 85 / 85 |
| backward | 80 / 102 / 117 |
| random jumps | 81 / 99 / 109 |
| held key (ArrowRight every 30 ms, 19 steps) | settles in 1,847 ms; 0 out-of-order frames; final frame correct |
| play at the recorded rate / as fast as possible | 2.0 Hz shown (recorded 2.13 Hz), 0 skipped / 4.3 Hz shown, 0 skipped |

JS heap 25 → **409 MB** max. The frame buffer holds 271 MB for 56 items (~4.8 MB per frame and sensor set) of a
512 MB budget, with no evictions in 20 frames. 532 requests, 279 MB, 30 aborted (cancelled prefetch on jumps,
expected), 0 console errors.

**Scaling:** the browser is fine for a 60-frame GT sequence. The 512 MB frame buffer holds ~100 GT frames, so on
450-frame 1v5r sequences or long GT runs it evicts by design (L3 LRU). The JS heap tracks the buffer (~0.8x
heap / buffer). The cold p95 (607 ms) is the backend's cold derive (B1), not the browser. Warm switching is
79-102 ms end to end, under the 300 ms target. What needs a visible pane on the target: real WebGL draw time of
400k points at 2.5k px (long tasks > 50 ms would argue for moving decimation / colour buffers into a Worker).

### B6 storage formats (Windows, 20 frames)
| | GT (synth_real) | 1v5r (bench_1v5r_450) |
|---|---|---|
| frame JSON size / read / `json.loads` / `json.dumps` | 44 kB / 0.3 / 1.5 / 3.3 ms | 40 kB / 0.3 / 1.2 / 1.6 ms |
| whole-sequence load of all frame JSONs | 60 frames: ~130 ms | 450 frames: ~0.7 s |
| tensor blob per frame | 12.4 MB | 4.1 MB |
| points (lidar 394k×6 / radar 66k×15) buffered read + `frombuffer` / mmap | 9.1 / 10.4 ms | 166 / 3.0 ms (first reads after generation; antivirus) |
| as JSON (4 fields) dumps / loads / bytes | 1,164 / 785 ms / 26.6 MB | 269 / 204 ms / 5.4 MB |
| Arrow IPC none / lz4 / zstd: bytes, mmap read | 9.5 MB 3.7 ms / **5.4 MB 5.3 ms** / 4.5 MB 8.5 ms | 3.9 MB 1.9 / 1.9 MB 2.3 / 1.6 MB 3.4 ms |
| Parquet snappy / zstd: bytes, read, write | 6.7 MB 9.9 ms (write 337) / 6.0 MB 10.5 ms (268) | 2.3 MB 6.2 / 2.1 MB 6.7 ms |
| f16 points | 4.7 MB | 2.0 MB |
| run-level detections table (Arrow lz4 / Parquet zstd) vs 20 frame JSONs | 0.23 / 0.37 MB vs 0.88 MB; one frame from Parquet 6.5 ms | same |

Formats are not a bottleneck. The binary point wire format (`GTPC`, float32 columns) is the right choice: JSON would
cost ~2 s per GT frame. Compression is the only real lever: lz4 Arrow (or Blosc-style shuffle + lz4) halves point
blobs and derived columns at ~1-2 ms. That matters for disk (13 MB per GT frame: 60k frames are ~0.8 TB) and for remote
access, not for local latency.

### Prototypes
**Hot loops** (`proto_hot_loops.py`, synth_real frames 0-2, Windows). The product function is the baseline:

| frame | points / boxes | `_fp_box_counts` Python | numpy | speed-up | identical | `_sensor_frame_partial` Python | numpy | `TensorArray` decode / `frombuffer` |
|---|---|---|---|---|---|---|---|---|
| 0 | 403k / 14 | 1,997 ms | 108 ms | 18.4x | yes | 1,485 ms | 19.8 ms | 12.5 / 10.0 ms |
| 1 | 395k / 17 | 2,045 ms | 132 ms | 15.6x | yes | 1,227 ms | 16.4 ms | 12.1 / 7.7 ms |
| 2 | 391k / 11 | 1,587 ms | 101 ms | 15.7x | yes | 1,952 ms | 23.2 ms | 8.5 / 6.4 ms |

Decoding is not the problem (`array.array.frombytes` is about as fast as numpy). The Python loops over the decoded
values are the problem.

**HTTP layer and GIL** (`proto_http.py`, Windows, 4 s per measurement):

| | stdlib ThreadingHTTPServer (HTTP/1.1 keep-alive, as the product) | stdlib asyncio server |
|---|---|---|
| 50 kB JSON, 6 clients | 2,128 req/s, p50 2.7 / p95 4.3 ms | 1,573 req/s, 3.6 / 5.1 ms |
| 50 kB JSON, 32 clients | 1,804 req/s, 16.5 / 26.4 ms | 1,602 req/s, 18.7 / 27.2 ms |
| 9.7 MB points, 6 clients | 131 req/s (~1.2 GB/s), 29 / 109 ms | 78 req/s, 77 / 105 ms |

| small request latency while … | p50 / p95 / max ms |
|---|---|
| idle | 0.79 / 0.98 / 2.5 |
| a pure-Python CPU job runs in a **server thread** | **125.6 / 173.3 / 174.0** |
| the same job runs in **another process** | 0.80 / 0.94 / 1.9 |

Wire size of 400k points × 4 float32 (6.4 MB, synthetic xyz): zlib-1 5.6 MB (375 ms), byte-shuffle + zlib-1 5.1 MB
(322 ms; 43 ms to inflate), int16-cm xyz + u8 intensity 2.8 MB. zlib is too slow for the request path; lz4 (Arrow
IPC, B6: 5 ms) is the codec to use.

**Columnar evidence** (`proto_columnar_evidence.py`, the 600-frame store doubled up to 19,200 frames; Parquet zstd of
the six large tables; queries on pyarrow / Acero after loading the Parquet files; SQLite = the same SQL on the
store; one run each, Windows):

| frames | SQLite MB | Parquet MB | population (filter) SQLite / Arrow ms | recall by class × 10 m (join + group) | FP categories (group) | cohort recall (join) | matches_cost (group over `match`) | Arrow tables in RAM |
|---|---|---|---|---|---|---|---|---|
| 600 | 74 | 11.4 | 8.2 / 7.1 | 9.6 / 15.6 | 3.0 / 0.7 | 6.5 / 7.4 | 257 / 8.7 | 72 MB |
| 2,400 | 291 | 29.8 | 39.9 / 9.5 | 50.2 / 18.0 | 15.1 / 1.1 | 32.8 / 10.8 | 1,598 / 15.5 | 288 MB |
| 9,600 | 1,195 | 112.5 | 336 / 23.9 | 237 / 51.2 | 82.1 / 3.0 | 192 / 26.1 | 14,113 / 46.5 | 1.16 GB |
| 19,200 | 2,421 | 219.2 | **1,311 / 86.9** | 543 / 160 | 164 / 6.0 | 302 / 63.7 | **36,280 / 90.8** | 2.3 GB |

Columnar storage is **10-11x smaller** and **3-400x faster** on these queries at 19k frames. The engine runs at
~5-9 ms per 1k frames instead of 15-1,900 ms per 1k frames. Reading all six tables from Parquet takes 2.5 s at 19k
frames. That is a one-off cost: DuckDB would scan the Parquet lazily with projection pushdown instead of holding
2.3 GB in RAM as this prototype does. SQLite's `matches_cost` (36 s here; 18 s in B3 with a warm page cache) is an
unindexed GROUP BY over 4.9M `match` rows, the kind of scan a column store is built for.

## 3. Bottlenecks and where each becomes unacceptable

| # | Bottleneck (stage) | Scaling law | Unacceptable on this box at | Estimated on the A6000 host (§5) |
|---|---|---|---|---|
| 1 | Studies: pure-Python per-point loops (`sd.point_counts`, `sd.fp_sensor_support`) + serial per-frame studies (`ld.late_layer_rise`, `sc.best_threshold`, `du.dist_sweep`) | linear in frames × points; partly frame-sampled | **1 GT sequence** (96 s serial, 45 s w3); 1v5r 450 frames (79 / 64 s) | ~15 s per GT sequence, ~30 s per 1v5r sequence with 8 workers: OK per sequence, ~25 min for 100 sequences |
| 2 | Explain signatures / clusters (FP traces, derive) | linear in FPs; 120 s deadline | **~500 GT frames** (504 at 600) | ~2,500-5,000 frames (pool ~5x + 2x CPU); 504 again for 10 × 450-frame 1v5r sequences or > ~40 GT sequences |
| 3 | Cold frame switch on GT lidar: numpy derive of box owners / hist / scatter (~300-375 ms per route) | linear in points per frame, constant in run length | **always** for cold GT frames (p95 1.5 s Windows, 526 ms WSL); OK after a restart (tier p95 328 ms) | p95 ~0.6-0.8 s cold, ~150 ms from the tier / RAM (64 GB budget holds whole sequences) |
| 4 | Evidence SQLite queries / cohort-eval (row-store joins + Python analysis) | linear in frames (0.28-0.85 ms per frame) | ~800-1,000 frames (cohort-eval / query p95 > 300 ms) | ~1,600-2,000 frames; > 10 s timeouts beyond ~30-50k frames |
| 5 | Run summary / tracks (serial Python per frame) | linear, ~15-19 ms per frame | 20+ frames for an interactive wait; 600 frames = 11 s | 2x faster; still seconds per run, so it must be persisted / precomputed |
| 6 | Cold run listing with the guard on (Windows); 44 ms Nagle stall per small keep-alive response (Linux) | linear, ~22 ms per run (Windows) / 0.65 ms per run (Linux) | ~15 runs cold (Windows) / ~450 runs cold (Linux); warm ~2,300 runs | Linux law (0.65 ms per run → ~0.3 ms): fine to ~1,000 runs; the 44 ms stall stays until `TCP_NODELAY` |
| 7 | GIL: a CPU job in the server process stalls every request | 0.8 → 126 ms per small request | whenever a study / signature job runs in a server thread (light tier: always serial in-process) | the same on any CPU count; process pool / free-threading needed |
| 8 | Evidence materialise (per-point extraction in Python) | linear, ~1.0 s per GT frame with 3 workers, ~1.85 s serial | 600 frames = 623 s with 3 workers (~62 s per sequence: at the 1-minute limit) | ~10-15 s per sequence with 8 workers |

**The first thing that breaks is #1** (studies, at one GT sequence on the dev box). On the target host it is **#2**
(explain signatures at a few thousand frames, as a 504). After that comes **#4** (evidence interactivity at ~2k
frames). Frame switching (#3) is a cold-path latency issue that the tier and the RAM budget mostly hide on the
target.

## 4. Linux (WSL ext4) vs Windows
Same box, WSL 2 Ubuntu 24.04 on ext4 (`~/gt_rw`, committed code at 5a5e44b, Python 3.13.18, 4 cores, 7 GB). The data
was generated inside WSL and deleted afterwards. The WSL venv has no pyarrow, so B6 has no Arrow / Parquet columns.

| | Windows | WSL ext4 |
|---|---|---|
| B1 synth_real cold switch p50 / p95 | 395 / 1,505 ms | **288 / 526 ms** |
| B1 synth_real RAM-warm p50 / p95 | 330 / 461 ms | 265 / 393 ms |
| B1 synth_real restart (tier) p50 / p95 | 214 / 328 ms | 233 / 429 ms (tier on a disk the probe sees as `hdd`, buffered reads; features/hardware_profiles.md "WSL reports its virtual disk as rotational") |
| B1 bench_1v5r_450 (first 120 frames) cold / warm / restart p95 | 155 / 135 / 143 ms | 196 / 159 / 242 ms |
| B2 studies serial / w3 / after restart | 95.8 / 45.4 / 9.4 s | 82.3 / 42.3 / 5.8 s |
| B2 explain signatures serial / w3 | 14.2 / 8.4 s | 8.3 / 10.9 s |
| B2 summary / tracks (serial) | 0.90 / 1.74 s | 1.81 / 0.10 s |
| proto hot loops: box counts Python → numpy | 1.6-2.0 s → 101-132 ms | 1.2-2.1 s → 66-92 ms (18-27x, identical) |
| proto hot loops: field stats Python → numpy | 1.2-2.0 s → 16-23 ms | 1.0-1.3 s → 13-15 ms |
| B4 `/api/runs` cold, 1,000 runs | 21,901 ms | **651 ms** (0.65 ms per run) |
| B4 `/api/runs` warm, 10 / 100 / 1,000 runs | 2.3 / 13 / 131 ms | **44 / 48 / 55 ms** (server time 2-13 ms: see below) |
| proto_http, threaded stdlib server, small JSON, 6 clients | p50 2.7 ms, 2,128 req/s | **p50 44 ms, 139 req/s** |
| proto_http, asyncio server, same | p50 3.6 ms | p50 3.2 ms |

What this shows:
- **Per-point Python costs the same on both OSes.** The ranking of bottlenecks does not change on Linux.
- **The cold GT switch and the cold run listing are much slower on Windows** (NTFS + antivirus on first reads, and
  the guard effect in B4, which does not appear on Linux: 0.65 ms per run). The 22 ms per run is a Windows / dev-box
  problem. It does not show on the Linux target.
- **A Linux-only finding: ~40 ms Nagle / delayed-ACK stalls on keep-alive connections.** On Linux the stdlib
  `BaseHTTPRequestHandler` writes the headers and the body as two `send()`s. `socketserver.StreamRequestHandler`
  leaves `disable_nagle_algorithm = False`, and the product server does not set it (no `TCP_NODELAY` /
  `disable_nagle_algorithm` in `backend/gtdebug_backend`). The second small segment then waits for the client's
  delayed ACK: every small response on a reused connection takes ~44 ms (B4 warm: 44 ms for a request whose server
  time is 2 ms; proto: 44 ms floor; the asyncio server, which coalesces writes, is not affected). Large responses
  (points, frame JSON) are mostly unaffected. The fix is one line (`disable_nagle_algorithm = True` on the handler,
  or one buffered write of headers + body). It is adopt-now, because the target is Linux. It needs confirmation on
  real Ubuntu (WSL 2's network stack is a VM's).
- The GIL comparison of `proto_http` is masked by the same 44 ms floor on WSL; the Windows numbers stand.

## 5. Extrapolation to the A6000 host (assumptions)
- **CPU**: one workstation core ≈ 2x an N95 core in single-thread throughput (both clocks ~3.4-5 GHz; the N95 has no
  turbo headroom at 15 W). All pure-Python and numpy costs above are divided by 2.
- **Process pool**: `server.process_workers` = 8 (tier `workstation_gpu`) for studies / signatures / evidence. Use the
  measured pooled fraction (Amdahl from w1 vs w3). Studies on one GT sequence: serial part 20 s, parallel 76 s
  → (20 + 76 / 8) / 2 ≈ 15 s. 10 sequences: serial 162 s, parallel 194 s → (162 + 24) / 2 ≈ 93 s for 600 frames.
  1v5r 450: (57 + 3) / 2 ≈ 30 s.
- **Memory**: ~700 MB per signature worker × 8 = 5.6 GB, which fits 128 GB. The RAM budget of 64 GB holds a GT
  sequence's derived columns (~10 MB per frame × 60 = 0.6 GB), so RAM-warm switching becomes ~35-40 ms (W30
  RAM-hit numbers).
- **Disk**: NVMe + ext4 + mmap (the hardware layer turns `prefer_mmap` on). Reads were never more than ~15 ms of a
  switch here, so the gain is small.
- **GPU**: not used by any measured path. The A6000 does not change these numbers unless point kernels move to the
  GPU (CuPy / torch), which is option "later" below.
- **Needs the A6000 to confirm**: real pool speed-up with 8-23 workers (memory bandwidth, spawn / forkserver cost),
  mmap tier reads on ext4 NVMe, RAM-warm switching with the 64 GB budget, explain signature time on 4,500 1v5r
  frames against the 120 s deadline, the guard overhead with many runs on Linux, and the browser at 2.5k+ px with
  a discrete GPU.

## 6. Upgrade options (evidence, cost, risk, recommendation)

Ranked by (measured gain at the breaking point) / (cost × risk). "Measured" means a number from this benchmark.
"Expected" means an estimate from the stated reasoning that was not measured here. Nothing was installed. The owner
adds the libraries named for later adoption through `uv` / `pyproject.toml`.

| Rank | Upgrade | Evidence | Expected gain | Cost | Risk | Recommendation |
|---|---|---|---|---|---|---|
| **1** | **Vectorised point kernels for studies, explain and evidence extraction** (numpy now, numba later). Rewrite `studies.s_sensors._fp_box_counts`, `studies.context._sensor_frame_partial`, the evidence sensor counts and the per-frame `TensorArray` loops (`ld.late_layer_rise`, `sc.best_threshold`, `du.dist_sweep`, `sa.dup_mutual_attention`) on `numpy.frombuffer` views, keeping the stdlib fallback (AGENTS.md §5) | measured: box counts 1,587-2,045 → 101-132 ms per frame (**15-18x**), field stats 1,227-1,952 → 16-23 ms (**60-90x**), identical counts; these two studies are 90 of the 96 s of one GT sequence | studies on one GT sequence 96 s → ~10-15 s serial on the dev box (~5 s on the target); evidence materialise (dataset stage 217 s for 600 frames) several times faster; the process pool becomes optional | M (5-8 functions + equivalence tests on both paths) | low: results are checked to be identical | **adopt now** |
| 1b | numba `@njit` for loops that stay loop-shaped (one pass over the points for all boxes, ring / grid binning) | not installed; the numpy prototype spends 100+ ms on 11-17 boxes because it rescans 400k points per box | expected a further 3-10x over numpy for multi-box counts (single pass, no temporaries) | S once the numpy kernels exist; adds `numba` + `llvmlite` (~40 MB of wheels) | medium: JIT warm-up (~1 s per kernel per process; `cache=True`), wheels lag new Pythons, no free-threaded support yet | **later** (after rank 1, if a profile still shows these loops) |
| **2** | **Evidence store on DuckDB + Parquet** (the planned `stores.py` swap, features/query_and_cohorts.md "Moving to DuckDB / Parquet") | measured SQLite: linear, 0.43 ms per frame p95, slowest example 0.96 ms per frame, cohort-eval 0.35 ms per frame; 19,200 frames: p95 8.3 s, max 18.4 s, cohort 6.6 s; > 300 ms from ~1-2k frames. Columnar prototype (pyarrow / Acero, same queries): at 19,200 frames population filter 1,311 → 87 ms, cohort recall 302 → 64 ms, matches_cost 36,280 → 91 ms, files 2.4 GB → 0.22 GB (§2 Prototypes) | expected 10-50x on aggregate / join queries, 10x+ smaller files; interactive to ~50k+ frames | M (stores.py + `ReadOnlySQLQueryEngine` on DuckDB, SQLite idioms in 2-3 examples, Parquet partitions per stage) + the `duckdb` wheel (~20 MB, no deps; pyarrow already present) | medium: SQL dialect differences; DuckDB file locking (use Parquet + an in-memory / read-only DuckDB) | **adopt now** (before evidence grows beyond ~2k frames) |
| **3** | **Sequence-wide results as persisted background jobs** (summary, tracks, explain signatures / clusters, studies). Chunk them per sequence with progress and make them resumable. Write the results to the W30 tier. The UI reads results instead of waiting on a 120 s request | measured: signatures / clusters **504 at 120 s** for 600 frames (serial and pool); summary 11 s at 600 frames; tier after a restart: studies 96 → 9.4 s, signatures 14.2 → 0.06 s, internals 2.9 → 0.1 s | no 504s at any run size (time becomes a progress bar); repeated opens are instant | M (a job runner exists for studies / materialise; extend it to explain + summary; per-sequence keys) | low | **adopt now** |
| **4** | **Keep CPU work out of the server process; fix the guard's per-run overhead.** On the light tier, run heavy jobs in one worker process instead of serially in-process. Find what in the guard watchdog makes the cold `/api/runs` 10x slower | measured: a CPU job in a server thread: interactive p50 0.8 → **126 ms**; in another process: 0.8 ms. `/api/runs` cold: guard on ~22 ms per run, off ~2 ms per run (300 runs: 6.7 s vs 0.64 s) | interactive requests stay at a few ms while studies run; run listing 10x faster | S-M | low (pool code exists, W31) | **adopt now** |
| 4c | **`TCP_NODELAY` on the backend handler** (`disable_nagle_algorithm = True`, or one buffered write of headers + body) | measured on WSL ext4: every small response on a reused keep-alive connection takes ~44 ms (B4 warm `/api/runs` 44 ms for 2 ms of server time; proto 44 ms floor vs 3 ms for the asyncio server); not seen on Windows | -40 ms on every small request after the first per connection on Linux (the target OS) | XS (one line) | low | **adopt now** (confirm on real Ubuntu) |
| 4b | Free-threaded CPython (3.13t / 3.14t) | not installed (no free-threaded build on either box); numpy ≥ 2.1 and recent pyarrow publish free-threaded wheels (the build is experimental) | expected: threads instead of processes for pure-Python work (no pickling, shared caches, ~700 MB less per worker) | M (CI matrix, C-extension audit) | high today (3.13t is experimental, single-thread slowdown ~10-20 %, wheel gaps) | **later** (re-evaluate with 3.14t, after ranks 1-4) |
| **5** | **Compressed binary for point blobs and derived columns**: Arrow IPC + lz4 (or a Blosc-style byte shuffle + lz4) for `.bin` bundles and the W30 `GTDA0001` arrays; optional f16 / int16-cm xyz on the wire for remote access | measured: lidar 9.5 MB → 5.4 MB (lz4) / 4.5 MB (zstd); mmap read 3.7 → 5.3 / 8.5 ms; f16 4.7 MB; Parquet is slow to write (270-340 ms per frame); JSON points ~2 s per frame | disk per GT frame 13 MB → ~7 MB (60k frames: ~0.8 → ~0.45 TB); 2x less over remote links; local latency unchanged | M (bundle schema minor bump, capture writer, reader fallback) | low-medium (format migration) | **later** (when disk or remote access is the constraint; it does not fix latency) |
| 6 | Use the hardware "auto" RAM budget on the target (drop the `config/cache.toml` pins) | measured: the RAM-warm GT switch is still 330 ms p50 here because the light-tier budget evicts 60 frames of derived columns; the tier after a restart is 214 ms; W30 RAM hits are 35 ms | warm GT switching ~35-40 ms on the A6000 host | XS (config) | low | **adopt now** (on the target: remove `ram.max_mb = 4096` or use "use auto") |
| 7 | GPU point kernels (CuPy / torch on the A6000) for the player derive (box owners, ground, hist / scatter) | measured: the cold GT switch is dominated by numpy derive, 300-375 ms per route at 400k points | expected 5-20x on derive; cold switching < 300 ms p95 | M-L (dual CPU / GPU path) | medium (GPU shared with the model server; VRAM budget W29) | **later** |
| 8 | ASGI server (uvicorn / FastAPI / hypercorn) with streaming and HTTP/2 | measured: the stdlib threaded HTTP/1.1 server with keep-alive is *not* a bottleneck: 2,128 small req/s (p95 4.3 ms, 6 clients) and 131 point payloads/s (~1.2 GB/s), better than a stdlib asyncio server (1,573 / 78). The cost is in the handlers (GIL-bound compute), which an event loop does not fix | none locally; HTTP/2 multiplexing and compression help only over a remote / high-latency link | L (routing, threading model, guard integration) | high | **no** (for remote access, a reverse proxy such as Caddy or nginx gives HTTP/2 and compression without code changes) |
| 9 | orjson / msgspec for JSON encoding | measured: the `encode` stage is ≤ 12 ms per request (frame JSON dumps 1.6-3.3 ms) | small (expected 3-10x on a stage that is < 5 % of a switch) | S | low | **later / optional** |
| 10 | Pillow / simplejpeg (real JPEG in synth and crops) | not installed; images are 40-50 kB flat PNGs vs 180-360 kB real JPEG q80; image route p50 13-24 ms | realistic synthetic I/O sizes (bigger reads, browser decode); no latency gain | S | low | **later** (synth realism only) |
| 11 | Web Workers / OffscreenCanvas in the frontend | `frontend/js` has no `new Worker`; WebGL2 is used for points (`glPoints.js`); images decode off-thread (`createImageBitmap`); decimation / colour buffers run on the main thread (~20 ms per 380k-point cloud, features/diagnostics.md). B5: warm switch 79-102 ms end to end, cold p95 607 ms (backend derive), JS heap max 409 MB with a 271 MB frame buffer; draw cost not measured (hidden pane) | expected: long tasks off the main thread during play / held keys | M | low | **later** (when the browser probe shows > 50 ms long tasks at real scale) |

## 7. What is left behind
- `tools/bench/**` (scripts, README, `results/*.json`).
- Generated data was deleted at the end: `artifacts/bench_runs/` (1v5r 450 frames, 10 × 60 GT, 9.6 GB),
  `artifacts/bench_scratch/` (evidence DBs, many-runs folders, logs), the bench cache roots
  (`%LOCALAPPDATA%\gt_workbench_bench`, WSL `~/.cache/gt_workbench_bench`) and the WSL copies
  (`~/gt_rw/artifacts/bench_runs`). `artifacts/runs/synth_real` and `synth_real_1v5r_slice` were only read.
- To reproduce: regenerate the runs with the `tools/synth` commands in §1 and run the `tools/bench/README.md` commands.
