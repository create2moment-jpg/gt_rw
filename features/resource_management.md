# Data cache and resource management (W24) 🟢 backend + tab + frame / player wiring · 🟡 capture wiring pending

Contract: `docs/architecture/DATA_CACHE_RESOURCES_DESIGN.md`. Config: `config/cache.toml`.

## What it answers
- Where does everything the workbench fetched or derived live? **One fixed folder** (the cache root), never inside
  the repository or the read-only reference.
- How much disk (L1), backend RAM (L2) and browser memory (L3) does it use, per namespace and per run, and how close
  is it to the limits? What is the machine's free RAM / disk?
- Can I clear memory at any time, and see exactly what will be freed before it is? (Yes: every clear is a dry run first.)
- Does a second open of a dataset touch the (slow, remote) source again? (No.)

## Eval-time flow (production, owner decision 2026-11-30)
The remote reference base path is Azure Blob over HTTPS. **The reference loader loads it (auth included) during eval**; this tool does
not access Azure.
1. **Eval with capture** (model environment): `run_capture` (also `--no-model`, recorder, patches) writes its bundle to
   `<cache_root>/bundles/<run_id>` (resolver `gtdebug_backend.resources.config.capture_run_dir(run_id)`; wiring in
   adapters/capture is pending, see "Open"). While it runs, `progress.json` says `state: running`: the bundle is
   **auto-pinned** (never evicted or cleared).
2. **Cache bundles**: the `bundles` namespace is reconciled with the folders on disk (sizes, running state); no
   cooperation from the writer is needed.
3. **Workbench**: the backend lists runs from `<cache_root>/bundles` **in addition to** `artifacts/runs`
   (`/api/runs` rows get `storage: "runs" | "cache"`; artifacts/runs wins on name clashes).
4. **Resources tab** (`#/resources`): usage per layer / namespace / run, prefetch, limits, warnings.
5. **Clear**: pick a scope, read the dry run in the dialog, confirm; the toast reports what was freed. Running
   captures, pinned runs and everything outside the cache root are never touched.

Local / mounted data (the reference test data, a mounted share) uses the L0 read-through instead:
`run_export.py --cache --to-cache`.

## How to use
```bash
# Linux (target)
.venv/bin/python -I -B backend/run_backend.py --port 8765            # cache root from config/cache.toml or default
GTWB_CACHE_ROOT=/data/gtwb_cache .venv/bin/python -I -B backend/run_backend.py --port 8765
# export the local reference test data through the cache into the cache's bundles namespace
.venv/bin/python -I -B <integration>/run_export.py --split tiny_test --cache --to-cache
#   --offline: never touch the source (cache only) · --cache-root <dir>: override the root
```
```powershell
# Windows (dev box)
.venv\Scripts\python.exe -I -B backend\run_backend.py --port 8765
.venv\Scripts\python.exe -I -B <integration>\run_export.py --split tiny_test --cache --to-cache
```
Default cache root: Linux `$XDG_CACHE_HOME/gt_workbench` (else `~/.cache/gt_workbench`), macOS
`~/Library/Caches/gt_workbench`, Windows `%LOCALAPPDATA%\gt_workbench\cache`. Refused (status `refused`, every disk
operation answers 403): inside or containing the reference project or the workspace git repo, a filesystem root,
the home directory itself.

## Layers
| Layer | What | Bounded by | Module |
|---|---|---|---|
| L0 | local folder / mounted share (implemented); azure_blob / adls / https / s3 / the integration's runtime source (documented stubs) | — | `resources/sources.py` |
| L1 | `<cache_root>`: `objects/ab/<sha256>` (namespaces raw / derived / thumbs) + `bundles/<run>` | `disk.max_gb`, `disk.min_free_gb`, `disk.quota_gb.*`, LRU, pins | `resources/disk.py` |
| L2 | backend RAM caches | `ram.max_mb` (ResourceRegistry) | `resources/registry.py` (RAM-cache owner) |
| L3 | browser frame buffer | `browser.max_mb` (reported by the browser) | frontend frame buffer (pending) |

### L1 rules
- Content-addressed: reference `data_lake/<digest>.<ext>` files are keyed by the digest. **Verified: the digest is the
  sha256 of the file content** for all 358 files of the test data (260 jpeg, 60 pcd, 20 json, 18 png;
  the integration's cache test `test_01_digest_is_sha256`); every copy is re-hashed before it enters the cache.
  Other files are keyed by (source, path) and, unless immutable (Delta commits, parquet parts, data_lake), by
  (size, mtime). Listings / stats / link resolutions are cached for `listing_ttl_s` (-1 never, 0 always).
- Atomic writes (temp in `tmp/` → fsync → `os.replace` → fsync of the directory on POSIX); large files (≥ 64 MB) are
  copied resumably (`tmp/<key>.part` + `.part.json`), cancellable between 4 MB chunks.
- Eviction: LRU by last access within quotas, `max_bytes` and the drive floor `min_free_gb`; pinned entries, running
  bundles and **capture bundles** (not regenerable) are never auto-evicted (`disk.auto_evict_captures = false`);
  dataset exports are. If nothing evictable is left, the file is served from the source uncached (`uncached` counter).
- Cross-process: sqlite index (WAL), one `.lock` file (fcntl / msvcrt); two processes writing the same object are
  safe (same key = same content).
- Integrity: `POST verify` re-hashes; corrupt objects and index rows without files are removed, files without rows
  (crash between rename and insert) are deleted.
- Clearing deletes only inside the cache root (`_safe_delete` refuses everything else, and unlinks links instead of
  following them). `artifacts/runs`, the source data and the reference are never touched. `settings.json` survives a
  clear.

## API (`/api/x/resources/`)
| Route | Body / result |
|---|---|
| `GET status` | `cache` (root, state, problems), `l1` (namespaces with bytes / quota / items / hit rate / evictions, runs with live state and pins, groups, disk), `l2` (registry status or `available: false`), `l3` (client reports), `system` (RAM, cache drive, RSS), `prefetch`, `sources`, `limits`, `runs_search`, `warnings` |
| `GET limits` · `PUT limits` | flat `{"disk.max_gb": 40, "disk.quota_gb.raw": 20, "ram.max_mb": 2048, "prefetch.frames_ahead": 4, ...}`; validated, persisted to `<cache_root>/settings.json`, applied live (RAM via `registry.set_budget`), response has a `gc_preview` |
| `POST clear` | `{"scope": "ram" \| "disk" \| "run:<id>" \| "namespace:<raw\|bundles\|derived\|thumbs>" \| "all", "dry_run": true, "include_pinned": false, "include_stale_running": false}` → `ram`, `disk.selected` (bytes, items, by namespace, runs, keys), `disk.skipped` (with reasons), `total_bytes`; the real call returns the same selection plus `result.freed_bytes` |
| `POST pin` · `POST unpin` | `{"group": "run:<id>" \| "dataset:<id>" \| "key:<sha256>"}` |
| `POST gc` | `{"dry_run": true}` → `would_free` / `freed`, `skipped`, `short` (what still exceeds a limit) |
| `POST verify` | `{"limit": N}` |
| `GET prefetch` · `POST prefetch/focus` | `{"run", "seq", "frame"}` → queued window |
| `POST client` | `{"client_id", "frame_buffer": {bytes, items, max_bytes, ...}, "js_heap_bytes"}` (L3 report) |
| `POST attach` | make cache bundles visible in `/api/runs` (done automatically on the first resources call) |

## Prefetch
`Prefetcher` (`resources/prefetch.py`): frames `+1..+ahead`, `-1..-behind` around the viewed one (nearest first),
one task per frame; a jump cancels the old window (queued tasks dropped, running ones stop between items; frames in
both windows are kept), bounded queue (farthest dropped), workers yield while a foreground request is marked. For a
bundle run the items warm the frame JSON, tensor blob and images into the OS page cache; for a dataset export with
the `datums` list of the sensor-timing key (written by `run_export.py`) they fetch the datums L0 → L1.

## Measured (dev box, tiny_test: 20 frames, 160 datum files, 162 MB of 236 MB)
| | first open | second open | source ops on 2nd |
|---|---|---|---|
| local SSD source (catalog + frames + all datums + 1 PCD parsed) | 2.8 s | 2.6-2.9 s | 0 |
| simulated remote, 20 ms latency, 50 MB/s (`SimulatedRemote`) | 16.0-16.4 s | 1.2-4.0 s | 0 |
| export `run_export.py --cache --to-cache` (CPU bound: PCD → bundle) | 29.6 s | 30.1 s | 0 (206 cache hits) |

Frame stepping over the simulated remote (8 datum files per frame, 0.5 s on each frame, prefetch +3 / −1, 4 workers):
**p50 0.58 s per step without prefetch → 0.075 s with prefetch** (max 0.17 s). Locally the cache buys nothing for
speed (the cost is parsing); its value is for a slow or remote source and for never re-reading it.

## Platform-specific code paths (everything else is shared, Linux first)
| Where | POSIX (Linux target) | Windows (dev box) |
|---|---|---|
| `disk.FileLock` | `fcntl.flock` | `msvcrt.locking` |
| `disk.fsync_dir` | fsync of the directory after a rename | no-op (cannot fsync directories) |
| `disk.DiskCache.put_bytes` / `read_bytes` | `os.replace` atomic even while readers hold the file | replace / open can fail while another process holds the file → treated as "already present" / short retry |
| `disk._remove` | unlink works on open files | open files are `busy`, kept and reported |
| `disk._safe_delete` | symlinks unlinked | symlinks and junctions unlinked |
| `disk.disk_usage` | `shutil.disk_usage` (statvfs) | `shutil.disk_usage` (GetDiskFreeSpaceEx) |
| `config.default_cache_root` | XDG / `~/.cache`, macOS `~/Library/Caches` (pure posixpath logic, tested on Windows too) | `%LOCALAPPDATA%` |
| `config.is_inside` | case-sensitive | case-insensitive (`os.path.normcase`) |
| `sources._long`, the direct loader's `long_path` | identity | `\\?\` long-path prefix |
| system RAM / RSS | `/proc/meminfo`, cgroups, `/proc/self/status` (registry.py) | ctypes (registry.py) |

Tests marked "Linux-verified only on the target": `test_resources.ConfigTests.test_posix_case_sensitive` (skipped on
Windows); the fcntl branch of `FileLock` and `fsync_dir` run only on POSIX.

## Memory guard (owner requirement 2026-11-30: "must not crash or hang")

`backend/gtdebug_backend/guard` (config `config/hardware.toml [guard]`, details in features/hardware_profiles.md).
The registry budget stays the **soft** limit; on top of it a watchdog thread (every 1.5 s, started by the server main;
`GTWB_GUARD=0` disables it) samples process RSS, system available RAM (cgroup-aware), VRAM and cache-disk free space:

| Level | When | What happens (mode `auto`, the default) |
|---|---|---|
| ok | RSS below baseline + RAM budget | nothing; earlier adjustments are restored step by step |
| soft | RSS above baseline + budget, or available < 2 x 768 MB | evict LRU caches (effective budget 75 -> 50 -> 25 %), lower read-ahead / warm-up depth |
| high | RSS above the high-water mark (85 % of the hard ceiling), or available < 768 MB | also pause background studies / materialisation, cap served lidar points (150k -> 50k, header `X-GTWB-Decimated`), lower the model-server replay batch, halve heavy-request slots |
| shed | RSS above the hard ceiling = min(cgroup limit, total RAM) - max(2 GB, 10 %), or available < 384 MB | clear all RAM caches and the read-ahead queue, cancel running heavy jobs, reject new heavy requests with 503 `memory_pressure` + Retry-After (the OS OOM killer never gets the process) |

- **Controller** (`guard.mode` = advise | auto | auto_aggressive): one knob step per 3 s, restore only at level ok
  with RAM < 70 % of high-water for 10 s, minimum dwell 10 s per knob, LIFO restore exactly to the configured values
  (caps are `min(configured, cap)`, never above). Pin a knob (`POST /api/guard/pin`) to keep it untouched. Every
  change is an event `{kind: adjustment, what, from, to, why, when, revert_condition}` in `/api/guard/advisories`.
  `advise` changes nothing automatically; `auto_aggressive` applies high-level knobs at soft and clears caches at
  high. Destructive remedies (clear, cancel) run automatically only at `shed` (or high in auto_aggressive).
- **Admission control**: heavy request classes (frame_points, aggregate, studies, evidence, explain, trainprobe,
  export) have slots and a peak-memory estimate (`[guard.classes]`, or the route's own, e.g. `?max=` points x fields x
  4 B); a request waits at most 10 s for a slot / headroom, else 503 `busy` / `memory_pressure` with the estimate.
- **Deadlines** per class (interactive 30 s ... evidence 900 s): `guard.checkpoint()` between frames / chunks raises
  504 `deadline_exceeded` with what was done; client disconnects cancel too. A job past deadline + 15 s is a hang:
  all thread stacks go to `logs/guard_hangs.log` and into `/api/guard` (Diagnostics), the job is cancelled (an
  asynchronous exception in a hung pure-Python request thread), and a background feature (prefetch / warm) that hangs
  3 times is stopped until `POST /api/guard/actions/reset`.
- **Advisor**: RSS / available / VRAM / disk-free slopes with time-to-level, request queue growth, interactive p95 vs
  baseline, jobs past 50 / 80 % of their deadline, saturated slots, the guard thread running late (GIL starvation);
  advisories `{id, severity, title, detail, predicted_at, actions: [{id, label, effect, endpoint, payload}]}` resolve
  themselves 6 s after the condition clears.
- **Streaming**: sequence-wide aggregates process frame by frame; a 450-frame sequence summary stays within a fixed
  traced-memory bound with the RAM budget injected small (tests/backend/test_hardware_guard.py).
- Status fields for the Resources / Diagnostics tabs: registry `status()["guard"]` (level, mode, counts: evictions,
  sheds, cancelled jobs, hangs, OOM retries; rejections memory / busy / shed; queue depth; thresholds) and
  `status()["gpu"]`.

## Persistent results tier (W30) 🟢

Owner requirement (2026-11-30): "keep it on SSD / even SATA and load it to RAM as needed, so that if I close the app
and open it again it is still there until we request to wipe it (from the resource monitor widget)".
Module: `backend/gtdebug_backend/resources/persist.py`; objects live in the L1 `derived` namespace.

**Read order of every producer: RAM LRU → disk (derived tier) → compute.** A computed result is handed to a bounded
background writer (write-behind) and the request returns at once; after a backend restart the first request is
served from disk.

| Producer | What | RAM cache (registry) | Format |
|---|---|---|---|
| `sensors.derived_columns` | derived point columns per frame / sensor / field group (geo, ground, box, doppler; + point → GT box owner) | `player.frame_contexts` | arrays |
| `sensors.box_members` | point indices per GT / detection box (CSR) | `player.frame_contexts` | arrays |
| `sensors.frame_scalars` | ground model, static boundary | `player.frame_contexts` | json |
| `player.stats` | box tables, histograms, scatter (frame or sequence scope) | `player.stats` (48 MB) | json |
| `studies.results` | one Insights study result per run (pair) + parameters (errors are not persisted) | `studies.results` | json |
| `explain.internals` / `explain.signatures` | Sparse Internals aggregates / FP signatures of a run | `explain.internals` / `explain.signatures` | json |
| `explain.clusters` | FP clusters of a signature population (≥ 50 signatures) | `explain.clusters` | json |
| `trainprobe.step_summary` | per-step summary of a probe bundle | `trainprobe.steps` | json |

- **Content key** = sha256 of {producer, version, code version, inputs, params}. Inputs are file identities (size +
  mtime_ns): for a frame the manifest, the frame JSON, its two neighbours (ego-pose difference) and the tensor blob
  + index; for run-level producers `studies.runner.run_signature` (manifest sha256 + frames / tensors tree
  signature); the explain knowledge files; the hints KB for box tables. Params: every query / analysis parameter and
  the numpy / stdlib path. Code version: sha256 of the producer's source modules (`gtdebug_backend.explain.*` = the
  whole package), so editing a producer never serves an old result. Changed input / param / code → new key →
  recompute; old keys age out by LRU within `disk.quota_gb.derived` or are wiped.
- **Formats.** arrays: `GTDA0001` + u64 header length + JSON header (`columns: [{name, dtype "<f4", shape, offset,
  nbytes}]`, `meta`) + 64-byte aligned raw little-endian columns; read with `numpy.frombuffer` over an `mmap`
  (`resources.io.prefer_mmap`, SSD / NVMe: zero copy, read-only) or one sequential buffered read with a read-ahead
  hint (HDD / unknown); without numpy as `array.array`. json: `GTDJ0001` + UTF-8 JSON with tuples / non-string dict
  keys / sets tagged so values round-trip exactly (NaN kept). Index row: `source = derived:<producer>`, refs
  `run:<id>` per input run.
- **Write-behind**: one daemon thread; queue ≤ 64 items / 512 MB; a full queue, disk pressure (free − object <
  `disk.min_free_gb` + 256 MB), the guard at `shed`, an unencodable value or `CacheFull` **skip** the write (counted
  per producer as `skipped.*`). The writer yields (≤ 0.5 s) while foreground player requests run. Never blocks a
  request.
- **Read mode**: `resources.io.prefer_mmap` (hardware layer: true on SSD / NVMe) → `mmap`; else `buffered`. Env
  `GTWB_IO_MODE=mmap|buffered` forces it. Windows (dev box) stays buffered unless forced (a mapped file cannot be
  deleted / replaced there). The same mode applies to **bundle blobs**: `Run.tensor_bytes` returns a read-only
  memoryview of a mapping (zero copy into numpy) in mmap mode.
- **Enablement**: on by default in the backend; `GTWB_DERIVED_PERSIST=0` turns it off; test processes (pytest,
  tests/*/run_tests.py) default to RAM only (hermetic suites; `tests/backend/test_persist.py` enables it on temp
  roots with `persist.configure`).
- **Sources** (`resources.sources.cache_local_sources`, hardware layer: false on SSD / NVMe): a plain `local`
  source is then read in place (no copy into `raw`); mounted / slow sources are always copied; a source's own
  `cache = true|false` in cache.toml wins.
- **Stage timing** (W31 `stages.py`): `ram_hit` on RAM hits, `nvme_read` / `ssd_read` / `hdd_read` / `net_read`
  for buffered disk-tier reads, `mmap` for mapped reads (derived objects and bundle blobs), `decode` for JSON,
  `derive` for computations.
- **Single flight**: `store.LRU.get`, `explain.internals.InternalsCache` and `explain.signature.ContentCache` use
  `guard.singleflight.SingleFlight` (waits bounded: `GTWB_SINGLEFLIGHT_TIMEOUT_S`, default 120 s, then 503 busy; the
  waiter's own deadline; a dead or failed owner lets the waiter compute). No unbounded 600 s waits are left.

### Wipe (Resources tab → "Persistent results (derived tier)")
`POST /api/x/resources/clear` scopes, dry run first with exact sizes from the index (`disk.selected.bytes`,
`by_producer`, `pending_writes`), then the real call (`disk.result.freed_bytes`, `pending_dropped`):

| Scope | Disk | RAM |
|---|---|---|
| `derived` | every persisted result | all producers' RAM caches |
| `derived:run:<id>` | results computed from run `<id>` (also pair results that read it) | that run's entries (frame contexts, player stats) |
| `derived:producer:<name>` | one producer | that producer's RAM caches |

Queued writes of the scope are dropped, so a wipe is not undone by the writer. Pinned groups (`run:<id>` pins) are
kept unless `include_pinned`. `namespace:derived` and `run:<id>` (bundle + RAM) keep working as before. Status:
`GET status` → `derived` (producers with disk bytes / items / hits / writes / queued / skips, per-run usage, queue,
io mode, disk class) and `io`; every registry row of a producer's RAM cache carries `disk` (both tiers in one row).
The tab shows a per-producer table and a per-run table with wipe buttons, and a "disk tier" column in the RAM cache
table.

### Measured (dev box: Intel N95, Windows 11, cache disk class "unknown" to the probe; 8 frames, lidar + radar, one frame switch = summary + lidar points + radar points (all derived columns) + GT box table + radar histogram)
| | real_dyo_gt_tiny_test (379k lidar + 30k radar) | synth_real (395k + 29k) |
|---|---|---|
| cold, no tier (before W30) p50 | 323-492 ms | 368-380 ms |
| cold with tier (compute + enqueue) p50 | 328-413 ms | 379-380 ms |
| RAM hit p50 | 33-46 ms | 35-37 ms |
| disk tier, same process right after the writes, p50 | 186 (mmap) / 447 (buffered) ms | 196 (mmap) / 226 (buffered) ms |
| **after a backend restart** (new tier / DiskCache / Store, empty RAM) p50 / mean | **59 / 131 ms (mmap), 123 / 186 ms (buffered)** | **68 / 150 ms (mmap), 78 / 165 ms (buffered)** |
| disk bytes per frame | 9.9-10.6 MB (derived columns 99.5 %) | 10.2-10.8 MB |
| writer drain for 8 frames | 0.7-0.8 s (background) | 0.7-0.8 s |

Run-level (real_dyo_gt_tiny_test): all studies cold 37.4 s → RAM 0.01 s → **after restart 3.5 s** (disk; most of it
the run-signature tree walk + 100+ small reads); explain internals / signatures 0.08 s cold → 0.015 s from disk.
Notes: the "same process right after the writes" row is inflated on Windows by the antivirus scanning freshly written
objects (profiled: ~10 ms per `open` of a new file); a restarted process reads already-scanned files. The remaining
per-switch cost after a restart is the raw point decode + JSON serialisation of ~10 MB of float32 columns, not the
derived computation. Linux target (NVMe, 128 GB) not measured here.

## Background jobs of sequence-wide results (W32 item 3) 🟢
Run summary, tracks, explain FP signatures / clusters and studies no longer run inside an HTTP request against its
deadline (the 504s of docs/research/scale_benchmark.md). `backend/gtdebug_backend/jobs/`:
- **Job** = (kind, run, params), content key = input hash + params + code version (`resources/persist.py`); same key =
  same job (a second request joins it). Runs in a daemon thread (`jobs.concurrent`, default 2), chunked per sequence
  (`jobs.chunk_frames`, default 120 frames; studies: one unit per study), batches on the process pool
  (`parallel.map_units`) when more than one worker is configured, each batch under a guard background-job token
  (`jobs.chunk_deadline_s`, `guard.pace` pauses it under memory pressure).
- **Resumable**: every finished chunk is written to the derived tier at once; a cancelled job or a restarted server
  continues from them (studies share the per-study `studies.results` objects with `run_studies`).
- **Result** persisted in the derived tier (signatures under the same `explain.signatures` key the explain cache reads)
  and kept in the registered RAM LRU `jobs.results`; after a restart the first request is a disk read.
- **HTTP**: a ready result answers 200 at once; else the request waits at most `wait` s (query `wait=` / body `"wait"`,
  default `jobs.wait_s` = 2 s, capped by `jobs.max_wait_s` and the guard deadline) and answers **202**
  `{status: "pending", job: {id, state, progress {done, total, sequences_done, sequences_total, resumed}, eta_s,
  status_url, cancel_url}}`. `GET /api/x/jobs[/{id}]`, `POST /api/x/jobs/{id}/cancel` (or `DELETE`). `force=1` reruns.
- **Frontend**: `js/api/jobs.js` (`withJobs` / `awaitJob`: poll 0.5 → 2 s, then repeat the request) used by the API
  client and the explain / insights clients; `components/JobsTray.js` shows a LongOp row (progress, Cancel) per job.

Measured (dev box, synth_real = 1 GT sequence of 60 frames, 1 worker, chunks of 20 frames): request answers in
< 0.1 s (202) instead of blocking; job wall time summary 1.2 s, FP signatures 18.8 s, all 670 studies 30-79 s (other
CPU load on the box); **after a restart** summary 0.04 s, signatures 0.05-0.09 s, studies 0.13-0.15 s (disk tier).

## Tests
`tests/backend/test_jobs.py` (W32 jobs: keys, resume after a simulated restart, cancel, failure, forced rerun, kinds
equal to the synchronous code, HTTP 202 → poll → 200, persisted result after restart), `tests/frontend/test_jobs.js`,
`tests/backend/test_resources.py` (config, DiskCache incl. interruption + resume in a killed subprocess, two-process
access, cross-process lock, LRU / quota / pin / gc / min_free with a fake disk probe, integrity, sources, prefetch),
`tests/backend/test_resources_api.py` (HTTP contract, refusal, clear scopes, runs listing),
the integration's cache test (read-through on fixtures; real-data integration, skipped when absent),
`tests/frontend/test_resources.js` (bars, rows, dry-run summary, limits, L3 report, API client),
`tests/backend/test_persist.py` (W30: formats, restart persistence with zero recompute, key invalidation, player /
studies / explain / trainprobe / clusters, write-behind bounds and slow disk, disk-pressure skip, quota LRU, wipe
scopes with dry run, mmap vs buffered equivalence incl. bundle blobs, bounded single flight, registry rows, local
sources read in place).

## Open
- Capture wiring (adapters/capture, owner: capture): default output → `capture_run_dir(run_id)`.
- Done 2026-12-04: every frame request (any tab, the Sensor Player included) moves the server read-ahead
  (`prefetch_focus`, only with the manager the server created at start-up); the browser frame buffer
  (`globalThis.gtwbFrameBuffer`) is reported as L3 and cleared with RAM; the cache runs are attached at start-up.
- A parsed-catalog cache (Delta/parquet rows in `derived`) would cut the CPU part of a second open.
- W30 persistent tier: numbers on the Linux target (NVMe, mmap) are still to be measured;
  `ext/explain.py` / `ext/trainprobe.py` keep their RAM caches in front of the disk tier (their route code is
  not owned by the tier); the frontend frame buffer is not persisted (L3).
