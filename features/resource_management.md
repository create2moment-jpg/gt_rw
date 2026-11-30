# Data cache and resource management (W24) 🟢 backend + tab · 🟡 wiring of player / capture / frame buffer pending

Contract: `docs/architecture/DATA_CACHE_RESOURCES_DESIGN.md`. Config: `config/cache.toml`.

## What it answers
- Where does everything the workbench fetched or derived live? **One fixed folder** (the cache root), never inside
  the repository or the read-only reference.
- How much disk (L1), backend RAM (L2) and browser memory (L3) does it use, per namespace and per run, and how close
  is it to the limits? What is the machine's free RAM / disk?
- Can I clear memory at any time, and see exactly what will be freed before it is? (Yes: every clear is a dry run first.)
- Does a second open of a dataset touch the (slow, remote) source again? (No.)

## Eval-time flow (production, owner decision 2026-11-30)
The remote Loomy base path is Azure Blob over HTTPS. **Loomy loads it (auth included) during eval**; this tool does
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

Local / mounted data (the Loomy test data, a mounted share) uses the L0 read-through instead:
`run_export.py --cache --to-cache`.

## How to use
```bash
# Linux (target)
.venv/bin/python -I -B backend/run_backend.py --port 8765            # cache root from config/cache.toml or default
GTWB_CACHE_ROOT=/data/gtwb_cache .venv/bin/python -I -B backend/run_backend.py --port 8765
# export the local Loomy test data through the cache into the cache's bundles namespace
.venv/bin/python -I -B adapters/loomy_direct/run_export.py --split tiny_test --cache --to-cache
#   --offline: never touch the source (cache only) · --cache-root <dir>: override the root
```
```powershell
# Windows (dev box)
.venv\Scripts\python.exe -I -B backend\run_backend.py --port 8765
.venv\Scripts\python.exe -I -B adapters\loomy_direct\run_export.py --split tiny_test --cache --to-cache
```
Default cache root: Linux `$XDG_CACHE_HOME/gt_workbench` (else `~/.cache/gt_workbench`), macOS
`~/Library/Caches/gt_workbench`, Windows `%LOCALAPPDATA%\gt_workbench\cache`. Refused (status `refused`, every disk
operation answers 403): inside or containing the reference project or the workspace git repo, a filesystem root,
the home directory itself.

## Layers
| Layer | What | Bounded by | Module |
|---|---|---|---|
| L0 | local folder / mounted share (implemented); azure_blob / adls / https / s3 / loomy_runtime (documented stubs) | — | `resources/sources.py` |
| L1 | `<cache_root>`: `objects/ab/<sha256>` (namespaces raw / derived / thumbs) + `bundles/<run>` | `disk.max_gb`, `disk.min_free_gb`, `disk.quota_gb.*`, LRU, pins | `resources/disk.py` |
| L2 | backend RAM caches | `ram.max_mb` (ResourceRegistry) | `resources/registry.py` (RAM-cache owner) |
| L3 | browser frame buffer | `browser.max_mb` (reported by the browser) | frontend frame buffer (pending) |

### L1 rules
- Content-addressed: Loomy `data_lake/<digest>.<ext>` files are keyed by the digest. **Verified: the digest is the
  sha256 of the file content** for all 358 files of the test data (260 jpeg, 60 pcd, 20 json, 18 png;
  `tests/loomy_direct/test_cache.py::test_01_digest_is_sha256`); every copy is re-hashed before it enters the cache.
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
`loomy.datums` (written by `run_export.py`) they fetch the datums L0 → L1.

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
| `sources._long`, `loomy_direct.paths.long_path` | identity | `\\?\` long-path prefix |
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

## Tests
`tests/backend/test_resources.py` (config, DiskCache incl. interruption + resume in a killed subprocess, two-process
access, cross-process lock, LRU / quota / pin / gc / min_free with a fake disk probe, integrity, sources, prefetch),
`tests/backend/test_resources_api.py` (HTTP contract, refusal, clear scopes, runs listing),
`tests/loomy_direct/test_cache.py` (read-through on fixtures; real-data integration, skipped when absent),
`tests/frontend/test_resources.js` (bars, rows, dry-run summary, limits, L3 report, API client).

## Open
- Capture wiring (adapters/capture, owner: capture): default output → `capture_run_dir(run_id)`.
- Sensor Player / frame routes: call `resources.api.prefetch_focus(app, run, seq, frame)` per viewed frame.
- Frontend frame buffer: expose `stats()` / `clear()` as `ctx.frameBuffer` (or `globalThis.gtwbFrameBuffer`) so the
  tab reports L3 and clears it with RAM.
- server.py: attach the cache runs at start-up (today on the first `/api/x/resources` call).
- A parsed-catalog cache (Delta/parquet rows in `derived`) would cut the CPU part of a second open.
