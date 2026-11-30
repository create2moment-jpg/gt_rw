# Data cache and resource management (W24)

**Owner requirement (2026-11-30):** in production the data comes from a *remote* Loomy base path, so loading through
Loomy on every view is too slow. The workbench needs one fixed local folder where everything fetched or derived is
kept, a buffer for visualisation, and full resource management: it must know what it uses (disk and RAM), stay
within limits on its own, and let the user inspect and clear it at any time.

## 1. Layers

| Layer | What | Where | Bounded by |
|---|---|---|---|
| L0 source | Loomy datasets: local path (test data), mounted share, or remote base path | outside the workspace | — |
| L1 disk cache | raw source files (content-addressed by Loomy datum digest) and exported bundles / derived artefacts | `cache_root` (one fixed folder, outside the git repo and the reference) | `disk.max_gb`, per-namespace quotas, LRU + pins |
| L2 RAM | backend in-memory caches (frames, tensors, point clouds, derived columns, player contexts, images) | backend process | one global `ram.max_mb` budget shared by all caches |
| L3 browser | HTTP caching of immutable resources, client frame buffer (± N frames) | browser | client budget (MB) |

Loomy `data_lake/<digest>.<ext>` files are content-addressed, so L1 keys are the digests: identical files are stored
once across datasets and splits, and a cached file never goes stale. Mutable things (Delta logs, indexes) are keyed
by (source URI, version) and revalidated.

## 2. Configuration (`config/cache.toml`, overridable by env `GTWB_CACHE_ROOT`)
```toml
[cache]
root = "D:/gt_workbench_cache"   # fixed folder; default %LOCALAPPDATA%/gt_workbench/cache
[disk]
max_gb = 200
min_free_gb = 20                 # never fill the drive below this
[ram]
max_mb = 4096                    # all backend caches together
[prefetch]
frames_ahead = 3
frames_behind = 1
workers = 4
[sources.default]
kind = "local"                   # local | mounted | loomy_runtime | (remote kinds as adapters)
base_path = "..."
```
The cache root must not be inside the reference project or the workspace git repo (refused at start-up).

## 3. Interfaces (backend package `gtdebug_backend/resources/`)
- `ResourceRegistry` (process-wide singleton): every RAM cache registers `name`, `cost_bytes()`, `max_bytes`,
  `evict(bytes) -> freed`, `clear()`, `stats()`. A global accountant enforces `ram.max_mb` by asking the least
  recently used caches to evict; it also watches system free memory (stdlib: `GlobalMemoryStatusEx` via ctypes on
  Windows, `/proc/meminfo` on Linux) and sheds load under pressure.
- `DiskCache`: content-addressed store (`objects/ab/cdef…`), atomic writes (temp + rename), size index (SQLite),
  LRU by last access, pins (per run / per dataset), quotas per namespace (`raw`, `bundles`, `derived`, `thumbs`),
  integrity check (digest verify on read when the key is a digest), cross-process lock, resumable downloads, `gc()`.
- `SourceAdapter`: `list(dataset)`, `open(uri) -> stream`, `stat(uri)`; implementations: local path, mounted path,
  and a stub for remote kinds (e.g. Azure ADLS / blob) that names what credentials/library it needs.
- `Prefetcher`: background read-ahead of frames ±N (L0→L1→L2), cancellable when the user jumps, priority to the
  frame on screen, never blocks a foreground request.

## 4. API and UI
- `/api/x/resources/`: `status` (per layer, per cache, per run/namespace: bytes, items, hit rate, evictions; system
  RAM/disk free), `limits` (GET/PUT), `clear` (POST: scope = ram | disk | run:<id> | namespace:<n> | all; dry-run
  first, shows what would be freed), `pin`/`unpin`, `gc`, `prefetch` status.
- **Resources tab**: usage bars per layer and run, hit rates, live prefetch queue, buttons to clear RAM, clear a
  run's disk cache, pin/unpin, change limits; warnings when near limits.

## 5. Rules
- Deleting cache content never touches source data, the reference project or anything outside `cache_root`.
- "Clear" asks for confirmation in the UI and reports exactly what was freed.
- Every cache is bounded; no unbounded dict anywhere in the backend (a test scans for registered caches).
