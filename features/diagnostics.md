# Diagnostics

## What it answers
Is the workbench healthy right now, and if not, what is wrong and how do I fix it? (W26) Checks are OK / WARN /
FAIL with a detail and a fix hint; the header dot (green / amber / red) links to the tab.

## How to use
- Header: the **dot** is the shallow diagnostics status (refreshed every minute); the **⚠ tray** lists advisories
  (backend guard + the browser's own predictors) and automatic adjustments with one-click actions (destructive ones
  ask "Confirm?" first); the **auto ×n** chip shows active automatic adjustments ("Lidar points drawn reduced
  400k → 160k — page janky; restores automatically") with Pin / Don't auto-adjust / Undo now. A critical advisory
  (e.g. *Backend not responding* after three failed health polls) shows a banner with Retry, Diagnostics and the
  restart command.
- **Diagnostics** tab: **Run checks** (all, including one sample frame per run), **Quick** (no sample frames),
  **Self-test** (per run: load frame, analysis, project one point, sensor points; evidence store query; settings
  resolve; in the browser: frame fetch and a WebGL render check; progress and Cancel), **Export JSON** (no data
  content: no points, images, boxes).
- The slim **loading bar** under the top bar shows bytes / total, MB/s, ETA and the source tier (RAM cache, NVMe /
  SSD / HDD, computed) for loads over ~150 ms (all requests of a frame switch aggregated).

## Checks
| Group | Checks |
|---|---|
| Backend | version, schema, uptime, port; Python; numpy; platform |
| Extensions | each extension loaded or its import error |
| Settings | declarations, user file valid, stored values valid, pending restart, hardware layer |
| Run store | runs found; per run: manifest valid, schema major, missing frame files (sampled), missing camera images, capabilities |
| Real data | per run, first frame: calibration (R orthonormal, det > 0, intrinsics), optical axis projects to (u0, v0), lidar lands in every camera, NaN / constant fields (F-58: all-NaN `delta_t`), ego motion (needed with radar), GT present; sensor health summary per run with point sensors (`real.<run>.health`, features/sensor_health.md) |
| Resources | cache root usable and writable, RAM budget headroom, system RAM, disk headroom vs min free, RAM evictions per minute |
| Performance | route latency p50 / p95 over the last N requests (ring buffer in server.py, `advanced.diagnostics_window`), slowest routes, 4xx / 5xx, browser frame-switch p50 / p95 |
| Integrations | local AI reachable, integrity guard (latest `integrity/reports/verify_*.json`), git state, running captures (progress.json, stale) |
| Guard | level ok / soft / high / shed, rejections / timeouts / OOM retries, hang reports with thread stacks |
| This browser | JS errors and unhandled rejections, failed requests, client timeouts, main-thread long tasks, WebGL2, automatic adjustments |

API: `GET /api/diagnostics[?deep=0]`, `GET /api/diagnostics/status`, `POST /api/diagnostics/client`,
`POST /api/diagnostics/selftest {runs?}`, `GET /api/diagnostics/export`. Responses carry `X-Source-Tier` and
`X-Disk-Class` (diagnostics/tier.py).

## Server guard (W26/W29)

Section "Server guard" under the browser block (backend only; hidden when `GET /api/guard/advisories` is not served).
It shows the guard level and mode, the open advisories with their actions, a table of the guard's knobs (value,
step, level from which it acts, Pin / Unpin), the recent backend adjustments (what, from, to, why, restore condition)
and, folded away, the guard events and resolved advisories.

Nothing fires on render or on a single click: every button (an advisory action, Pin / Unpin, changing the mode) first
asks the backend for a dry run and shows what would happen; only "Confirm" sends the real request, "Cancel" drops
it. Destructive actions (clear caches, cancel a job) get a red confirm button.

The advisory tray (bell) offers the same actions. It also lists the backend adjustments from the `adjustments` of the
same document, but only while their knob is still adjusted, and shows the knob's current step. Their "Pin" posts
`{knob, pinned: true}` to `POST /api/guard/pin` and also restores the knob to its configured value. Earlier the
browser posted `{key, keep}`, which was refused, and offered an "Undo now" action the server does not have; both are
gone. A knob is restored by the guard itself, by pinning it, or by switching the mode to `advise`.

Code: `frontend/js/tabs/diagnostics_guard.js` (pure: `guardView`, `pinRequest`, `modeRequest`, `actionRequest`,
`dryRunText`; DOM: `createGuardPanel`), `core/health.js` (`adjustmentActions`, `actionPath`, `backendTrayItems`).

## Stage timing (W31, `backend/gtdebug_backend/stages.py`)
Every backend and model-server response carries `Server-Timing` with the fixed vocabulary of
`frontend/js/core/stages.js` (ram_hit, nvme_read, ssd_read, hdd_read, net_read, mmap, decode, compute, derive,
db_query, queue_wait, gpu_h2d, gpu_compute, gpu_d2h, encode); it is listed in `Access-Control-Expose-Headers`.
Durations are **exclusive** (a nested stage is subtracted from its parent, whose desc carries `incl=<ms>`), so the
stages add up to the server time; the part no stage covered is sent as `compute` (desc "other"). API:
`with stage(name, desc) as st`, `add_stage(name, ms, desc)`, `storage_stage(path, desc)` (disk class of the path ->
nvme/ssd/hdd/net_read; unknown counts as ssd_read), `current_stages()`, `wrap` / `submit` (thread pools),
`capture` / `merge` (process-pool units; parallel units are scaled to the wall time of the parallel section).
Emitters: queue_wait (admission, worker pool), encode (JSON responses, PNG crops), derive (studies sensor tables,
FP signatures, evidence extraction, pool units), db_query (evidence store writes), decode (model-server JSON),
gpu_* (live replay, CUDA events), storage reads (store / resources / sensors, W30 builder). The diagnostics timing
ring buffer keeps the stages of every request: `slowest_routes[].stages_mean_ms`.

## Client robustness
Every request has a timeout by route class (light 1/4, data 1x, jobs 10x of `advanced.request_timeout_s`) and is
cancellable; a 503 (memory pressure) on a GET is retried after `Retry-After` at most twice with a page-wide retry
budget; 504 is reported as `deadline_exceeded`; a toast says why and the last good view stays on screen.

## Limits
- "ram" vs "compute" for JSON answers is a heuristic (answered in < 2 ms = from the in-memory caches).
- Long tasks are measured, not yet moved off the main thread (colour buffers and decimation run on the main thread;
  ~20 ms per 380k-point cloud when decimating).
- Progress + Cancel is wired for the self-test and the export; studies / materialise use their own buttons.

## Related
`features/settings.md`, `features/resource_management.md`, `features/remote_access.md`,
`backend/gtdebug_backend/diagnostics/`, `frontend/js/tabs/diagnostics.js`, `frontend/js/core/health.js`.
