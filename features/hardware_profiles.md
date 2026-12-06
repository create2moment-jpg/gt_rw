# Hardware profiles, CPU / GPU balancing and the memory + hang guard (W29) 🟢 backend + model server + Resources card · 🟢 Diagnostics "Server guard" section

## What it answers

- What hardware is this process on (GPUs from `nvidia-smi`, cores, cgroup limits, RAM, disk class of the cache)?
- Which budgets follow from it (RAM caches, read-ahead, worker threads, VRAM for cached head inputs, replay batch,
  precision), and why ("48 GB VRAM, 45 GB free -> budget 36 GB (80%)")?
- Is the server running out of memory or hanging, what did it adjust by itself, and what can I do about it?

## How to use

```bash
python -m gtdebug_backend.hardware            # profile, tier, recommendations with reasons, warnings
python -m gtdebug_backend.hardware --json     # the same as GET /api/hardware ... (see API)
python -m gtdebug_backend.hardware --tier light   # what another tier would get (also env GTWB_HARDWARE_TIER)
```

The policy lives in `config/hardware.toml` (commented). `[apply] enabled = false` or env `GTWB_HARDWARE=0` switches
the hardware layer off (the report still works).

## Detection (`backend/gtdebug_backend/hardware/detect.py`, stdlib only)

| Field | Source |
|---|---|
| `gpus[]` index, name, memory total / used / free (MiB), compute capability, utilisation, driver, PCIe gen / width | `nvidia-smi --query-gpu=... --format=csv,noheader,nounits` (5 s timeout). Absent binary / driver failure / timeout -> no GPU with `gpu_error`. Old drivers without `compute_cap` are retried with a short query; cc then inferred from the name (`compute_cap_source: "name"`). Garbled lines are skipped (`gpu_problems`). Filtered and ordered by `CUDA_VISIBLE_DEVICES` (`cuda_index`). WSL: `/usr/lib/wsl/lib/nvidia-smi`. |
| `cpu` logical, physical, model, affinity, cgroup quota, effective | `os.cpu_count`, `/proc/cpuinfo` (Windows: `GetLogicalProcessorInformationEx`, registry), `os.sched_getaffinity`, `/sys/fs/cgroup/cpu.max` (v1 cfs quota); effective = min of all |
| `ram` total, available, cgroup limit | `/proc/meminfo` tightened by `memory.max` / v1 `limit_in_bytes`; Windows `GlobalMemoryStatusEx` |
| `disk` free / total at the cache root, `speed_class` nvme / ssd / hdd / network / unknown, device, rotational, hw_sector_size; `paths` (runs dir) | `shutil.disk_usage`; `/proc/mounts` (nfs / cifs / 9p / drvfs -> network), `/sys/dev/block/<maj:min>` (NVMe by device name, `queue/rotational`, `queue/hw_sector_size`, partition -> parent); WSL `/mnt/<drive>` = network-like 9p; Windows: unknown |
| `os` name, release, WSL, container | `sys.platform`, `/proc/version`, `WSL_DISTRO_NAME`, `/.dockerenv` |

Cached for `detect.ttl_s` (10 s). One implementation for both processes: the model server (which runs with
`PYTHONPATH=adapters/capture:adapters/live` only) loads `backend/gtdebug_backend/hardware` **by file path** as
`gtwb_hardware` (`adapters/live/gtdebug_live/hwprofile.py`); the package imports only the stdlib and itself, and a
test asserts both import routes give byte-identical recommendations. (Chosen over a copy, which would drift, and
over a new `adapters/common` path entry, which would need PYTHONPATH / pyrefly search-path changes everywhere.)

## Tiers (first match of `tiers.order`)

| Tier | Match | RAM budget | Workers | Read-ahead (ahead/behind/threads) | Warm-up | VRAM budget | Max replay batch | Synth scale |
|---|---|---|---|---|---|---|---|---|
| `workstation_gpu` | >= 40 GB VRAM and >= 64 GB RAM | 50 % of total, <= available - 8 GB, cap 64 GB | cores - 4, cap 24 | 8 / 3 / 4 | +-2 | 80 % of free | 32 | real |
| `laptop_gpu` | >= 8 GB VRAM | 35 %, <= avail - 4 GB, cap 16 GB | cores - 2, cap 8 | 4 / 2 / 2 | +-2 | 70 % of free | 8 | dev |
| `light` | <= 16 GB RAM or <= 4 CPUs | 20 %, <= avail - 1 GB, cap 3 GB | cores - 1, cap 2 | 2 / 1 / 1 | +-1 | (50 %) | 2 | tiny |
| `cpu_only` | otherwise | 35 %, <= avail - 2 GB, cap 16 GB | cores - 2, cap 8 | 3 / 1 / 2 | +-1 | 0 | 1 | dev |

Rules on top of the tier (`policy.recommend`, every value with its reason):

- **Disk**: cache root on SSD / NVMe (the target machine: data on a local SSD, no remote streaming) -> shallow RAM
  read-ahead (ahead <= 2, behind <= 1), more parallel readers (SSD 4, NVMe 8, capped by cores),
  `resources.io.prefer_mmap = true`, `resources.sources.cache_local_sources = false`. HDD / network -> deep read-ahead
  stays, one reader. Not on an SSD (or unknown) -> a warning in the report.
- **RAM budget < 1 GB** -> read-ahead <= 2.
- **GPU** (best visible GPU by free memory, >= 4 GB): `gpu.vram_budget_mb` = free x fraction;
  `gpu.replay_batch` = budget / 768 MB per row (x2 in fp32), capped by the tier; `gpu.resident_frames` =
  (budget - batch x row) / 96 MB per cached frame (**placeholder until W28 measures bytes per frame**);
  `gpu.pinned_host_mb` = pinned host tier; `gpu.precision` bf16 if cc >= 8.0, fp16 if >= 7.0, else fp32;
  `gpu.torch_compile` if cc >= 7.0 and Linux; `gpu.streams` from the tier.

### This dev mini PC (Windows, Intel N95, 4 cores, 15.8 GB RAM, no NVIDIA GPU) -> `light`

RAM budget ~1.8-2.8 GB (available - 1 GB headroom; it moves with what else runs), 2 worker threads, 1 process, prefetch
2 / 1 / 1 thread, warm-up +-1, synth `tiny`, GPU keys 0 / fp32 / batch 1, warning "cache root could not be
confirmed to be on an SSD". Nothing is sized for this box; it only scales down.

### The A6000 48 GB + 128 GB host (fixture in tests/backend/test_hardware.py) -> `workstation_gpu`

VRAM budget 36 GB (80 % of 45 GB free), replay batch 32, resident frames 128 (placeholder estimate), pinned host
19 GB, bf16, torch.compile allowed, 2 streams, RAM budget 64 GB (cap), 24 worker threads, 8 studies workers, NVMe:
prefetch 2 / 1 with 8 parallel readers, mmap preferred, local sources not copied, warm-up +-2, synth `real`.

## Application: `auto` values

`gtdebug_backend.hardware.recommendations()` -> `{key: {value, reason, unit}}` is the **"hardware" layer of the
Settings registry** (W25, `settings/registry.py`, already wired by the Settings builder): default < hardware <
config/*.toml < user < env < run. Keys: `resources.ram.max_mb`, `resources.ram.min_free_mb`,
`resources.prefetch.frames_ahead` / `frames_behind` / `workers`, `gpu.vram_budget_mb`, `gpu.replay_batch`,
`gpu.precision`, `gpu.torch_compile` (declared there), plus `server.workers`, `server.process_workers`,
`studies.workers`, `evidence.workers`, `player.warm.depth`, `resources.io.prefer_mmap`,
`resources.sources.cache_local_sources`, `synth.default_scale`, `synth.workers`, `gpu.device`,
`gpu.resident_frames`, `gpu.pinned_host_mb`, `gpu.streams`, `live.*` (read through `hardware.effective(key)`).

Note: `config/cache.toml` no longer pins `ram.max_mb` or the prefetch values (W32): the hardware layer decides them
(A6000 host 128 GB: 64 GB RAM budget; 16 GB dev box: <= 3 GB). A value pinned in `config/*.toml` or saved in the
Settings tab would win again; "use auto" (POST /api/settings/auto) removes a per-user pin.
`tests/backend/test_w32_server.py` fails when a `config/*.toml` pins a key the hardware layer recommends.

Consumers wired: `ResourceRegistry.configure` (RAM budget when neither cache.toml nor env sets one, only in a
workspace with config/hardware.toml), `prefetch.hardware_defaults()`, sensor-player warm-up depth
(`sensors/warm.py`, env `GTWB_PLAYER_WARM_DEPTH` overrides), the model server (VRAM tier, batch, precision,
timeouts), `hardware.synth_defaults()` for tools/synth (read-only, not wired there).

## Model server (`adapters/live`)

- `--cache-device auto` (new default): cached head inputs in a **tiered cache** `GPU -> pinned host RAM -> disk`
  (`vram_tier.TieredHeadCache`). The VRAM budget is enforced *before* every promotion against the budget and against
  `torch.cuda.mem_get_info()` minus `min_free_vram_mb` (1.5 GB for activations); LRU entries are demoted to pinned
  memory, whose copies back are asynchronous (`non_blocking`) and overlap with the replay (the next frame of a range
  replay is prefetched); pinned host overflow goes to `<output root>/head_cache` files. `cpu` / `cuda` keep the old
  behaviour.
- `--live-precision auto` (default): the config's autocast precision lowered to what the GPU supports (bf16 -> fp16
  -> fp32 on old GPUs).
- **CUDA OOM**: release cached VRAM, empty the CUDA cache, halve the batch and retry down to 1 (one retry at 1), then
  a clean 503 `gpu_out_of_memory`; the server never crashes.
- **Stuck GPU**: after each replay `torch.cuda.synchronize()` runs with a wall-clock limit (`cuda_sync_timeout_s`); a
  stuck replay marks the engine unhealthy (503 `engine_unhealthy` until restart).
- **Per-request timeout** (`request_timeout_s`, 120 s): requests run on a bounded pool; a timeout returns 504
  `deadline_exceeded` and marks that session unhealthy; session locks are acquired with a timeout (503
  `session_busy`); `/v1/health` never waits.
- `GET /v1/guard` (status: plan, reasons, cache tiers, OOM retries), `POST /v1/guard {replay_batch_cap, release_vram}`
  (used by the workbench guard).

## Memory + hang guard (`backend/gtdebug_backend/guard`)

See features/resource_management.md "Memory guard" for the levels and the controller. In short: a watchdog thread
(every 1.5 s, started by the server main) samples RSS / available RAM / VRAM / disk, sets the level
ok / soft / high / shed, steps non-destructive knobs down under pressure and restores them exactly, predicts trends
(advisories with actions), detects hangs (stack dump to `logs/guard_hangs.log`, cancel, stop a repeatedly hanging
background feature), and gates heavy requests (admission control, 503 `memory_pressure` / `busy` + Retry-After,
504 `deadline_exceeded`).

## API

| Route | |
|---|---|
| `GET /api/hardware[?refresh=1]` | profile + tier + recommendations + warnings |
| `GET /api/health` | liveness, answered before any heavy lock; `guard: {level, mode, top_advisory, busy_workers, queued, active_jobs}` |
| `GET /api/guard` | full guard status (thresholds, admission, pool, caps, knobs, active jobs, hangs) |
| `GET /api/guard/advisories` | advisories (with action effect estimates), adjustments (kind=adjustment), events, resolved |
| `POST /api/guard/actions/{id}` | clear_caches, pause, resume, cancel_job, set_points_cap, reduce_prefetch_depth, reduce_replay_batch, release_live_vram, disk_gc, pin, set_mode, reset (`dry_run` everywhere) |
| `POST /api/guard/pin` | `{knob, pinned}`: do not auto-adjust a knob |
| registry status `gpu`, `guard` | Resources tab: GPU memory per device, guard level / counts / rejections |

## Tests

`tests/backend/test_hardware.py` (captured nvidia-smi outputs: A6000, A3000 laptop, Maxwell M40 / GTX 980 old driver,
multi-GPU, no GPU, timeout, garbled; cgroup v1 / v2; disk classes; tiers; A6000 and mini-PC math; precision; CLI;
settings layer), `tests/backend/test_hardware_guard.py` (levels, controller escalation / restore / no oscillation /
pinning / shed, admission 503, deadlines 504, single-flight, pool, hang watchdog, advisors, actions, HTTP health
under saturation, 450-frame streaming bound), `tests/live/test_hardware_live.py` (shared loader identity, VRAM tier,
OOM retry, stuck sync, request timeout, session lock timeout).

## Open

- UI: done 2026-12-04: Resources tab card "GPU memory and memory guard" (GPU bars from nvidia-smi, guard level in
  plain words, evictions / sheds / refusals, thresholds). Done: the Diagnostics "Server guard" section (level, mode,
  advisories with two-step actions, knobs with Pin, recent adjustments; see diagnostics.md).
- `config/cache.toml` pins (see above); `player.lidar.max_points` / points cap header handled by the guard hook only
  for `?max=` on the points route.
- W28 must measure bytes per cached frame and replay row (placeholders in `[estimates]`). Batched ablation replay in
  the live sweep is done (W31, features/what_if_replay.md "Batched sweep"); `server.process_workers` /
  `studies.workers` / `evidence.workers` size the W31 process pool (`backend/gtdebug_backend/parallel.py`:
  min(process workers, feature key), spawn / forkserver, serial on the light tier); `guard.pace()` (checkpoint +
  wait while a background job is paused) runs in the studies / evidence / summary / explain / trainprobe loops;
  `run_capture --max-wall-s` and the probe's `max_wall_s` cap capture wall time.
- Not owned here: mmap reads / no copy of local sources (`resources/sources.py`, `api.py` should read
  `resources.io.prefer_mmap` / `resources.sources.cache_local_sources`); tools/synth reading
  `hardware.synth_defaults()`.

## Note: WSL reports its virtual disk as rotational
Under WSL 2 the Linux filesystem lives on a Hyper-V virtual disk whose block device reports `rotational = 1`, so the
profiler classifies `/home` as `hdd` even when the host has an SSD (seen on the dev box, 2026-11-30). On real Ubuntu
the NVMe/SSD detection reads the physical device. Override with `resources.io.prefer_mmap = true` in the user
settings if needed under WSL.
