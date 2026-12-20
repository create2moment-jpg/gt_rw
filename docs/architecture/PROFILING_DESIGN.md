# Profiling design: the model recompute pipeline (`perf`)

Status: **proposal, revision 2** (2026-12-20). **P0 / P1a implemented** (2026-12-20, 80/20 scope: see below); P1b and later are not built and need decision 0009 (section 13, still a proposal).

**Implemented in P0 / P1a (owner: apply 80/20, find the few big bottlenecks):** `--profile` / `GTDEBUG_PROFILE` / `perf.mode`; L0 wall spans (setup phases, per-forward stages, generator phases), discard counters, one coarse
bundle-write bucket, the automatic report (`report.md`, `report.html`, `summary.json`, console lines), the parallel merge, the fault injector, error isolation. Code: `adapters/perfkit/`,
`adapters/capture/gtdebug_capture/perf_gate.py` and `perf/`, `backend/gtdebug_backend/perf/`. Docs: `features/profiling.md`, `schemas/profile.md`, `docs/decisions/0009-profiling-instrumentation.md`.
**Deviations:** (a) `resolve_mode` and `NullProfiler` live in `gtdebug_capture/perf_gate.py`, outside `perf/`, because the `perf` package must not be imported when the mode is off; (b) stage marks (`prof.mark`)
replace span context managers in the capture loop (no re-indentation); (c) the stage vocabulary is `data, transfer, forward, decode, extract, frame_record, explain, cameras, sink, manifest_flush, other`;
(d) `report.py` is added to perfkit (one call: summarise, classify, rank actions, write the files); (e) `compare` is deferred to P5.
**Deferred, only if measurements show a need:** per-stage `thread_time`, allocator / `memory_stats`, `gc_ms` and dynamo counters, the `ordering.py` `on_depth` callback, per-kind IO detail and path relativisation, `compare()`, the
`tracemalloc` no-allocation test.

**Naming.** The feature is called `perf`. The name `profile` is already taken: `backend/gtdebug_backend/profile.py` and `frontend/js/core/profile.js` both mean the model profile, and Python has a stdlib `profile` module.

**Abbreviations** (all under `adapters/capture/gtdebug_capture/`):
- `RC` = `run_capture.py`
- `HK` = `hooks.py`
- `BW` = `bundle_writer.py`
- `PP` = `parallel_plan.py`

## Revision 2 (review findings and owner clarification)

**Owner clarification.** One profiling mode switch, default `off`, that applies to every run type. When the mode is not `off`, each run writes a report automatically (§1, §3.1, §3.5). The mode switch and the L0 report are now part of P1a.

**Citations corrected:**
- live-mode writes are at `BW:431-438`;
- `VOCAB` is at `stages.py:54-55`;
- `allowed_mode` is at `reference_project.toml:46`;
- `EXTENSIONS` is at `ext/__init__.py:22-23`;
- the route-timing path is `backend/gtdebug_backend/diagnostics/timing.py`;
- a frame costs 3 atomic writes (each with an `mkdir`), plus 1 per camera image, plus 2 in live mode;
- `dm.setup` runs lazily inside the data generators.

**Review findings applied:**
- **B1.** `--profile off` stays the default and keeps `FrameTimer` byte-for-byte. A test checks that `perf` is never imported when the mode is off.
- **M1.** L1 brackets every capture hook. Modules report inclusive time and time excluding capture hooks. The forward is split into `forward.model` and `forward.capture_overhead`.
- **M2.**
  - At L0 the forward is labelled "undetermined".
  - At L1 hook time is split into wait and work.
  - High-confidence gpu/sync verdicts need L2 (CUPTI).
  - The classifier now picks the class with the largest share instead of the first rule that matches. Two test cases were added.
  - The gpu/sync classes moved to P2.
- **M3.** Compiled modules are hooked only at their outer boundary. Dynamo compile time and recompile counts are recorded.
- **M4.** An off-vs-off control is a precondition for every bit-identity check. In-process passes reuse one dynamo state.
- **M5.** Stages added for explain, patches, ego, progress, and `write.encode` vs `write.io`. Replays are tagged. A closure check (stages sum to wall time) is part of the acceptance criteria.
- **M6.** The IO observer is passed in through the constructor. It records absolute paths, retries, and more file kinds.
- **M7.** Phases and discarded-frame counters are recorded inside the generators.
- **M8.** A `none` baseline, judging against the off-vs-off noise band, fault injection, and a sync-debug check in gpuval.
- **Minor findings:**
  - Loomy worker, CPU, allocator, NVML and disk metrics;
  - merge semantics;
  - **raw records in the capture; analysis in a shared stdlib leaf `perfkit` (no backend code loaded into the capture);**
  - L2 limits;
  - sink locking;
  - a sync census;
  - path validation in `ext/perf`.
- **Phases.** P1 is split into P1a and P1b. P6 is blocked until the MF bridge exists.

## 0. What the code shows today

### Reusable pieces
- `FrameTimer`: `timing.py:22-48`, with hint texts at `:98-107`.
- CUDA-event `GpuTimer`: `adapters/live/gtdebug_live/timing.py:57-99`.
- Stage vocabulary: `backend/gtdebug_backend/stages.py:54-55`.
- Route timing ring: `backend/gtdebug_backend/diagnostics/timing.py:1-25`.
- `/proc` RSS sampler: `tools/bench/benchlib.py:92-126,196-235`.
- nvidia-smi probe: `PP:87-101`.
- Equivalence check V1: `equivalence.py:3-8`.
- Bundle comparison: `compare_bundles.py`.

### Problems in today's timer
- It forces 3 GPU syncs per forward (`timing.py:38-48`, called at `RC:1267,1286,1299,1416`).
- Decode (`RC:1310`) and reference metrics (`:1311-1313`) are counted as "capture".
- "data" also includes `on_before_batch_transfer` (`RC:912-919`), the ordering buffer (`ordering.py:28-30`) and the filtered-out frames (`RC:593-604`).
- `dm.setup` (`RC:549-555`) runs at the first `next()`, so it lands in the first frame.

### The forward is sync-bound by construction
- Every hook copies to the CPU synchronously (`HK:377-381`).
- Scalar reads force syncs:
  - `HK:398,538,542,701`;
  - about 16 `_first()` calls per camera (`HK:574-588`);
  - `.tolist()` at `HK:494-495,506-507`;
  - the GT `.cpu()` calls at `RC:947-953`.
- With `--batch` every hook runs once per slot (`HK:208-210`).

### Compiled reference modules
- `pypillars_voxelizer.py:415` (`@torch.compile(fullgraph=True)`).
- `deep_pointcloud_encoder.py:126-127` and `efficient_pillar_scatter.py:539-542` (`module.compile()` when `compile_backbone` is set).

### Loomy loader
- Worker threads plus an optional `_prefetch_stream` (xtorch_extensions `datasets/loomy/dataset.py:170-190,389-394`).
- The copy to the GPU can therefore happen inside the loader, on a side stream.

### Hotspot hypotheses (not measured)
- Python projection loops (`convert.py:146-172`) and the V3 check (`RC:987-994`).
- Per frame: `.bin` + `.idx.json` (`BW:216-251`) + frame `.json`, then images, then `frames.jsonl` + `progress.json` (`BW:431-438`).
- Encoding cost in `BW:212` and `BW:90-142`.
- Manifest flush every 10 frames, so bytes written grow as O(n²) (`RC:1411-1412`, `BW:485-487`).
- JPEG encoding (`cameras.py:461,572-600`).
- `torch.save` per frame (`head_inputs.py:128`).
- The checkpoint is read twice (`RC:474`, `RC:68-76,1072`).
- `merge_parts` rewrites the frame JSONs (`PP:117-129`).

### Known numbers
- The only measurement so far (`roadmap/BACKLOG.md:434-435`): 0.38 frames/s read, about 11 s per frame, about 1 GB of 48 GB VRAM used.
- Model Forensic (MF), read-only for us:
  - its download job reports bytes, throughput, cache hits and SHA-256 (`run_analysis.py:118-159`);
  - its Azure path reads the whole file into memory (`runhistory.py:251-252,272-273`);
  - its default port is 8765, the same as the workbench.

## 1. Goals, non-goals and scope

### Goals
- **One mode switch**, `off | L0 | L1 | L2`, default `off`.
- When the mode is not `off`, every run produces a **report** (`report.md` + an offline `report.html`) that says where to optimise.
- The report contains:
  - the wall-time attribution;
  - a bottleneck verdict with its confidence;
  - a compare view between two runs.
- A reproducible benchmark.
- An isolated Profile tab.

### Mode resolution
The first source that is set wins:
1. CLI `--profile`
2. env `GTDEBUG_PROFILE`
3. workbench setting `perf.mode`. Run Control and the commands launched from the workbench export it as `GTDEBUG_PROFILE`, so no command needs its own option.
4. `off`

The effective mode and its origin go into `manifest.source.profile = {mode, origin}`. The key is written only when the mode is not `off`, so "absent" means `off` and off-mode runs stay byte-for-byte unchanged.

### Run types and the phase that covers each

| Run type | Phase |
|---|---|
| capture, single and batched | P1a |
| parallel capture + merged report | P1a |
| bench | P4 |
| head-only replay (`gtdebug_live.head_replay`) | P2 |
| What-if server re-runs (per-session report built from its existing `GpuTimer` stages) | P5 |
| MF bridge acquisition | P6, blocked |

### Non-goals
- Doing the optimisations themselves.
- Editing reference or MF code.
- Continuous monitoring.
- Profiling training.
- The `--no-model` sensor export. Its `FrameTimer` (`sensor_export.py:305,364`) stays unchanged.

## 2. Architecture

```mermaid
flowchart LR
  MODE["mode: --profile > GTDEBUG_PROFILE > perf.mode > off"] --> RCAP
  subgraph GPU[Model machine]
    RCAP[run_capture.main] -->|one injected handle| P[Profiler / NullProfiler]
    GEN[iterate_* generators] --> P
    HK[CaptureHooks observer=] --> P
    BW[BundleWriter io_observer=] --> P
    MT[ModuleTimer L1] --> P
    SMP[ResourceSampler L1] --> P
    DP[DeepProfiler L2] --> TR[profile/trace/*]
    P --> SINK[ProfileSink] --> RAW[profile/records.jsonl + meta.json]
    RAW --> KIT1[perfkit: summarize, classify, render]
    KIT1 --> REP[profile/summary.json, report.md, report.html]
  end
  RP[run_parallel: GPU sampler, orchestrator.jsonl] -->|after merge_parts| KIT1
  subgraph WB[Workbench backend]
    EXT[ext/perf.py] --> KIT2[perfkit: compare, re-render, list]
    UI[tabs/ext/perf.js] --> EXT
  end
  REP --> EXT
```

**Where the analysis code lives: a shared stdlib leaf package `perfkit`** (`adapters/perfkit/perfkit/`).
- Both sides need the same summarize, classify and render code. The capture runs it at the end of a run; the backend runs it to compare and re-render.
- `perfkit` depends on nothing: it imports only the stdlib and none of `gtdebug_capture`, `gtdebug_backend`, torch or the reference. An AST test enforces this.
- The capture side (`PYTHONPATH`, through `commands/_common.sh`) and the backend (its search path) both import it.
- So both dependencies point one way, into a leaf. Compared with the alternatives:
  - the capture loading backend code by file path was rejected in review;
  - a capture-local copy would duplicate code and drift.
- The capture `perf` package does the measuring only. It imports `perfkit`, plus torch lazily.

## 3. Components and interfaces

### 3.1 Mode switch and capture side: `gtdebug_capture/perf/`

```python
def resolve_mode(cli: str | None, env: Mapping[str, str]) -> tuple[str, str]   # (mode, origin); "none" only for the bench

@dataclass(frozen=True)
class PerfConfig:
    mode: Literal["off", "L0", "L1", "L2"] = "off"
    warmup_forwards: int = 3
    sampler_period_ms: int = 500
    module_patterns: tuple[str, ...] = DEFAULT_MODULES
    l2_window: tuple[int, int, int] = (5, 2, 5)
    auto_l2_active: int = 0
    hook_wait_split: bool = False
    memory_history: bool = False
    nvtx: bool = False
    sync_census: bool = False
    event_pool: int = 4096
    trace_cap_mb: int = 512
    strict: bool = False
    inject: dict[str, float] = field(default_factory=dict)   # bench fault injector, e.g. {"write": 50}

class Profiler:                       # NullProfiler: a shared no-op; `perf` is not imported when off
    def phase(self, name: str, **tags) -> ContextManager[None]
    def begin_forward(self, idx: int, slots: int) -> None
    def span(self, stage: str) -> ContextManager[None]          # wall + thread_time
    def gpu_span(self, stage: str) -> ContextManager[None]      # + lazy CUDA events (P1b)
    def count(self, key: str, n: float = 1, **tags) -> None
    def end_forward(self) -> None
    def instrument_iter(self, it: Iterable[T], name: str) -> Iterator[T]
    def hook_observer(self) -> HookObserver | None              # enter(path) -> token; exit(token, d2h_bytes, syncs)
    def io_observer(self) -> IOObserver | None                  # (abs_path, nbytes, s, retries, sleep_s)
    def register_run_dir(self, run_dir: Path) -> None
    def finish(self, run_dirs: list[Path], notes: Callable[[str], None]) -> None   # drain, raw files, report

class LazyEventResolver   # bounded pool; poll never blocks; drain at finish; overflow -> events_dropped
class ModuleTimer         # register(model, hooks); post hooks prepend/always_call; compiled -> outer boundary only
class ResourceSampler     # /proc, NVML or one long-lived nvidia-smi; children skip if GTDEBUG_PERF_GPU_SAMPLER=parent
class DeepProfiler        # torch.profiler/CUPTI window, auto-shrink, memory history (max_entries)
class ProfileSink         # per-thread buffers, one lock on flush
```

### 3.2 Edits to existing files

Each edit is a few lines and does nothing under `NullProfiler`.

- **`HK`:** new `CaptureHooks(observer=None)` argument.
  - `_guard` (`HK:180-215`) brackets each hook: host time, plus an event pair at L1, plus an optional wait split.
  - `_cpu` (`HK:377-381`) reports the bytes and syncs it causes.
  - `ModuleTimer` reads `is_suspended` and tags explain replays as `replay`.
- **`BW`:** new `BundleWriter(io_observer=None)` argument.
  - `write.encode`: `_json_safe` + `dumps` (`BW:212`) and `encode_tensor`.
  - `write.io`: the write, `os.replace` retries and sleeps (`BW:201-208`), `append_jsonl`, and `copyfile` (`BW:369`).
  - Kinds: `frame_json`, `tensor_bin`, `idx_json`, `image`, `copy`, `manifest`, `progress`, `frames_jsonl`, `events_jsonl`, `head_inputs`.
  - Paths are relativised against every registered run dir.
- **`RC` generators** (`iterate_batches`, `iterate_slots`, `iterate_scene_batches`) take `prof`.
  - Phases: `data_module_create`, `dm_setup`, `first_batch`, and `scene_setup` per scene (tagged with the scene id).
  - Discarded frames are counted with the reason and the time they took (`RC:593-604`).
- **`RC.main` phases:** config `:1052`, model build `:1067`, checkpoint load `:1070`, hash `:1072`, to device `:1074`, hook registration `:1116-1199`, compile (dynamo `compile_times`), finalize `:1420-1471`.
- **`RC.main` stages per forward:**
  - `transfer` `:1285`, `forward` `:1298`, `decode` `:1310`, `refmetrics` `:1311`;
  - `extract_gt` `:1317`, `points` `:1327`, `ego` `:1343`, `frame_record` `:1361`;
  - `explain` `:1372-1375`, `patches` `:1376-1378`, `cameras` `:1379-1388`;
  - `head_inputs` `:1399`, `recorder` / `sink` `:1400-1410`, `manifest_flush` `:1411`, `progress_print` `:1417-1418`.
- **`ordering.py`:** new `on_depth(held, approx_bytes)` callback.
- **`run_parallel` / `merge_parts`:**
  - the parent owns the GPU sampler and writes `orchestrator.jsonl`;
  - `merge_parts` moves each part's `profile/` to `profile/parts/p{i}`, also when a part failed;
  - the parent then builds the merged report.
- **`timing.py`:** unchanged in P1a. From P1b it can be fed by events behind `--profile-events`.

### 3.3 `perfkit` (stdlib leaf)

```python
def load_raw(run_dir: Path) -> RawProfile            # single run or parts + orchestrator; acquire.json if present
def summarize(raw: RawProfile, warmup: int) -> dict
def classify(summary: dict, th: Mapping[str, float] = DEFAULTS) -> dict
def actions(summary: dict, verdict: dict) -> list[Action]   # stage -> file:function catalogue
def compare(a: dict, b: dict) -> dict
def merge(parts: list[dict], orchestrator: dict | None) -> dict
def render_md(summary: dict) -> str
def render_html(summary: dict) -> str                # self-contained: inline CSS/SVG, no scripts from outside, no CDN
def console_lines(summary: dict, n: int = 8) -> list[str]
```

### 3.4 `ext/perf.py`

Registered in `EXTENSIONS` (`ext/__init__.py:22-23`). Routes:
- `GET runs`: the runs that have a report;
- `GET runs/{run}/report.html|md|summary`;
- `GET runs/{run}/timeline?...`;
- `GET runs/{run}/traces/{name}`;
- `GET compare?a=&b=`;
- `GET bench`.

Validation: `run` is resolved through the run registry, `name` must be listed in `meta.json`, and the resolved path must stay inside `<run>/profile`. Results are cached, and the work is wrapped in `stages.stage("derive")`.

### 3.5 Automatic report

**When.** Whenever the mode is not `off`:
- at the end of a run, inside `Profiler.finish` (the `finally` path of `RC.main`);
- after a parallel merge, in the parent.

**Files written:** `profile/summary.json`, `profile/report.md` and `profile/report.html`.

**What the report contains:**
1. **Verdict** and its confidence.
2. **Wall-time breakdown:** setup phases plus per-frame stages, with the closure %.
3. **Top-N bottlenecks**, ranked by Amdahl headroom, each with a concrete **"where to optimise"** action at file:function. Examples:
   - `write.io` → `bundle_writer._atomic_write_bytes`;
   - `manifest_flush` → `BundleWriter.flush_manifest` / `RC.main` flush cadence;
   - `frame_record` → `convert.project_sample_points`;
   - capture overhead → `CaptureHooks._cpu` / the hooks with the most syncs;
   - `data` → `--num_workers`, mirror, `ordering.py`.
4. **Top modules, hooks and writers.**
5. **Resource peaks:** VRAM, RSS, CPU, disk, network.
6. **Environment:** batch, workers, level, data source, GPU, mode.
7. **The profiler's own overhead.**
8. **Trace links.**

**Console.** The run prints a 5-10 line summary and the report path.

**Errors** become a stderr line (and, for a merged parallel run, a `PERF` manifest note; the single-run report is built after `finalize`, so its notes cannot enter the bundle) and never fail the run. `strict` re-raises, for tests only.

## 4. Data schema (`schemas/profile.md`, raw v1.0.0)

### `meta.json`
- `schema`, `schema_version`, `run_id`, `part`, `mode`, `origin`.
- `t0_wall_ns` and `t0_mono_ns`: anchors for aligning processes.
- `env`:
  - GPU, driver, torch and CUDA versions;
  - `cudnn.benchmark`, deterministic, autocast;
  - batch, workers, capture level, parallel, data source;
  - torch / OMP / MKL threads, cores, allocator backend;
  - `compiled_modules`;
  - Loomy `transfer_to_gpu` and prefetch stream.
- `sources`: which measurement sources were available (proc, nvml, nvidia-smi, cupti), with the reason for each one that was missing.
- `traces`.

### `records.jsonl`
Each line carries `t` (record type) and `ts_ns`.
- **`f`, once per forward:**
  - `i`, `slots`, `seq`, `replay`;
  - `ms{stage}`, `cpu_ms{stage}`, `gpu_ms{...}`;
  - `hooks{path: [host, wait, gpu, d2h_bytes, syncs]}`;
  - `io{kind: [files, bytes, ms, retries, sleep_ms]}`;
  - `mem{alloc, reserved, num_alloc_retries, num_ooms, inactive_split}`;
  - `q{loader_wait, order_held, order_bytes}`;
  - `gc_ms`;
  - `dynamo{recompiles, graph_breaks}`.
- **`m`, per module, L1:** `[inclusive_ms, self_excl_capture_ms, compiled]`.
- **`s`, sampler:**
  - per-pid CPU (`utime`, `stime`, `delayacct_blkio_ticks`), `rchar` / `read_bytes`, `wchar` / `write_bytes`, RSS;
  - `/proc/stat`, loadavg;
  - `host_net`, from `/proc/net/dev` (labelled host-wide);
  - `Dirty` / `Writeback`, diskstats;
  - NVML: utilisation, memory, clocks, power, temperature, throttle reasons, PCIe, per-process utilisation.
- **`p`, phases.**
- **`c`, counters:** frames read / used / discarded with reason, and `events_dropped`.

### `summary.json` (written by perfkit)
- stages with p50 / p95 / share;
- `forward.model` and `forward.capture_overhead`;
- modules, hooks, writers, gpu, host;
- `closure`;
- `verdict`, `headroom`, `actions`, `overhead`, `parts`, `efficiency`.

### Merge semantics
- Per-part means are weighted by frame count, and parts are aligned on `t0`.
- `efficiency` = aggregate fps / (N × single-process fps). It is only reported when a bench reference exists.

## 5. Overhead budget

The baseline is `off` (today's `FrameTimer`). The bench also has `none`: no timer at all.

| Mode | Runs | Budget vs off | Extra syncs from perf |
|---|---|---|---|
| L0 | host spans + thread time, phases, counters, allocator stats; event pairs from P1b | inside the off-vs-off noise band, and ≤1 % | 0, plus 1 drain at the end |
| L1 | adds hook and module events, IO detail, sampler | ≤5 % | 0 (the opt-in wait split adds syncs) |
| L2 | adds a CUPTI window and memory history | not budgeted inside the window; ≤2 % outside it | profiler-internal |

- **"Outside the window"** means steady-state fps over the forwards that are neither in the L2 schedule nor among the 2 forwards after it.
- **Measurement:**
  - local or mirrored data only;
  - fixed frames;
  - at least 5 repeats;
  - median compared against the noise band;
  - the profiler's own time is reported in the summary.

## 6. Bottleneck classifier (perfkit)

### Inputs
Shares of steady-state wall time:
- D: data + transfer
- W: `write.*` + `manifest_flush`
- P: post-processing, cameras, explain, patches
- F: forward
- K: hook host time; Kw is the wait part of it
- G: GPU busy time. CUPTI at L2, NVML at L1, unknown at L0.

### Rule
- Every class whose share reaches its threshold is a candidate. Default thresholds, all settings: data 0.35, write 0.30, cpu_postproc 0.30, gpu 0.60, sync 0.30.
- The candidate with the **largest share** wins. Runners-up are listed.
- If there is no candidate, the verdict is `balanced`, with the top 3 shares.

### Classes
- **`data`.** Subcauses: remote source, `num_workers=0`, or I/O-blocked workers (`delayacct`, `rchar` ≫ `read_bytes`).
- **`write`.** Reports the top IO kind and the retry and sleep time, and flags O(n²) manifest growth.
- **`cpu_postproc`.**
- **`forward_undetermined`** (L0): the forward dominates but L0 cannot tell why. Suggests running L1.
- **`gpu`** (P2):
  - L1, *medium* confidence: NVML p50 ≥80 % and Kw/F < 0.3;
  - L2, *high* confidence: kernel time / wall ≥ 0.6.
- **`sync`** (P2): Kw/F ≥ 0.3 while GPU busy < 0.5.

### Extras in the verdict
- `headroom` = wall / (wall − stage), the Amdahl ceiling if that stage cost nothing.
- GPU-only fps bound = 1/G (L2 only).
- TFLOPS. A lower bound, because `with_flops` counts only some ops.

## 7. Benchmark harness

> **Status (2026-12-20):** the 80/20 subset is built (P4a, fake-tested): `tools/bench/capture_bench.py` (axes `--batch`, `--workers`, `--level`, `--profile off|L0`; `--repeats`, `--warmup`, per-cell timeout, `--matrix` TOML, batch-blocker skips, bundle cleanup), aggregation and reports in `perfkit/bench.py` + `bench_render.py`, `commands/28_capture_bench.sh`, `features/profiling.md` "Batch-size bench". Not built from the sketch below: `--parallel`, `--data`, `--profile none|L1`, `--inject` (the `GTDEBUG_PERF_INJECT` environment variable passes through), `--py-spy`, `--nsys`. The tool has no remote-vs-local verdict rule: it records the settings and the docs say remote results are informational.

```
python -B tools/bench/capture_bench.py --matrix tools/bench/capture_matrix.toml --config C --checkpoint X|--random_weights \
  --sequences A,B --max_frames 40 --warmup 3 --repeats 5 --profile none,off,L0,L1 --workers 0,6,12 --batch 1,8 \
  --level minimal,standard,detailed --parallel 1,4,auto --data local,mirror,remote [--inject write=50|data=200] [--py-spy] [--nsys]
```

- **Running a cell.** Each cell sets `GTDEBUG_PROFILE`, runs as a subprocess, and keeps its report.
- **Skipped cells.** Cells that `batch_blockers` refuses (`RC:223-245`) are not run.
- **What counts for verdicts.** Only local and mirrored data. Remote cells are informational.
- **Outputs:**
  - `results/capture_<tag>.json`;
  - a Markdown table;
  - links to the per-cell reports.
- **Laptop.** `--random_weights --device cpu`.
- **Fault injection.** `--inject` adds a sleep. The verdict must name the injected class.

## 8. UI: Profile tab (isolated extension)

`frontend/js/tabs/ext/perf.js`, in the `workbench` section. It is hidden unless `perf` loads and uses canvas only.

- **Run list.** Lists every run that has a report.
- **Report view.**
  - Shows `report.html` in a sandboxed iframe served by `ext/perf`.
  - Adds interactive panels: the waterfall, module and hook bars, sampler charts and parallel lanes.
- **Compare A/B.** Puts two reports side by side with a delta table and comparability warnings.
- **Traces.** Download only. Viewed offline; nothing is uploaded.
- **Settings and Run Control.** The `perf.mode` setting appears in Settings and as a toggle in Run Control.
- **Diagnostics link.** Links to Diagnostics > Performance for the workbench's own routes.

## 9. File placement

### New
- `adapters/perfkit/perfkit/{__init__,raw,summary,classify,actions,compare,merge,render}.py`
- `adapters/capture/gtdebug_capture/perf/{__init__,mode,config,profiler,events,modules,sampler,deep,sink,census}.py`
- `backend/gtdebug_backend/ext/perf.py`
- `frontend/js/tabs/ext/perf.js`
- `tools/bench/capture_bench.py` and `capture_matrix.toml`
- `schemas/profile.md`
- `features/profiling.md`
- decision 0009
- tests
- gpuval `S7 profile`

### Edited
A few lines each:
- `run_capture.py`
- `hooks.py`
- `bundle_writer.py`
- `ordering.py`
- `run_parallel.py`
- `parallel_plan.py`
- `commands/_common.sh` (`PYTHONPATH` + `GTDEBUG_PROFILE`)
- `25_eval_capture.sh`
- `ext/__init__.py`
- `tabs/registry.js`
- the settings catalog (`perf.mode`)
- the launcher (exports the mode)

### Unchanged
`timing.py` until P1b, and `sensor_export.py`.

## 10. Tests

**Pure tests (perfkit):**
- **summarize, merge, compare, render:**
  - merge weights per-part means by frame count and handles a failed part;
  - the HTML report is self-contained: it loads no external URL.
- **classify:**
  - every hook syncs and the GPU is 30 % busy → `sync`;
  - D = 0.40 and W = 0.45 → `write`;
  - L0 run dominated by the forward → `forward_undetermined`.
- **`ext/perf`** refuses unknown runs, traversal names, and paths outside the run's profile directory.

**Capture tests with fakes:**
- **Mode resolution:** the order of precedence holds. When the mode is off:
  - `perf` is not in `sys.modules`;
  - `timing.json` and `manifest.json` are byte-identical;
  - `NullProfiler` allocates nothing (`tracemalloc`).
- **Closure:** |Σ stages − wall| / wall ≤ 2 % per forward.
- **IO accounting:**
  - two writers in one process;
  - `PermissionError` retries are counted;
  - discard counters work;
  - phases recorded inside generators are attributed correctly.
- **Replay tagging and pools:**
  - replays are tagged;
  - the resolver never blocks;
  - a full event pool drops events and counts them.
- **Error handling:**
  - a failing component is turned off with a note;
  - a failing report builder becomes a note;
  - `strict` raises instead.
- **Isolation (AST):**
  - `perfkit` uses the stdlib only and imports neither side;
  - the capture `perf` package imports no `xtorch*`, `xcontract*` or `gtdebug_backend`, and imports torch only inside functions.

**A6000 tests (gpuval S7):**
- **Bit-identity, with a control:**
  1. Run off vs off as a control, both in one process (equivalence V1) and across processes (`compare_bundles`), with `--deterministic`. That flag uses `warn_only` (`RC:534`), so the control may not be bit-identical.
  2. Run off vs L1 and off vs L2. When the control is not bit-identical, they must stay within the control's spread.
  3. Reuse one warmed dynamo state; never reset it between passes.
- **Compiled modules:** L1 adds no recompiles and no graph breaks.
- **No hidden syncs:** wrap the perf calls in `torch.cuda.set_sync_debug_mode("error")` at L0 and L1.
- **Opt-in sync census:** one forward with mode `"warn"` plus stacks lists every sync site.
- **P1b:** L0 GPU forward time is within X % of `--profile-sync`.

## 11. Phases and acceptance criteria

| Phase | Content | Acceptance |
|---|---|---|
| P0 | Decision 0009, raw schema, perfkit summarize, classify (data / write / cpu_postproc / balanced / undetermined), render | Unit tests, including both classifier cases |
| **P1a** | **Mode switch** (CLI > env > setting, recorded in the manifest), L0 host-side measurement (phases inside generators, all stages, IO observer, counters), **automatic report.md / report.html + console summary** for single, batched and parallel (after merge) captures | Off mode: not imported, files byte-identical. Closure ≤2 %. L0 overhead within the noise band on local data. An injected write or data bottleneck is named and ranked first in the report, with a file:function action. Report errors never fail a run |
| P1b | Lazy CUDA events; `FrameTimer` fed from events behind `--profile-events` | Within X % of `--profile-sync`; zero added syncs |
| P2 | L1: hook brackets and wait split, ModuleTimer with the compiled-module rule, sampler, NVML; gpu and sync classes; head-only replay reports | Overhead ≤5 %; bit-identity with control; no recompiles; gpu and sync correct on injected cases |
| P3 | L2: CUPTI window, auto-shrink, memory history, NVTX | Trace opens offline; bit-identity holds; trace stays under its size cap |
| P4 | Bench matrix on local and mirrored data | At least 5 repeats; reproducible within the noise band. **Status: 🟡 P4a built (batch x workers x level x profile, fake-tested, 2026-12-20); the A6000 run is W42** |
| P5 | `ext/perf`, Profile tab (list, report, compare), What-if session reports | Frontend tests on a synthetic fixture; path validation |
| P6 | MF bridge acquisition timing (`acquire.json` in the report) | **Blocked until the bridge exists** |

## 12. Risks

- **CUDA events:**
  - Events time the current stream only. Loomy's `_prefetch_stream` copies run on another stream; the report notes this.
  - An event span includes GPU idle time.
  - The event pool is bounded.
- **Hooks:**
  - `prepend` and `always_call` need torch 2.0 / 2.1, so older versions need a fallback.
  - Compiled modules are hooked only at their boundary.
- **The L1 wait split** changes timing (not results). It is opt-in and labelled.
- **L2:**
  - memory history is incompatible with `cudaMallocAsync`, so it is skipped there;
  - without CUPTI, the verdict stays at L1 confidence;
  - when a trace would exceed its cap, the window shrinks instead of the trace being dropped.
- **Parallel runs on one GPU:** contention inflates times; such runs are labelled "contended".
- **Missing data sources** (for example no `/proc` on Windows) are listed in `meta.sources`, never reported as zeros.
- **No `fsync`:** disk figures reflect the page cache; `Dirty` / `Writeback` are shown alongside.
- **`run_capture.main` keeps growing:** limited by a fixed stage vocabulary and the null handle.

## 13. Decision record needed (0009)

Scope:
- hooks on reference modules outside the head;
- process-wide torch state: profiler / CUPTI, memory history, NVTX, sync-debug mode in gpuval;
- external samplers (py-spy, nsys) attached by pid.

The record should also state:
- **Defaults:** the mode is **off by default** and L0 is opt-in. Making L0 the default is a **separate later decision**, after P1b is validated on the A6000.
- **Mode conflict:** `allowed_mode = 1` (`config/reference_project.toml:46`) disagrees with the mode-3 captures that already run.
- **Rollback:** set the mode to off. Everything under `profile/` is additive.

## 14. Dependencies

None required. Optional, with owner approval:
- `nvidia-ml-py`, for the NVML details. Without it, a single long-running nvidia-smi process is used.
- `py-spy`, an external profiler that needs ptrace permission.

## 15. Proposals for Model Forensic's owner

1. Stream Azure downloads instead of reading them whole (`runhistory.py:251-252,272-277`, `connector.py:466-471`).
2. Hash while writing (`store.py:265-268`).
3. Expose the per-file `on_stage` timings (`store.py:168-174`).
4. Change the default port: 8765 collides with the workbench.

## 16. Open questions

1. Are pynvml and CUPTI available in the A6000 model environment, and which torch version is installed there?
2. What A6000 peak TFLOPS and bandwidth figures should the report use?
3. Approval of decision 0009, and what to do about `allowed_mode`.
4. When should L0 become the default (separate decision)?
5. May the capture trust MF's SHA-256 instead of hashing the checkpoint again?
6. Which offline trace viewer should the report link to?
7. Should `decode` and `refmetrics` count as model time? Proposed: keep them as separate stages.
8. What will the MF bridge interface be?
9. May the profiler read private DataLoader fields, or only measure the `next()` wait?
10. What tolerance X applies in P1b?
11. Should `perfkit` get its own `PYTHONPATH` entry (as proposed), or live under `adapters/capture`?
