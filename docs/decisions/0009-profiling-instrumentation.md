# 0009: Profiling instrumentation of the capture (`perf`)

- **Status:** Proposed (not approved). Nothing in this record is approved except what is stated as "inside the existing capture" below.
- **Scope:** the `--profile` mode switch, the L0 host-side report (built, P0 / P1a), and the deeper levels (P1b, P2+), which need approval.
- **Changes to the reference:** none on disk. The deeper levels would add hooks and process-wide torch state in the workspace process (mode 3).
- **Design:** `docs/architecture/PROFILING_DESIGN.md` (revision 2).

## Context
A capture takes about 11 s per frame on the A6000 while the model holds 1 GB of 48 GB (`roadmap/BACKLOG.md` W33). The existing `FrameTimer` forces
three GPU syncs per forward and lumps decode, reference metrics, cameras and writing into "capture", so it cannot say what to optimise. The owner asked for the few big
bottlenecks (80/20), not fine-tuning.

## What P0 / P1a does (built, stays inside the capture's own code)
- One mode switch `off | L0 | L1 | L2`, default **off**: `--profile` > `GTDEBUG_PROFILE` > the workbench setting `perf.mode` > off. L1 / L2 run as L0.
- L0 measures **wall-clock spans of our own capture code** only: setup phases, per-forward stages, phases inside the data generators, discard counters, and one bucket
  for the bundle writer's file writes (bytes, time, replace retries). A report (`report.md`, `report.html`, `summary.json`) and a console summary are written when the mode is not off.
- It adds **no** forward hooks on reference modules, no `torch.profiler` / CUPTI / NVTX / memory history, no CUDA events, no new `cuda.synchronize`, no NVML / nvidia-smi sampler, no py-spy / nsys.
  It reads no model internals. The reference is not touched.
- Isolation: the `gtdebug_capture.perf` package is imported only when the mode is not off; analysis is the stdlib leaf `perfkit`; AST tests keep both free of `xtorch*`, `xcontract*`
  and `gtdebug_backend`. Errors become notes and never fail a run.
- Rollback: set the mode to off (the default). Everything under `<bundle>/profile/` and `manifest.source.profile` is additive; delete `perf_gate.py`, `perf/`, `adapters/perfkit/` and the
  marked lines in `run_capture.py`, `bundle_writer.py`, `scene_source.py`, `run_parallel.py`, `parallel_plan.py` to remove the feature.

## What needs approval (P1b, P2+; not built, not approved)
1. **P1b:** lazy CUDA event pairs for GPU stage times (no extra syncs, one drain at the end); feeding `FrameTimer` from events behind `--profile-events`.
2. **P2 (L1):** forward hooks on **reference modules outside the sparse-detection head** (a module timer; compiled modules only at their outer boundary), brackets around every capture hook with an
   opt-in wait split (adds syncs), a resource sampler (`/proc`, NVML or one long-lived nvidia-smi), gpu and sync verdict classes, head-only replay reports.
3. **P3 (L2):** process-wide torch state: `torch.profiler` / CUPTI windows, `torch.cuda.memory._record_memory_history`, NVTX ranges, `torch.cuda.set_sync_debug_mode` in the GPU validator.
4. **External samplers** attached by pid: py-spy (needs ptrace permission), nsys.
5. Optional dependency `nvidia-ml-py`.
Each is a mode-3 instrumentation of the reference's execution and is requested separately, with the bit-identity control of the design (off vs off, off vs L1 / L2) as its acceptance test.

## Defaults and conflicts
- **Off by default.** Making L0 the default is a separate later decision, after P1b is validated on the A6000.
- **Mode conflict:** `config/reference_project.toml` `allowed_mode = 1` disagrees with the mode-3 captures that already run (decisions 0005, 0008). The owner should align the file with practice or the practice with the file; this record does not decide it.

## Alternatives considered
- Always-on L0: rejected for now (an unmeasured change of every run's output folder and, however small, its timing).
- Using the existing `FrameTimer`: its syncs and coarse stages are the problem.
- Analysis code inside the capture or loaded from the backend by path: rejected (duplication, or backend code in the model process); a shared stdlib leaf is the one-way dependency.

## Open points (A6000)
Closure on a real run; L0 overhead inside the off-vs-off noise band; off-mode byte identity on the real model (`roadmap/BACKLOG.md` W42).
