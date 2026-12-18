# Runbook: GPU validation (one command, one report)

Everything in the workspace that needs the real model, a GPU or Linux is checked by one command on the model
machine (Ubuntu, RTX A6000 48 GB, 128 GB RAM, NVMe). It writes one report folder; you send back one zip.
This is the main blocker before the tool is shown to the team.

The command collects the checklists that were spread over the repository:
- `adapters/capture/EXPLAIN_VALIDATION.md`: E0-E7, R0-R6, P0-P5 and the ego checks;
- `adapters/live/VALIDATION.md`: L0-L6;
- `features/training_timeline.md`: T0-T3;
- `adapters/capture/README.md`: V1-V3 and F-58;
- the runtime checks in `roadmap/README.md`: frame spacing, F-58, F-94, the 250-box cap and 1v5r at 15 Hz;
- `roadmap/BACKLOG.md` W28/W29: bytes per frame and replay throughput.

Code: `tools/validate/` (`validate_gpu.py`, wrapper `run_validation.sh`, package `gpuval/`). Tests:
`tests/validate/` (run anywhere, no torch).

## 1. Prerequisites (once per machine)

1. **Workspace checkout and tools.** From the workspace root, run `uv sync`. This creates `.venv`, the workbench's
   own Python with numpy. The backend smoke stage (S8) uses it when it is present.
2. **Model environment.** Use a virtualenv with torch and the reference's requirements, as in
   `adapters/capture/README.md` "Setup on the GPU machine" step 2. Activate it before running, or point
   `GTVAL_PYTHON` at its interpreter. Do **not** `pip install -e` the reference.
3. **Reference checkout (read-only).** Copy `config/reference_project.local.toml.example` to
   `config/reference_project.local.toml` and set `path` to the local checkout. You can instead export
   `GTDEBUG_REFERENCE_PATH`. The validator puts the reference's `*/src` dirs and `adapters/{capture,live}` on the
   children's `PYTHONPATH`. Extra entries you export yourself (for example `xhelpers`) are kept.
4. **Machine baseline (recommended).** Run `python -I -B tools/integrity/integrity.py manifest` once. The committed
   baseline comes from another checkout, so on a new machine S0 reports it as WARN. The run itself is always guarded
   by its own snapshot (see section 5).
5. **Checkpoint.** The default setup is the **1v5r trifocal config** (`sparse_detection_temporal_1v5r_loomy_trifocal`):
   pass its `.ckpt` with `--checkpoint`; E4, R3, the 1v5r rate in S1 and the 1v5r numbers in S6 then run on the main
   config. The lidar GT config is an explicit extra (`--config-gt`, `--checkpoint-gt`: F-58, GT explain, and the
   largest config for the S6 hardware estimates); `--config-name <GT config> --checkpoint <GT ckpt>` still makes GT the
   main config. `--config-1v5r` / `--checkpoint-1v5r` name another 1v5r config next to a GT main config.
6. **Data.** For 1v5r use remote Loomy data (`--overrides loomy_data_config.use_local_dataset=False`), a mirrored
   split (`commands/16_mirror_split.sh`) or a raw recording (scene source). The reference's local GT test data is the
   **offline lidar smoke test**: copy it into the workspace, for example
   `cp -r $REF/xtorch_usecases/tests/xtorch_usecases_tests/test_data/multimodal/dyo_ground_truth_loomy artifacts/data/`,
   and pass that folder with `--data-root` together with `--config-name <GT config>`
   (`VAL_PRESET=gt_local_testdata`). Reading in place needs `--allow-data-read-from-reference`.
7. **Free disk space.** Expect about 5-15 GB below `artifacts/runs/gpuval_<id>/`, which holds the captures, and a few
   MB for the report.

Check the setup without the GPU work: `tools/validate/run_validation.sh --dry-run`. It takes about 2 minutes, runs
S0, S8 and S9, and prints what every other stage would run.

## 2. The command

**Defaults file (recommended).** Put your machine's values once into `config/validation.local.toml` (git-ignored;
copy `config/validation.local.toml.example`): checkpoint, split, `overrides` (e.g.
`loomy_data_config.use_local_dataset=False` for the remote Azure data), model-environment `python`. Then the whole
validation is `tools/validate/run_validation.sh --bundle-report`. Precedence: built-in < `config/validation.toml` <
`config/validation.local.toml` < command line; `overrides` lists are concatenated. `--no-defaults-file` ignores both
files. Note: `--frames` is frames *per capture* (default 20); S1 reads its >= 200 frames independently, so don't raise
`--frames` to get more data checks.


```bash
cd ~/GT_Research_Workspace
source ~/venvs/model/bin/activate            # the model environment (torch)
# default: the 1v5r trifocal config on remote data
tools/validate/run_validation.sh \
    --checkpoint /ckpts/trifocal.ckpt \
    --overrides loomy_data_config.use_local_dataset=False --split TEST \
    --bundle-report
# plus the lidar parts (F-58, GT explain) on the GT config and its checkpoint
tools/validate/run_validation.sh --checkpoint /ckpts/trifocal.ckpt --config-gt sparse_detection_temporal_ground_truth_loomy \
    --checkpoint-gt /ckpts/gt.ckpt --overrides loomy_data_config.use_local_dataset=False --bundle-report
# the offline lidar smoke test on the reference's local test data (GT config)
tools/validate/run_validation.sh --config-name sparse_detection_temporal_ground_truth_loomy --checkpoint /ckpts/gt.ckpt \
    --data-root ~/GT_Research_Workspace/artifacts/data/dyo_ground_truth_loomy --bundle-report
```

Useful options:

| Option | Effect |
|---|---|
| `--quick` | Fewer frames and variants. About 1 h instead of 2 h. Skips E5 boost, R4, the R5 Ctrl-C test and S5 per-precision restarts |
| `--stages S2,S5` / `--skip S7` | Run part of it (S0 and S9 are always added) |
| `--frames N` | Frames per capture (default 20; S1 always reads at least 200, or 30 with `--quick`) |
| `--split-sha SHA[,SHA]` | Only recordings of these Loomy split SHAs (`split_hash`; full or a unique prefix of >= 7 characters), passed to every capture and data probe; the config's own recording filters still apply |
| `--sequences S` | Sequences per data capture (S2 standard/detailed, S3 explain, S5 r0/r1): a number (the first N) or comma-separated names; default 1. Fixed-size checks (recorder, Ctrl-C, patches) keep 1. Each capture prints `plan:` and `frame k/N` lines, which also appear in the main log |
| `--budget-minutes M` | Overall budget: stages that would start after it are SKIP |
| `--config-name`, `--split`, `--dataset-name`, `--overrides k=v ...` | As for `run_capture` |
| `--config-gt C --checkpoint-gt K` | The lidar GT parts next to a 1v5r main config (F-58, GT explain, S6 largest config) |
| `--config-1v5r C --checkpoint-1v5r K` | The 1v5r parts when the main config is not 1v5r (default: the main config) |
| `--with-train --train-args '<train.py args>'` | T3: 300-step smoke training on 2 GPUs through the change set's launcher |
| `--t2-metrics A B --t2-ckpt A B` | T2: compare two deterministic training runs you made with the probe off and on |
| `--out DIR` | Report folder (default `<cache_root>/bundles/_gpu_validation/gpuval_<id>`, the W24 resolver) |
| `--work-dir DIR` | Captures and live-server output (default `artifacts/runs/gpuval_<id>`; must be inside the workspace) |
| `--no-write-measured` | Keep the S6 numbers in the report only |
| `--bundle-report` / `--bundle-report-from DIR` / `--no-images` | Zip the report folder (now / an existing one / without the contact sheet) |
| `--list` | The stage table with estimates |

Ctrl-C stops the running stage's processes. The final integrity check still runs, and you get a partial report.
Exit codes: `0` ready, `1` failures, `130` interrupted.

## 3. Stages, checks and expected duration on the A6000

Estimates are for `--frames 20`, the tiny_test split and a warm page cache. The time box of each stage is about
2.5x the estimate: when a stage runs past it, its processes are killed and the run goes on.

| Stage | What it checks | Pass criteria (summary) | Full / quick |
|---|---|---|---|
| S0 environment | Hardware report and tier; torch, CUDA and cuDNN versions; GPUs and free VRAM; lightning, scipy, `hungarian_cuda`; reference path and packages; integrity snapshot and verify (before); disk class of the output roots; git commit; checkpoint sha256 | GPU visible, torch + CUDA, reference present, integrity UNCHANGED | 2 / 2 min |
| S1 data | Config builds; N frames iterate; frame-spacing histogram (dt); EgoMotionData; F-58 (`check_lidar_nan`); frames at the 250-box cap; F-94 (`AZUREML_DATAREFERENCE_ingest_init`, weight-init defaults); 1v5r data rate | Frames > 0. Findings (F-58 CONFIRMED, legacy 0.25 Hz, frames at the cap) are WARN, not failures | 6 / 3 min |
| S2 capture equivalence | V1 (hooks on/off bit-identical incl. memory state), V2 shapes, V3 projection at standard and detailed; standard and detailed captures open through the backend store API; `explain.report` | All ok | 12 / 8 min |
| S3 explain | E0 imports + `tests/capture` suite; E1 explain equivalence + matching == loss assignment; E2 fp32 capture (top-k ≤ 1e-6, contributions ≤ 1e-4, DN ≤ 1e-3, attribution base ≤ 1e-5, guards); E3 bf16 (autocast tolerances); E4 1v5r; E5 rollout and boosted score; E6 capabilities / batched fallback; E7 manual | All ok | 25 / 15 min |
| S4 recorder / patches / ego | R0 off by default; R1 ego sources, consistency (1 mm / 0.01° / 1 ms), yaw rate, `--no-model` poses; R2 triggers and counts; R5 live following + Ctrl-C; R4 memory cap; R6 speed; R3 1v5r; P0 image type / YUV conversion; P1/P2 **contact sheet (MANUAL)**; P3 Spearman > 0.9; P4 manual; P5 size | R0, R2, P0 must pass; the rest WARN | 30 / 10 min |
| S5 live server | L0 bind / Host / output-root refusals, loopback only; L1 baseline == capture (slots, Δscore ≤ 1e-3 or 5e-3 bf16, centres ≤ 1 cm); `as_recorded` == baseline; L2 drop == `x.ablate_score`, LiveHooks path; L3 refusal; L4 chain / stride / zero ego; batched probe == B=1; release-VRAM + batch-cap-1 path; Server-Timing `gpu_*`; L5 weights guard; L6 latency < 1 s; timing per precision | L0, L1, L2.1, L5 must pass | 20 / 8 min |
| S6 W28/W29 | Head-input MB/frame (fp32 / fp16), VRAM per resident frame, replay rows/s per batch {1..32} × {fp32, fp16, bf16}, batched == B=1, a real CUDA OOM → `oom_retry`, VRAM tier with a 1.5-frame budget; writes `config/hardware.measured.json` and checks that the hardware policy reads it | Probe ok, weights unchanged | 10 / 6 min |
| S7 training probe | T0 registration; T1 toy equivalence (1 GPU, DDP when there are 2 GPUs); T2 with `--t2-*`; T3 with `--with-train` | All ok | 5 / 3 min |
| S8 workbench smoke | Backend on a free port; the new bundles listed and opened over HTTP (manifest, summary, frames); FP per frame and FP/h at 15 Hz; frame-switch probe (`tests/loomy_direct/perf_frame_switch.py`); Server-Timing stage breakdown; guard level ok; backend RSS ≤ RAM budget + 2 GB; backend stopped | Bundles open, 0 probe errors | 8 / 6 min |
| S9 final | Reference unchanged against the S0 snapshot (also after Ctrl-C); workspace-baseline status the same; checkpoint sha256 unchanged | All ok | 1 / 1 min |
| **Total** | | | **about 2 h / 1 h** |

The slowest part is S4 R2: 200 frames at explain level with the recorder (attribution replays, about 1000 rows per
frame). If S4 hits its time box, rerun it with `--stages S4 --quick`.

## 4. Reading the report

The report folder is `<out>`, printed at the start and at the end:

- `report.md`: the verdict in the title (`READY FOR PILOT`, `READY WITH ISSUES`, `BLOCKED: n`, `INCOMPLETE`,
  `DRY-RUN`). Then come:
  - the summary table (stage, status, key numbers, time);
  - **Pilot blockers**;
  - **Manual checks**, the files to look at;
  - per-stage details: every check with its value and criterion, numbers, log excerpts of failures, and the commands
    a skipped stage would have run;
  - "Where this run wrote".
- `report.json`: the same, machine-readable (`gtwb.gpu_validation/1`).
- `logs/`: one log per child process (`S3_capture_explain_fp32.log`, ...).
- `probes/`: the probes' JSON (environment, S1 data, equivalence reports, explain reports, S6 measurements).
- `contact_sheet_patches.png` + `.json` legend (P1/P2).
- `hardware.measured.json` (S6).
- `integrity/`: the run's snapshot and verify reports.

Statuses: PASS, FAIL, WARN (a finding or a soft limit), SKIP (with the reason: missing requirement, `--quick`,
not selected), MANUAL (look at the named file), INFO (a measurement). A stage is FAIL if any of its checks fails.

**Manual checks** (in the report under "Manual checks"):
- P1/P2: open `contact_sheet_patches.png`. Each tile is one slot × camera crop of the last layer, and the red cross is
  the projected sampling point. Expect natural colours (no green or magenta cast, not washed out) and the object at
  the cross in the right camera. The legend JSON lists the slot, camera and score of every tile.
- P4 BEV windows, R2 three recorder events, E7 the explain bundle, L3 move_ref / inject_query: in the workbench.
  Start it with `--runs-dir artifacts/runs/gpuval_<id>`.
- L5.2: the weight-mutation test stays a manual shell test, as described in `adapters/live/VALIDATION.md`.

## 5. Safety

- **The reference is read-only.** S0 writes a structure snapshot of the reference (`integrity.py manifest
  --no-hash`, under `<out>/integrity`). S9 verifies against it with `verify --quick`, so a single added `.pyc` or
  touched mtime fails the run. S9 also runs after Ctrl-C.
- **Writes.** The validator writes to the report folder (`--out`) and the work folder (`artifacts/runs/gpuval_<id>`,
  inside the workspace, because the capture and live safety layers refuse anything else). S6 also writes
  `config/hardware.measured.json` (`--no-write-measured` turns this off). The S8 backend's cache and sessions go
  below `<out>/backend`. Every child runs with the capture adapter's isolation: caches, temp, cwd and bytecode are
  redirected into its run directory.
- **The weights are never modified.** Every capture fingerprints the parameters per frame. The live server and S6
  check them with WeightGuard, and S9 compares the checkpoint's sha256.
- **Failures stay contained.** Each stage runs in its own time box. A failing or crashing stage is recorded, and the
  next stage starts.

## 6. What to send back

The zip printed at the end, `<out>/gpuval_<id>_report.zip`. You can also make it later with
`python tools/validate/validate_gpu.py --bundle-report-from <out>`. It contains the report, logs (each capped at
2 MB), probe JSONs, integrity reports and the contact sheet (`--no-images` leaves it out). It contains no bundles,
no data and no images other than the contact sheet. If you want the measured hardware values used on every machine,
commit `config/hardware.measured.json` too.

## 7. Which failures block the pilot

Blocking checks are flagged "(blocks pilot)" and listed under **Pilot blockers**:

| Area | Blocking checks | Why |
|---|---|---|
| Safety | `integrity_before` / `integrity_after` / `integrity_repo_same`, `checkpoint_unchanged`, L0 refusals (bind, Host, output root), `L5_guard`, S6 `weights_*`, any `stage_error` | The tool must never touch the reference or the weights |
| Environment | GPU visible, torch + CUDA, reference present and importable, checkpoint / data present | Nothing else can be trusted without these |
| Bundles | V1 / V2 / V3 at standard and detailed, standard and detailed captures, bundles open (store API and HTTP), R0, R2 capture, P0 | The team will look at these bundles |
| Explain | E0 imports, E1 equivalence, matching == loss, E2 / E3 reports and their named checks, guards | The Explain and FP Backtrace tabs depend on them |
| What-if | L1 baseline == capture, L2 drop == ablation | Live results must equal the captured evidence |

These do not block the pilot. Record them and decide:
- WARN findings: F-58, frame spacing, the box cap, F-94, ego yaw rate, P3, R4, R5, latency, RSS;
- training-probe failures, which need a separate change set;
- 1v5r parts;
- E6 notes: no GT at predict time, or a batched-replay fallback.

## 8. Troubleshooting

- **S0 `reference_packages` FAIL:** `PYTHONPATH` does not reach the reference. Check `config/reference_project.local.toml`.
- **`xhelpers` WARN:** it is not part of the reference. Install it into the model environment, or add its folder to
  `PYTHONPATH`.
- **S0 `integrity_repo_baseline` WARN on a new machine:** expected. Run `integrity.py manifest` once (section 1).
- **S2 `open_cap_*` FAIL with `SchemaError`:** a frame breaks a schema rule the workbench enforces. The check's detail
  lists each failing rule with its frame count and one example. To check an existing capture without a new run:
  `python tools/validate/bundle_check.py <work>/cap_standard` (`--json` for everything).
- **A stage hits its time box:** rerun only that stage (`--stages S4`), with `--quick` or fewer `--frames`.
- **On Windows with the Microsoft Store Python:** writes below `%LOCALAPPDATA%` are virtualised, so the default
  report folder falls back to `artifacts/validation/`. Use the `.venv` python or `--out`.
