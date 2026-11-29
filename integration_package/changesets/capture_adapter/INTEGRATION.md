# Capture adapter in `gt_workbench/`

| | |
|---|---|
| Change set | `capture_adapter` |
| Version | 0.1.0 |
| Kind | additive: 10 new files in a new top-level folder `gt_workbench/`; no existing file changes |
| Decision record | none needed (additive) |
| Target folder | `gt_workbench/`, chosen by the owner on 2026-11-29 |
| Approved by / date | |
| Applied on / baseline | |

## Purpose
This puts the debug-capture tool inside the GT project, so the model machine can produce workbench bundles
straight from the project checkout. You no longer need a copy of the workspace there. The tool is still
maintained in the workspace (`adapters/capture/`) and delivered here as a new patch version.

## What changes in the project
| Target | Kind | Notes |
|---|---|---|
| `gt_workbench/README.md` | add | How to set up and run it inside the project |
| `gt_workbench/gtdebug.toml` | add | Project root (`..`) and output root (default `~/gtdebug_workspace`, must be outside the project) |
| `gt_workbench/gtdebug_capture/__init__.py` | add | |
| `gt_workbench/gtdebug_capture/safety.py` | add | Isolation guards. Finds `gtdebug.toml` and protects the project from writes ("integrated mode") |
| `gt_workbench/gtdebug_capture/bundle_writer.py` | add | Schema-v1 bundle writer (stdlib) |
| `gt_workbench/gtdebug_capture/geometry.py` | add | Projection mirror (stdlib) |
| `gt_workbench/gtdebug_capture/convert.py` | add | Captures to schema records (stdlib) |
| `gt_workbench/gtdebug_capture/hooks.py` | add | Forward hooks (torch, lazy) |
| `gt_workbench/gtdebug_capture/run_capture.py` | add | CLI: build the model like `evaluate.py`, write a bundle |
| `gt_workbench/gtdebug_capture/equivalence.py` | add | V1-V3 checks |

The full list with hashes is in `patches/capture_adapter.manifest.json`.

## Touch points with the GT code
These are read-only: imports, forward hooks and config calls. Nothing is monkeypatched. The full table with
line references is in the workspace's `adapters/capture/README.md` ("Hook points").
- Config: `load_raw_config(MULTIMODAL_CONFIGS, PipelineStep.EVALUATE_TORCH, ...)` with the
  `load_config_with_overrides` order (`xtorch_common/config/config_manager.py`). Default config name:
  `sparse_detection_temporal_ground_truth_loomy` (`get_run_config_loomy_temporal_gt`).
- Module: `MultiModalUseCaseInferenceModule` + `MultiModalTorchTemporalBackend`, as `multimodal/evaluate.py` builds them.
- Weights: `xtorch.training.checkpoint.load`, `filter_out_loss_fn`, `apply_state_dict` (strict by default).
- Hooks on `SparseDetectionHead` sub-modules (`_fusion_head`, memory manager, transformer decoder layers,
  cross-attention position predictor/projector/reducer, `_decoder`), plus the tracer env switch for self-attention.

Upstream risk: if those attribute paths or kwargs are renamed, the adapter fails at start-up with the path it
could not resolve. It does not capture wrong data silently. Rebuild the change set after such a change.

## Config and switches
- Nothing runs unless you call `python -m gtdebug_capture.run_capture` or `... .equivalence`. Importing the
  project's own code is not affected: `gt_workbench/` is not on any default import path.
- Output root: `gtdebug.toml` `[output] root`, or `$GTDEBUG_OUTPUT_ROOT`. A root inside the project is refused.
- To switch it off, leave `gt_workbench` out of `PYTHONPATH`. To remove it, roll back (below).

## Dependencies
None beyond the model environment the project already uses (torch, omegaconf, dm-tree; h5py only for
`--attention trace`). Python 3.11 or newer (`tomllib`). Nothing needs installing.

## Validation
Run on the model machine, from outside the project (for example `cd ~/gtdebug_workspace`), with `PYTHONPATH` as
in `gt_workbench/README.md`:

1. **Import and layout smoke test:**
   `python -B -c "from gtdebug_capture import safety; l = safety.resolve_layout(); print(l.mode, l.reference, l.output_root)"`
   should print `integrated <project root> <output root>`.
2. **Equivalence (V1-V3):** `python -B -m gtdebug_capture.equivalence --checkpoint <ckpt> --data_root <copied data>
   --level detailed --frames 8 --deterministic --dump`. The report under `<output root>/artifacts/runs/equiv_*/`
   must show V1 passed (predictions identical with hooks on and off), V2 shapes matched and V3 projections matched.
3. **First bundle:** `python -B -m gtdebug_capture.run_capture --checkpoint <ckpt> --data_root <copied data>
   --split TINY_VAL --level standard --max_frames 20`. Copy the bundle to the workstation and open it in the workbench.
4. **No writes in the project:** from the workspace, `py -I -B tools\integrity\integrity.py verify` should list
   exactly the 10 new files above as added, and nothing else. In particular, no `__pycache__` under `gt_workbench/`.

Already verified in the workspace on 2026-11-29: the patch applies cleanly to an empty copy and reverses to zero
files. Integrated mode resolves the project and output root correctly, and the stdlib modules import. Steps 2-3
need the GPU machine (blocker B1).

## Rollback
From the project root: `git apply -R <WS>\integration_package\patches\capture_adapter.patch`. Then delete the
empty `gt_workbench/` folder. Bundles in the output root are not touched; delete them separately if you want.
