# Model capture 🟡

## What it answers
How do I record a real model run (predictions plus internals: per-layer predictions, sampling points, sensor contributions, attention, memory selection, track IDs) for the workbench, without modifying the model code?

## How to use (model machine: Linux, CUDA, the model's Python environment)
1. **Make the reference importable read-only** (no `pip install -e`):
   ```bash
   export PYTHONPATH=$REF/xtorch_usecases/src:$REF/xtorch/src:$REF/xtorch_common/src:$REF/xtorch_extensions/src:$REF/xcontract/src:$REF/xusecases/src:$REF/loomy/src:$REF/loomy_usecases/src:$REF/evil/src:~/GT_Research_Workspace/adapters/capture
   ```
2. **Capture:**
   ```bash
   python -B -m gtdebug_capture.run_capture --checkpoint /ckpts/model.ckpt --data_root <copy of the dataset in the workspace> --level detailed --sequences 2 --max_frames 30
   ```
   `--config_name` selects any registered config (default: the GT config).
3. **Copy** `artifacts/runs/<run_id>/` to the workstation; it appears in the run selector.

| Capture level | Content | Size per frame |
|---|---|---|
| `minimal` | Detections and GT | small |
| `standard` | Plus all slots per layer, track IDs, memory selection | small |
| `detailed` | Plus sampling points, camera projections, sensor norms, attention top-K | ~0.9 MB |
| `full` | Plus embeddings and feature-map norms | ~6 MB |

## Explain capture (schema 1.3)
`--level explain` (= `detailed` + all flags) or individual flags add the internals needed to trace an FP backwards:
- `--explain-logits`: raw logits, top-k funnel (rank, kept, output index), memory selection (boost, kept-by-boost), track decisions.
- `--explain-matching`: Hungarian assignment per layer with the model's own loss matcher, each cost term separately (needs loss GT in the model inputs).
- `--explain-contrib`: exact per-feature-map shares of every cross-attention update, sampling OOB, feature stats.
- `--explain-dn`: a separate no-grad DN replay of the fusion head (configs with DN enabled).
- `--explain-attrib` (`--explain-top K`, `--explain-chunk C`): head-only replays for the FPs/TPs of each frame: per-map / per-sensor / self-attention / memory ablations, gradient × input, attention rollout. Slow: limit with `--max_frames`.

Weights are never changed (fingerprint per frame, sha256 at start and end). Check a bundle with `python -B -m gtdebug_capture.explain.report <run_dir>`; GPU-machine steps: `adapters/capture/EXPLAIN_VALIDATION.md`. Contract: `docs/architecture/EXPLAIN_DESIGN.md` §2, `schemas/README.md` "Schema 1.3".

## Equivalence check
Run this before trusting captures. It compares outputs with hooks off, on, and off again:
```bash
python -B -m gtdebug_capture.equivalence --checkpoint … --data_root … --level detailed
```
Expect bit-identical outputs. It also checks shapes (V2) and projections (V3).

## Safety
- Forward hooks only; no monkeypatching.
- Bytecode and caches are redirected; output inside the reference is refused.
- Checkpoints are loaded strictly.
- The F-33 geometry guard refuses `--environment local` runs whose BEV layout no longer matches the head's detection range.

## Limits
- **Not yet run on a real model** (no torch/GPU on the workstation); expect a debugging pass on the first run.
- Batch size 1; eval mode only (DN is shown through the explain replay, not a training step).
- The explain capture is also not yet run on a real model (`EXPLAIN_VALIDATION.md` lists the first-run checks).
- Camera images are not exported yet.
- See the "Known limitations" list in `adapters/capture/README.md`.

## Related
- `adapters/capture/README.md`
- `docs/architecture/DEBUGGER_DESIGN.md` §4, §9
- `schemas/README.md`
