# Explain capture (schema 1.3): GPU-machine validation checklist

The explain code (`gtdebug_capture/explain/`) has only been unit-tested on the workstation (stdlib bookkeeping,
`tests/capture/test_explain.py`). Every torch path below runs for the first time on the GPU machine. Work through
E0–E7 in order; stop at the first failure and fix before trusting any explain bundle.

Conventions: run from the workspace root with the model environment active and the reference on `PYTHONPATH`
(read-only, see `features/model_capture.md` step 1). `CKPT` = checkpoint, `DATA` = workspace copy of the dataset.
Every command writes only below `artifacts/runs/` (safety layer); verify the reference afterwards with
`py -I -B tools/integrity/integrity.py verify`.

## E0 Prerequisites
```bash
python -B -c "import torch, scipy, hungarian_cuda; print(torch.__version__, torch.cuda.is_available())"
python -B -I tests/capture/run_tests.py          # from the workspace root: 120 stdlib tests must pass
```
Expected: CUDA available; `scipy` and `hungarian_cuda` import (the loss matcher needs them).

## E1 Side-effect freedom (hooks + every explain replay), fp32, bit-identical
```bash
python -B -m gtdebug_capture.equivalence --checkpoint $CKPT --data_root $DATA --level explain \
    --frames 8 --deterministic --no_autocast --out artifacts/runs/equiv_explain_fp32
```
`equivalence_report.json` must have `ok: true`, specifically:
- `V1_hooks_off_vs_on.ok` and `V1_off_vs_off_after_remove.ok`: all head outputs, decoded boxes **and the carried
  memory state** bit-identical with the explain hooks registered and the DN / attribution replays executed every frame
  (`run_pass(..., explain)` finishes each frame before recording outputs and state). With `--explain-attrib` all
  three passes run under `no_grad` instead of `inference_mode` (same numerics).
- `explain.ok`: the per-frame checks of E2 evaluated with fp32 tolerances; plus
  `matching_equals_loss_forward == true` on every frame with GT: the full `FusionHeadLoss.forward` was run on the
  same frame and the assignment its matcher returned equals `m.assign`.
If V1 fails only with `--explain-attrib`/`--explain-dn`: a replay mutated state — check `memory_state_unchanged`
and the parameter guard first.

## E2 Explain capture fp32 + bundle report
```bash
python -B -m gtdebug_capture.run_capture --checkpoint $CKPT --data_root $DATA --level explain \
    --sequences 1 --max_frames 10 --no_autocast --deterministic --out artifacts/runs/explain_fp32
python -B -m gtdebug_capture.explain.report artifacts/runs/explain_fp32
```
The report exits 0 and prints `ok: true`. What it checks (keys in `frame.capture_checks.explain`, tolerances in
`explain/report.py:TOLERANCES`, fp32 column):

| # | Check | Key / rule | Expected |
|---|---|---|---|
| 1 | recomputed top-k scores = decoder output | `topk_score_max_abs_diff` | ≤ 1e-6 (0 expected) |
| 2 | recomputed top-k slots = decoder output | bundle: `post.out_index[det.query] == det.id` for every detection | no problem listed |
| 3 | memory score = `_compute_max_scores` | `mem_scores_equal_compute_max_scores` | true |
| 4 | boost re-implementation = model selection | `mem_boost_verified` (only with `prioritise_tracks`) | true or null |
| 5 | `mem.keep` = `memory_selected_slots` | bundle | no problem listed |
| 6 | track decisions consistent with `q.track_id` | bundle | no problem listed |
| 7 | Hungarian: terms + bias reproduce an optimal assignment | `matching_rel_cost_gap_vs_scipy` | ≤ 1e-5 |
| 8 | BoxCost split = BoxCost | `box_split_max_abs_diff` | ≤ 1e-4 |
| 9 | stored terms + bias = stored total | bundle (f16 storage, rel 2e-2) | no problem listed |
| 10 | contributions reconstruct the projection output | `contrib.reconstruct_rel` (‖W·ΣR(f_m)+b − (out − query)‖ / ‖out − query‖) | ≤ 1e-4 |
| 11 | recomputed reduction = actual `_output_proj` input | `contrib.full_vs_proj_input_max_abs` | ≤ 1e-5 |
| 12 | per-map parts sum to the full reduction | `contrib.sum_parts_vs_full_max_abs` | ≈ 0 (informative) |
| 13 | shares sum to 1 − bias share | bundle (`q.layer.contrib`, `q.layer.contrib_bias`) | ≤ 1e-3 |
| 14 | number of maps = `manifest.model.feature_maps` | `contrib_num_maps` | equal |
| 15 | DN replay leaves clean outputs unchanged | `dn_clean_vs_main_logits_max_abs` | ≤ 1e-3 |
| 16 | attribution baseline = capture | `attrib_base_vs_main_score_max_abs` | ≤ 1e-5 |
| 17 | batched replay rows = B=1 baseline | `attrib_batched_probe_max_abs` (else `attrib_batched_fallback` note) | ≤ 1e-3 |
| 18 | weights/buffers unchanged | per-frame fingerprint (raises), `source.notes`: "sha256 start == end: True" | true |
| 19 | carried memory unchanged by replays | `memory_state_unchanged` | true |
| 20 | no gradients written | `grads_written` | `[]` |
| 21 | head still in EVALUATION | `head_module_state` | `ModuleState.EVALUATION` / "evaluation" |

Also inspect once by hand: `manifest.model.capabilities.explain_*` all true (matching/DN false means no
`SparseDetectionGT` in the predict batches — see E6), `manifest.model.explain.matching.cost_terms` lists
`label:focal_loss_cost` (weight = `class_loss_weight`) and the BoxCost terms, `explain.attrib.ablate_names` match
the feature maps.

## E3 Production precision (bf16 autocast)
```bash
python -B -m gtdebug_capture.run_capture --checkpoint $CKPT --data_root $DATA --level explain \
    --sequences 1 --max_frames 10 --out artifacts/runs/explain_bf16
python -B -m gtdebug_capture.explain.report artifacts/runs/explain_bf16 --autocast
```
Same checks with the autocast column of `TOLERANCES` (contributions are computed in fp32 from bf16 activations, so
`reconstruct_rel` ~1e-2 is expected; 1e-4 is only required in E2).

## E4 Other configs (decision 0002: nothing config-specific)
```bash
python -B -m gtdebug_capture.run_capture --checkpoint $CKPT_1V5R --config_name <a sparse_detection_temporal_1v5r config> \
    --data_root $DATA --level explain --sequences 1 --max_frames 5 --no_autocast --out artifacts/runs/explain_1v5r
python -B -m gtdebug_capture.explain.report artifacts/runs/explain_1v5r
```
Expected additionally: slot groups `[radar | learned | memory(192)]`; `q.layer.contrib` M = camera maps + `radar`;
the weighted path (`cross_attn_compute_weights=True`) passes checks 10–13 (it calls the reference
`_weight_and_sum_up_features` on masked features); ablations contain `drop:radar` once and `drop:radar_global`;
`trk.decision`/`mem.*` use N including radar slots.

## E5 Re-implemented pieces: explicit equivalence
Everything else calls the reference functions. These were re-implemented and need the listed evidence:

| Re-implemented | Reference | Evidence |
|---|---|---|
| boosted memory score (`scoring.boosted_scores`) | `SD/fusion_head.py:1225-1230` (inline) | check 4 on a config with `prioritise_tracks=True` (e.g. `--overrides task_configs.sparse_detection.head_config.fusion_head_params.prioritise_tracks=True` for this check only; the override changes the model's memory policy, do not keep such bundles) |
| per-term cost sum (`matching.compute_matching`) | `hungarian_matcher.py:173-188` (inline) | checks 7, 9 and E1 `matching_equals_loss_forward` |
| reshapes of the reduction (`contrib._reduce`) | `SD/deformable_cross_attention.py:601-610` | checks 10, 11 |
| track decisions (`scoring.track_decisions`) | derived from `TrackIdManager` in/out | check 6 |
| torch rollout (`attrib.rollout_rows`) vs `attrib.rollout_py` | — | snippet below |

```bash
python -B -c "
import random, torch
from gtdebug_capture.explain.attrib import rollout_py, rollout_rows
n, L = 12, 3
A = [torch.rand(n, n + 5).cuda() for _ in range(L)]
py = rollout_py([a.tolist() for a in A], n)
idx, w = rollout_rows(A, [0, 5, 11], n, k=4)
for r, s in enumerate([0, 5, 11]):
    top = sorted(range(n), key=lambda j: -py[s][j])[:4]
    assert idx[r] == top, (idx[r], top); assert max(abs(w[r][k] - py[s][top[k]]) for k in range(4)) < 1e-5
print('rollout ok')"
```

## E6 Known open points to confirm on the first run
1. **Loss GT at predict time.** Matching and DN read `SparseDetectionGT` from the model inputs (data hook output
   `.gt`, `SD/head.py:723`). If the predict split does not run the sparse-detection GT converter
   (`SD/data_converter.py:186-208`), `capture_checks.explain.matching` says so and `explain_matching` stays false.
   Then decide (owner) whether to enable the converter for the capture split.
2. **Batched replays.** `tree_expand` expands every leading-dim-1 tensor of the cached `FusionHeadInput`
   (including camera models via a shallow copy). If `attrib_batched_fallback` appears, replays ran one row each
   (correct, slower); report the message.
3. **Rollout** needs `need_weights` (tracer active): `--attention hooks` is forced for `--explain-attrib`; if
   `attrib_rollout` reports "no self-attention weights", the tracer env did not activate.
4. **`no_memory_input`** passes an `attn_mask` where the model normally passes none; the mask code path may differ
   numerically (~1e-6) from the unmasked one for the other rows. Expected, not a failure.
5. **Cost of attribution:** with S ≈ 80 slots and A ≈ 13 ablations, ~1000 replay rows per frame (`--explain-chunk`
   rows per replay). Record seconds/frame from the final note; reduce with `--explain-top` or `--max_frames`.

## E7 Hand-off
Copy `artifacts/runs/explain_*` to the workstation, run `py -3.13 -I -B -m gtdebug_capture.explain.report <run>`
there too (stdlib), and load the runs in the workbench (Explain / Sparse Internals tabs).
