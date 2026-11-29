# 0002: The workbench is config-agnostic (any Loomy sparse-detection config)

- **Status:** accepted (owner, 2026-11-29: "there are different model configs with loomy and gt is one config.. our tool should be flexible")
- **Changes to the reference:** none.

## Context
- **Registry:** `MM/configs/config_collection.py` registers 64 multimodal configs.
  - 33 use the sparse-detection task: 19 `sparse_detection_*` (GT included) and 14 `release_temporal_*` multitask configs.
  - The rest use other heads (occupancy, lanesegnet, traffic light/sign, road symbol, light_detr, …).
- **Sparse-detection parameters vary:**

| Parameter | Values seen (evidence) |
|---|---|
| learned queries / memory tokens | 896/256 GT (`GT/model.py:221-222`), 512/128 GT lightweight (`:735-736`), 256/64 default (`TC/:329,419`), memory 192 (`release_temporal_1v5r/model.py:359`, `sparse_detection_temporal_1v5r/model.py:387`) |
| embed dim | 512, 256, 64 (`release_temporal_1v5r/model.py:354`) |
| decoder layers | 4; 3 (`sparse_detection_temporal_1v/task_config.py:90`) |
| cross-attention weights | off by default (`TC/:338`), **on** in `sparse_detection_temporal/model.py:392` |
| radar queries / radar head | off for GT, on by default for the temporal task builder (`TC/:179`) |
| camera focal heads | off for GT, default on (`TC/:177,340`) |
| subclasses | off for GT, `PREDICT_SUBCLASSES_DEFAULT` elsewhere |
| tasks per config | release multitask configs hold several heads (e.g. `sparse_detection` and `sparse_detection_camera_only`, plus non-detection tasks) |

## Decision
1. **One bundle per (config, task head).** The capture walks the instantiated model, finds every `SparseDetectionHead`, and writes one bundle per selected task (`--task`, default: all sparse tasks). Unsupported task types are listed in `manifest.source.unsupported_tasks` and skipped.
2. **Architecture comes from the model, not from constants.** Slot layout, layers, embed dim, sampling points, cameras, feature maps, classes, range and capabilities are read from the built modules/config at capture time and written to the manifest (schema 1.1, `schemas/README.md`).
3. **Capabilities drive the UI and analyses.** Views and rules that need a capability are hidden or explained when it is absent:
   - no temporal memory → no tracking or lineage, no `temporal_carryover`
   - no captured self-attention → no attention tab
   - cross-attention weights shown when the model has them; per-sensor norms otherwise
4. **Model-specific knowledge is data, not code.** Notes such as the GT findings (F-10, F-12, F-13, F-32) live in capture profiles (`adapters/capture/profiles.toml`, keyed by config-name pattern) and travel in `manifest.model.notes`. The UI renders notes only when present.
5. **Data always through Loomy** and the config's own data module (decision 0001).

## Consequences
- **Schema:** 1.1 is additive. 1.0 bundles keep working, with defaults derived from `num_learned_queries`/`num_memory_tokens`.
- **Synthetic profiles:** the generator gets profiles (`gt`, `release`, `nontemporal`) so flexibility is tested without a model.
- **Out of scope for now:** non-detection heads (occupancy, lanes, …). They get a clear "unsupported task" message; supporting them later means a new `head_type` with its own frame payload, not changes to the detection views.
