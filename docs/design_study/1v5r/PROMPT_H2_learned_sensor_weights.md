# Prompt: H2 experiment (learned per-query sensor weights) for the 1v5r trifocal sparse-detection model

Self-contained brief for an LLM assistant on the model machine. Copy everything below the line.

---

## Role and goal

You are helping run one training experiment on the **1v5r trifocal sparse-detection model**. The model uses one FC1 trifocal camera and five radars and is quantised for QNN. The experiment enables **learned per-query sensor weights** in the decoder's deformable cross-attention.

The main product goal is **no false positives that cause phantom braking**: confident, persistent detections in the ego corridor ahead (|y| < ~2 m, 20-170 m) from static radar clutter (gantries, bridges, guardrail ends, multipath). Every change is judged **at fixed recall on stopped in-lane vehicles**, because the counter-risk is braking late for a real queue.

## Background (verified in code; paths relative to `xtorch_usecases/src/xtorch_usecases/multimodal/`)

**Today (baseline):**
- `cross_attn_compute_weights` defaults to `False` in `configs/model/sparse_detection_temporal/task_config.py:338`.
- The 1v5r trifocal config (`configs/model/release_temporal_1v5r/model.py`, `get_run_config_loomy_trifocal` at about line 717) does not override it.
- The decoder therefore mixes the sampled camera and radar features with `ReduceConv1x1` (`tasks/sparse_detection/deformable_cross_attention.py:532, 603-610`). With the default `ReductionType.SUM` this is a **fixed, non-learned plain sum** (`xtorch/nn/blocks/reduce_conv.py`, weights 1, `requires_grad=False`).
- The camera cannot down-weight radar per query, and "camera cannot see here" vs "camera sees empty road" give similar vectors.

**The weighted path already exists:**
- `AttentionPredictor`: `tasks/sparse_detection/deformable_cross_attention.py:383-460`.
- `_weight_and_sum_up_features`: `:616-649`. It was written for Qualcomm and includes a QNN-friendly reshape.
- It is already used by the lidar-only fusion head (`configs/model/sparse_detection_temporal/model.py:392`).

**How the weights are computed:**
- Per head, per sampling point, per feature map: a Linear of `query + query_pos`, plus the camera embedding for camera maps.
- Initialisation: weight 0, bias 1.
- With `avoid_softmax=True`: ReLU6, normalised by the count (`:416-418`). At initialisation this is an equal-weight average.
- The weights see the query content and position, so they can learn in-FOV vs out-of-FOV trust.
- They do **not** see the sampled features or whether the projected point lies inside the image.

**Trap (F-79):** the defaults are inconsistent.
- Layer params: `cross_attn_compute_weights=True`, `avoid_softmax=True` (`tasks/sparse_detection/sparse_detection_parameters.py:55-56, 64`).
- Module defaults: `compute_weights=True`, `avoid_softmax=False` (`deformable_cross_attention.py:476-490`).
- Task config: `compute_weights=False`.

**Set both flags explicitly.**

**Known context that affects the comparison:**
- The camera samples only the STRIDE_32 map (about 0.78° per cell). Outside the image, the camera sample is the constant `ReLU6(calibration embedding)` (F-10), which covers about 69% of the azimuth.
- F-145: R1 EVALUATE_QNN filters radar after conversion. Account for this before comparing torch and QNN KPIs.

## Task

1. **Confirm the facts above** in the code on this machine (the code may have moved since 2026-12-08). Report any difference before going on.
2. **Baseline evaluation, no training.** Evaluate the current trifocal checkpoint and report:
   - mAP / NDS overall, and per sector (`fc1`, `radar-only`), torch and QNN;
   - **corridor FP rate**: false-positive detections per hour with |y| < 2 m and 20-170 m ahead, at the deployment rate (15 Hz). Also count them as confirmed tracks if the tracker can be run offline;
   - **stopped in-lane vehicle recall** at the same operating point.

   If a metric does not exist, write the smallest evaluation script that computes it from the existing eval outputs. Do not change the model.
3. **Experiment config.** Create a new config function that copies the baseline and sets, for the fusion head's decoder layer params:
   ```python
   layer_params.cross_attn_compute_weights = True
   layer_params.avoid_softmax = True
   ```
   Change nothing else: same data, seed, epochs, schedule, batch size and number of decoder layers.

   **Initialisation:** with `avoid_softmax=True` the weights are `ReLU6(bias)/N` (N = points x maps, here 2), so the hard-coded bias 1 halves the old sum. Training from scratch: fine. **Fine-tuning from a checkpoint:** after building the model, set every `AttentionPredictor` weighter bias to N so step 0 reproduces the old sum.

   **Config:** use the deployed `_gen7` trifocal config, not only the `main` one, and first check whether it already sets `cross_attn_compute_weights`.

   Verify by printing the built model that each decoder layer has an `_attention_predictor` and that `_reducer` is no longer used in the forward pass.
4. **Weight logging (diagnostic, training and eval).** For each decoder layer, record the mean normalised weight of camera maps vs radar maps per query. Bin it by:
   - query azimuth: in the camera FOV, the 45-65° border band, outside the FOV;
   - range: 0-40, 40-80, 80-170 m.

   Use a forward hook on `AttentionPredictor`; do not modify the module.
5. **Train.** One S1 trifocal run, SD-only, the same recipe as the baseline. If budget allows, run a second seed for both arms.
6. **Evaluate the experiment exactly as in step 2,** torch and QNN. Also run a QNN BASIC profile and report the latency per graph vs the baseline.

## Acceptance criteria

Accept H2 only if all four hold:
- Corridor FP rate **goes down** at equal or better stopped-vehicle recall.
- `fc1` and `radar-only` sector mAP are **not worse** (beyond seed noise).
- QNN latency stays within the budget.
- The QNN-vs-torch score gap does not widen.

## Expected result (hypothesis, not a promise)

- mAP +0.3 to +1.5.
- Corridor static-ghost FPs -10 to -30 %, measured on ghosts that remain with v4 labels.
- In the weight logs: the camera weight should fall outside the FOV, and the radar weight should fall in-FOV for queries that have no camera support.
- If the weights stay near their initial values, the model did not learn to gate. Report this: it explains a null result.

## Constraints

- Do not change anything except the new config function and the diagnostic hook/script.
- Report exact commands, config names, checkpoints and real numbers. Never claim a result that was not run.
- State which numbers are single-seed.

## Report format

1. Code facts confirmed or changed.
2. Baseline KPIs.
3. Experiment KPIs, as a table with the delta per metric.
4. Weight-log summary per layer, azimuth bin and range bin.
5. QNN latency.
6. Accept / reject per criterion.
7. Recommended next step: if it is accepted, add an explicit camera-validity mask H1 on top (multiply the camera weight by `[z > 0.5] · [|u| ≤ 1] · [|v| ≤ 1]` from the projection in `deformable_cross_attention.py:268-292`); if it is rejected, give the likely reason from the weight logs.
