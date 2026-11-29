# Loss-balancing study: uncertainty weighting in the sparse-detection head (GT and 1v5r)

**Scope.** How the sub-losses of the sparse-detection (SD) head are combined, what the uncertainty weighting (UW) does at and before its equilibrium, how to diagnose imbalance from training logs, which alternatives exist, and what to try for the offline GT model and the online 1v5r model. The workbench tool that implements the diagnostics is the **Training & Loss** tab (`features/training_and_loss.md`).

**Conventions.**
- Line references are relative to the reference project root (read-only).
- Path aliases (as in `AGENTS.md`):
  - `MM/` = `xtorch_usecases/src/xtorch_usecases/multimodal/`
  - `SD/` = `MM/tasks/sparse_detection/`
  - `GT/` = `MM/configs/model/sparse_detection_temporal_ground_truth/`
  - `TC/` = `MM/configs/model/sparse_detection_temporal/task_config.py`
  - `RT/` = `MM/configs/model/release_temporal/model.py`
  - `R1/` = `MM/configs/model/release_temporal_1v5r/model.py`
  - `UW/` = `xtorch/src/xtorch/losses/multi_task/uncertainty_weighted_task_loss.py`
  - `TR/` = `MM/modules/training.py`
  - `XTM/` = `xtorch/src/xtorch/training/training_module.py`
- Labels:
  - **(code)**: read in the code
  - **(derivation)**: arithmetic on code facts
  - **(inference)**: a reasoned guess, not executed
  - **(synthetic)**: seen only on the synthetic logs of `tools/synth/make_synthetic_training_log.py`
- Related records:
  - DC-T-10 (UW) and DC-T-17 (clipping) in `docs/design_study/training/README.md`
  - DD-04 §15-16 (UW maths, LR schedule)
  - Findings F-02, F-04, F-22, F-27, F-36, F-83 in `docs/ground_truth/11_findings.md`
- The owner's forensic tool (`project/tmp/scripts_collection/_tooling/_azure_tooling/model_forensic_pipeline_v2`) is called **owner's tool**. It is compared in section 7. It is not a source of truth about the model.

---

## 1. Summary: five insights

1. **At equilibrium UW turns the SD objective into a weighted sum of log-losses, `sum_i (W_i/2) ln L_i`.** Every constant factor inside a sub-loss cancels, and so does the type constant `c`. That covers the class weight 2.0, `dn_loss_weight`, the missing DN factor 0.22 (F-02) and `c = 1/2`. What survives:
   - the weights `W_i = w_task * w_bar_i`
   - the relative weights inside a sub-loss
   - the log form itself

   In GT all emitted `W_i` are equal (`1.5/37`), so the whole balance is "`1/(2 L_i)` per sub-loss". With one sigma per layer, the deeper, lower-loss layers get the larger weights. (derivation, section 3)
2. **The GT logs already contain what is needed to check the balance**: `L_i`, `s_i` and the weighted terms per sub-loss every 250 steps (section 2.8). The logged totals mislead, though:
   - `weighted_total_loss_no_reg` tends to `sum W_i / 2 = 0.324` (GT) whatever the model quality.
   - `total_loss` contains `sum W_i s_i` and can fall only because the sigmas fall.

   Use the unweighted `L_i` for quality and `q_i = L_i e^{-2 s_i} / c_i` against 1/2 for balance. (code + derivation)
3. **Absolute scales act only through the global gradient scale.** This covers `uw_fusion_head_loss_weight = 1.5`, the normalisation mass 0.649 and the 1v5r task weight 42.
   - AdamW cancels a constant scale, so these scales matter through gradient clipping (1.0, over all parameters including the log-sigmas) and through `eps`.
   - The gradient norm is not logged, so F-36 and F-83 cannot be settled from current logs.
   - In 1v5r (`W` about 1.6 per fusion sub-loss), the log-sigma gradients alone can exceed the clip value early in training (derivation, section 3.5).
   - The task-weight ratio 42 : 12.2 is not cancelled by UW, because the task weight also multiplies the regulariser. It gives SD about 75 % of the no_reg budget at equilibrium.
4. **Log-sigmas move by at most about `lr` per Adam step.** Reaching `s* = 1/2 ln(2L/c)` (0.6-0.8 for classification) takes at least about 700 steps at peak LR. With F-04 the GT warmup is 761 steps, 6 % of an epoch instead of 15 %. So the network runs at peak LR while the UW weights are still in their transient phase, where classification has twice the weight of regression because of `c`. Fixing F-04 aligns the warmup with the sigma adaptation. (derivation + code, sections 3.4 and 2.6)
5. **UW cannot fix these failure modes; the tool detects them:**
   - frozen or slow sigmas and loss-scale jumps (a family's share far above `W/sum W`, `q` far from 1/2)
   - sub-losses that are often exactly zero (`s` driven down without bound)
   - anti-correlated sub-losses (candidates for gradient conflict)

   The owner's tool's "giving up" rule (`Δs >= 0.5` while the loss does not improve) also fires on the normal approach to equilibrium from `s = 0`. The `q` test separates the two cases. (section 7)

---

## 2. What is implemented

### 2.1 Sub-losses per consumer
The SD task loss returns a flat dict of sub-losses (`SD/loss.py:146-169`; "no uncertainty weighting" in the task total, `:166-167`).

**Per decoder layer `l`, from the fusion head:**
- `d{l}_loss_cls` (`SD/fusion_head_loss.py:1146`)
- `d{l}_loss_bbox` (`:1147`)
- `d{l}_loss_proj` (`:1149`), only with an image cost
- `d{l}_dn_loss_cls` and `d{l}_dn_loss_bbox` (`:1195-1196`), both multiplied by `dn_loss_weight`

**Radar head:** `radar_head_<name>` (`SD/loss.py:146-152`).

**Camera focal heads:** `camera_head_<k>_<name>`.

The UW registry is built in `SD/task.py:833-913`.

| Sub-loss | Type (`c`) | post-UW weight | Registered | Emitted GT | Emitted 1v5r |
|---|---|---|---|---|---|
| `d{0..3}_loss_cls` | classification (1) | `uw_fusion_head_loss_weight` = 1.5 (`TC/:456`) | 4 | 4 | 4 |
| `d{0..3}_loss_bbox` | regression (2) | 1.5 | 4 | 4 | 4 |
| `d{0..3}_loss_proj` | regression (2) | 1.5 | 4 | 0 (needs image cost, `SD/definitions.py:651`) | 0 |
| `d{0..3}_dn_loss_cls` | classification (1) | 1.5 | 4 | 4 | 4 |
| `d{0..3}_dn_loss_bbox` | regression (2) | 1.5 | 4 | 4 | 4 |
| `camera_head_k_{class, centerness}` | classification (1) | `uw_camera_head_loss_weight` = 0.5 | 2 per head | 0 (`num_camera_heads = 0`, `GT/model.py:299`) | 2 (1 head) |
| `camera_head_k_{bbox_l1, bbox_giou, center}` | regression (2) | 0.5 | 3 per head | 0 | 3 |
| `radar_head_{objectness, class}` | classification (1) | 1.0 | 2 (always, `SD/task.py:900-911`) | 0 (`enabled_radar_head=False`, `GT/model.py:301`) | 2 |
| `radar_head_{delta_center_xy, delta_front_xy, z_center, width, height}` | regression (2) | 1.0 | 5 (always) | 0 | 5 |

1v5r emission counts are from DC-T-10 (camera head 1, radar head on). The occupancy task in 1v5r has its own registry from its config (`MM/tasks/occupancy/task.py:472-478`), with height, gradient, semantic, visibility and motion sub-losses per head (`MM/configs/model/occupancy_dual_grid/task_config.py`); its post-UW weights were not traced (inference: equal).

Sub-losses that exist in `fusion_head_loss.py` but are **not registered** raise a `KeyError` in UW (`UW/:186`) if enabled (F-22):
- `d{l}_loss_centerness`, `d{l}_loss_yawness` (`SD/fusion_head_loss.py:915-916`)
- `d{l}_loss_sparsity` (`:1160`)
- quality / token-halting losses

### 2.2 Task weights
`UncertaintyWeightedTaskLoss(tasks, task_weights)` is built in `TR/:292-297` from `task.get_weight()` (`TR/:304-319`, `SD/task.py:581-583`).

| Consumer | SD `loss_weight` | Other tasks |
|---|---|---|
| GT | 1.0 (`TC/:269`) | none |
| 1v5r (R1) | **42.0** (`R1/:349`) | occupancy **12.2** (`R1/:382`) |

The task weight multiplies **both** UW terms of every sub-loss of the task (`UW/:198-200`).

### 2.3 UW formula, `c = 1/2`, one log-sigma per sub-loss
For each emitted sub-loss `i` of task `t` (`UW/:176-206`):

$$ T_i = W_i \left( \frac{L_i}{c_i\, e^{2 s_i} + 10^{-10}} + s_i \right), \qquad W_i = w_{t}\, \bar w_i, \qquad \mathcal L = \sum_{i\ \text{emitted}} T_i $$

- `c = 1.0` for classification, `2.0` for regression (`UW/:35-38`). This is Kendall et al. 2018: `1/(2 sigma^2)` for a Gaussian likelihood, `1/sigma^2` for a softmax / Boltzmann likelihood.
- `s_i` is one learnable scalar per **registered** sub-loss id `task/subloss`, initialised at `uw_log_sigma_init = 0` (`UW/:52,110-115`). There are 16 sigmas in GT (one per layer and kind) and 28 in 1v5r SD.
- `L_i` must be a non-negative scalar. This is checked with `.item()`, one host sync per sub-loss (`UW/:177-183`, F-17b).
- The task's own `total_loss` is ignored (`UW/:125-127`).

**Parameterisation check.** The regulariser `s_i` sits inside the bracket, so it is weighted by `W_i` too (`UW/:197-200`). Hence `dT/ds = W (1 - 2 L e^{-2s}/c)` and `e^{2 s*} = 2 L / c`, **independent of `W`**.

A variant with an unweighted regulariser (`W L/(c e^{2s}) + s`) would give `e^{2s*} = 2 W L / c`, and then `W` itself would cancel at equilibrium. The forms "`e^{2s*} = 2cL/w`" seen in some notes belong to such variants. They are not what the code does. (code + derivation)

### 2.4 Post-UW normalisation
With `normalize_post_uw_subloss_weights = True` (`RT/:1611`, `R1/:521`), the weights are normalised per task over **all registered** sub-losses (`UW/:280-306`):

$$ \bar w_i = \frac{\omega_i}{\sum_{j \in \text{registered}} \omega_j} $$

| | Registered weight sum | `w_bar` fusion | `W` fusion | Emitted `w_bar` mass |
|---|---|---|---|---|
| GT | `20 x 1.5 + 7 x 1.0 = 37` | 0.0405 | 0.0405 | `16 x 0.0405 = 0.649` |
| 1v5r SD | `30 + 5 x 0.5 + 7 = 39.5` | 0.0380 | `42 x 0.038 = 1.595` | 0.848 (`W` sum 35.6) |
| 1v5r occupancy | config | (inference: `1/n`) | `12.2 x w_bar` | up to 1 |

Normalisation does not change ratios inside a task. It sets the absolute task mass, which shrinks when registered sub-losses are not emitted: 35 % of the GT mass is dead (`loss_proj`, radar head) (F-36). (derivation)

### 2.5 Optimizer and log-sigmas (F-27)
- **One AdamW over model and loss parameters** (`TR/:333-341`): `chain(self._model.parameters(), self._loss_fn.parameters())`, `eps = 1e-5`, `lr = 1e-3`, `weight_decay = 0.01` (`RT/:1593-1594`, `R1/:503-504`).
  - The log-sigmas get the same LR and the same decoupled weight decay as the weights (F-27). There is no param group.
- **Muon option.** Parameters with `ndim >= 2` use Muon, all others AdamW (`TR/:345-360`). The 0-d log-sigmas land in the AdamW group (inference).
- **Weight decay** pulls `s` to 0, i.e. `sigma = 1`, by `lr * wd * s = 1e-5 s` per step at peak LR. This is small against Adam's up to about `lr` per step.
- **Not-emitted sub-losses.** A sub-loss that is not emitted has `grad = None`, and AdamW skips it, decay included. So F-27 acts only on emitted sub-losses. (inference from PyTorch AdamW semantics)

### 2.6 Gradient clipping, LR schedule, NaN handling
- **Clipping:** `gradient_clip_val = 1.0` (`RT/:1568`, `R1/:471`). This is Lightning's global-norm clipping over all optimizer parameters, log-sigmas included (DC-T-17).
  - The pre-clip norm is **not logged** by the MM training module (no `on_before_optimizer_step` logging in `TR/`; inference from a grep).
- **Schedule:** `SequentialLR(LinearLR(0.1 -> 1.0, total_iters = int(0.15 E)), cosine to 0.001 lr)` (`RT/:1595-1607`, `R1/:505-517`).
  - **GT:** `E` is the release epoch length, frozen before GT sets its own (`GT/model.py:374-378`). The warmup is 761 steps = 6.1 % of a GT epoch instead of 15 % (F-04, DD-04 §16).
  - **R1:** uses its own epoch length (`R1/:461-467`), so it is not affected.
- **NaN gradients:** after every backward, all gradients are checked. Parameters with non-finite gradients get `grad = None`, and more than `tolerated_nan_gradients_per_epoch = 10` such steps abort the run (`TR/:248-271`, `RT/:1609`). The only trace is a warning line "There are invalid gradients for" (`TR/:266-269`). The count is not logged.
- **`nan_to_num`** on loss values (`SD/fusion_head_loss.py:749,836`) turns a NaN sub-loss into 0. That pushes the sub-loss's `s` down for that step (section 4.3, TL-SIGMA-RUNAWAY).

### 2.7 Auxiliary heads and DN
- **Auxiliary heads** (camera focal heads, radar head) are separate sub-losses with their own sigmas and lower post-UW weights (0.5 / 1.0 vs 1.5).
  - In GT both are off, but the radar head is still registered (mass loss, F-36).
  - In 1v5r they are emitted. Their `W` relative to fusion (1/3 and 2/3) is the only part of their weighting that survives at equilibrium (section 3.3).
- **DN** sub-losses are UW-weighted separately from the matched main losses: `dn_loss_cls`, `dn_loss_bbox` per layer, normalised by the number of positive DN queries (`SD/fusion_head_loss.py:1162-1196`).
  - F-02: `dn_class_average_factor` 0.22 is not forwarded. The cls term is 4.55 times smaller than intended, a constant factor that UW absorbs at equilibrium (section 3.3).
  - F-23: the DN loss ignores `batch_mask` / `valid_frame`.
  - A batch without GT gives DN sub-losses of exactly 0 (`M = max(1, 0)`, empty sum), which drives their sigmas down (inference; rare in driving data).

### 2.8 What is logged (metric names, frequency, availability)
Every `log_every_n_steps` training batches (`XTM/:370-374`), the training module logs three groups.

**Totals and weighted sub-losses (`XTM/:372-373`):**
- `train_total_loss`: the weighted total **including** the regulariser `sum W s`.
- `train_<task>/<sub>/weighted_loss`: `T_i`.

**Additional loss metrics (`UW/:231-240`, `XTM/:374`):**
- per sub-loss: `.../unweighted_loss` (`L_i`), `.../weighted_loss_no_reg` (`W L/(c e^{2s})`) and `.../uncertainty_weight_log_sigma` (`s_i`)
- per task: `train_<task>/weighted_task_loss_no_reg`, `train_<task>/unweighted_task_loss`
- run-wide: `train_unweighted_total_loss`, `train_weighted_total_loss_no_reg`

**Learning rate:** `lr-AdamW`, from `LearningRateMonitor(logging_interval="step")` (`MM/configs/run.py:522`).

Naming and storage details:
- **Names:** prefix `train_` (`xtorch/src/xtorch/training/metric_handling.py:22-49`). Epoch means get the suffix `_epoch` (`XTM/:413-427`) and come from a loss history updated every 100 steps (`TR/:218`).
- **SD task id:** probably `multiviewbox3d_embd` (inference: `BOX_3D_RELEASE_TASK_ID`, `xtorch_common/src/xtorch_common/datasets/alliance/factory.py:65`).
- **CSV:** `CSVLogger(log_dir/"csv", name=...)` writes `csv/<name>/version_<n>/metrics.csv` (`xtorch/src/xtorch/training/runner.py:462-464`).

| | GT | 1v5r (R1) |
|---|---|---|
| `log_every_n_steps` | 250 (`GT/model.py:379`) | 1000 (`R1/:475`) |
| CSV during training | **on** (`GT/model.py:385-390`, with a note on flaky CSV I/O) | off: `enable_csv_logging = pipeline_step.is_evaluate` (`R1/:867`); TensorBoard only |
| Logged per sub-loss | `L`, `T`, no_reg, `s` | same (TensorBoard) |
| Not logged | grad norm, clip factor, NaN-skip count, per-term gradient norms, match counts | same |

Each logged value is the value of **one batch** at `batch_idx % 250 == 0`, not a mean. The tool smooths `L` with a rolling median before computing `q`.

For 1v5r the TensorBoard scalars must be exported, for example to JSONL lines `{"step": ..., "<tag>": value}`, which the parser reads.

---

## 3. Equilibrium analysis

### 3.1 Derivation
For one term `T(s) = W (L e^{-2s}/c + s)` (ignoring `1e-10`):

$$ \frac{\partial T}{\partial s} = W\left(1 - \frac{2L}{c}e^{-2s}\right),\qquad \frac{\partial^2 T}{\partial s^2} = \frac{4WL}{c}e^{-2s} > 0 $$

- `T` is convex in `s` with a unique minimum at `e^{2s*} = 2L/c`, i.e. `s* = 1/2 ln(2L/c)`.
- At the minimum, `q := L e^{-2s}/c = 1/2`.
- With batch noise, the stationary point of the expected objective is `s* = 1/2 ln(2 E[L] / c)`. Adam's moving averages make `s` track a running mean of `L` (inference).
- Inserting `s*`: `T(s*) = (W/2)(1 + ln(2L/c))`. So near equilibrium:

$$ \mathcal L \approx \sum_i \frac{W_i}{2}\ln L_i + \text{const},\qquad \nabla_\theta \mathcal L = \sum_i \frac{W_i}{2 L_i} \nabla_\theta L_i $$

### 3.2 Effective weights at equilibrium
The multiplier on `dL_i/dtheta` at any time is the **effective weight** `eff_i = W_i e^{-2 s_i} / c_i`. At equilibrium `eff_i* = W_i / (2 L_i)`.

**GT examples (derivation, with `W = 0.0405`):**
- `L_cls = 0.6`: `eff* = 0.034`.
- `L_bbox = 1.2`: `eff* = 0.017`.
- A sub-loss twice as large gets half the weight.

**Two corollaries:**
- **Contributions equalise.** Each `eff_i L_i -> W_i/2`, so the share of every no_reg term converges to `W_i / sum_j W_j`. That is 1/16 each in GT, and 75 / 25 % between SD and occupancy in 1v5r.
- **Per-layer sigmas re-weight deep supervision.** The deeper layers usually have lower losses and so get larger weights. This is about 1.3x d3 vs d0 on the synthetic GT log (synthetic). It contradicts the "equal per layer" intent (DC-T-10).

### 3.3 Cancellation of constant factors

**What cancels.** Scaling a sub-loss by `k` shifts `s*` by `1/2 ln k` and leaves `eff* L` and the gradient `W/(2kL) * k grad L` unchanged (DD-04 §15). This cancels at equilibrium:
- `class_loss_weight = 2.0` and `dn_loss_weight`
- the missing `dn_class_average_factor` 0.22 (F-02), with `Δs* = 1/2 ln 4.55 = 0.76`
- the box term normalisers, if constant
- **the type constant `c` itself.** `c = 2` only halves the regression weight while `s` is still at 0.

**What survives.**
- **Non-uniform `W_i`.** In 1v5r, fusion 1.5 vs camera 0.5 vs radar 1.0 inside SD, and the task weights 42 vs 12.2 across tasks. The task weight is **not** cancelled by UW, because it also scales the regulariser.
- **Relative weights inside one sub-loss.** For example x / y 0.5 vs z and size 0.25 vs motion 0.25 inside `loss_bbox` (`SD/definitions.py:628-644`), focal alpha / gamma, and the SmoothL1 beta.
- **The log-loss form:** `1/L` weighting rewards relative, not absolute, improvements.

**What only scales globally.** Uniform scaling of all `W` changes the gradient norm uniformly. This includes `uw_fusion_head_loss_weight` when all emitted sub-losses share it (GT), the normalisation mass, and a single task's weight. AdamW is invariant to that, apart from `eps = 1e-5` and **gradient clipping** (section 3.5, F-36).

### 3.4 Transient and adaptation speed
- **Initial state.** At `s = 0`, `eff = W/c`: classification starts with twice the weight of regression. `q = L/c`, so `L_cls = 2.2` gives `q = 2.2` and `s*` = 0.79.
- **Speed.** Adam moves a parameter by up to about `lr` per step when its gradient has a consistent sign. A gap of `|s - s*| = 0.7` therefore needs at least 700 steps at `lr = 1e-3`, and far more during the warmup (`lr` from `1e-4`).
- **GT with F-04.** The 761-step warmup covers only part of the sigma transient, so the network reaches peak LR while `eff` is still off its equilibrium. With a 15 % warmup (1875 steps) the sigmas are at equilibrium (q within 25 %) by the end of the warmup: 1250-2000 steps on the synthetic reference (synthetic).
- **F-02 fix.** The same speed limit means a fix of F-02 changes training only during the about 760 steps that `s` needs to absorb the factor 4.55 (DD-04 §15).

### 3.5 Interaction with clipping, Adam and weight decay

**Clipping scale factor.** Clipping multiplies the whole gradient by `min(1, 1/||g||)`.
- A **constant** factor cancels in Adam's `m/sqrt(v)`.
- A **time-varying** factor reweights steps against each other: high-norm batches count less (inference).
- When clipping is always active, the absolute loss scale (42, 1.5, 0.649) has no effect on step size. Only the **direction mix** of the gradient remains, i.e. the relative `W_i/(2L_i)` (F-83).

**Log-sigma gradients in the clipped norm.** The log-sigmas are inside the clipped norm. Their gradient is `W(1 - 2q)`.

| | Early, `|1-2q|` up to about 1 | At equilibrium |
|---|---|---|
| GT (`W = 0.04`, 16 sigmas) | `||g_s|| <= sqrt(16) x 0.04 = 0.16` | negligible |
| 1v5r SD (`W` about 1.6, 28 sigmas) | up to about `sqrt(28) x 1.6 x 0.5 = 4.2` | negligible |

In 1v5r the sigma gradients alone can exceed the clip value 1.0 early and shrink every network update. GT is far below the clip value. (derivation)

**Weight decay** biases `s` slightly toward 0. The pull is negligible against the Adam drift, except for sub-losses with long zero phases (F-27).

### 3.6 Worked numbers

| Quantity | GT | 1v5r SD fusion | 1v5r occupancy |
|---|---|---|---|
| `W` per sub-loss | 0.0405 | 1.595 | `12.2 x w_bar` |
| `sum W` (emitted) | 0.649 | 35.6 (whole SD) | 12.2 (if all emitted) |
| no_reg total at equilibrium (`sum W/2`) | 0.324 | 17.8 | 6.1 |
| Share at equilibrium | 1/16 per sub-loss | SD 0.745 | 0.255 |
| `s*` for `L_cls = 0.6` / `L_bbox = 1.2` | 0.09 / 0.09 | same | - |
| `eff*` for `L_cls = 0.6` | 0.034 | 1.33 | - |

`s*` does not depend on `W`. (derivation)

---

## 4. Diagnosing imbalance from logs

### 4.1 Signals
All of these are computed per logged step by `backend/gtdebug_backend/training_logs/analysis.py`.

| Signal | Formula | Healthy | Meaning |
|---|---|---|---|
| Effective weight | `eff = W e^{-2s}/c` | tends to `W/(2L)` | multiplier on `dL/dtheta` |
| Contribution share | `eff L / sum eff L` (= share of `weighted_loss_no_reg`) | tends to `W/sum W` | who drives the update magnitude (loss-scaled proxy, not the gradient share) |
| Equilibrium ratio | `q = L_smooth e^{-2s}/c` | 1/2 (band 0.40-0.625) | whether sigma tracks the loss |
| Equilibrium sigma | `s* = 1/2 ln(2 L_smooth / c)` | `s` close to `s*` | the lag `s - s*` in sigma units; `|s - s*|/lr` is the minimum number of steps to close it |
| Implied fixed weight | `W/(2 L_tail)` | - | fixed weights that reproduce the final UW balance |
| Steps to equilibrium | first step from which `q` stays in the band for 5 logged points | at most about the warmup | transient length |
| Clip fraction | share of steps with `||g|| > clip` | depends | whether absolute weights matter |
| Warmup / epoch | `T_w / E` | 0.15 | F-04 |

### 4.2 Deriving missing quantities
The parser classifies columns by name. When a column is missing, it derives what the algebra allows:
- `s = (weighted - no_reg) / W`, when `s` is not logged but `W` is known.
- `s = 1/2 ln(W L / (c no_reg))`, from no_reg and `L`.
- `L = no_reg c e^{2s} / W`.
- **Constants check:** `W = (weighted - no_reg)/s` (for `|s| > 0.05`) and `c = W / (no_reg e^{2s}/L)` are measured from the logs. They are compared with the profile's `w_task * w_bar` and `c`. A mismatch means the assumed config (task weight, registry, normalisation) is wrong for the run (TL-CONST-MISMATCH).
- Constants are taken, in order, from `training_meta.json`, the profile (GT / 1v5r registry of `SD/task.py:833-913`), the logs, and name rules (heuristic, marked).

### 4.3 Alert catalogue
Every alert carries the observation (numbers), an explanation, a hint, a label (observation / correlation / derived / hypothesis) and references.

#### TL-DOMINANT: a family or sub-loss takes most of the budget
A family (all layers of one kind, or a task) has more than 40 % of `sum eff L` and more than twice its equilibrium share `sum W / total W`; or a single sub-loss has more than 50 % and three times its equilibrium share.

Under working UW this cannot persist. Look for:
- frozen or slow sigmas
- a loss-scale jump (data, noise, normaliser)
- UW switched off

Fallback: fixed weights from the equilibrium table.

#### TL-NOT-AT-EQ: sigmas do not track their losses
Tail `q` is outside [0.25, 1.0].
- `q > 1/2`: the loss is larger than the sigma accounts for. The sigma is held down by a small LR on the sigmas, by being excluded from the optimizer (`TR/:334`), or the loss jumped.
- `q < 1/2`: the loss fell faster than the sigma adapts.

The minimum time to close the gap is `|s - s*|/lr` steps.

#### TL-SIGMA-RUNAWAY: zero-valued sub-losses
A sub-loss is exactly 0 in at least 30 % of logged steps. Causes include no targets, the DN loss without GT, and `nan_to_num`.

With `L = 0` the gradient on `s` is `+W`, so `s` falls every such step and `e^{-2s}` grows. Only weight decay opposes it.

Fixes:
- emit the sub-loss only with targets
- clamp `s`
- share sigmas

#### TL-EFFW-SPREAD: effective weights span more than 20x
This is the log-loss property: small sub-losses get large multipliers whatever their importance. Compare with the intended design weights.

#### TL-DEEP-SUPERVISION: deeper layers get larger weights
The effective weight increases monotonically with the layer index for a loss kind. This is the expected result of per-layer sigmas. If unwanted, use one sigma per loss type (DC-T-10 option 2).

#### TL-DN-RATIO: DN vs main classification weight
Reports `eff(dn_cls)/eff(cls)` per layer. Under UW the F-02 factor is not visible here at equilibrium. Use the steps-to-equilibrium column to see the transient.

#### TL-UW-MASS: registered vs emitted sub-losses
The emitted `w_bar` mass is below 1 (GT 0.649, 1v5r SD 0.848). It acts as a global scale, through clipping and `eps` only (F-36).

#### TL-TASK-BALANCE: cross-task shares
Reports each task's tail share against its equilibrium share `sum W_task / sum W`. Task weights survive UW, so these shares are the real SD : occupancy priority (F-83).

#### TL-CONST-MISMATCH: profile constants contradict the logs
`W` measured from the logs differs by more than 10 % from `w_task * w_bar` of the selected profile. Choose another profile or add `training_meta.json`.

#### TL-WARMUP-SHORT: warmup much shorter than intended
The detected warmup is below 60 % of the expected fraction (0.15) of an epoch. The warmup is detected by a linear fit to the rising LR points, bracketed by the log interval.

For GT this is F-04: `int(0.15 x 5078) = 761` steps, 6.1 % of a 12,500-step epoch. Spikes within half an epoch after the warmup are reported as a correlation.

#### TL-LR-END: cosine does not reach eta_min
`final lr / peak` is above 5x `min_lr_ratio`. `T_0` ignores the warmup offset (F-04), which is negligible unless the run stopped early.

#### TL-LR-RESTART: LR rises after the peak
A resumed run or a different scheduler. Check the `version_N` folders.

#### TL-CLIP-ALWAYS: clipping active in at least 90 % of steps
The absolute scales (task weights, UW mass) set only the direction, not the step size (F-83, DC-T-17).

Options:
- re-derive task weights from gradient shares
- set the clip value relative to the median norm
- rescale `W` so that `sum W` is of order 1

#### TL-CLIP-OFTEN: clipping active in 30-90 % of steps
The global loss scale partly matters. Compare warmup and late phases.

#### TL-CLIP-UNOBSERVED: no gradient-norm column
The default MM logs do not contain the gradient norm. Log the pre-clip norm in `on_before_optimizer_step`, for example with Lightning's `grad_norm` utility (`grad_2.0_norm_total`, DC-T-17 option 1).

#### TL-NAN: non-finite values or NaN-gradient skips
Counts come from logged non-finite values, NaN counter columns and "There are invalid gradients for" lines in text logs. More than 10 skips per epoch abort the run (`TR/:267-268`).

#### TL-DIVERGE: the total loss rises far above its minimum
Under UW a rising total can also come from rising sigmas (the regulariser `W s`). Compare with the unweighted losses.

#### TL-SPIKES: spikes in the total loss
A spike is a log-value more than 6 robust sigmas and 1.5x above the centred rolling median. Single-batch outliers are expected at a sampled log interval; clusters after the warmup point to LR or clipping.

#### TL-RISING: sub-losses rising in the second half
UW may trade them off: their `s` rises and their weight falls. Check `q` and the correlations.

#### TL-PLATEAU: flat total in the last quarter
Expected at the end of a cosine schedule. Earlier, it points to an LR that decays too early.

#### TL-CONFLICT: anti-correlated sub-losses
Pearson correlation below -0.3 of consecutive changes of `log L`. This is a candidate gradient conflict (correlation, not proof). Confirm with gradient cosines on the shared trunk (owner's tool `LossGradProbe`). If confirmed, try PCGrad or CAGrad.

#### TL-NO-SUBLOSSES: no per-sub-loss columns
Neither the UW layout nor `loss/<name>` / `<name>_loss` columns were found. Only totals, LR and gradient norm are analysed.

### 4.4 Pitfalls
- **Logged values are single-batch samples.** They are not means. `q` uses a rolling median of `L`, and spikes are judged against a centred median.
- **`train_total_loss` includes `sum W s`.** It can be negative and can fall only because the sigmas fall.
- **`weighted_total_loss_no_reg` tends to `sum W / 2`.** It is an equilibrium indicator, not a quality metric.
- **Compare runs on the unweighted `L_i`,** especially across configs with different `W`.
- **The contribution share is a loss-scaled proxy.** True gradient shares need per-term gradient norms, which are not logged.
- **Resumed runs produce several `version_N` folders.** The parser merges them by step, and later values win.
- **Coarse LR logging.** At a 250-step interval, a 761-step warmup has only 4 rising points. The warmup estimate is a fit, reported with its bracket.

---

## 5. Alternatives
All are training-time only, so they are **neutral for QNN / ONNX export** of 1v5r.

| Method | Idea | Cost | GT | 1v5r | Notes |
|---|---|---|---|---|---|
| **Implemented:** Kendall UW per sub-loss + per-task normalisation | `W(L e^{-2s}/c + s)` | 1 scalar per sub-loss | works; log-loss weighting | works across tasks | sections 2-3 |
| Fixed weights from the equilibrium | freeze `w_i = W_i / (2 L_i^{tail})` from a UW run | none | **try**: reproducible, no sigma noise or transient | possible per task | the "implied fixed weight" column; equal to UW's end state without dynamics |
| UW with one shared sigma per loss type | 4 sigmas (cls, bbox, dn_cls, dn_bbox) shared over layers | naming change in `SD/task.py:833-913` | **try** | **try** inside SD | restores equal per-layer deep supervision; DC-T-10 option 2 |
| UW per task, fixed intra-task weights | sigma per task, design weights inside | small | - | **try** | intra-task design (2.0, 0.22) becomes effective again |
| Loss-scale normalisation | divide each `L_i` by a detached EMA of itself | trivial | possible | possible | equivalent to UW at equilibrium without a transient or regulariser |
| UW with positive regulariser | `ln(1 + sigma^2)` (Liebel & Koerner 2018) or clamped `s` | trivial | fixes TL-SIGMA-RUNAWAY | same | bounded weights |
| GradNorm (Chen et al., ICML 2018) | learn weights so gradient norms on a shared layer match target rates | 1 extra gradient per task on one layer | heavy for 16 sub-losses | per task: feasible | needs a chosen shared layer |
| DWA (Liu et al., CVPR 2019) | weights from loss-ratio rates `L(t-1)/L(t-2)` with temperature | trivial | possible | possible | heuristic; noisy with single-batch values |
| PCGrad (Yu et al., NeurIPS 2020) | project conflicting task gradients | T backward passes | not needed (single task) | only SD vs occupancy, if conflicts are shown | needs a gradient-cosine probe first |
| CAGrad (Liu et al., NeurIPS 2021) | conflict-averse update in a ball around the mean gradient | T backward passes + small QP | - | as PCGrad | better convergence guarantees |
| IMTL (Liu et al., ICLR 2021) | closed-form weights with equal projections of the gradient plus loss-scale learning | T backward passes | - | candidate | scale-invariant like UW, plus gradient balance |
| Aligned-MTL (Senushkin et al., CVPR 2023) | align the gradient matrix (condition number) | T backward passes + SVD of a T x T matrix | - | candidate | stable for few tasks |
| Nash-MTL (Navon et al., ICML 2022) | bargaining solution over task gradients | T backward passes + solver | - | candidate | costlier |

The gradient-based methods (GradNorm, PCGrad, CAGrad, IMTL, Aligned-MTL, Nash-MTL) need per-task gradients on the shared parameters:
- **Cost:** compute and memory scale with the number of tasks, so they are sensible for 2 tasks (1v5r) and not for 16-28 SD sub-losses.
- **Risk:** interaction with clipping and with the DDP static graph (`MM/train.py:119-122`): several backward passes per step need care (inference).

---

## 6. Recommendations and experiments

### 6.1 GT (offline, quality first)

| # | Change | Expected effect (hypothesis) | Cost | Risk | Experiment | Observe in the workbench |
|---|---|---|---|---|---|---|
| G1 | Log the pre-clip gradient norm and the NaN-skip count (`on_before_optimizer_step`) | makes F-36 and DC-T-17 decidable | trivial | none | one run | clip fraction (TL-CLIP-*) |
| G2 | Fix F-04: warmup from the GT epoch length (`GT/model.py:374-378`, scheduler built after the override) | sigmas reach equilibrium within the warmup; fewer early spikes; slightly better early loss | trivial | low | 2 seeds, A/B; early-loss AUC, spike count, final manual-label metrics | TL-WARMUP-SHORT gone; steps-to-equilibrium below the warmup |
| G3 | One sigma per loss type, shared over layers | equal-per-layer deep supervision; deep-layer over-weighting removed | small (`SD/task.py:833-913` plus a shared sigma id) | medium: changes balance | A/B vs baseline; per-layer error, mAP or recall on manual labels | TL-DEEP-SUPERVISION gone; per-layer `L` curves |
| G4 | Fixed weights `W_i/(2 L_i^{tail})` from a baseline UW run | same final balance without transient and sigma noise; reproducible | trivial | low | A/B; final metrics and run-to-run variance | the equilibrium table's "implied fixed weight" column |
| G5 | Exclude log-sigmas (and norms, biases, reference points) from weight decay (F-27) | small; cleaner equilibrium | param groups in `TR/:326-341` | low | as part of G3 or G4 | tail `q` closer to 0.5 |
| G6 | Normalise over emitted sub-losses or drop the dead registrations (F-36) | global scale only; matters only if clipping is often active | trivial | low | only after G1 shows the clip fraction | TL-UW-MASS |
| G7 | Fix F-02 (forward 0.22) | transient only (about 760 steps) | trivial | none | no separate experiment; bundle with G2 | steps-to-equilibrium of `dn_loss_cls` |

Order: G1 first (it is free and decides G6), then G2, then G3 or G4 as the real balancing experiment.

### 6.2 1v5r (online, latency-bound; all items are training-only and export-neutral)

| # | Change | Expected effect (hypothesis) | Cost | Risk | Experiment | Observe |
|---|---|---|---|---|---|---|
| V1 | Enable CSV logging in training or export TensorBoard to JSONL; log the gradient norm | the tool becomes usable for R1 | trivial | CSV I/O flakiness (`GT/model.py:385-389`) | - | all panels |
| V2 | Verify F-83: if clipping is active nearly always, rescale task weights by a common factor (for example 42 -> 1, 12.2 -> 0.29) **or** set the clip value relative to the median norm | same direction mix, better-conditioned step sizes; re-tune LR | trivial | changes the effective LR | A/B on SD mAP and occupancy IoU | TL-CLIP-ALWAYS; task shares |
| V3 | Clip the model parameters only, not the log-sigmas | early updates no longer shrunk by sigma gradients (section 3.5) | small | low | A/B; early loss | clip fraction in the first epoch |
| V4 | UW per task (SD, occupancy) with fixed intra-task weights, or one sigma per loss type inside SD | intra-SD design weights (fusion vs camera vs radar, 2.0, 0.22) effective again | small | medium | A/B | TL-EFFW-SPREAD, TL-DEEP-SUPERVISION |
| V5 | Emit `camera_head_*_centerness` only with targets, or clamp `s >= -2` | no runaway sigma | trivial | low | - | TL-SIGMA-RUNAWAY |
| V6 | PCGrad or CAGrad for SD vs occupancy, only if a gradient-cosine probe (owner's tool `LossGradProbe`) shows a persistent negative cosine | resolves the conflict | 2 backward passes per step | DDP static graph, clipping | A/B | TL-CONFLICT, owner's tool `loss_interactions` |

---

## 7. Owner's tool vs this tool
The owner's tool reads Azure ML runs. Its loss analyses are under `backend/src/model_forensic/analysis/`. It is read here as a tool, not as a source of truth about the model.

| Topic | Owner's tool | This tool (Training & Loss) |
|---|---|---|
| Metric names | `domain/naming.py:1-60` maps the same UW layout (`.../d3_loss_cls/unweighted_loss` -> `train/uloss/cls[layer=3]`, `.../uncertainty_weight_log_sigma` -> `task_log_sigma`) | same layout parsed from Lightning CSV / JSONL; also generic `loss/<x>`, LR, grad norm, NaN counters, text-log NaN warnings |
| UW weights | `plugins/heads.py:661-790` `task_weighting`: effective weight `exp(-2 log sigma)` share; its limitation states that constant weights are ignored (`:674`) | `eff = W e^{-2s}/c` with `c` and `W = w_task * w_bar` from the `SD/task.py` registry and normalisation (`UW/:280-306`), checked against the logs (`W = (weighted - no_reg)/s`) |
| "Giving up" / "self-muted" | `heads.py:738-746`: `Δ log sigma >= 0.5` with less than 5 % loss progress is flagged as giving up (severity high); `plugins/study.py:196-205` flags self-muted families | the `q` test: a sigma rising from 0 to `1/2 ln(2L/c)` while `L` is flat is the **normal** approach to equilibrium (for example `L_cls` 2 gives `s*` 0.69). The owner's rule flags it (inference from reading the rule); this tool reports it as "at equilibrium" |
| Loss shares | `plugins/loss_forensics.py:65-111` (final shares of logged components; dominant at 70 %), `study.py` ledger (raw / weighted / no_reg shares, sigma range, DN/main) | shares compared with the **equilibrium share** `W/sum W` (the no_reg share tends to it by construction, so a no_reg ledger mostly reproduces the config weights) |
| Dynamics | `training_dynamics.py` (divergence, spikes, oscillation, plateau, overfitting), `loss_questions.py`, `loss_dynamics.py` (LR schedule vs learning, warmup end at 95 % of peak) | divergence, spikes, plateau, rising terms; warmup fit vs **epoch length** and the F-04 prediction `int(0.15 x E_release)` |
| Gradients | `LossGradProbe` / `loss_interactions` (`heads.py:7,506-528`): per-term gradient norms and cosines from its instrumentation kit | not available from default logs; Δlog-L correlation as a proxy (TL-CONFLICT); clipping fraction and scale when the grad norm is logged |
| Model-specific | generic | GT / 1v5r profiles, F-02 / F-04 / F-27 / F-36 / F-83 alerts, registered vs emitted mass, deep-supervision weighting, zero-sub-loss runaway, implied fixed weights |

**What this tool adds:** the exact UW algebra of this codebase (`c`, `W`, normalisation, regulariser inside the weight), the equilibrium test, derivation of missing quantities and the constants check, config-aware alerts tied to the findings, and GT vs 1v5r recommendations.

**What the owner's tool has beyond this one:** gradient probes, eval / loss decoupling, Azure ML connectivity, run-vs-baseline comparisons. Use it to confirm TL-CONFLICT and TL-CLIP-* hypotheses.

---

## 8. References
- **Kendall, Gal, Cipolla**, "Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics", CVPR 2018.
- **Liebel, Koerner**, "Auxiliary Tasks in Multi-task Learning", 2018 (the `ln(1 + sigma^2)` regulariser).
- **Chen et al.**, "GradNorm", ICML 2018.
- **Liu, Johns, Davison**, "End-to-End Multi-Task Learning with Attention" (DWA), CVPR 2019.
- **Yu et al.**, "Gradient Surgery for Multi-Task Learning" (PCGrad), NeurIPS 2020.
- **Liu et al.**, "Conflict-Averse Gradient Descent for Multi-task Learning" (CAGrad), NeurIPS 2021.
- **Liu et al.**, "Towards Impartial Multi-task Learning" (IMTL), ICLR 2021.
- **Senushkin et al.**, "Independent Component Alignment for Multi-Task Learning" (Aligned-MTL), CVPR 2023.
- **Navon et al.**, "Multi-Task Learning as a Bargaining Game" (Nash-MTL), ICML 2022.
- **Workspace:**
  - `docs/design_study/training/README.md` (DC-T-10, DC-T-17)
  - `docs/ground_truth/deep_dives/DD-04_math_appendix.md` §15-16
  - `docs/ground_truth/06_training_and_losses.md` §6, §8
  - `docs/ground_truth/11_findings.md`
