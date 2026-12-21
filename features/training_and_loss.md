# Training & Loss (loss balancing) ✅

## What it answers
Questions about how the sub-losses of a training run are balanced:
- Is the uncertainty weighting (UW) at its equilibrium?
- Which sub-loss or family drives the update?
- What are the effective weights, and are any sigmas running away?
- Is the LR warmup sized for the epoch (F-04)?
- Is gradient clipping always on (F-83)?
- Are there NaN steps, spikes, plateaus or anti-correlated sub-losses?

The reasoning behind every panel is in `docs/research/loss_balancing_study.md`.

## How to use
1. Put a training-log folder under `artifacts/training/<name>/`. Any of these works:
   - Lightning's `csv/<exp>/version_N/metrics.csv` (several versions are merged)
   - any `*.csv` / `*.jsonl` with a step column
   - optional: text logs, which are scanned for NaN-gradient warnings
   - optional: `training_meta.json` with `profile`, `task_weights`, `post_uw_weights`, `loss_types`, `trainer.{epoch_length, gradient_clip_val, warmup_iters, release_epoch_length, ...}`

   Or generate examples:
   ```powershell
   py -3.13 -I -B tools\synth\make_synthetic_training_log.py          # gt_reference, gt_short_warmup, gt_imbalance, r1v5r_reference
   py -3.13 -I -B tools\synth\make_synthetic_training_log.py --list
   ```
2. Start the backend and open the **Training & Loss** tab (`#/training`).
3. Pick a log and a profile:
   - **auto**: 1v5r when camera/radar-head sub-losses or an occupancy task are present
   - **GT**: `w_bar = 1.5/37`, task weight 1
   - **1v5r**: SD task weight 42 over a weight sum of 39.5, occupancy 12.2
4. Filter by family (`loss_cls`, `dn_loss_bbox`, `camera_head`, ...) and layer. Toggle the log y axis.

**Panels:**
- Run summary
- **Alerts**: severity, label, observation, explanation, hint, findings refs, and a **study ›** button that shows the matching section of the study doc inline
- Sub-losses `L`
- Log-sigma `s` vs `s* = ½ ln(2L/c)`
- Effective weight `W·e^{-2s}/c`
- Contribution share per family vs equilibrium share
- Equilibrium ratio `q` with the band around 1/2
- Equilibrium table: `c`, `W`, `L`, `s`, `s*`, `q`, eff, share, implied fixed weight, steps to equilibrium
- LR schedule with warmup and epoch markers (F-04)
- Gradient norm with the clip line
- Totals
- Correlation heatmap of Δlog L
- Task balance and constants check

The **Study doc** button opens the document's table of contents.

**Routes** (GET, JSON):

| Route | Returns |
|---|---|
| `/api/x/training/logs` | the log folders |
| `/api/x/training/logs/<name>` | summary and column classification |
| `/api/x/training/logs/<name>/series?cols=a,b&max_points=` | raw columns |
| `/api/x/training/logs/<name>/analysis?profile=auto\|gt\|1v5r&max_points=&smooth=` | the analysis |
| `/api/x/training/doc[?section=<slug or alert id>]` | study-doc sections |

## Limits
- **Logged values are single-batch samples** taken every `log_every_n_steps`: 250 in GT, 1000 in 1v5r. `q` uses a rolling median, and the warmup is a fit bracketed by the log interval.
- **The contribution share is a loss-scaled proxy.** Real gradient shares and conflicts need per-term gradient norms or cosines, for example from the owner's tool's probe kit.
- **The gradient norm and NaN-skip count are not logged** by the MM training module. Clipping panels need an instrumented run.
- **1v5r (R1) does not write CSV during training.** Export TensorBoard scalars to JSONL first.
- **Occupancy post-UW weights are not reproduced.** The tool assumes `1/n`; set them in `training_meta.json`. The constants check flags a mismatch when `weighted_loss`, `no_reg` and `s` are logged.
- **Synthetic logs are simulated** and say nothing about the real model.

## Related
- Code:
  - `backend/gtdebug_backend/ext/training.py`
  - `backend/gtdebug_backend/training_logs/` (`parser.py`, `analysis.py`; the loss profiles are in `integrations/gtwb_integ_ref/training_profiles.py`)
  - `frontend/js/tabs/ext/training.js`, `training_chart.js`, `training_logic.js`
- Tools: `tools/synth/make_synthetic_training_log.py`
- Tests:
  - `tests/backend/test_training.py`, `tests/backend/test_training_api.py`
  - `tests/frontend/test_training.js`
- Docs and records:
  - `docs/research/loss_balancing_study.md`
  - DC-T-10, DC-T-17
  - DD-04 §15-16
  - F-02, F-04, F-27, F-36, F-83
