# R-5 Weight EMA, saved beside the raw weights in every training

Status and result: [README.md](README.md) of this folder. Class: training infrastructure; S (one callback), no training of its own; certainty: mechanism high, size low. **Full replacement of 2026-12-28 (verdict).**
Changed against the first version: expected size lowered; the no-training check replaced; concrete build; it is no longer "a lever" but a property of every run.

## Plan
- **Problem and mechanism (code).** 5 epochs on a cosine schedule (`SDT/model.py:198`), noisy auto labels, Hungarian matching: the last weights carry step noise. No averaged weights exist in the multimodal path (grep: only `xtorch_usecases/src/xtorch_usecases/ics/hod/training_ssl.py:208`).
- **Evidence.** [read in a paper by the study] DINO 50.4 to 50.7 AP with EMA, COCO, 24 epochs ([OD-DETR](https://ar5iv.labs.arxiv.org/html/2406.05791)). One clean pair, 2D. [H] for a 3D temporal detector with our label noise: small, possibly inside seed noise. A second possible benefit [H]: less run-to-run noise, which helps every later comparison.
- **Change.** A callback keeps an exponential average of all floating-point weights during training and writes it as a second checkpoint file per epoch, in the same folder and the same format as the normal one, so the unchanged evaluation stage can read it. Key `training_config.weight_ema_decay: float | None = None` (None = no callback, no file, today's behaviour). Files: new `MM/callbacks/weight_ema.py`; one registration in `MultiModalRunConfig.callbacks` (`MM/configs/run.py`); one field in `MultiModalTrainingConfig` (`MM/configs/train.py:47`).
- **Update rule.** `ema = d_t * ema + (1 - d_t) * w` after every optimiser step, `d_t = min(decay, (1 + t) / (10 + t))` (t = steps done, so the start is not biased to the initial weights). Integer and boolean buffers and BatchNorm statistics are copied, not averaged. The raw model is never changed.
- **Decay.** One value, written down before the run, no sweep: horizon `1 / (1 - decay)` about 2 % of the total step count of the run. Provisional design value; the owner may set another one before the run, not after.
- **Effect on 1v5r and on GT; export.** Identical for both. Float model: no risk. 1v5r: the convert / QAT step must start from the EMA file as a whole (weights and BatchNorm statistics from the same file); one check on the convert step before an EMA model is ever released. The learned loss weights (log-sigmas) are averaged too; they are not used at inference.
- **Cheapest test (no training).** Evaluate every saved epoch checkpoint of the existing baseline run (`MM/evaluate_multi_ckpt.py`; one checkpoint per epoch exists, `MM/configs/run.py:626-636`). If the score of the last two epochs differs by less than the sequence interval and rises monotonically, late noise is small and EMA has little to win. This does not kill EMA (it costs nothing to keep); it sets the expectation. **Not a valid test:** averaging epoch checkpoints by hand.
- **Experiment.** Training T-A: baseline config, new seed, EMA on. Compare raw and EMA weights of the same epoch of the same run: evil F1 at 1 m, project mAP, by range band. Failure sign: EMA worse than raw at the last epoch (decay too long for the run, or BatchNorm statistics not taken from the EMA file).

## Prediction (write before the test)
EMA is at least as good as raw at the last epoch and clearly better at the earlier epochs. At the last epoch the difference is small and may lie inside the sequence interval; then EMA stays on as a default but is reported as "no effect".

## Results
| Date | Config, checkpoint | Score, distance, range | Result with interval | Decision |
|---|---|---|---|---|

## Prompt for Copilot (Terra)
P1 is the whole plan. Review by Claude before the first training that uses it.

```text
ROLE AND GOAL
You add an optional training callback that keeps an exponential moving average (EMA) of the model weights and saves it as
an extra checkpoint file. It matters because it gives a second, smoother model from every training at no extra cost, and
lets us compare raw and averaged weights of the same run.

READ FIRST
- GT_Research_Workspace: AGENTS.md, PROJECT_RULES.md (section 4), worklog/HANDOVER_TARGET.md,
  docs/improvement_plans/configs/1v5r_release/R-5_weight_averaging.md, integration_package/changesets/_template/*.
- Reference (read-only), MM = xtorch_usecases/src/xtorch_usecases/multimodal/ :
  MM/configs/run.py (class MultiModalRunConfig, method callbacks(self, pipeline_step)), MM/configs/train.py
  (class MultiModalTrainingConfig), MM/merge_checkpoints.py (function _save_lightning_checkpoint: how a
  Lightning-compatible checkpoint file with only weights is written), MM/callbacks/ (existing callbacks, style),
  MM/evaluate_multi_ckpt.py (how a checkpoint file is chosen for evaluation).

FACTS (verify)
- Training uses pytorch_lightning. MultiModalRunConfig.callbacks builds the list; it contains a ModelCheckpoint with
  save_last=True, save_top_k=-1, save_weights_only=True, save_on_train_epoch_end=True, dirpath=checkpoint_path.
- There is no weight averaging anywhere in MM.
- CHECK FIRST: the installed pytorch_lightning version, and whether pytorch_lightning.callbacks has a class named
  WeightAveraging or EMAWeightAveraging. Report what you find. Use the own class below in any case (it must write a
  separate file and must not swap weights at the end); mention the built-in one in the report as a later option.

TASK (new change set integration_package/changesets/weight_ema/ from _template; decision record needed for the two edits)
1. New file MM/callbacks/weight_ema.py:
       class WeightEma(pytorch_lightning.Callback):
           def __init__(self, decay: float, dirpath: str | Path, warmup: bool = True) -> None
               # ValueError unless 0.0 < decay < 1.0
           def on_fit_start(self, trainer, pl_module) -> None
               # self._ema = {k: v.detach().clone() for k, v in pl_module.state_dict().items()}; self._steps = 0
           def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None
               # d = min(decay, (1 + steps) / (10 + steps)) if warmup else decay
               # with torch.no_grad(): for k, v in pl_module.state_dict().items():
               #     if v.dtype.is_floating_point and k is not a BatchNorm running statistic:
               #         self._ema[k].mul_(d).add_(v.detach(), alpha=1 - d)
               #     else: self._ema[k].copy_(v)
               # steps += 1
               # A key is a BatchNorm statistic if it ends with "running_mean", "running_var" or "num_batches_tracked".
           def on_train_epoch_end(self, trainer, pl_module) -> None
               # only if trainer.is_global_zero: write {"state_dict": self._ema, plus the same top-level keys
               # _save_lightning_checkpoint writes} to dirpath / f"ema-epoch={trainer.current_epoch}.ckpt",
               # and copy it to dirpath / "ema-last.ckpt".
           @property
           def ema_state_dict(self) -> dict[str, torch.Tensor]
   Structured log line once per epoch: file written, decay, steps.
2. MM/configs/train.py, MultiModalTrainingConfig: add  weight_ema_decay: float | None = None  with a docstring line.
3. MM/configs/run.py, MultiModalRunConfig.callbacks: after the ModelCheckpoint is appended, and only for the training
   pipeline step, append WeightEma(decay=..., dirpath=checkpoint_path) if training_config.weight_ema_decay is not None.
   CHECK FIRST the exact attribute path from the run config to the training config and the name of the training step.

TESTS TO WRITE FIRST (new file under the reference test tree beside the other MM callback tests; CHECK FIRST where they live)
T1 arithmetic: module = torch.nn.Linear(1, 1, bias=False) with weight 0.0; WeightEma(decay=0.5, warmup=False);
   call on_fit_start; set weight to 1.0, call on_train_batch_end -> ema weight 0.5; set weight to 3.0, call again -> 1.75.
T2 warm-up: decay=0.999, warmup=True, weight 0.0 at start, then 1.0: after the first call d = 1/10, ema = 0.9.
T3 buffers: module with a BatchNorm1d; after one forward in train mode and one callback step, ema running_mean equals
   the module's running_mean exactly, and num_batches_tracked is equal.
T4 raw model untouched: the module's state_dict before and after a callback step is equal.
T5 file: on_train_epoch_end with a stub trainer (is_global_zero=True, current_epoch=2) writes ema-epoch=2.ckpt and
   ema-last.ckpt into tmp_path; torch.load gives a dict with "state_dict" whose keys equal the module's state_dict keys;
   module.load_state_dict(that, strict=True) works.
T6 off switch: with weight_ema_decay None the list from MultiModalRunConfig.callbacks contains no WeightEma (use the
   smallest existing config fixture; CHECK FIRST which test already builds this list).
T7 bad value: WeightEma(decay=1.0, ...) raises ValueError.

ACCEPTANCE
- pytest on the new file and on the existing tests that build the callback list: all pass, no existing test edited.
- A two-epoch smoke training on the synthetic or smallest available training fixture (the one the handover names) with
  weight_ema_decay set: the checkpoint folder holds the normal files and ema-epoch=0.ckpt, ema-epoch=1.ckpt, ema-last.ckpt;
  the evaluation stage accepts ema-last.ckpt without a code change. With the key None the folder content and the final
  raw weights are identical to a run of the unpatched code with the same seed (report how you compared).
- Report: Lightning version, files, test output, the folder listing, the decay used.

DO NOT
- Do not swap EMA weights into the model, do not change what last.ckpt contains, do not change the optimiser or schedule,
  do not pick a decay by trying several. No edit of existing tests. Reference read-only; deliver the change set only.
- No real data or names in tests. The 340 TEST sequences are never used for training.

STOP AND ASK WHEN
- MultiModalRunConfig.callbacks or MultiModalTrainingConfig is not found or the checkpoint folder is not available there;
- training runs on several GPUs and the per-rank state dicts are not identical (do not invent a sync);
- the evaluation stage cannot read a file with only "state_dict"; a test fails twice; a fourth file must be touched.
```
