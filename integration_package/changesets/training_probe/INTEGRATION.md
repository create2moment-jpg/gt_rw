# Training probe in `gt_workbench/`

| | |
|---|---|
| Change set | `training_probe` |
| Version | 0.1.0 |
| Kind | additive: new files below `gt_workbench/` only (`gtdebug_capture/probe/` + launcher + TOML + doc); no existing file changes |
| Depends on | `capture_adapter` applied (`gt_workbench/gtdebug_capture/`, `gt_workbench/gtdebug.toml`) |
| Decision record | none needed (additive) |
| Approved by / date | |
| Applied on / baseline | |

## Purpose
See the learning process of a long multi-GPU GT training run in the workbench (design
`docs/architecture/SETTINGS_DIAGNOSTICS_TRAINING_PROBE_DESIGN.md` §W27, feature page `features/training_timeline.md`):
a fixed probe set evaluated in eval mode on rank 0 every N steps / at checkpoints, one standard capture bundle per
probe step, a per-run index, optional training-batch snapshots (Hungarian assignment per layer and DN queries the
loss saw, no extra forward).

## What changes in the project
| Target | Kind | Notes |
|---|---|---|
| `gt_workbench/gtdebug_capture/probe/*.py` | add | the callback, controller, scheduler, state guard, runner, index, cost model, equivalence checks |
| `gt_workbench/gt_workbench_train_probe.py` | add | launcher: registers the callback, then calls `multimodal/train.py`'s `main()` unchanged |
| `gt_workbench/training_probe.toml` | add | probe settings; `enabled = false` |
| `gt_workbench/TRAINING_PROBE.md` | add | how to use it |

The full file list with hashes is in `patches/training_probe.manifest.json` after the build.

## How it reaches the training config (no edit of a reference file)
- `TrainerConfig.callbacks: dict[str, Any]` is the reference's config-driven callback table
  (`xtorch/src/xtorch/training/trainer_config.py:180-215`): `to_kwargs()` instantiates every entry through
  `CallbackConfigParser.load_objects` (`xtorch/config/parser/parser.py:75-93`), and custom classes must be registered
  with `CallbackRegistry.register_class` before (`xtorch/config/registry/callback_registry.py:29-66`). The launcher
  does that registration, then runs `xtorch_usecases.multimodal.train.main` (`multimodal/train.py:53`) unchanged.
- The flag: the callback exists only with `--overrides trainer.callbacks.GtWorkbenchProbe.config_file=<toml>` (CLI
  dotlist, `xtorch_common/config/config_manager.py:313-320`), and it probes only with `enabled = true`.
- `config.setup_callbacks_for_pipeline_step` (`multimodal/configs/run.py:664-671`) still adds the usual callbacks
  (ModelCheckpoint, NonFiniteStateGuard, ...); the probe only reads `trainer.checkpoint_callbacks` paths.

## Touch points with the GT code (read-only)
- `MultiModalUseCaseTrainingModule` (`multimodal/modules/training.py:174`): `_model(batch, state)` (the same call as
  `forward_temporal`, `:493-502`), `_get_initial_temporal_state(1)` (`:416-430`), `tasks`, `_config.enable_temporal_training`,
  the batch-transfer hooks (`:569-577`). The training state `_previous_state` / `_sequence_index` is never touched.
- Capture hooks / frame records: the `capture_adapter` code (`hooks.py`, `run_capture.py` helpers).
- Batch snapshot: a forward hook on `FusionHeadLoss` (`SD/fusion_head_loss.py:162`) calling its own
  `_prepare_gt_matching_context` and `_project_and_match_decoder_layers` on detached inputs (`:282-447`).
- Checkpoint paths: `ModelCheckpoint._last_checkpoint_saved` / `last_model_path` (Lightning).

Upstream risk: if `_model`, `_get_initial_temporal_state` or the `FusionHeadLoss` helpers are renamed, the probe fails,
logs the error, and disables itself after 3 failures; training is not affected.

## Dependencies
None beyond the model environment (torch, pytorch_lightning 2.x, the reference packages). Python 3.11+.

## Validation (GPU machine; T0-T5 also in `features/training_timeline.md`)
1. **Import / registration:** `python -B -c "from gtdebug_capture.probe import register; print(register())"`.
2. **Toy equivalence (T1):** `python -B -m gtdebug_capture.probe.equivalence toy --steps 60 --every 7` and with
   `--devices 2 --strategy ddp`: exit 0 (losses and final state bit-identical with and without the probe).
3. **Smoke run:** a short training (`trainer.max_steps=300`, `every_n_steps=100`, `on_checkpoint=true`) through the
   launcher on 2 GPUs: 3+ probe bundles, `_trainprobe/<id>/index.json` with `seconds` / `bytes`, no failures; open the
   bundles in the workbench (Training timeline tab, Overview).
4. **Real-run equivalence (T2):** two runs with the same seed and `trainer.deterministic=True`, probe off / on
   (`every_n_steps=50`), then `python -B -m gtdebug_capture.probe.equivalence compare --metrics A/metrics.csv
   B/metrics.csv --ckpt A/last.ckpt B/last.ckpt`: exit 0.
5. **Failure isolation:** set `config_name` to a wrong name: training runs on, the log shows the probe failure 3 times
   and "training probe disabled".
6. **No writes in the project:** `py -I -B tools\integrity\integrity.py verify` lists exactly the added files.

## Rollback
`git apply -R <WS>\integration_package\patches\training_probe.patch` from the project root. Probe bundles in the
output root are not touched; delete them separately.

## Note on rebuilding `capture_adapter`
`capture_adapter` ships the whole `adapters/capture/gtdebug_capture` folder, so a rebuild of it after this change
set would also contain `probe/`. Apply only one of the two for `probe/` (or add `exclude = ["probe/*"]` to
`capture_adapter` when both are kept separate).
