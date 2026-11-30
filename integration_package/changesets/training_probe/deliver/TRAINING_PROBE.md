# gt_workbench: training probe

`GtWorkbenchProbe` is a Lightning callback that shows the learning process of a training run in the GT Research
Workbench (Training timeline tab). Every N optimizer steps and at each checkpoint, global rank 0 runs a small
fixed probe set (20-50 frames plus warm-up frames for the temporal memory) through the model in eval mode and
writes one capture bundle per probe step, plus an index per training run. Training numerics are not changed.

It is off by default and changes no file of this project. Delete `gt_workbench/gtdebug_capture/probe/`,
`gt_workbench_train_probe.py`, `training_probe.toml` and this file to remove it.

## Use (GPU machine, model environment, `PYTHONPATH` as in `README.md`, run from outside the project)

1. Edit `gt_workbench/training_probe.toml`: `enabled = true`, the probe split / frames, `every_n_steps`.
2. Start training through the launcher (same arguments as `multimodal/train.py`), naming the callback:

```bash
python -B -m gt_workbench_train_probe --config_name sparse_detection_temporal_ground_truth_loomy ... \
    --overrides trainer.callbacks.GtWorkbenchProbe.config_file=$REF/gt_workbench/training_probe.toml
```

Single keys can be overridden the same way, e.g. `trainer.callbacks.GtWorkbenchProbe.every_n_steps=500`.

Output: `<output root>/<training_run_id>__s<step>/` bundles and `<output root>/_trainprobe/<training_run_id>/`
(index, batch snapshots, composed eval config). Copy both, and the run's Lightning `csv/` log folder as
`artifacts/training/<training_run_id>/`, to the workstation.

## Guarantees

- Rank 0 only, no barrier; the other ranks wait in their next all-reduce for the probe's duration (seconds).
- RNG streams, train / eval flags of every module, buffers, the training temporal state, cuDNN flags, grad mode and
  autocast are saved and restored; parameters and gradients are verified unchanged (else the probe disables itself).
- A probe error is logged and skipped; it never stops training. After 3 failures the probe disables itself.
- At most `max_probes` bundles are kept per run; each probe records its measured seconds and bytes in the index.

Equivalence check before relying on it: `python -B -m gtdebug_capture.probe.equivalence toy` (T1) and the two-run
comparison described in `gtdebug_capture/probe/equivalence.py` (T2).
