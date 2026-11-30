"""Training launcher with the GT Workbench training probe available (additive; the probe is OFF by default).

    python -B -m gt_workbench_train_probe <the usual multimodal/train.py arguments> \\
        [--overrides ... trainer.callbacks.GtWorkbenchProbe.config_file=/abs/path/gt_workbench/training_probe.toml]

What it does, and nothing else:
1. registers ``GtWorkbenchProbe`` with the reference's ``CallbackRegistry`` (xtorch/config/registry/
   callback_registry.py) so the config-driven callback table ``trainer.callbacks`` (xtorch/training/
   trainer_config.py, instantiated by ``CallbackConfigParser`` in ``TrainerConfig.to_kwargs``) can name it;
2. calls ``xtorch_usecases.multimodal.train.main()`` unchanged (same argv parsing, same config, same pipeline).

Without the ``trainer.callbacks.GtWorkbenchProbe`` override no callback is created: the run is identical to
``python -m xtorch_usecases.multimodal.train``. With it, the callback is created but only probes when
``enabled = true`` (TOML or ``trainer.callbacks.GtWorkbenchProbe.enabled=true``).

DDP: Lightning's subprocess launcher re-runs this module (``python -m gt_workbench_train_probe ...``) on every local
rank, and torchrun starts it per rank, so the registration happens in every process; only global rank 0 probes.
"""
from __future__ import annotations


def main() -> None:
    from gtdebug_capture.probe.lightning import register

    register()
    from xtorch_usecases.multimodal.train import main as train_main

    train_main()


if __name__ == "__main__":
    main()
