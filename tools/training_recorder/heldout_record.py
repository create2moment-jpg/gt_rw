"""What a recorded training was started with: ``<training>/started.json``, written by ``run.py``.

Trainings recorded before that file existed: the log of their start (``command_runs/*_72_record_training``), where ``run.py``
prints the command with ``--output_folder <training>/project``. From it come the dataset name and version of the training, and the settings that change the model: the check must
build the same model, so they go to every capture. Standard library only.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

PROGRAM, OVERRIDES, OUTPUT = " -m gtdebug_capture.train_stats ", " --overrides ", "--output_folder "
NOTHING_STARTED = ("[training] only shown, nothing was started", "[training] NOT STARTED")
SPLIT_AT = re.compile(r"\s+(?=~|\+{0,2}[A-Za-z_][\w.@/]*=)")      # a value may hold spaces: "{Usage.TRAINING: 13, ...}"
PLAIN = re.compile(r"^[A-Za-z_][\w.@/]*=")                        # the one form the capture takes
# how a training runs, not what its network computes; everything else is taken to change the model
NOT_MODEL = ("run_mode=", "runtime_environment=", "train_checkpoint=", "enable_debug_data_logging=", "trainer.", "visualization_config.",
             "training_config.seed=", "training_config.lr_scheduler_config.", "training_config.optimizer", "training_config.pretrained_weights",
             "training_config.freeze_encoder_weights_patterns=", "training_config.trainable_module_name_patterns=",
             "training_config.tolerated_nan", "data_config.batch_size_", "data_config.num_workers_", "data_config.sequence_length=",
             "data_config.sampling_step_size=")
# loomy_data_config is about which data is read (xtorch_common/datasets/loomy/config/data_module.py): only these of it change
# what the model gets as input and go to a capture; nothing else of it ever does
INPUT = ("input_stream_configs", "common_transforms", "common_transforms_from_xtorch", "default_synchronization_time_window")
EXPECTED = ("use_local_dataset", "local_dataset", "batch_size_", "num_workers_")     # left out without a word: the check sets its own


class Refused(Exception):
    """The check cannot be started; the text says why and what to do."""


def started_with(training: Path, command_runs: Path) -> list[str] | None:
    """The config overrides of the start of this training, newest start first; None = no start of it is on record."""
    try:
        own = json.loads((training / "started.json").read_text(encoding="utf-8"))["overrides"]
        if isinstance(own, list) and all(isinstance(o, str) for o in own):
            return own
    except (OSError, ValueError, KeyError, TypeError):
        pass                                                      # an older training: the log of its start
    want = os.path.normcase(os.path.normpath(training / "project"))
    for log in sorted(command_runs.glob("*_72_record_training*/log.txt"), reverse=True):
        try:
            with log.open(encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if PROGRAM not in line or OVERRIDES not in line:
                        continue
                    head, tail = line.strip().split(OVERRIDES, 1)
                    if os.path.normcase(os.path.normpath(head.rpartition(OUTPUT)[2])) == want \
                            and not any(s in next(fh, "") for s in NOTHING_STARTED):
                        return SPLIT_AT.split(tail)
                    break
        except OSError:
            continue
    return None


def dataset_of(overrides: list[str], split: str) -> tuple[str | None, str | None]:
    """(dataset name, version of the ``split`` part) the training was given; None where it was given none."""
    given = dict(o.split("=", 1) for o in overrides if "=" in o)                # the last one wins, as in the training
    version = given.get("loomy_data_config.local_dataset_version", "").strip()
    of_part = re.search(rf"\bUsage\.{split}\s*:\s*(\d+)", version)
    return (given.get("loomy_data_config.local_dataset_name") or None,
            of_part[1] if of_part else version if version.isdigit() else None)


def model_settings(overrides: list[str]) -> tuple[list[str], list[str], list[str]]:
    """(settings for the captures, names of those that change the model and cannot go, names of data settings left out)."""
    passed, cannot, left = [], [], []
    for o in overrides:
        key = o.lstrip("+~").split("=", 1)[0]
        if key.startswith(NOT_MODEL) or f"{key}=".startswith(NOT_MODEL):
            continue
        root, _, rest = key.partition(".")
        if root == "loomy_data_config" and re.split(r"[.\[]", rest)[0] not in INPUT:
            if not rest.startswith(EXPECTED):
                left.append(key)
        elif PLAIN.match(o):
            passed.append(o)
        else:
            cannot.append(o.split("=", 1)[0])
    return passed, cannot, left


def started_as(started: list[str] | None, split: str, config: str, name: str, version: str) -> tuple[list[str], list[str], str, str]:
    """(notes, model settings for the captures, dataset name, version) from the record of the training's start. ``name``
    and ``version`` are the form's: they stay where the training was given none. Raises ``Refused``."""
    if started is None:
        return ([f"How this training was started is not on record: its model is built as the config {config} says. "
                 "Settings it was given on top (more overrides) are not known."], [], name, version)
    passed, cannot, left = model_settings(started)
    if cannot:
        raise Refused(f"the training was started with settings that change the model and that a capture cannot take "
                      f"({', '.join(cannot)}): it would be checked with another model, so it is not checked")
    notes = []
    own_name, own_version = dataset_of(started, split)
    if (own_name or name, own_version or version) != (name, version):
        name, version = own_name or name, own_version or version
        notes.append(f"The dataset is the one the training was given: {name}, version {version}.")
    if passed:
        notes.append("The training changed settings of the model, and the check uses them too: "
                     + ", ".join(o.split("=", 1)[0] for o in passed) + ".")
    if left:
        notes.append("Data settings of the training that the check does not take over: " + ", ".join(left) + ".")
    return notes, passed, name, version
