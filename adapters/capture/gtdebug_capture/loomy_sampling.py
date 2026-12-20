"""Random recordings for the captures that feed the Sensor Player and Detections: ``--loomy-shuffle recording`` and
``--loomy-seed N`` (scripts ``EVAL_SHUFFLE`` / ``EVAL_SEED`` and ``SENSOR_SHUFFLE`` / ``SENSOR_SEED``).

Off by default: without the options the config's own shuffle level and seed are untouched and nothing is added to the bundle.

What the reference does (read, not run)
- ``loomy_data_config.shuffle_level`` is a ``ShuffleLevel`` (``xtorch_extensions/datasets/loomy/utilities.py:47-53``). The data module
  config defaults to FRAME (``config/data_module.py:64``); the eval configs set NONE for the non-training pipeline steps
  (``release_temporal/model.py:1040``). Nothing forces NONE for validation / test, so overriding it is honoured
  (``data_module.py:290`` passes it to the generator). ``seed`` (``config/data_module.py:66``) defaults to a random number drawn at
  import time: two processes shuffle differently unless the seed is given; the effective seed is therefore recorded.
- Evaluation uses ``SeedingMode.RESET_ON_ITER`` (``data_module.py:266-268``): the same seed gives the same order on every pass.
- RECORDING shuffles the partition order and the recording order within partitions (``iterator.py:333-363``), every recording is
  still read in order, so ``--sequences N`` (the first N recordings reached) means N random recordings of the seed.
- Only ``none`` and ``recording`` are offered. PARTITION behaves like NONE at evaluation (the iterator keeps the sorted order for it),
  and FRAME at evaluation is recording order plus out-of-order pieces, which the model memory and the relative odometry cannot use.

Pure parts (names, checks, the record) are stdlib and unit-tested (``tests/capture/test_loomy_sampling.py``); only
:func:`apply` imports the reference (the enum), on demand.
"""
from __future__ import annotations

from typing import Any

LEVELS = ("none", "recording")
MAX_SEED = 2 ** 32 - 1


class SamplingError(ValueError):
    """The option cannot be honoured (one clear line; the caller turns it into SystemExit)."""


def add_cli(p: Any) -> None:
    g = p.add_argument_group("loomy sampling (features/model_capture.md, Loomy shuffle and seed)")
    g.add_argument("--loomy-shuffle", "--loomy_shuffle", dest="loomy_shuffle", choices=LEVELS, default=None,
                   help="override loomy_data_config.shuffle_level: none | recording (random recordings: --sequences N = N "
                        "random recordings of the seed, each read in order). Default: the config's own level")
    g.add_argument("--loomy-seed", "--loomy_seed", dest="loomy_seed", type=int, default=None,
                   help="override loomy_data_config.seed (0 .. 2**32-1); the same seed gives the same selection. Default: the "
                        "config's seed (random per process); the effective seed is written to manifest.source.sampling")


def requested(args: Any) -> bool:
    return getattr(args, "loomy_shuffle", None) is not None or getattr(args, "loomy_seed", None) is not None


def check_args(args: Any, *, scene: bool) -> None:
    """Conflicts known before anything heavy is imported (raises :class:`SamplingError`)."""
    if not requested(args):
        return
    seed = getattr(args, "loomy_seed", None)
    if seed is not None and not 0 <= seed <= MAX_SEED:
        raise SamplingError(f"--loomy-seed must be between 0 and {MAX_SEED}")
    if scene:
        raise SamplingError("--loomy-shuffle / --loomy-seed need a Loomy dataset (the scene source reads raw recordings in order)")


def apply(config: Any, args: Any) -> tuple[list[str], dict[str, Any]]:
    """Set the shuffle level / seed on the Loomy data config; returns (bundle notes, record for manifest.source.sampling)."""
    ldc = getattr(config, "loomy_data_config", None)
    if ldc is None:
        raise SamplingError("this config has no loomy_data_config (not a Loomy config)")
    from xtorch_extensions.datasets.loomy.utilities import ShuffleLevel

    before = getattr(ldc, "shuffle_level", None)
    level = getattr(args, "loomy_shuffle", None)
    if level is not None:
        ldc.shuffle_level = ShuffleLevel[level.upper()]
    if getattr(args, "loomy_seed", None) is not None:
        ldc.seed = int(args.loomy_seed)
    effective = str(getattr(ldc.shuffle_level, "value", ldc.shuffle_level))
    record = {"shuffle": effective.lower(), "seed": getattr(ldc, "seed", None),
              "shuffle_requested": level, "seed_requested": getattr(args, "loomy_seed", None),
              "config_shuffle": str(getattr(before, "value", before)).lower() if before is not None else None,
              "shard": getattr(args, "shard", None)}   # "i/n" of a parallel capture (every shard has the same seed)
    notes = [f"loomy sampling: shuffle level {record['shuffle']} (config: {record['config_shuffle']}), seed {record['seed']}"
             + (" (from the config: random per process, recorded here to repeat the selection)"
                if record["seed_requested"] is None else "")
             + (f", shard {record['shard']}" if record["shard"] else "")
             + "; the same seed gives the same selection (evaluation reseeds on every pass)"]
    if record["shuffle"] == "recording" and getattr(args, "sequences", None) and str(args.sequences).isdigit():
        notes.append(f"loomy sampling: --sequences {args.sequences} = the first {args.sequences} recordings reached in the "
                     "shuffled order (random recordings of this seed)")
    return notes, record
