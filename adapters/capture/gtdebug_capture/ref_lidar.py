"""Reference lidar is opt-in for sensor-only exports (``--no-model``): ``--with-lidar`` (scripts ``SENSOR_LIDAR=1``).

Loading and decoding the reference lidar (up to 460k points per frame, ``alliance/loader/lidar.py``) is the slowest part of a
sensor export of a config that has it (ground-truth configs, 5v5r1l). Nothing in a sensor export needs it, so by default
the lidar loader streams are removed from ``loomy_data_config.input_stream_configs`` after the config is built
(:func:`drop_lidar`, pure attribute work, no reference import). A model capture never uses this module: a model that
consumes lidar keeps it in its input, and storing the point clouds stays opt-in through ``--sensor-points``.

Frame set. With ``required_input_data_ids`` None the Loomy frame acceptor requires every remaining loader of the task
(``multimodal_dataset.py:1069-1083``, ``1233-1281``), so after the removal "all required" means "all but lidar": nothing needs
to be written into the task. Frames that have no lidar sample are then no longer excluded, and the synchronisation policy
no longer lists the lidar streams (``policies``, ``:1292``), so a run that took its target stream from the lidar would
sync on another stream. Both are said in a bundle note. When a task LISTS the lidar as a required input (an explicit
``required_input_data_ids``, e.g. the lidar-only config ``sparse_detection_temporal/model.py:447``) the loader is kept:
removing it would change the frames the task selects (and the generator refuses a required input it cannot load).
The lidar is also kept when no camera or radar loader would remain (``LIDAR_ONLY_INPUT_MODALITIES``,
``ground_truth/definitions.py:73-76``, leaves only the odometry): the sync target would fall back to the label stream or
assert (``multimodal_dataset.py:1361-1373``). A config without lidar gets no note, so its bundles stay byte-identical.
"""
from __future__ import annotations

from typing import Any

OFF_NOTE = "reference lidar not loaded (opt-in: --with-lidar / SENSOR_LIDAR=1)"


def add_cli(p: Any) -> None:
    g = p.add_argument_group("reference lidar (sensor exports)")
    g.add_argument("--with-lidar", "--with_lidar", dest="with_lidar", action="store_true",
                   help="--no-model sensor export: also load and store the reference lidar (slow: up to 460k points per "
                        "frame). Default: the lidar streams are not loaded. Model captures are not affected")


def wanted(args: Any) -> bool:
    return bool(getattr(args, "with_lidar", False))


def drops(args: Any) -> bool:
    """True when this run is a sensor export that should not load the lidar."""
    return bool(getattr(args, "no_model", False)) and not wanted(args)


def is_lidar_key(key: Any) -> bool:
    return "lidar" in str(getattr(key, "value", key)).lower()


def is_sensor_target_key(key: Any) -> bool:
    """A real sync-target candidate besides the lidar: a radar, or an FC1 image (the reference picks the target from the FC1 /
    TV-front label streams, then lidar / radar streams: ``multimodal_dataset.py:1325-1373``). Other cameras (e.g. the surround
    TV cameras) are not candidates, so a config with only those and a lidar keeps the lidar."""
    k = str(getattr(key, "value", key)).lower()
    return "radar" in k or ("fc1" in k and ("camera" in k or "image" in k))


def drop_lidar(config: Any) -> list[str]:
    """Remove the lidar loader streams; returns bundle notes ([] when the config has no lidar: nothing changes)."""
    ldc = getattr(config, "loomy_data_config", None)
    if ldc is None:
        return []
    streams = list(ldc.input_stream_configs)
    lidar = [c for c in streams if is_lidar_key(c.batch_key)]
    if not lidar:
        return []
    names = [str(getattr(c.batch_key, "name", c.batch_key)) for c in lidar]
    holders = []
    for task_id, tc in config.multi_task_collection().enabled_task_to_config.items():
        req = getattr(tc, "required_input_data_ids", None)
        if req is not None and any(is_lidar_key(k) for k in req):
            holders.append(str(task_id))
    if holders:
        return [f"reference lidar kept ({', '.join(names)}): task(s) {holders} list it as a required input, so removing it "
                "would change which frames they select (--with-lidar is implied for this config)"]
    rest = [c for c in streams if not is_lidar_key(c.batch_key)]
    if not any(is_sensor_target_key(c.batch_key) for c in rest):
        return [f"reference lidar kept ({', '.join(names)}): no radar or FC1 image loader would remain, so the sync target "
                "would fall back to the label stream (use a config with a radar / FC1 camera for a lidar-free export)"]
    ldc.input_stream_configs = rest
    return [OFF_NOTE + f"; removed {', '.join(names)}. Frames without a lidar sample are no longer excluded and the "
            "synchronisation no longer lists the lidar streams: the frame set of a config with lidar can differ from a run "
            "with --with-lidar (compare 'kept'). A config whose sync target was the lidar now syncs on the radar (camera policies "
            "come first, then lidar, then radar): frames are timed at radar timestamps and the box timing can shift"]
