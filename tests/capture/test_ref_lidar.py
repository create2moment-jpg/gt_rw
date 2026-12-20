"""Reference lidar is opt-in for sensor exports (gtdebug_capture/ref_lidar.py): dropped from the loader by default,
kept with --with-lidar, kept when a task lists it as required (frame selection), never touched in a model capture."""
from __future__ import annotations

from gtdebug_capture import ref_lidar as rl
from gtdebug_capture import run_capture as rc


class Key:
    def __init__(self, name):
        self.name = name
        self.value = name.lower()


REF, FRONT, FC1, RADAR = Key("REF_LIDAR"), Key("FRONT_LIDAR"), Key("CAMERA_FC1"), Key("RADAR")


class Loader:
    def __init__(self, key):
        self.batch_key = key


class Task:
    def __init__(self, required=None):
        self.required_input_data_ids = required


class Collection:
    def __init__(self, tasks):
        self.enabled_task_to_config = tasks


class Ldc:
    def __init__(self, keys):
        self.input_stream_configs = [Loader(k) for k in keys]


class Cfg:
    def __init__(self, keys, tasks):
        self.loomy_data_config = Ldc(keys)
        self._tasks = tasks

    def multi_task_collection(self):
        return Collection(self._tasks)


def keys_of(cfg):
    return [c.batch_key for c in cfg.loomy_data_config.input_stream_configs]


def test_flag_and_when_it_applies():
    assert rc.parse_args([]).with_lidar is False
    assert rc.parse_args(["--with-lidar"]).with_lidar is True
    assert rl.drops(rc.parse_args(["--no-model"])) is True          # sensor export, default: lidar not loaded
    assert rl.drops(rc.parse_args(["--no-model", "--with-lidar"])) is False
    assert rl.drops(rc.parse_args([])) is False                     # model capture: never touched
    assert rc.batch_blockers(rc.parse_args(["--with-lidar"])) == rc.batch_blockers(rc.parse_args([]))


def test_lidar_is_dropped_by_default_and_the_frame_set_rule_is_stated():
    task = Task()
    cfg = Cfg([FC1, REF, FRONT, RADAR], {"sparse_detection": task})
    notes = rl.drop_lidar(cfg)
    assert keys_of(cfg) == [FC1, RADAR]
    assert notes[0].startswith(rl.OFF_NOTE) and "REF_LIDAR, FRONT_LIDAR" in notes[0] and "frame set" in notes[0]
    # None = every remaining loader is required (multimodal_dataset.py:1069-1083): nothing to write into the task
    assert task.required_input_data_ids is None


def test_lidar_stays_when_a_task_requires_it_for_frame_selection():
    task = Task([FRONT])
    cfg = Cfg([FC1, FRONT, RADAR], {"sparse_detection": task})
    notes = rl.drop_lidar(cfg)
    assert keys_of(cfg) == [FC1, FRONT, RADAR] and task.required_input_data_ids == [FRONT]
    assert "kept" in notes[0] and "sparse_detection" in notes[0]
    cfg2 = Cfg([FC1, REF], {"t": Task([REF, FC1])})   # an explicit list naming REF_LIDAR as well
    rl.drop_lidar(cfg2)
    assert keys_of(cfg2) == [FC1, REF]


def test_an_explicit_list_without_lidar_does_not_keep_it():
    task = Task([FC1, RADAR])
    cfg = Cfg([FC1, REF, RADAR], {"t": task})
    rl.drop_lidar(cfg)
    assert keys_of(cfg) == [FC1, RADAR] and task.required_input_data_ids == [FC1, RADAR]


def test_a_config_without_lidar_is_untouched_and_gets_no_note():
    cfg = Cfg([FC1, RADAR], {"t": Task()})
    assert rl.drop_lidar(cfg) == [] and keys_of(cfg) == [FC1, RADAR]   # 1v5r bundles stay byte-identical


def test_no_loomy_config_is_not_an_error():
    class NoLoomy:
        loomy_data_config = None
    assert rl.drop_lidar(NoLoomy()) == []


def test_lidar_is_kept_when_no_camera_or_radar_would_remain():
    ODOM = Key("REL_ODOM")
    cfg = Cfg([REF, ODOM], {"t": Task()})                 # LIDAR_ONLY_INPUT_MODALITIES: lidar + odometry only
    notes = rl.drop_lidar(cfg)
    assert keys_of(cfg) == [REF, ODOM] and "no radar or FC1 image" in notes[0]
    cfg = Cfg([REF, RADAR, ODOM], {"t": Task()})          # a radar remains: the target is a sensor stream
    rl.drop_lidar(cfg)
    assert keys_of(cfg) == [RADAR, ODOM]


def test_string_keys_work_too():
    cfg = Cfg(["camera_fc1", "ref_lidar"], {})
    rl.drop_lidar(cfg)
    assert keys_of(cfg) == ["camera_fc1"]


def test_stdlib_only_at_import_time():
    import ast
    from pathlib import Path
    tree = ast.parse(Path(rl.__file__).read_text(encoding="utf-8"))
    top = {a.name.split(".")[0] for n in tree.body if isinstance(n, ast.Import) for a in n.names}
    top |= {(n.module or "").split(".")[0] for n in tree.body if isinstance(n, ast.ImportFrom)}
    assert top <= {"__future__", "typing"}


def test_other_cameras_are_not_sync_targets_so_camera_plus_lidar_keeps_the_lidar():
    tv = Key("CAMERA_TV_FRONT")
    cfg = Cfg([tv, REF], {"t": Task()})                      # camera + lidar, no radar, no FC1: the lidar is the target
    notes = rl.drop_lidar(cfg)
    assert keys_of(cfg) == [tv, REF] and "reference lidar kept" in notes[0]
    assert rl.is_sensor_target_key(RADAR) and rl.is_sensor_target_key(FC1) and not rl.is_sensor_target_key(tv)
    cfg = Cfg([tv, REF, RADAR], {"t": Task()})               # with a radar the lidar goes
    assert "removed" in rl.drop_lidar(cfg)[0] and keys_of(cfg) == [tv, RADAR]
