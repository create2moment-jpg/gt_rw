"""Scene source (decision 0005): raw .scene recordings through the reference sequence-runner reader, no Loomy.

The reference (torch, xtorch_common, data_formats) is not installed here: every reference piece is a stdlib fake with
the same shape (``FakeBase`` = ``CassandraDataset``, ``FakeDataModule`` = ``CassandraSceneDataModule``, ``make_ref``).
The real reader is verified on the model machine (docs: features/model_capture.md, "Raw recordings").

The central test is the BIT-IDENTITY one: the debug-field sidecar must never change what the model receives.
"""
from __future__ import annotations

import dataclasses
import enum
import json
import math
import pickle
import sys
import tempfile
import types
import unittest
from collections import namedtuple
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest import mock

from gtdebug_capture import run_capture as RC
from gtdebug_capture import scene_source as SS
from gtdebug_capture import sensor_export as SE

NAN = float("nan")
Meta = namedtuple("Meta", "frame_idx sequence_name timestamp_ns first_frame_in_sequence")


class OdometrySource(enum.StrEnum):
    AUTO = "auto"
    GETK = "getk"
    AUTOBOX = "autobox"
    IMU_GT_TRAJECTORY = "imu_gt_trajectory"
    FLEXRAY = "flexray"


class RadarSource(enum.StrEnum):
    HDF5 = "hdf5"
    GETK = "getk"


@dataclasses.dataclass
class FakeConfig:
    scene_file: Path | None = None
    start_frame_id: int = -1
    num_frames: int = -1
    every_n_frames: int = 1
    syscal_file: Path | None = None
    mock_calstorage_reader_results: bool = False
    odometry_source: Any = OdometrySource.AUTO
    radar_source: Any = RadarSource.HDF5
    apply_camera_timesync: bool = False
    camera_context_filter: str | None = "A"
    batch_size_val: int = 4
    num_workers_val: int = 0
    trifocal_cams: list = dataclasses.field(default_factory=list)
    load_view_occlusion_masks: bool = False
    common_transforms: list = dataclasses.field(default_factory=list)


class FakeBase:
    """Shape of the reference CassandraDataset: _get_radar_data_dict / _process_point_cloud_data / __iter__."""

    instances: ClassVar[list[FakeBase]] = []

    def __init__(self, config, enabled_input_modalities):
        self.config = config
        self.modalities = enabled_input_modalities
        self._max_num_radar_points = 4
        self._radar_features = ("rv", "rcs")
        FakeBase.instances.append(self)

    def radar_dict(self, i) -> dict[str, Any]:
        n = 6 if i % 2 == 0 else 2          # more points than the model keeps (cut), then fewer (NaN padding)
        return {"x": [float(10 * i + k) for k in range(n)], "y": [0.5 * k for k in range(n)], "z": [0.0] * n,
                "rv": [1.0 * k for k in range(n)], "rcs": [-3.0 * k for k in range(n)],
                "snr": [100.0 + k for k in range(n)], "quality": [k % 2 for k in range(n)],
                "label": ["a"] * n, "short": [1.0]}

    def _process_point_cloud_data(self, data_dict, max_num_points, num_features, feature_keys):
        pts = [[data_dict["x"][i], data_dict["y"][i], data_dict["z"][i]] for i in range(len(data_dict["x"]))]
        feats = [[data_dict[k][i] for k in feature_keys] for i in range(len(data_dict["x"]))]
        n = min(len(pts), max_num_points)
        return ([*pts[:n], *[[NAN] * 3 for _ in range(max_num_points - n)]],
                [*feats[:n], *[[NAN] * num_features for _ in range(max_num_points - n)]])

    def _get_radar_data_dict(self, radar_dict):
        pts, feats = self._process_point_cloud_data(radar_dict, self._max_num_radar_points, 2, self._radar_features)
        return {"RADAR": {"valid": True, "data": (pts, feats)}}

    def __iter__(self) -> Iterator[dict[str, Any]]:
        stem = Path(self.config.scene_file).stem
        n = self.config.num_frames if self.config.num_frames > 0 else 3
        for i in range(n):
            sample: dict[str, Any] = {"FRAME_META": {"valid": True, "data": Meta(100 + 2 * i, stem, 1000 + i, -1)}}
            sample.update(self._get_radar_data_dict(self.radar_dict(i)))
            sample["ODOM"] = {"valid": True, "data": [float(i)]}
            yield sample


def fake_collate(sample):
    """batch size 1: every leaf becomes a one-element list (what the loader's collate does with tensors / strings)."""
    out: dict[str, Any] = {}
    for k, v in sample.items():
        if k == SS.SIDECAR_KEY:
            out[k] = {"names": [v["names"]], "values": [v["values"]]}
        elif k == "FRAME_META":
            m = v["data"]
            out[k] = {"valid": True, "data": Meta([m.frame_idx], [m.sequence_name], [m.timestamp_ns],
                                                  [m.first_frame_in_sequence])}
        else:
            out[k] = {"valid": v["valid"], "data": [v["data"]]}
    return out


class FakeDataModule:
    instances: ClassVar[list[FakeDataModule]] = []

    def __init__(self, config, enabled_input_modalities, dataset_factory=FakeBase):
        self.config, self.modalities, self.factory = config, enabled_input_modalities, dataset_factory
        self.setup_stage = self.torn_down = None
        self.hook_calls = 0
        self.prev = None
        FakeDataModule.instances.append(self)

    def setup(self, stage):
        self.setup_stage = stage
        self.dataset = self.factory(self.config, self.modalities)

    def predict_dataloader(self):
        return (fake_collate(s) for s in self.dataset)

    def on_before_batch_transfer(self, batch, dataloader_idx):   # stateful like RelativeOdometryProcessor
        self.hook_calls += 1
        cur = batch["FRAME_META"]["data"].frame_idx[0]
        out = dict(batch)
        out["REL_ODOM"] = {"valid": True, "data": (self.prev, cur)}
        self.prev = cur
        return out

    def teardown(self, stage):
        self.torn_down = stage


def make_ref(dataset_cls=None):
    cls = dataset_cls or SS.make_dataset_class(FakeBase, SS.DatasetKeys("FRAME_META", "data", flag=lambda v: v))
    return SimpleNamespace(
        InputDataId=None, ValueKey=None, DataModule=FakeDataModule, ConfigClass=FakeConfig, Dataset=FakeBase,
        OdometrySource=OdometrySource, RadarSource=RadarSource, trifocal_ids=("TRI_FAR", "TRI_MID"),
        modalities=lambda enabled: tuple(enabled), frame_meta="FRAME_META", data_key="data",
        trifocal_builder=lambda views, streams: FakeConfig(trifocal_cams=["FC1"], load_view_occlusion_masks=True),
        dataset_class=lambda: cls)


def run_config(modalities=("RADAR", "CAMERA"), own=None):
    return SimpleNamespace(training_config=SimpleNamespace(enabled_input_modalities=tuple(modalities)),
                           loomy_data_config=SimpleNamespace(input_stream_configs=["stream"]),
                           seq_runner_data_config=own)


class Tmp(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name).resolve()
        FakeBase.instances.clear()
        FakeDataModule.instances.clear()

    def tearDown(self):
        self._td.cleanup()

    def scene(self, name="fake_scene_a", body="scene"):
        d = self.tmp / "data" / name
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{name}.scene"
        p.write_text(body, encoding="utf-8")
        return p

    def args(self, *extra, scene=None, source="scene"):
        argv = ["--random_weights", "--source", source, "--config_name", "fake_trifocal_config"]
        if scene is not None:
            argv += ["--scene", str(scene)]
        return RC.parse_args(argv + list(extra))


# ----------------------------------------------------------------------------------------------------------------
class ArgumentTests(Tmp):
    def test_defaults_keep_the_loomy_source(self):
        a = RC.parse_args(["--random_weights"])
        self.assertEqual((a.source, a.scene, a.radar_debug_fields), ("loomy", None, "off"))
        self.assertEqual(SS.scene_args_problems(a), [])
        self.assertFalse(SS.is_scene(a))

    def test_scene_flags_need_the_scene_source(self):
        a = RC.parse_args(["--random_weights", "--scene", "/x/a.scene", "--syscal", "/x/s.json", "--mock_calstorage",
                           "--radar-debug-fields", "auto"])
        text = "; ".join(SS.scene_args_problems(a))
        for flag in ("--scene needs", "--syscal needs", "--mock_calstorage needs", "--radar-debug-fields needs"):
            self.assertIn(flag, text)

    def test_scene_needs_a_scene_and_refuses_loomy_only_options(self):
        problems = SS.scene_args_problems(self.args("--batch", "2", "--num_workers", "3", "--split_sha", "abcdef1",
                                                    "--shard", "0/2", "--data_root", "/d", "--dataset_name", "n"))
        text = "; ".join(problems)
        for needle in ("needs --scene", "--batch > 1", "--num_workers > 1", "--split_sha", "--shard", "--data_root",
                       "--dataset_name"):
            self.assertIn(needle, text)

    def test_explain_levels_that_need_ground_truth_are_refused(self):
        s = self.scene()
        for extra in (["--level", "explain"], ["--explain-matching"], ["--explain-dn"]):
            self.assertIn("ground truth", "; ".join(SS.scene_args_problems(self.args(*extra, scene=s))))
        self.assertEqual(SS.scene_args_problems(self.args("--level", "detailed", "--explain-logits",
                                                          "--explain-contrib", "--explain-attrib", scene=s)), [])

    def test_a_ground_truth_config_is_refused_for_a_recording(self):
        s = self.scene()
        bad = "; ".join(SS.scene_args_problems(self.args("--config_name", "sparse_detection_temporal_ground_truth_x",
                                                         scene=s)))
        self.assertIn("ground-truth config", bad)
        self.assertEqual(SS.scene_args_problems(self.args(scene=s)), [])

    def test_run_parallel_refuses_several_captures_for_a_recording(self):
        from gtdebug_capture import run_parallel

        with self.assertRaises(SystemExit) as cm:
            run_parallel.main(["--parallel", "4", "--", "--source", "scene", "--scene", "/x/a.scene"])
        self.assertIn("--parallel 1", str(cm.exception))

    def test_one_worker_and_zero_workers_are_fine(self):
        for w in ("0", "1"):
            self.assertEqual(SS.scene_args_problems(self.args("--num_workers", w, scene=self.scene())), [])

    def test_radar_debug_needs_sensor_points_and_a_model(self):
        s = self.scene()
        self.assertIn("--sensor-points", "; ".join(SS.scene_args_problems(
            self.args("--radar-debug-fields", "auto", scene=s))))
        self.assertEqual(SS.scene_args_problems(self.args("--radar-debug-fields", "auto", "--sensor-points",
                                                          scene=s)), [])
        self.assertIn("--no-model", "; ".join(SS.scene_args_problems(
            self.args("--radar-debug-fields", "auto", "--sensor-points", "--no-model", scene=s))))
        self.assertIn("x, y, z", "; ".join(SS.scene_args_problems(
            self.args("--radar-debug-fields", "x,snr", "--sensor-points", scene=s))))

    def test_parse_radar_debug(self):
        self.assertIsNone(SS.parse_radar_debug(None))
        self.assertIsNone(SS.parse_radar_debug("off"))
        self.assertEqual(SS.parse_radar_debug("auto"), SS.RadarDebugOptions(None))
        self.assertEqual(SS.parse_radar_debug(" snr, quality ,snr"), SS.RadarDebugOptions(("snr", "quality")))
        with self.assertRaises(ValueError):
            SS.parse_radar_debug("snr;drop")

    def test_scene_batches_are_never_batched(self):
        self.assertIn("--source scene", "; ".join(RC.batch_blockers(self.args(scene=self.scene()))))
        self.assertEqual(RC.batch_blockers(RC.parse_args(["--random_weights"])), [])

    def test_unknown_odometry_and_radar_names_are_refused_by_the_parser(self):
        with self.assertRaises(SystemExit):
            RC.parse_args(["--odometry_source", "gps"])
        with self.assertRaises(SystemExit):
            RC.parse_args(["--radar_source", "csv"])


# ----------------------------------------------------------------------------------------------------------------
class SceneSpecTests(Tmp):
    def test_one_scene_file(self):
        p = self.scene()
        specs = SS.scene_specs(self.args("--max_frames", "7", "--scene_every_n", "2", scene=p), reference=self.tmp / "ref")
        self.assertEqual(specs, [SS.SceneSpec(str(p), -1, 7, 2)])
        self.assertEqual(specs[0].scene_id, "fake_scene_a")

    def test_yaml_scene_list_uses_the_reference_reader_and_the_derived_root(self):
        a, b = self.scene("fake_scene_a"), self.scene("fake_scene_b")
        y = self.tmp / "data" / "list.yaml"
        y.write_text("x: 1\n", encoding="utf-8")
        seen = {}

        def load(path, base):
            seen["call"] = (path, base)
            return [{"scene_file": a, "start_frame_id": 5, "num_frames": -1, "every_n_frames": 1},
                    {"scene_file": b, "start_frame_id": -1, "num_frames": 9, "every_n_frames": 3}]

        specs = SS.scene_specs(self.args("--max_frames", "4", "--scene_start", "100", scene=y), reference=self.tmp / "r",
                               load_yaml=load)
        self.assertEqual(seen["call"], (y, y.parent.parent))            # default root = the YAML's parent's parent
        # the scene's own value wins; the command line fills only what the scene left at its default
        self.assertEqual(specs[0], SS.SceneSpec(str(a), 5, 4, 1))
        self.assertEqual(specs[1], SS.SceneSpec(str(b), 100, 9, 3))
        root = self.tmp / "data"
        SS.scene_specs(self.args("--scene_root", str(root), scene=y), reference=self.tmp / "r", load_yaml=load)
        self.assertEqual(seen["call"][1], root)

    def test_scene_shuffle_seed_picks_random_scenes_repeatably_and_default_keeps_the_order(self):
        specs = [SS.SceneSpec(f"/d/s{i}.scene", -1, -1, 1) for i in range(20)]
        self.assertEqual(SS.select_specs(specs, "3"), specs[:3])                          # default: the same first scenes every time
        a, b = SS.select_specs(specs, "3", 7), SS.select_specs(specs, "3", 7)
        self.assertEqual(a, b)                                                             # same seed, same scenes
        self.assertNotEqual(SS.select_specs(specs, "5", 7), SS.select_specs(specs, "5", 8))
        self.assertEqual(sorted(x.path for x in SS.select_specs(specs, None, 7)), sorted(x.path for x in specs))
        self.assertNotEqual(SS.select_specs(specs, None, 7), specs)
        with self.assertRaises(SS.SceneSourceError):
            SS.select_specs(specs, "3", -1)
        self.assertEqual(self.args("--scene-shuffle-seed", "5", scene=self.scene()).scene_shuffle_seed, 5)

    def test_refusals(self):
        p = self.scene()
        ref = self.tmp / "ref"
        with self.assertRaises(SS.SceneSourceError) as c:
            SS.scene_specs(self.args(scene="relative/a.scene"), reference=ref)
        self.assertIn("absolute", str(c.exception))
        with self.assertRaises(SS.SceneSourceError) as c:
            SS.scene_specs(self.args(scene=self.tmp / "missing.scene"), reference=ref)
        self.assertIn("not found", str(c.exception))
        other = self.tmp / "data" / "x.txt"
        other.write_text("x", encoding="utf-8")
        with self.assertRaises(SS.SceneSourceError) as c:
            SS.scene_specs(self.args(scene=other), reference=ref)
        self.assertIn(".scene", str(c.exception))
        with self.assertRaises(SS.SceneSourceError):
            SS.scene_specs(self.args(scene=p), reference=p.parent.parent)      # the scene lies inside "the reference"
        self.assertEqual(len(SS.scene_specs(self.args("--allow_data_read_from_reference", scene=p),
                                            reference=p.parent.parent)), 1)

    def test_yaml_problems(self):
        a = self.scene("fake_scene_a")
        y = self.tmp / "data" / "list.yaml"
        y.write_text("x: 1\n", encoding="utf-8")
        ref = self.tmp / "r"
        entry = {"scene_file": a, "start_frame_id": -1, "num_frames": -1, "every_n_frames": 1}
        with self.assertRaises(SS.SceneSourceError) as c:
            SS.scene_specs(self.args(scene=y), reference=ref, load_yaml=lambda p, b: [entry, dict(entry)])
        self.assertIn("duplicate", str(c.exception))
        with self.assertRaises(SS.SceneSourceError) as c:
            SS.scene_specs(self.args(scene=y), reference=ref, load_yaml=lambda p, b: [])
        self.assertIn("empty", str(c.exception))
        gone = dict(entry, scene_file=self.tmp / "gone" / "g.scene")
        with self.assertRaises(SS.SceneSourceError) as c:
            SS.scene_specs(self.args(scene=y), reference=ref, load_yaml=lambda p, b: [gone])
        self.assertIn("not found", str(c.exception))

        def bad(p, b):
            raise TypeError("Scene config YAML must be a mapping")

        with self.assertRaises(SS.SceneSourceError) as c:
            SS.scene_specs(self.args(scene=y), reference=ref, load_yaml=bad)
        self.assertIn("mapping", str(c.exception))
        with self.assertRaises(SS.SceneSourceError):
            SS.scene_specs(self.args("--scene_root", "rel", scene=y), reference=ref, load_yaml=lambda p, b: [entry])

    def test_sequences_select_scenes(self):
        a, b = self.scene("fake_scene_a"), self.scene("fake_scene_b")
        y = self.tmp / "data" / "list.yaml"
        y.write_text("x: 1\n", encoding="utf-8")

        def load(p, base):
            return [{"scene_file": f} for f in (a, b)]

        def pick(seq):
            return [s.scene_id for s in SS.scene_specs(self.args("--sequences", seq, scene=y), reference=self.tmp / "r",
                                                       load_yaml=load)]

        self.assertEqual(pick("1"), ["fake_scene_a"])
        self.assertEqual(pick("fake_scene_b"), ["fake_scene_b"])
        self.assertEqual(pick("fake_scene_b,fake_scene_a"), ["fake_scene_b", "fake_scene_a"])
        with self.assertRaises(SS.SceneSourceError) as c:
            pick("nope")
        self.assertIn("not scene ids", str(c.exception))
        with self.assertRaises(SS.SceneSourceError):
            pick("0")

    def test_missing_scene_argument(self):
        with self.assertRaises(SS.SceneSourceError):
            SS.scene_specs(self.args(), reference=self.tmp)


# ----------------------------------------------------------------------------------------------------------------
class DataConfigTests(Tmp):
    def test_origin_config_is_a_deep_copy_of_the_runs_own_field(self):
        own = FakeConfig(batch_size_val=8, trifocal_cams=["FC1"])
        cfg, origin = SS.base_scene_config(run_config(own=own), self.args(), make_ref())
        self.assertEqual(origin, "config")
        self.assertIsNot(cfg, own)
        self.assertEqual((cfg.batch_size_val, cfg.num_workers_val), (1, 1))
        self.assertEqual(own.batch_size_val, 8)          # the run config is not touched
        self.assertEqual(cfg.trifocal_cams, ["FC1"])

    def test_origin_trifocal_builder_when_a_trifocal_input_is_enabled(self):
        cfg, origin = SS.base_scene_config(run_config(("RADAR", "TRI_MID")), self.args(), make_ref())
        self.assertEqual((origin, cfg.trifocal_cams, cfg.load_view_occlusion_masks), ("trifocal_builder", ["FC1"], True))

    def test_origin_mono_default(self):
        cfg, origin = SS.base_scene_config(run_config(("RADAR", "CAMERA")), self.args(), make_ref())
        self.assertEqual((origin, cfg.trifocal_cams, cfg.load_view_occlusion_masks), ("mono_default", [], True))

    def test_cli_knobs_are_applied_and_untouched_when_not_given(self):
        sy = self.tmp / "syscal.json"
        sy.write_text("{}", encoding="utf-8")
        cfg, _ = SS.base_scene_config(run_config(), self.args(), make_ref())
        self.assertEqual((cfg.odometry_source, cfg.radar_source, cfg.camera_context_filter, cfg.syscal_file),
                         (OdometrySource.AUTO, RadarSource.HDF5, "A", None))
        self.assertFalse(cfg.mock_calstorage_reader_results or cfg.apply_camera_timesync)
        a = self.args("--odometry_source", "getk", "--radar_source", "getk", "--syscal", str(sy), "--mock_calstorage",
                      "--camera_timesync", "--camera_context", "none")
        cfg, _ = SS.base_scene_config(run_config(), a, make_ref())
        self.assertEqual((cfg.odometry_source, cfg.radar_source, cfg.syscal_file, cfg.camera_context_filter),
                         (OdometrySource.GETK, RadarSource.GETK, sy, None))
        self.assertTrue(cfg.mock_calstorage_reader_results and cfg.apply_camera_timesync)
        cfg, _ = SS.base_scene_config(run_config(), self.args("--camera_context", "B"), make_ref())
        self.assertEqual(cfg.camera_context_filter, "B")

    def test_syscal_must_exist_and_be_absolute(self):
        for bad in ("rel.json", str(self.tmp / "missing.json")):
            with self.assertRaises(SS.SceneSourceError):
                SS.base_scene_config(run_config(), self.args("--syscal", bad), make_ref())

    def test_per_scene_window(self):
        base = FakeConfig(batch_size_val=1)
        cfg = SS.config_for_scene(base, SS.SceneSpec("/x/fake_scene_a.scene", 3, 20, 2))
        self.assertEqual((cfg.scene_file, cfg.start_frame_id, cfg.num_frames, cfg.every_n_frames),
                         (Path("/x/fake_scene_a.scene"), 3, 20, 2))
        self.assertIsNone(base.scene_file)

    def test_plan_is_cached_and_turns_the_sidecar_off_with_common_transforms(self):
        p = self.scene()
        a = self.args("--radar-debug-fields", "auto", "--sensor-points", scene=p)
        own = FakeConfig(common_transforms=["augment"])
        plan = SS.ensure_plan(run_config(own=own), a, self.tmp / "ref", ref=make_ref())
        self.assertIsNone(plan.radar_debug)
        self.assertIn("common_transforms", plan.notes[0])
        self.assertIs(SS.ensure_plan(run_config(), a, self.tmp / "ref", ref=make_ref()), plan)
        b = self.args("--radar-debug-fields", "auto", "--sensor-points", scene=p)
        plan = SS.ensure_plan(run_config(own=FakeConfig()), b, self.tmp / "ref", ref=make_ref())
        self.assertEqual(plan.radar_debug, SS.RadarDebugOptions(None))

    def test_reference_import_problem_names_data_formats(self):
        e = ModuleNotFoundError("No module named 'data_formats'", name="data_formats")
        self.assertIn(SS.NOT_INSTALLED, str(SS._import_problem(e).code))
        other = ImportError("cannot import name Z", name="xtorch_common.x")
        msg = str(SS._import_problem(other).code)
        self.assertIn("cannot import name Z", msg)
        self.assertIn(SS.NOT_INSTALLED, msg)


# ----------------------------------------------------------------------------------------------------------------
def collect(tc: Tmp, scenes: list[Path], *argv: str, radar_debug: str = "off", holder=None):
    """Run iterate_scene_batches on fakes; returns [(seq, frame_idx, batch)]."""
    args = tc.args(*argv, "--radar-debug-fields", radar_debug, "--sensor-points", scene=scenes[0])
    ref = make_ref()
    specs = [SS.SceneSpec(str(p), -1, int(args.max_frames or -1), 1) for p in scenes]
    cfg = run_config(own=FakeConfig())
    plan = SS.ScenePlan(specs, SS.base_scene_config(cfg, args, ref)[0], "config", SS.parse_radar_debug(radar_debug))
    args._scene_plan = plan
    return list(SS.iterate_scene_batches(cfg, args, sidecar_sink=holder, ref=ref))


class IterationTests(Tmp):
    def test_one_datamodule_per_scene_and_the_first_frame_flag_per_scene(self):
        a, b = self.scene("fake_scene_a"), self.scene("fake_scene_b")
        out = collect(self, [a, b], "--max_frames", "3")
        self.assertEqual([s for s, _, _ in out], ["fake_scene_a"] * 3 + ["fake_scene_b"] * 3)
        flags = [bt["FRAME_META"]["data"].first_frame_in_sequence[0] for _, _, bt in out]
        self.assertEqual(flags, [1, 0, 0, 1, 0, 0])      # memory resets only on a scene's first frame
        self.assertEqual(len(FakeDataModule.instances), 2)
        self.assertEqual(len({id(d) for d in FakeDataModule.instances}), 2)
        for dm in FakeDataModule.instances:
            self.assertEqual((dm.setup_stage, dm.torn_down, dm.hook_calls), ("predict", "predict", 3))
        self.assertEqual([i for _, i, _ in out], [100, 102, 104] * 2)     # the camera frame counter, as the reader's
        # the stateful hook starts again with every scene (a new RelativeOdometryProcessor)
        self.assertEqual(out[0][2]["REL_ODOM"]["data"], (None, 100))
        self.assertEqual(out[3][2]["REL_ODOM"]["data"], (None, 100))
        self.assertEqual(out[4][2]["REL_ODOM"]["data"], (100, 102))

    def test_max_frames_and_max_total_frames(self):
        a, b = self.scene("fake_scene_a"), self.scene("fake_scene_b")
        self.assertEqual(len(collect(self, [a, b], "--max_frames", "2")), 4)
        FakeDataModule.instances.clear()
        out = collect(self, [a, b], "--max_frames", "3", "--max_total_frames", "4")
        self.assertEqual(len(out), 4)
        self.assertEqual(out[-1][0], "fake_scene_b")

    def test_a_scene_without_frames_is_reported_not_fatal(self):
        class Empty(FakeBase):
            def __iter__(self) -> Iterator[dict[str, Any]]:
                return iter(())

        args = self.args(scene=self.scene())
        cfg = run_config(own=FakeConfig())
        ref = make_ref(dataset_cls=SS.make_dataset_class(Empty, SS.DatasetKeys("FRAME_META", "data", lambda v: v)))
        args._scene_plan = SS.ScenePlan([SS.SceneSpec(str(self.scene()))], FakeConfig(), "config", None)
        self.assertEqual(list(SS.iterate_scene_batches(cfg, args, ref=ref)), [])

    def test_run_capture_iterate_batches_dispatches_the_scene_source(self):
        calls = []

        def fake(config, args, sidecar_sink=None):
            calls.append((config, sidecar_sink))
            yield "s", 1, "b"

        args = self.args(scene=self.scene())
        args.radar_debug_sink = holder = SS.SidecarHolder()
        with mock.patch.object(SS, "iterate_scene_batches", fake):
            self.assertEqual(list(RC.iterate_batches("cfg", args)), [("s", 1, "b")])
        self.assertEqual(calls, [("cfg", holder)])


# ----------------------------------------------------------------------------------------------------------------
class DatasetTests(Tmp):
    def keys(self):
        return SS.DatasetKeys("FRAME_META", "data", flag=lambda v: v)

    def test_base_sample_is_kept_and_only_the_flag_differs(self):
        cls = SS.make_dataset_class(FakeBase, self.keys())
        cfg = FakeConfig(scene_file=self.scene(), num_frames=3)
        base = list(FakeBase(cfg, ()))
        mine = list(cls(cfg, ()))
        self.assertEqual([s["FRAME_META"]["data"].first_frame_in_sequence for s in mine], [1, 0, 0])
        for b, m in zip(base, mine, strict=True):
            self.assertEqual(list(b), list(m))                                   # same keys, same order
            fixed = m["FRAME_META"]["data"]._replace(first_frame_in_sequence=-1)
            self.assertEqual(fixed, b["FRAME_META"]["data"])
            self.assertEqual(pickle.dumps({k: v for k, v in b.items() if k != "FRAME_META"}).hex(),
                             pickle.dumps({k: v for k, v in m.items() if k != "FRAME_META"}).hex())

    def test_a_second_iteration_starts_with_a_first_frame_again(self):
        ds = SS.make_dataset_class(FakeBase, self.keys())(FakeConfig(scene_file=self.scene(), num_frames=2), ())
        self.assertEqual([s["FRAME_META"]["data"].first_frame_in_sequence for s in (*ds, *ds)], [1, 0, 1, 0])

    def test_sidecar_is_aligned_with_the_model_radar_points(self):
        cls = SS.make_dataset_class(FakeBase, self.keys())
        cfg = FakeConfig(scene_file=self.scene(), num_frames=2)
        ds = cls(cfg, (), radar_debug=SS.RadarDebugOptions(None))
        for i, sample in enumerate(ds):
            side = sample[SS.SIDECAR_KEY]
            self.assertEqual(side["names"], "quality,snr")        # numeric, as long as x, not a model feature; sorted
            pts, _feats = sample["RADAR"]["data"]
            dbg = side["values"]
            self.assertEqual(len(dbg), len(pts))                  # same fixed length (the model's max points)
            for p, d in zip(pts, dbg, strict=True):
                self.assertEqual(math.isnan(p[0]), math.isnan(d[0]))          # NaN padding in the same rows
            k = 4 if i == 0 else 2                                          # frame 0: 6 points cut to 4; frame 1: 2
            self.assertEqual(sum(not math.isnan(p[0]) for p in pts), k)
            self.assertEqual([d[1] for d in dbg[:k]], [100.0 + j for j in range(k)])   # the first k points, in order

    def test_whitelist_ignores_unknown_names_and_keeps_the_given_order(self):
        cls = SS.make_dataset_class(FakeBase, self.keys())
        ds = cls(FakeConfig(scene_file=self.scene(), num_frames=1), (), radar_debug=SS.RadarDebugOptions(("snr", "nope", "quality")))
        side = next(iter(ds))[SS.SIDECAR_KEY]
        self.assertEqual(side["names"], "snr,quality")

    def test_no_extra_fields_means_no_sidecar(self):
        class Plain(FakeBase):
            def radar_dict(self, i) -> dict[str, Any]:
                d = super().radar_dict(i)
                return {k: d[k] for k in ("x", "y", "z", "rv", "rcs")}

        ds = SS.make_dataset_class(Plain, self.keys())(FakeConfig(scene_file=self.scene(), num_frames=1), (),
                                                       radar_debug=SS.RadarDebugOptions(None))
        self.assertNotIn(SS.SIDECAR_KEY, next(iter(ds)))
        self.assertEqual(SS.extra_radar_fields({"x": [1.0], "snr": ["a"], "short": [1.0, 2.0]}, (),
                                               SS.RadarDebugOptions(None)), [])
        self.assertEqual(SS.extra_radar_fields({"snr": [1.0]}, (), SS.RadarDebugOptions(None)), [])

    def test_split_sidecar(self):
        batch = {"a": 1, SS.SIDECAR_KEY: {"names": ["q"], "values": [[1.0]]}, "b": 2}
        clean, side = SS.split_sidecar(batch)
        self.assertEqual((list(clean), (side or {})["names"]), (["a", "b"], ["q"]))
        self.assertIn(SS.SIDECAR_KEY, batch)                       # the input is not modified
        same, none = SS.split_sidecar({"a": 1})
        self.assertEqual((same, none), ({"a": 1}, None))
        self.assertEqual(SS.sidecar_names({"names": ["q,snr"]}), ["q", "snr"])
        self.assertEqual(SS.sidecar_names({"names": "q,snr"}), ["q", "snr"])

    def test_a_fresh_interpreter_builds_the_class_from_the_reference_when_it_unpickles(self):
        """What a spawn worker does: nothing is registered yet, the pickle names gtdebug_capture.scene_source.
        GtdebugCassandraDataset, the module __getattr__ builds it from the (stub) reference classes."""
        import os
        import subprocess

        stub = self.tmp / "stubref"
        files = {
            "xcontract/data/definitions/inputs.py": ("class InputDataId:\n    FRAME_META = 'FRAME_META'\n"
                                                     "CAMERA_FC1_TRIFOCAL_INPUT_IDS = ()\n"),
            "xcontract/data/definitions/usage.py": "class ValueKey:\n    DATA = 'data'\n",
            "xtorch_common/sequence_reader/cassandra_datamodule.py": "class CassandraSceneDataModule: pass\n",
            "xtorch_common/sequence_reader/cassandra_datamodule_config.py": "class CassandraSceneDataModuleConfig: pass\n",
            "xtorch_common/sequence_reader/cassandra_reader.py": ("import enum\nclass OdometrySource(enum.Enum): AUTO = 'auto'\n"
                                                                 "class RadarSource(enum.Enum): HDF5 = 'hdf5'\n"),
            "xtorch_common/sequence_reader/dataset.py": ("class CassandraDataset:\n"
                                                         "    def __init__(self, config, enabled_input_modalities): pass\n"),
        }
        for rel, body in files.items():
            f = stub / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(body, encoding="utf-8")
            for d in f.parents:
                if d == stub:
                    break
                (d / "__init__.py").touch()
        saved = SS.__dict__.get(SS.DATASET_CLASS_NAME)
        try:
            payload = pickle.dumps(SS.make_dataset_class(PickledBase, self.keys(), register=True))
        finally:
            if saved is None:
                SS.__dict__.pop(SS.DATASET_CLASS_NAME, None)
            else:
                SS.__dict__[SS.DATASET_CLASS_NAME] = saved
        code = ("import pickle, sys\n"
                "assert 'gtdebug_capture.scene_source' not in sys.modules\n"
                "cls = pickle.loads(bytes.fromhex(sys.argv[1]))\n"
                "assert cls.__name__ == 'GtdebugCassandraDataset', cls\n"
                "assert [c.__name__ for c in cls.__mro__][1] == 'CassandraDataset', cls.__mro__\n"
                "assert cls.__module__ == 'gtdebug_capture.scene_source'\n"
                "import gtdebug_capture.scene_source as m\n"
                "assert m.GtdebugCassandraDataset is cls and pickle.loads(bytes.fromhex(sys.argv[1])) is cls\n"
                "print('ok')\n")
        adapters = str(Path(SS.__file__).resolve().parents[1])
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([adapters, str(stub)]), "PYTHONDONTWRITEBYTECODE": "1"}
        r = subprocess.run([sys.executable, "-B", "-c", code, payload.hex()], env=env, capture_output=True, text=True,
                           timeout=120)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "ok"), r.stderr[-1500:])

    def test_the_dataset_class_pickles_by_name_for_the_spawn_worker(self):
        saved = SS.__dict__.get(SS.DATASET_CLASS_NAME)
        try:
            cls = SS.make_dataset_class(PickledBase, self.keys(), register=True)
            self.assertIs(getattr(SS, SS.DATASET_CLASS_NAME), cls)
            self.assertEqual((cls.__module__, cls.__qualname__), ("gtdebug_capture.scene_source", SS.DATASET_CLASS_NAME))
            inst = cls(FakeConfig(scene_file=self.scene()), ("RADAR",), radar_debug=SS.RadarDebugOptions(("snr",)))
            back = pickle.loads(pickle.dumps(inst))
            self.assertIs(type(back), cls)
            self.assertEqual(back._gtdebug_options, SS.RadarDebugOptions(("snr",)))
        finally:
            if saved is None:
                SS.__dict__.pop(SS.DATASET_CLASS_NAME, None)
            else:
                SS.__dict__[SS.DATASET_CLASS_NAME] = saved
        with self.assertRaises(AttributeError):
            SS.__getattr__("not_there")


class PickledBase(FakeBase):
    """Top-level (picklable) base for the registration test."""


# ----------------------------------------------------------------------------------------------------------------
class BitIdentityTests(Tmp):
    """The debug sidecar must not change anything the model sees (decision 0005, MI-T-01)."""

    def run_mode(self, radar_debug: str):
        a, b = self.scene("fake_scene_a"), self.scene("fake_scene_b")
        holder = SS.SidecarHolder()
        FakeDataModule.instances.clear()
        out = collect(self, [a, b], "--max_frames", "3", radar_debug=radar_debug, holder=holder)
        predict_args = []

        def predict_step(batch, batch_idx):      # what the model's predict_step receives
            predict_args.append(pickle.dumps((batch, batch_idx)))

        for k, (_s, _i, batch) in enumerate(out):
            predict_step(batch, k)
        return [pickle.dumps(bt) for _, _, bt in out], predict_args, holder

    def test_model_input_is_byte_identical_with_the_sidecar_on_and_off(self):
        off_batches, off_args, off_holder = self.run_mode("off")
        on_batches, on_args, on_holder = self.run_mode("auto")
        self.assertEqual(len(off_batches), 6)
        self.assertEqual(off_batches, on_batches)
        self.assertEqual(off_args, on_args)
        self.assertEqual((off_holder.frames_with_fields, on_holder.frames_with_fields), (0, 6))
        self.assertIsNone(off_holder.current)
        self.assertEqual(SS.sidecar_names(on_holder.current or {}), ["quality", "snr"])

    def test_the_sidecar_key_never_reaches_the_datamodule_hook_or_the_model(self):
        seen = []
        orig = FakeDataModule.on_before_batch_transfer

        def spy(dm, batch, dataloader_idx):
            seen.append(sorted(batch))
            return orig(dm, batch, dataloader_idx)

        with mock.patch.object(FakeDataModule, "on_before_batch_transfer", spy):
            self.run_mode("auto")
        self.assertTrue(seen)
        self.assertTrue(all(SS.SIDECAR_KEY not in keys for keys in seen))

    def test_sidecar_is_off_in_the_loomy_path(self):
        # nothing of the scene source is imported or used by a Loomy capture: the flag only exists for scenes
        self.assertEqual(SS.scene_args_problems(RC.parse_args(["--random_weights"])), [])
        self.assertFalse(SS.is_scene(RC.parse_args(["--random_weights"])))


class BatchCloudsTests(Tmp):
    """sensor_export.batch_clouds writes the debug rows with the same NaN mask as the points."""

    def fake_xcontract(self):
        class InputDataId(enum.Enum):
            RADAR = "radar"
            REF_LIDAR = "ref_lidar"
            FRONT_LIDAR = "front_lidar"

        class ValueKey(enum.Enum):
            DATA = "data"

        def module(name: str, **attrs: Any) -> types.ModuleType:
            m = types.ModuleType(name)
            m.__dict__.update(attrs)
            return m

        mods = {n: module(n) for n in ("xcontract", "xcontract.data", "xcontract.data.definitions")}
        mods["xcontract.data.definitions.inputs"] = module("xcontract.data.definitions.inputs", InputDataId=InputDataId)
        mods["xcontract.data.definitions.usage"] = module("xcontract.data.definitions.usage", ValueKey=ValueKey)
        return mods, InputDataId, ValueKey

    def test_rows_and_spec(self):
        mods, InputDataId, ValueKey = self.fake_xcontract()
        pts = [[1.0, 2.0, 0.1], [NAN, NAN, NAN], [3.0, 4.0, 0.2], [5.0, 6.0, 0.3]]
        feats = [[10.0, -1.0], [NAN, NAN], [11.0, -2.0], [12.0, -3.0]]
        dbg = [[0.5, 7.0], [NAN, NAN], [0.6, 8.0], [NAN, 9.0]]            # NaN values inside real rows stay as loaded
        batch = {InputDataId.RADAR: {ValueKey.DATA: ([pts], [feats])}}
        side = {"names": ["quality,snr"], "values": [dbg]}
        specs: dict = {}
        notes: list[str] = []
        out: dict = {}
        saved = {n: sys.modules.get(n) for n in mods}
        sys.modules.update(mods)
        try:
            clouds = SE.batch_clouds(batch, None, specs, notes.append, None, radar_debug=side, debug_out=out)
        finally:
            for n, m in saved.items():
                if m is None:
                    sys.modules.pop(n, None)
                else:
                    sys.modules[n] = m
        self.assertEqual(len(clouds["radar"][1]), 3)
        names, rows = out["radar"]
        self.assertEqual(names, ["quality", "snr"])
        self.assertEqual(len(rows), 3)                                    # same mask as the points
        self.assertEqual(rows[0], [0.5, 7.0])
        self.assertEqual(rows[1], [0.6, 8.0])
        self.assertTrue(math.isnan(rows[2][0]) and rows[2][1] == 9.0)
        self.assertEqual((specs["radar"]["debug_fields"], specs["radar"]["debug_tensor"]),
                         (["quality", "snr"], "s0.radar.debug"))
        self.assertEqual(specs["radar"]["tensor"], "s0.radar.points")
        t = SE.debug_tensors(out)
        self.assertEqual(t["s0.radar.debug"][2], [3, 2])
        self.assertFalse(any("do not match" in n for n in notes))

    def test_mismatching_sidecar_is_not_stored_and_noted(self):
        mods, InputDataId, ValueKey = self.fake_xcontract()
        batch = {InputDataId.RADAR: {ValueKey.DATA: ([[[1.0, 2.0, 0.1], [3.0, 4.0, 0.2]]], [[[1.0], [2.0]]])}}
        notes: list[str] = []
        out: dict = {}
        saved = {n: sys.modules.get(n) for n in mods}
        sys.modules.update(mods)
        try:
            SE.batch_clouds(batch, None, {}, notes.append, None, radar_debug={"names": ["q"], "values": [[[1.0]]]},
                            debug_out=out)
        finally:
            for n, m in saved.items():
                if m is None:
                    sys.modules.pop(n, None)
                else:
                    sys.modules[n] = m
        self.assertEqual(out, {})
        self.assertTrue(any("do not match" in n for n in notes))

    def test_a_frame_with_another_field_set_is_dropped_and_counted(self):
        mods, InputDataId, ValueKey = self.fake_xcontract()
        pts, feats = [[1.0, 2.0, 0.1]], [[1.0]]
        batch = {InputDataId.RADAR: {ValueKey.DATA: ([pts], [feats])}}
        specs: dict = {}
        notes: list[str] = []
        saved = {n: sys.modules.get(n) for n in mods}
        sys.modules.update(mods)
        try:
            outs = []
            for names in (["a", "b"], ["a"], ["a", "c"], ["a", "b"]):
                out: dict = {}
                SE.batch_clouds(batch, None, specs, notes.append, None,
                                radar_debug={"names": [",".join(names)], "values": [[[1.0] * len(names)]]}, debug_out=out)
                outs.append(bool(out))
        finally:
            for n, m in saved.items():
                if m is None:
                    sys.modules.pop(n, None)
                else:
                    sys.modules[n] = m
        self.assertEqual(outs, [True, False, False, True])
        self.assertEqual(specs["radar"]["debug_fields"], ["a", "b"])
        self.assertEqual(specs["radar"]["debug_frames_dropped"], 2)
        self.assertEqual(len([n for n in notes if "differ from the first frame" in n]), 1)

    def test_scene_id_is_the_resolved_stem(self):
        d = self.scene("real_name").parent
        spec = SS.SceneSpec(str(d / "sub" / ".." / "real_name.scene"))
        self.assertEqual(spec.scene_id, "real_name")

    def test_debug_rows_follow_real_rows(self):
        xyz = [[1, 2, 3], [NAN, 0, 0], [4, 5, 6]]
        self.assertEqual(SE.debug_rows(xyz, [[1.0], [2.0], [3.0]]), [[1.0], [3.0]])
        self.assertEqual(SE.debug_tensors({}), {})


# ----------------------------------------------------------------------------------------------------------------
class ProvenanceTests(Tmp):
    def test_manifest_data_block(self):
        p = self.scene(body="index text")
        sy = self.tmp / "syscal.json"
        sy.write_text("{}", encoding="utf-8")
        a = self.args("--syscal", str(sy), "--odometry_source", "getk", "--radar_source", "getk", "--mock_calstorage",
                      "--max_frames", "5", scene=p)
        plan = SS.ensure_plan(run_config(), a, self.tmp / "ref", ref=make_ref())
        d = SS.scene_provenance(plan, a)
        json.dumps(d)                                                    # manifest-ready
        self.assertEqual((d["kind"], d["gt"], d["origin"]), ("scene", False, "mono_default"))
        self.assertEqual((d["odometry_source"], d["radar_source"], d["camera_context"]), ("getk", "getk", "A"))
        self.assertEqual((d["camera_timesync"], d["mock_calstorage"], d["radar_debug_fields"]), (False, True, None))
        self.assertEqual(len(d["syscal_sha256"]), 64)
        s = d["scenes"][0]
        self.assertEqual((s["id"], s["file"], s["num_frames"], s["start_frame_id"], s["every_n_frames"]),
                         ("fake_scene_a", str(p), 5, -1, 1))
        import hashlib

        self.assertEqual(s["index_sha256"], hashlib.sha256(b"index text").hexdigest())

    def test_unreadable_files_give_none_and_context_none_is_named(self):
        plan = SS.ScenePlan([SS.SceneSpec(str(self.tmp / "gone.scene"))], FakeConfig(camera_context_filter=None),
                            "config", SS.RadarDebugOptions(("snr",)))
        d = SS.scene_provenance(plan, None)
        self.assertEqual((d["scenes"][0]["index_sha256"], d["syscal_sha256"], d["camera_context"],
                          d["radar_debug_fields"]), (None, None, "none", ["snr"]))


# ----------------------------------------------------------------------------------------------------------------
class FakeDtype:
    kind = "f"

    def __str__(self):
        return "float32"


class ProbeTests(Tmp):
    def test_probe_reports_sensors_and_raw_radar_keys(self):
        class Cam(enum.Enum):
            FC1 = "fc1"
            TV = "tv"

        class FakeScene:
            def __init__(self, path, syscal, odom, radar, apply_camera_timesync=False):
                self.available_cameras = [Cam.FC1, Cam.TV]
                self.available_radars = ["fl", "fr"]
                self.available_lidars = {}
                self.ego_motion = SimpleNamespace(ego_pose_timestamps_ns=[1, 2, 3])
                self.odom = odom

        class FakeReader:
            def __init__(self, **kw):
                self.kw = kw

            num_frames = 42

            def __call__(self):
                yield None, {"x": SimpleNamespace(dtype=FakeDtype(), shape=(3,)), "label": ["a", "b"]}, None, None
                yield None, None, None, None

        scene_mod = SimpleNamespace(Scene=FakeScene, CameraName=Cam)
        reader_mod = SimpleNamespace(Reader=FakeReader, ReaderConfig=lambda **kw: SimpleNamespace(**kw), override={})
        args = self.args("--odometry_source", "getk", scene=self.scene())
        res = SS.probe_scene(SS.SceneSpec(str(self.scene())), args, make_ref(), frames=2, scene_module=scene_mod,
                             reader_module=reader_mod)
        json.dumps(res)
        self.assertEqual((res["cameras"], res["radars"], res["odometry_source"], res["ego_samples"],
                          res["frames_available"]), (["fc1", "tv"], ["fl", "fr"], "getk", 3, 42))
        self.assertEqual(res["radar_frames"][0]["x"], {"dtype": "float32", "length": 3})
        self.assertIsNone(res["radar_frames"][1])


class StreamTests(Tmp):
    """--probe --streams: every stream of the .scene, and the CAN / FlexRay messages of a .recbin (fake loaders)."""

    @staticmethod
    def entry(mt, mid, t, payload):
        return SimpleNamespace(msgtype=SimpleNamespace(name=mt), msgid=mid, timestamp=t, payload=payload)

    def recbin(self):
        e = self.entry
        ents = [e("can", 0x100, 10.0 + 0.1 * k, bytes([k % 2, 7, 0, 0])) for k in range(50)]     # 10 Hz, byte 0 toggles
        ents += [e("flexray", 0x2A0, 10.0 + 0.5 * k, b"\x01\x02\x03\x04") for k in range(10)]     # static payload
        ents += [e("can", 0x200, 12.0, bytes([9, 9])), e("can", 0x200, 12.5, bytes([9, 9])), e("can", 0x200, 14.0, bytes([200, 9]))]
        return SimpleNamespace(version=11061, header=SimpleNamespace(entries=ents))

    def test_recbin_summary_counts_rates_and_samples(self):
        r = SS.recbin_summary(self.recbin())
        json.dumps(r)
        self.assertEqual((r["messages"], r["msgtype_counts"]), (63, {"can": 53, "flexray": 10}))
        ids = {(i["msgtype"], i["msgid"]): i for i in r["ids"]}
        can = ids[("can", 0x100)]
        self.assertEqual((can["count"], can["msgid_hex"], can["rate_hz"], can["first_s"]), (50, "0x100", 10.0, 0.0))
        self.assertEqual(can["samples_hex"], ["00070000", "01070000", "00070000"])
        self.assertEqual(ids[("flexray", 0x2A0)]["rate_hz"], 2.0)
        self.assertEqual(r["ids"][0]["msgid"], 0x100)            # most frequent first
        self.assertNotIn("around", can)

    def test_around_lists_the_ids_whose_payload_changes(self):
        r = SS.recbin_summary(self.recbin(), around_s=2.0, around_window_s=0.5)       # 12.0 s absolute
        ids = {i["msgid"]: i["around"] for i in r["ids"]}
        self.assertTrue(ids[0x100]["changes"])
        self.assertEqual(ids[0x100]["changed_byte_positions"], [0])
        self.assertFalse(ids[0x2A0]["changes"])
        self.assertEqual((ids[0x200]["messages_in_window"], ids[0x200]["distinct_payloads"]), (2, 1))
        self.assertEqual((ids[0x200]["payloads_not_seen_outside"], ids[0x200]["novel_hex"]), (1, ["0909"]))   # the 14 s payload differs

    def test_around_keeps_a_bounded_number_of_distinct_payloads_per_id(self):
        """A counter-like signal has one distinct payload per message: memory and output stay bounded and the truncation is noted."""
        e = self.entry
        n = SS.MAX_PAYLOADS_PER_ID * 3
        ents = [e("can", 0x300, 10.0 + 0.001 * k, k.to_bytes(4, "little")) for k in range(n)]                # all inside the window
        ents += [e("can", 0x300, 20.0 + 0.001 * k, (100000 + k).to_bytes(4, "little")) for k in range(n)]    # all outside
        r = SS.recbin_summary(SimpleNamespace(version=11061, header=SimpleNamespace(entries=ents)), around_s=0.2, around_window_s=0.5)
        a = r["ids"][0]["around"]
        json.dumps(r)
        self.assertEqual(a["distinct_payloads"], SS.MAX_PAYLOADS_PER_ID)
        self.assertEqual(a["payloads_truncated"], {"inside": n - SS.MAX_PAYLOADS_PER_ID, "outside": n - SS.MAX_PAYLOADS_PER_ID,
                                                   "cap": SS.MAX_PAYLOADS_PER_ID})
        self.assertTrue(a["changes"])

    def test_old_format_timestamps_are_nanoseconds(self):
        e = self.entry
        rec = SimpleNamespace(version=1, header=SimpleNamespace(entries=[e("can", 1, 1_000_000_000, b"a"), e("can", 1, 3_000_000_000, b"b")]))
        r = SS.recbin_summary(rec)
        self.assertEqual((r["ids"][0]["rate_hz"], r["duration_s"]), (0.5, 2.0))

    def test_scene_streams_lists_every_stream_and_survives_a_bad_recbin(self):
        sc = self.scene("fake_scene_s")
        (sc.parent / "bus.recbin").write_bytes(b"x" * 10)
        (sc.parent / "bad.recbin").write_bytes(b"y")
        doc = [{"params": {"mapping": [{"dest": "flexray_msg"}]}, "filename": "bus.recbin"},
               {"params": {"mapping": [{"dest": "bad"}]}, "filename": "bad.recbin"},
               {"params": {"mapping": [{"dest": "cam"}]}, "filename": "cam.mp4"},
               {"params": {}, "filename": "x.bin"}]

        def load_recbin(p):
            if p.name == "bad.recbin":
                raise ValueError("damaged")
            return self.recbin()
        out = SS.scene_streams(SS.SceneSpec(str(sc)), load_scene=lambda p: doc, load_recbin=load_recbin)
        json.dumps(out)
        self.assertEqual([o["dest"] for o in out], ["flexray_msg", "bad", "cam", "?"])
        self.assertEqual((out[0]["size_bytes"], out[0]["recbin"]["messages"]), (10, 63))
        self.assertIn("ValueError: damaged", out[1]["recbin_error"])
        self.assertEqual((out[2]["exists"], "recbin" in out[2]), (False, False))

    def test_missing_reference_is_a_clear_exit(self):
        sc = self.scene("fake_scene_t")
        with self.assertRaises(SystemExit):                          # no reference on this machine: a clear exit, no traceback
            SS.scene_streams(SS.SceneSpec(str(sc)))


if __name__ == "__main__":
    unittest.main()
