"""Fake modules at the reference / torch / omegaconf boundary of the capture (installed through ``sys.modules``).

``install()`` registers: torch (fake_torch), omegaconf, and the reference packages the capture imports lazily
(xtorch, xtorch_common, xtorch_extensions, xtorch_usecases, xcontract; xusecases, loomy, loomy_usecases and evil only
as empty packages, so any other import fails as a missing module would). Names, attributes and shapes follow the
reference as hooks.py, run_capture.py and scene_source.py use them; the detector itself is fake_model.py.
Nothing of the workspace is patched: only imports resolve to these fakes. Every boundary call is traced
(fake_trace.py).
"""

from __future__ import annotations

import sys
import types
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum, Flag
from pathlib import Path
from typing import Any

import fake_model as M
import fake_torch as torch
import fake_trace as T
import numpy as np
from fake_model import InputDataId, ModelSpec, Usage, ValueKey
from fake_torch import Module, _t

BOX_3D_RELEASE_TASK_ID = "multiviewbox3d_embd"
ROOTS = (
    "xtorch",
    "xtorch_common",
    "xtorch_extensions",
    "xtorch_usecases",
    "xcontract",
    "xusecases",
    "loomy",
    "loomy_usecases",
    "evil",
)


# ---- config -------------------------------------------------------------------------------------------------------
class Cfg:
    """A config node: after ``finalize`` every attribute set is traced with its dotted path."""

    def __init__(self, _path: str = "", **kw: Any) -> None:
        self.__dict__["_path"], self.__dict__["_live"] = _path, False
        for k, v in kw.items():
            self.__dict__[k] = v

    def __setattr__(self, name: str, value: Any) -> None:
        if self.__dict__.get("_live"):
            T.record("config.set", path=f"{self._path}.{name}".strip("."), value=value)
        self.__dict__[name] = value

    def __getattr__(self, name: str) -> Any:  # only reached for names that were never set
        raise AttributeError(f"{self.__dict__.get('_path', '')}.{name}")

    def go_live(self) -> None:
        for k, v in list(self.__dict__.items()):
            if isinstance(v, Cfg) and not k.startswith("_"):
                v.go_live()
        self.__dict__["_live"] = True


class LoomyData(Cfg):
    def get_effective_dataset_basepath(self) -> str:
        return str(self.local_dataset_basepath if self.use_local_dataset else self.dataset_basepath)

    def get_effective_dataset_name(self) -> str:
        return str(self.local_dataset_name if self.use_local_dataset else self.dataset_name)


@dataclass
class IteratorConfig:
    task_identifiers: list = field(default_factory=lambda: ["sparse_detection"])
    recording_filter_module_name: str = ""
    recording_filter_function_name: str = ""


class SparseDetectionTask:
    def __init__(self, tid: str) -> None:
        self._tid = tid

    def identifier(self) -> str:
        return self._tid

    def _build_class_names_to_ids(self) -> dict[str, int]:
        return {"car": 1, "truck": 2, "bike": 3, "pedestrian": 4}


class OccupancyTask:
    def identifier(self) -> str:
        return "occupancy"


class TaskCollection:
    def __init__(self, tid: str) -> None:
        self._tid = tid
        self.enabled_task_to_config = {tid: object(), "occupancy": object()}

    def trainable_tasks_and_dependencies(self) -> tuple[list, dict]:
        return [SparseDetectionTask(self._tid), OccupancyTask()], {}


class RunConfig(Cfg):
    def finalize(self) -> None:
        T.record("config.finalize", config_name=self.config_name)
        self.go_live()

    def multi_task_collection(self) -> TaskCollection:
        return TaskCollection("sparse_detection")


DEFAULT_RECORDINGS = [["rec_alpha", 5], ["rec_beta", 4], ["rec_gamma", 3]]


def make_config(name: str) -> RunConfig:
    lidar = "ground_truth" in name
    c = RunConfig("")
    c.config_name = name
    c.enable_debug_data_logging = True
    c.fake = Cfg(
        "fake",
        radar=not lidar,
        lidar=lidar,
        views=2,
        layers=2,
        num_pts=2,
        compute_weights=False,
        camera_head=not lidar,
        recordings=[list(r) for r in DEFAULT_RECORDINGS],
        radar_points=24,
        interrupt_after=0,
    )
    stream = Cfg("data_loader_config", input_stream_name="label_dyo", label_definition=object())
    c.loomy_data_config = LoomyData(
        "loomy_data_config",
        use_local_dataset=False,
        local_dataset_basepath="/data/fake_loomy",
        local_dataset_name="fake",
        dataset_basepath="remote://fake",
        dataset_name="fake",
        dataset_version="1",
        batch_size_val=2,
        drop_last=True,
        num_workers_val=0,
        dataset_split=None,
        shuffle_level="recording",
        iterator_configs={"detection": IteratorConfig()},
        input_stream_configs=[stream],
    )
    c.training_config = Cfg(
        "training_config",
        enabled_input_modalities=(InputDataId.CAMERA_FC1_TRIFOCAL_CNN_FAR, InputDataId.RADAR),
        enable_temporal_training=True,
        enable_bev_temporal_aggregation=False,
        strict_loading=True,
    )
    c.trainer = Cfg("trainer", precision="bf16-mixed", float32_matmul_precision="high", benchmark=False)
    c.eval_config = Cfg("eval_config", eval_onnx_model_file="x.onnx", qnn_backend="qnn", eval_torch_model=False)
    tc = Cfg(
        "task_configs.sparse_detection",
        bev_layout=Cfg(x_min=-20.0, y_min=-10.0, x_max=40.0, y_max=10.0),
        fusion_bev_layout=None,
        head_config=Cfg(fusion_head_params=Cfg(detection_range=M.DetRange())),
        fov_metric_ranges_deg={"fc1": [-30.0, 30.0], "radar_front": [-60.0, 60.0]},
        eval_objectness_threshold=0.3,
        radar_data_id=None if lidar else InputDataId.RADAR,
    )
    c.task_configs = Cfg("task_configs", sparse_detection=tc)
    return c


def model_spec(config: Any) -> ModelSpec:
    f = config.fake
    return ModelSpec(
        radar=bool(f.radar),
        lidar=bool(f.lidar),
        views=int(f.views),
        layers=int(f.layers),
        num_pts=int(f.num_pts),
        compute_weights=bool(f.compute_weights),
        camera_head=bool(f.camera_head),
    )


def _parse(text: str) -> Any:
    low = text.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("null", "none"):
        return None
    for conv in (int, float):
        try:
            return conv(text)
        except ValueError:
            pass
    return text


class _OmegaConf:
    """omegaconf.OmegaConf: dotlist overrides are applied in order and traced."""

    @staticmethod
    def from_dotlist(items: list[str]) -> list[str]:
        T.record("omegaconf.from_dotlist", items=list(items))
        return list(items)

    @staticmethod
    def merge(config: Any, dotlist: list[str]) -> Any:
        T.record("omegaconf.merge", n=len(dotlist))
        for item in dotlist:
            key, _, val = item.partition("=")
            *path, leaf = key.split(".")
            node = config
            for part in path:
                node = getattr(node, part)
            if leaf not in node.__dict__:
                raise KeyError(f"Key '{leaf}' is not in struct (override {item!r})")
            node.__dict__[leaf] = _parse(val)
        return config

    @staticmethod
    def to_object(config: Any) -> Any:
        return config

    @staticmethod
    def structured(config: Any) -> Any:
        return config

    @staticmethod
    def to_yaml(config: Any, resolve: bool = False) -> str:
        return f"config_name: {config.config_name}\n"


class Registry:
    """The override registry of ``load_raw_config``: nothing is registered for the ``long`` run mode."""

    def get(self, key: Any) -> Any:
        T.record("registry.get", key=str(getattr(key, "value", key)))
        return None


class PipelineStep(Enum):
    EVALUATE_TORCH = 3


class RunMode(str, Enum):  # noqa: UP042
    SHORT = "short"
    MEDIUM = "medium"
    LONG = "long"


class RuntimeEnvironment(str, Enum):  # noqa: UP042
    LOCAL = "LOCAL"
    AZURE = "AZURE"
    KUBERNETES = "KUBERNETES"


def load_raw_config(collection: Any, step: Any, io: Any, name: str) -> tuple[Any, Registry]:
    T.record("load_raw_config", config_name=name, step=step.name)
    return make_config(name), Registry()


# ---- checkpoint ---------------------------------------------------------------------------------------------------
class StateDictApplicationOptions(Flag):
    IGNORE_MISSING_OR_UNEXPECTED_NAMES = 1
    IGNORE_SHAPE_AND_DTYPE_MISMATCHES = 2


def load(path: Any, map_location: Any = None) -> dict:
    Path(path).read_bytes()  # the file must exist
    T.record("checkpoint.load", map_location=map_location)
    return {"state_dict": {**M.state_dict_of_fake(), "loss_fn.weight": _t(np.zeros(1), np.float32)}}


def filter_out_loss_fn(sd: dict) -> dict:
    return {k: v for k, v in sd.items() if not k.startswith("loss_fn")}


def apply_state_dict(*, target: Any, checkpoint: Any, options: Any = None) -> None:
    T.record(
        "checkpoint.apply_state_dict",
        options=None if options is None else str(options),
        keys=sorted(checkpoint["state_dict"]),
    )


# ---- lightning-like bases (the capture's is_overridden_hook looks at the defining module) -------------------------
class _LightningHooks:
    def on_before_batch_transfer(self, batch: Any, idx: int) -> Any:
        T.record("lightning.on_before_batch_transfer", owner=type(self).__name__)  # the default does nothing
        return batch

    def transfer_batch_to_device(self, batch: Any, device: Any, idx: int) -> Any:
        return batch

    def on_after_batch_transfer(self, batch: Any, idx: int) -> Any:
        return batch


class _LightningDataModule(_LightningHooks):
    pass


class _LightningModule(_LightningHooks):
    pass


_LightningDataModule.__module__ = "lightning.pytorch.core.datamodule"
_LightningModule.__module__ = "lightning.pytorch.core.module"
_LightningHooks.__module__ = "lightning.pytorch.core.hooks"


# ---- data ---------------------------------------------------------------------------------------------------------
def frame_batch(slots: Sequence[tuple[str | None, int]], cfg: Any) -> dict:
    """One batch: per slot a frame ``(sequence, frame index)`` or a dummy ``(None, -1)`` (padding)."""
    B = len(slots)
    names = [n if n is not None else "" for n, _ in slots]
    idx = [i for _, i in slots]
    valid = [n is not None for n, _ in slots]
    poses = np.tile(np.eye(4), (B, 1, 1, 1))
    ts = np.zeros((B, 1), np.int64)
    gt: dict[str, list] = {k: [] for k in ("cls", "ctr", "dim", "rot", "mask", "tid", "vel")}
    pts = np.zeros((B, int(cfg.fake.radar_points), M.RADAR_COLS), np.float32)
    for b, (n, i) in enumerate(slots):
        g = M.frame_rng(n or "", i, 99)
        yaw = 0.02 * i
        poses[b, 0, :2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
        poses[b, 0, 0, 3], poses[b, 0, 1, 3] = 1.5 * i, 0.1 * i
        ts[b, 0] = 1_000_000_000 + 100_000_000 * i
        gt["cls"].append([1, 2, 3])
        gt["ctr"].append([[10.0 + i, 2.0, 0.5], [20.0, -3.0 + 0.1 * i, 0.7], [5.0, 5.0, 0.4]])
        gt["dim"].append([[4.0, 1.8, 1.5], [8.0, 2.4, 3.0], [1.0, 0.5, 1.2]])
        gt["rot"].append([np.eye(3).tolist()] * 3)
        gt["mask"].append([True, True, False])
        gt["tid"].append([1, 2, 3])
        gt["vel"].append([[1.0, 0.0], [0.0, 0.5], [0.0, 0.0]])
        if valid[b] and cfg.fake.radar:
            p = g.normal(0, 8, (pts.shape[1], M.RADAR_COLS))
            p[:, 5] = -0.05 * g.integers(0, 8, pts.shape[1])  # delta_t: scan age 0..7 (x 50 ms)
            p[:, 4] = g.normal(-5, 8, pts.shape[1])  # rcs
            p[:, 6], p[:, 7] = g.integers(0, 3, pts.shape[1]), 1
            pts[b] = p
    gt_t = M.BoxGT(
        [["auto", "manual", "auto"]] * B,
        _t(gt["cls"], np.int64),
        _t(gt["ctr"], np.float32),
        _t(gt["dim"], np.float32),
        _t(gt["rot"], np.float32),
        _t(gt["mask"]),
        _t(gt["tid"], np.int64),
        _t(gt["vel"], np.float32),
        _t(ts[:, 0], np.int64),
    )
    batch: dict = {
        InputDataId.FRAME_META: {ValueKey.DATA: M.Meta(names, _t(idx, np.int64)), ValueKey.VALID: _t(valid)},
        InputDataId.ODOM: {
            ValueKey.DATA: M.EgoMotionData(
                _t(poses, np.float64), _t(ts), _t(np.zeros((B, 1, 3))), _t(np.full((B, 1, 3), 0.01))
            )
        },
    }
    if cfg.fake.radar:
        batch[InputDataId.RADAR] = {ValueKey.DATA: M.RadarData(_t(pts[..., :3]), _t(pts[..., 3:]))}
    batch[BOX_3D_RELEASE_TASK_ID] = {ValueKey.DATA: gt_t}
    return batch


class RelOdom:
    """The stateful relative-odometry step of the datamodules' ``on_before_batch_transfer``."""

    def __init__(self) -> None:
        self.prev: dict[int, tuple[str, np.ndarray, int]] = {}
        self.calls = 0

    def __call__(self, batch: dict) -> dict:
        self.calls += 1
        T.record("on_before_batch_transfer", call=self.calls)
        meta = batch[InputDataId.FRAME_META][ValueKey.DATA]
        ego = batch[InputDataId.ODOM][ValueKey.DATA]
        poses, ts = np.asarray(ego.ego_poses)[:, 0], np.asarray(ego.ego_pose_timestamps_ns)[:, 0]
        rel = np.tile(np.eye(4), (len(poses), 1, 1))
        dt = np.zeros((len(poses), 1))
        for b, name in enumerate(meta.sequence_name):
            last = self.prev.get(b)
            if last is not None and last[0] == name:
                rel[b] = np.linalg.inv(poses[b]) @ last[1]
                dt[b, 0] = (ts[b] - last[2]) / 1e9
            self.prev[b] = (name, poses[b].copy(), int(ts[b]))
        out = dict(batch)
        out[InputDataId.REL_ODOM] = {ValueKey.DATA: M.RelativeEgoMotionData(_t(rel, np.float64), _t(dt))}
        return out


class LoomyDataModule(_LightningDataModule):
    """The Loomy datamodule: overrides only on_before_batch_transfer (xtorch_common/datasets/loomy/data_module.py:499)."""

    def __init__(self, config: Any) -> None:
        self._cfg = config
        self._rel = RelOdom()
        T.record("dm.create", kind="loomy", batch_size_val=int(config.loomy_data_config.batch_size_val))

    def setup(self, stage: str) -> None:
        T.record("dm.setup", stage=stage)

    def teardown(self, stage: str) -> None:
        T.record("dm.teardown", stage=stage)

    def on_before_batch_transfer(self, batch: Any, idx: int) -> Any:
        return self._rel(batch)

    def predict_dataloader(self) -> Any:
        ldc = self._cfg.loomy_data_config
        T.record("dm.predict_dataloader", batch_size=int(ldc.batch_size_val), drop_last=bool(ldc.drop_last))
        B = int(ldc.batch_size_val)
        streams: list[list[tuple[str, int]]] = [[] for _ in range(B)]
        for k, (name, n) in enumerate(self._cfg.fake.recordings):
            streams[k % B] += [(str(name), i) for i in range(int(n))]
        steps = max(len(s) for s in streams)
        if ldc.drop_last:
            steps = min(len(s) for s in streams)
        for t in range(steps):
            slots = [s[t] if t < len(s) else (None, -1) for s in streams]
            yield frame_batch(slots, self._cfg)
            if self._cfg.fake.__dict__.get("interrupt_after") == t + 1:  # Ctrl-C in the middle of the run
                import signal

                signal.raise_signal(signal.SIGINT)


def get_data_module(config: Any) -> LoomyDataModule:
    return LoomyDataModule(config)


# ---- model module -------------------------------------------------------------------------------------------------
class MultiModalUseCaseInferenceModule(Module, _LightningModule):
    """predict_step as TemporalInferenceModule does: reset the temporal state on a new sequence, then the backend."""

    def __init__(self, config: Any, tasks: list, task_dependencies: Any = None, *, dont_build_metrics: bool = False):
        super().__init__()
        ids = [t.identifier() for t in tasks if isinstance(t, SparseDetectionTask)]
        self.backend = M.TorchBackend(M.TemporalMultiTaskModel(model_spec(config), ids))
        self.backends = [self.backend]
        self._last: dict[int, str] = {}
        T.record("module.build", tasks=[t.identifier() for t in tasks], dont_build_metrics=dont_build_metrics)
        self.freeze()

    def state_dict(self) -> dict:
        return M.state_dict_of_fake()

    def to(self, device: Any) -> MultiModalUseCaseInferenceModule:
        T.record("module.to", device=str(device))
        return self

    def transfer_batch_to_device(self, batch: Any, device: Any, idx: int) -> Any:
        T.record("transfer_batch_to_device", device=str(device))
        return batch

    def on_after_batch_transfer(self, batch: Any, idx: int) -> Any:
        T.record("on_after_batch_transfer")
        return batch

    def predict_step(self, batch: Any, batch_idx: int) -> dict:
        meta = batch[InputDataId.FRAME_META][ValueKey.DATA]
        names = [str(n) for n in meta.sequence_name]
        new = [self._last.get(b) != n for b, n in enumerate(names)]
        for b, n in enumerate(names):
            self._last[b] = n
        if any(new):
            T.record("reset_temporal_state", mask=new)
            for be in self.backends:
                be.reset_temporal_state(new)
        Module.CALLS = []
        try:
            out = self.backend(batch)
            calls = Module.CALLS
        finally:
            Module.CALLS = None
        T.record(
            "predict_step",
            idx=batch_idx,
            seqs=names,
            frames=[int(i) for i in np.asarray(meta.frame_idx)],
            calls=self._calls_text(calls),
        )
        return {self.backend.name: out}

    def _calls_text(self, calls: list[str]) -> Any:
        """The module paths called in this forward; later forwards with the same list only say so."""
        key = "|".join(calls)
        if key == getattr(self, "_first_calls", None):
            return "same as the first forward"
        self.__dict__["_first_calls"] = key
        return calls


# ---- scene source (decision 0005) ----------------------------------------------------------------------------------
class OdometrySource(str, Enum):  # noqa: UP042
    FLEXRAY = "flexray"


class RadarSource(str, Enum):  # noqa: UP042
    RADAR_5R = "radar_5r"


class CassandraSceneDataModuleConfig(Cfg):
    def __init__(self, **kw: Any) -> None:
        super().__init__(
            "scene_config",
            odometry_source=OdometrySource.FLEXRAY,
            radar_source=RadarSource.RADAR_5R,
            syscal_file=None,
            mock_calstorage_reader_results=False,
            apply_camera_timesync=False,
            camera_context_filter=None,
            batch_size_val=1,
            num_workers_val=1,
            scene_file=None,
            start_frame_id=-1,
            num_frames=-1,
            every_n_frames=1,
            common_transforms=None,
            load_view_occlusion_masks=False,
        )
        self.__dict__.update(kw)


def get_sequence_runner_data_config_trifocal(views: Any, streams: Any) -> CassandraSceneDataModuleConfig:
    T.record("scene.trifocal_builder")
    return CassandraSceneDataModuleConfig(load_view_occlusion_masks=True)


def get_sequence_runner_input_modalities(enabled: tuple, include_lidar_in_visualization: bool = False) -> tuple:
    return tuple(enabled)


class CassandraDataset:
    """The reference scene dataset: one batch-1 sample per frame; the radar dict goes through _get_radar_data_dict."""

    def __init__(self, config: Any, enabled_input_modalities: Any) -> None:
        self._config = config
        self._radar_features = ["x", "y", "z"]
        self._max_num_radar_points = 24

    def _get_radar_data_dict(self, radar_dict: Any) -> Any:
        return radar_dict

    def __iter__(self) -> Any:
        cfg = self._config
        name = Path(str(cfg.scene_file)).resolve().stem
        n = int(cfg.num_frames) if int(cfg.num_frames) > 0 else 4
        fake = Cfg("fake", radar=True, radar_points=24)
        for i in range(n):
            self._get_radar_data_dict({"x": np.zeros(3)})
            sample = frame_batch([(name, i)], types.SimpleNamespace(fake=fake))
            sample.pop(BOX_3D_RELEASE_TASK_ID)  # a recording has no ground truth
            yield sample


class CassandraSceneDataModule(_LightningDataModule):
    def __init__(self, config: Any, enabled_input_modalities: Any = (), dataset_factory: Any = None) -> None:
        self._cfg, self._mods, self._factory = config, enabled_input_modalities, dataset_factory
        self._rel = RelOdom()
        T.record("dm.create", kind="scene", scene=Path(str(config.scene_file)).stem)

    def setup(self, stage: str) -> None:
        T.record("dm.setup", stage=stage)

    def teardown(self, stage: str) -> None:
        T.record("dm.teardown", stage=stage)

    def on_before_batch_transfer(self, batch: Any, idx: int) -> Any:
        return self._rel(batch)

    def predict_dataloader(self) -> Any:
        T.record("dm.predict_dataloader", batch_size=1)
        return iter(self._factory(self._cfg, self._mods))


# ---- install ------------------------------------------------------------------------------------------------------
def _mod(name: str, **attrs: Any) -> types.ModuleType:
    m = sys.modules.get(name) or types.ModuleType(name)
    m.__path__ = []  # type: ignore[attr-defined]  (a package: unknown sub-imports fail like missing modules)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m


def install() -> None:
    """Register every fake module. Call before the capture imports anything of the reference."""
    torch.install()
    _mod("omegaconf", OmegaConf=_OmegaConf)
    for root in ROOTS:
        _mod(root)
    _mod("xcontract.training"), _mod("xcontract.training.run_mode", RunMode=RunMode)
    _mod("xcontract.data"), _mod("xcontract.data.definitions")
    _mod("xcontract.data.definitions.usage", Usage=Usage, ValueKey=ValueKey)
    _mod(
        "xcontract.data.definitions.inputs",
        InputDataId=InputDataId,
        CAMERA_FC1_TRIFOCAL_INPUT_IDS=(
            InputDataId.CAMERA_FC1_TRIFOCAL_CNN_FAR,
            InputDataId.CAMERA_FC1_TRIFOCAL_CNN_MID,
            InputDataId.CAMERA_FC1_TRIFOCAL_CNN_WIDE,
        ),
    )
    (
        _mod("xtorch_common.config"),
        _mod("xtorch_common.config.config_manager", IOSettings=lambda **kw: kw, load_raw_config=load_raw_config),
    )
    _mod("xtorch_common.environment", RuntimeEnvironment=RuntimeEnvironment)
    _mod("xtorch_common.pipeline", PipelineStep=PipelineStep)
    _mod("xtorch_common.datasets"), _mod("xtorch_common.datasets.alliance")
    _mod("xtorch_common.datasets.alliance.factory", BOX_3D_RELEASE_TASK_ID=BOX_3D_RELEASE_TASK_ID)
    (
        _mod("xtorch_common.sequence_reader"),
        _mod("xtorch_common.sequence_reader.cassandra_datamodule", CassandraSceneDataModule=CassandraSceneDataModule),
    )
    _mod(
        "xtorch_common.sequence_reader.cassandra_datamodule_config",
        CassandraSceneDataModuleConfig=CassandraSceneDataModuleConfig,
    )
    _mod("xtorch_common.sequence_reader.cassandra_reader", OdometrySource=OdometrySource, RadarSource=RadarSource)
    _mod("xtorch_common.sequence_reader.dataset", CassandraDataset=CassandraDataset)
    (
        _mod("xtorch.training"),
        _mod(
            "xtorch.training.checkpoint",
            StateDictApplicationOptions=StateDictApplicationOptions,
            apply_state_dict=apply_state_dict,
            load=load,
        ),
    )
    _mod("xtorch.nn"), _mod("xtorch.nn.module", ModuleState=M.ModuleState)
    _mod("xtorch.nn.blocks"), _mod("xtorch.nn.blocks.reduce_conv", ReduceConv1x1=M.ReduceConv1x1)
    _mod("xtorch.nn.encoders"), _mod("xtorch.nn.encoders.voxelizers")
    _mod("xtorch.nn.encoders.voxelizers.definitions", RadarPointFeatureIndex=M.RadarPointFeatureIndex)
    mm = "xtorch_usecases.multimodal"
    for p in (
        mm,
        f"{mm}.configs",
        f"{mm}.common",
        f"{mm}.common.data",
        f"{mm}.modules",
        f"{mm}.tasks",
        f"{mm}.tasks.sparse_detection",
        f"{mm}.components",
        f"{mm}.components.radar",
        f"{mm}.components.radar.nn",
        f"{mm}.components.radar.nn.voxelizers",
        f"{mm}.scripts",
        f"{mm}.configs.model",
        f"{mm}.configs.model.release_temporal",
    ):
        _mod(p)
    _mod(f"{mm}.configs.config_collection", MULTIMODAL_CONFIGS=object())
    _mod(
        f"{mm}.configs.model.release_temporal.model",
        get_sequence_runner_data_config_trifocal=get_sequence_runner_data_config_trifocal,
    )
    _mod(f"{mm}.common.checkpoint_loading", filter_out_loss_fn=filter_out_loss_fn)
    _mod(f"{mm}.common.data.dyo_label_utils", DyoLabelClasses=M.DyoLabelClasses)
    _mod(f"{mm}.modules.training", MultiModalUseCaseInferenceModule=MultiModalUseCaseInferenceModule)
    _mod(f"{mm}.modules.data", get_data_module=get_data_module)
    _mod(
        f"{mm}.scripts.sequence_runner_helpers",
        get_sequence_runner_input_modalities=get_sequence_runner_input_modalities,
        _load_scene_configs=lambda path, base: [],
    )
    sd = f"{mm}.tasks.sparse_detection"
    _mod(f"{sd}.task", SparseDetectionTask=SparseDetectionTask)
    _mod(f"{sd}.head", SparseDetectionHead=M.SparseDetectionHead, MultiModalDataHook=M.MultiModalDataHook)
    _mod(
        f"{sd}.fusion_head",
        FusionHead=M.FusionHead,
        InferenceBoxDecoder=M.InferenceBoxDecoder,
        PositionRescaler=M.PositionRescaler,
        _compute_scores_indices_labels_keep_slot=M.compute_scores_indices_labels_keep_slot,
    )
    _mod(
        f"{sd}.memory_manager",
        MemoryManager=M.MemoryManager,
        reorder_topk_indices_keep_slots=M.reorder_topk_indices_keep_slots,
        topk_gather=M.topk_gather,
    )
    _mod(f"{sd}.transformer", TransformerDecoder=M.TransformerDecoder)
    _mod(
        f"{sd}.deformable_cross_attention",
        MultiModalAndLevelDeformableAttention=M.MultiModalAndLevelDeformableAttention,
        PositionPredictor=M.PositionPredictor,
        PositionProjector=M.PositionProjector,
    )
    _mod(
        f"{sd}.definitions",
        CameraOrder=type(
            "CameraOrder",
            (),
            {
                "camera_ordered_ids": (
                    InputDataId.CAMERA_TV,
                    InputDataId.CAMERA_FC1,
                    InputDataId.CAMERA_SCF,
                    InputDataId.CAMERA_RCW,
                )
            },
        ),
    )
    _mod(
        f"{mm}.components.radar.nn.voxelizers.radar_pypillars_voxelizer",
        RadarPypillarsVoxelizer=M.RadarPypillarsVoxelizer,
    )
    _mod("xtorch_extensions.datasets"), _mod("xtorch_extensions.datasets.loomy")
    _mod("xtorch_extensions.datasets.loomy.utilities", ShuffleLevel=Enum("ShuffleLevel", "NONE RECORDING FRAME"))
    T.record("fakes.installed", roots=sorted(ROOTS))
