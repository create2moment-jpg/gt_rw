"""Data source ``scene``: run the model on raw Cassandra ``.scene`` recordings, no Loomy dataset (decision 0005).

The model is fed by the reference's own sequence-runner reader (``xtorch_common.sequence_reader``, the code
``sequence_runner_torch.py`` uses), through the same ``CassandraSceneDataModule`` the reference builds for a scene.
Everything else of ``run_capture`` (config, weights, hooks, bundle writer) is unchanged; only the batch iterator and the
manifest provenance differ. Loomy stays the evaluation reference (decision 0001): a scene run has **no ground truth**
and is a debugging source, never a metric source.

Facts the design rests on (reference, read-only; ``project/`` = the reference checkout)
-----------------------------------------------------------------------------------------
1. ``FrameMetaTuple.first_frame_in_sequence`` defaults to -1 (``xtorch/data/definitions/bev.py``) and
   ``CassandraDataset`` never sets it, so the model's ``NewSequenceCheck`` would fall back to "same sequence only if
   frame_idx == previous + 1" (``new_sequence_check.py``), which the camera context filter, ``every_n_frames`` and frames
   dropped without radar break: the temporal memory would reset on (nearly) every frame. The runner avoids this with
   ``disable_state_reset=True`` and a new module per scene; our capture module resets normally, so the dataset subclass
   here sets the flag: 1 on the first frame of a scene, 0 afterwards (the flag path of ``NewSequenceCheck``).
2. ``RelativeOdometryProcessor`` is stateful and never resets -> one datamodule per scene.
3. ``predict_dataloader`` hard-codes ``multiprocessing_context="spawn"`` (needs >= 1 worker) and the dataset does not
   shard across workers -> exactly one worker, batch size 1, and the dataset class must be importable by name in the
   worker (module-level ``GtdebugCassandraDataset``, built lazily by ``__getattr__`` from the reference class).
4. Relative paths in scene YAMLs resolve against the cwd (our cwd is ``<run>/_env/cwd``) -> absolute paths only.
5. The radar fields come from the external ``data_formats`` package; the raw radar keys are only known on the model
   machine (``--probe`` prints them).

MI-T-01 debug radar fields (docs/model_improvement/06_ideas_register.md): with ``--radar-debug-fields`` the dataset
subclass also puts the raw radar fields the model does not use next to the sample (key ``SIDECAR_KEY``), cut and padded
with the model's own ``_process_point_cloud_data`` so the rows line up with ``s0.radar.points``. The sidecar is removed
by :func:`split_sidecar` before the batch reaches the datamodule hook and the model, so the model input is bit-identical
with the sidecar on or off (tests/capture/test_scene_source.py).

Pure stdlib except the lazily imported reference; the reference is injected in the tests (``reference_api``).
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import functools
import hashlib
import json
import random
import re
import sys
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

SOURCE_LOOMY = "loomy"
SOURCE_SCENE = "scene"
DATA_KIND = "scene"
ODOMETRY_SOURCES = ("auto", "autobox", "imu_gt_trajectory", "flexray", "getk")
RADAR_SOURCES = ("hdf5", "getk")
CAMERA_CONTEXTS = ("A", "B", "none")
SIDECAR_KEY = "gtdebug.radar_debug"   # key of the debug-field sidecar in a dataset sample (not an InputDataId)
SCENE_SUFFIX = ".scene"
YAML_SUFFIXES = (".yaml", ".yml")
ORIGINS = ("config", "trifocal_builder", "mono_default")
NOT_INSTALLED = "data_formats (xflow-data-formats) is not installed in the model environment"
_FIELD_RE = re.compile(r"^[A-Za-z0-9_]+$")
_XYZ = ("x", "y", "z")
DATASET_CLASS_NAME = "GtdebugCassandraDataset"


class SceneSourceError(SystemExit):
    """A scene-source problem the user can fix (clear message, no traceback)."""


# ----------------------------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------------------------


def add_cli(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("recording source (decision 0005): raw Cassandra .scene files, no Loomy dataset")
    g.add_argument("--source", choices=(SOURCE_LOOMY, SOURCE_SCENE), default=SOURCE_LOOMY,
                   help="loomy (default: the config's Loomy dataset, has ground truth) | scene (raw .scene recordings "
                        "read by the reference's sequence-runner reader; no ground truth, a debugging source)")
    g.add_argument("--scene", default=None,
                   help="--source scene: absolute path of one .scene file, or of a YAML list of scenes (the "
                        "sequence-runner scene config: scene id -> start_frame_id / num_frames / every_n_frames)")
    g.add_argument("--scene_root", "--scene-root", dest="scene_root", default=None,
                   help="--scene YAML: folder the scene ids are resolved in (default: the YAML's parent's parent, i.e. "
                        "<root>/<id>/<id>.scene next to <root>/<list>/x.yaml; the reference itself derives it from the "
                        "configured scene_file, so pass this to be explicit)")
    g.add_argument("--scene_start", "--scene-start", dest="scene_start", type=int, default=None,
                   help="start_frame_id of the reader (default -1 = from the start)")
    g.add_argument("--scene_every_n", "--scene-every-n", dest="scene_every_n", type=int, default=None,
                   help="every_n_frames of the reader (default 1)")
    g.add_argument("--scene_shuffle_seed", "--scene-shuffle-seed", dest="scene_shuffle_seed", type=int, default=None,
                   help="--scene YAML list: shuffle the scenes with this seed before --sequences N takes the first N (variety; the "
                        "same seed gives the same scenes). Default: the list's order (the same scenes every time)")
    g.add_argument("--syscal", default=None, help="--source scene: absolute path of the syscal JSON (camera calibration)")
    g.add_argument("--odometry_source", "--odometry-source", dest="odometry_source", choices=ODOMETRY_SOURCES,
                   default=None, help="reference OdometrySource (default: the config's / auto)")
    g.add_argument("--radar_source", "--radar-source", dest="radar_source", choices=RADAR_SOURCES, default=None,
                   help="reference RadarSource (hdf5 from 2024-12-03; getk for CAS recordings)")
    g.add_argument("--mock_calstorage", "--mock-calstorage", dest="mock_calstorage", action="store_true",
                   help="calibration from the syscal JSON instead of CalStorage (mock_calstorage_reader_results)")
    g.add_argument("--camera_timesync", "--camera-timesync", dest="camera_timesync", action="store_true",
                   help="correct camera timestamps with the radar PTP sync messages (CAS CL061)")
    g.add_argument("--camera_context", "--camera-context", dest="camera_context", choices=CAMERA_CONTEXTS,
                   default=None, help="camera context filter A | B | none (the reference default is A)")
    g.add_argument("--radar-debug-fields", "--radar_debug_fields", dest="radar_debug_fields", default="off",
                   help="MI-T-01: also store raw radar fields the model does not use (s0.radar.debug, aligned with "
                        "s0.radar.points; needs --source scene and --sensor-points): off | auto | comma-separated "
                        "field names. Display only: the model input is unchanged (bit-identity test)")


SCENE_ONLY_FLAGS = ("scene", "scene_root", "scene_start", "scene_every_n", "syscal", "odometry_source", "radar_source",
                    "camera_context", "scene_shuffle_seed")
MAX_SCENE_SEED = 4294967295
SCENE_ONLY_SWITCHES = ("mock_calstorage", "camera_timesync")


def source_of(args: Any) -> str:
    return str(getattr(args, "source", SOURCE_LOOMY) or SOURCE_LOOMY)


def ego_source_of(args: Any) -> str:
    """``ego_motion.source`` of a capture: ``loomy_odometry``, or ``scene_<odometry source>`` (``scene_getk``, ``scene_flexray``, ``scene_auto``,
    ...) for a raw recording, whose velocity / angular rates the reference reader loads from that odometry stream."""
    if source_of(args) != SOURCE_SCENE:
        return "loomy_odometry"
    return f"scene_{getattr(args, 'odometry_source', None) or 'auto'}"


def is_scene(args: Any) -> bool:
    return source_of(args) == SOURCE_SCENE


@dataclass(frozen=True)
class RadarDebugOptions:
    """Which raw radar fields to keep next to the model's. ``fields`` None = every extra numeric field."""

    fields: tuple[str, ...] | None = None


def parse_radar_debug(value: str | None) -> RadarDebugOptions | None:
    """``off`` -> None, ``auto`` -> all extra fields, else a comma-separated whitelist. ValueError on a bad name."""
    v = (value or "off").strip()
    if v.lower() in ("", "off", "0", "false", "no"):
        return None
    if v.lower() == "auto":
        return RadarDebugOptions(None)
    names = tuple(dict.fromkeys(s.strip() for s in v.split(",") if s.strip()))
    bad = [n for n in names if not _FIELD_RE.match(n)]
    if bad or not names:
        raise ValueError(f"--radar-debug-fields: expected off | auto | comma-separated field names, got {value!r}")
    if any(n in _XYZ for n in names):
        raise ValueError("--radar-debug-fields: x, y, z are the point coordinates, not debug fields")
    return RadarDebugOptions(names)


def scene_args_problems(args: Any) -> list[str]:
    """Why these arguments cannot run as a scene capture (empty = fine). Pure; used by ``run_capture.main``."""
    out: list[str] = []
    if not is_scene(args):
        for k in SCENE_ONLY_FLAGS:
            if getattr(args, k, None) not in (None, ""):
                out.append(f"--{k} needs --source scene")
        for k in SCENE_ONLY_SWITCHES:
            if getattr(args, k, False):
                out.append(f"--{k} needs --source scene")
        if str(getattr(args, "radar_debug_fields", "off") or "off").lower() not in ("off", ""):
            out.append("--radar-debug-fields needs --source scene")
        return out
    if not getattr(args, "scene", None):
        out.append("--source scene needs --scene (an absolute .scene file or a YAML list of scenes)")
    if int(getattr(args, "batch", 1) or 1) > 1:
        out.append("--batch > 1: a scene is one stream (batch size 1, the temporal model resets per scene)")
    if int(getattr(args, "num_workers", 0) or 0) > 1:
        out.append("--num_workers > 1: the scene reader needs exactly one worker (it does not shard frames)")
    if "ground_truth" in str(getattr(args, "config_name", "") or ""):
        out.append(f"--config_name {args.config_name}: a ground-truth config takes labelled input (GT boxes as model "
                   "input), which a recording does not have; use a trifocal / camera-radar config")
    if getattr(args, "split_sha", None):
        out.append("--split_sha is a Loomy split filter, not available for scenes")
    if getattr(args, "shard", None):
        out.append("--shard is a Loomy recording filter, not available for scenes (run the scenes one after another)")
    for k in ("data_root", "dataset_name"):
        if getattr(args, k, None):
            out.append(f"--{k} is a Loomy dataset option, not available for scenes")
    from .explain import flags_from_args

    fl = flags_from_args(args)
    if fl.matching or fl.dn:
        out.append("--level explain / --explain-matching / --explain-dn need ground truth, which a recording does not "
                   "have: use --level detailed (optionally with --explain-logits / --explain-contrib / "
                   "--explain-attrib)")
    try:
        dbg = parse_radar_debug(getattr(args, "radar_debug_fields", "off"))
    except ValueError as e:
        out.append(str(e))
        dbg = None
    if dbg is not None:
        if not getattr(args, "sensor_points", False):
            out.append("--radar-debug-fields needs --sensor-points (the debug fields are stored next to the points)")
        if getattr(args, "no_model", False):
            out.append("--radar-debug-fields is not supported with --no-model yet")
    for k in ("scene_start", "scene_every_n"):
        v = getattr(args, k, None)
        if v is not None and (int(v) < -1 or (k == "scene_every_n" and int(v) < 1)):
            out.append(f"--{k} {v} is out of range")
    return out


# ----------------------------------------------------------------------------------------------------------------
# scenes
# ----------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SceneSpec:
    """One scene and the reader window to run (reference ``_SceneConfigDict``)."""

    path: str
    start_frame_id: int = -1
    num_frames: int = -1
    every_n_frames: int = 1

    @property
    def scene_id(self) -> str:
        """The stem of the resolved file = ``FRAME_META.sequence_name`` of the reference dataset (it uses
        ``scene_path.resolve().stem``, so a symlink named differently gives the target's name)."""
        return Path(self.path).resolve().stem


def _hash_file(path: str | Path | None) -> str | None:
    if not path:
        return None
    h = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
    except OSError:
        return None
    return h.hexdigest()


def _is_inside(path: str | Path, root: str | Path) -> bool:
    from .safety import is_inside

    return is_inside(path, root)


def _require_absolute_file(value: str, what: str) -> Path:
    p = Path(str(value).strip())
    if not p.is_absolute():
        raise SceneSourceError(f"{what} must be an absolute path (the capture runs in <run>/_env/cwd, so relative "
                               f"paths would not resolve): {value}")
    if not p.is_file():
        raise SceneSourceError(f"{what} not found (or not a file): {p}")
    return p


def _load_yaml_scenes(yaml_path: Path, base: Path) -> list[dict]:
    """The reference's own YAML reader (``sequence_runner_helpers._load_scene_configs``; private -> wrapped)."""
    try:
        from xtorch_usecases.multimodal.scripts.sequence_runner_helpers import _load_scene_configs
    except ImportError as e:
        raise _import_problem(e, "the sequence-runner scene YAML reader (sequence_runner_helpers._load_scene_configs)") \
            from e
    return list(_load_scene_configs(yaml_path, base))


def _cli_or(cli: int | None, value: int, default: int) -> int:
    """The scene's own value wins; the command-line value fills only what the scene left at its default."""
    return int(cli) if cli is not None and value == default else int(value)


def scene_specs(args: Any, *, reference: str | Path | None = None,
                load_yaml: Callable[[Path, Path], list[dict]] | None = None) -> list[SceneSpec]:
    """The scenes of ``--scene`` (a ``.scene`` file or a YAML list), validated; ``--sequences`` selects among them.

    Refuses: relative or missing paths, other suffixes, scenes inside the reference (unless
    ``--allow_data_read_from_reference``), duplicate scene ids, ``--sequences`` names that are not scene ids."""
    raw = getattr(args, "scene", None)
    if not raw:
        raise SceneSourceError("--source scene needs --scene")
    path = _require_absolute_file(raw, "--scene")
    suffix = path.suffix.lower()
    start, every = getattr(args, "scene_start", None), getattr(args, "scene_every_n", None)
    max_frames = getattr(args, "max_frames", None)
    specs: list[SceneSpec] = []
    if suffix == SCENE_SUFFIX:
        specs.append(SceneSpec(str(path), _cli_or(start, -1, -1), int(max_frames) if max_frames else -1,
                               _cli_or(every, 1, 1)))
    elif suffix in YAML_SUFFIXES:
        root = getattr(args, "scene_root", None)
        if root:
            base = Path(str(root))
            if not base.is_absolute() or not base.is_dir():
                raise SceneSourceError(f"--scene_root must be an existing absolute folder: {root}")
        else:
            base = path.parent.parent   # our own default (layout <root>/<id>/<id>.scene); the reference derives its base
            #                             from the configured scene_file instead, so --scene_root overrides it
        loader = load_yaml or _load_yaml_scenes
        try:
            entries = loader(path, base)
        except SystemExit:
            raise
        except Exception as e:   # YAML syntax, a mapping error, ...: the user's file
            raise SceneSourceError(f"cannot read the scene list {path}: {type(e).__name__}: {e}") from e
        for e in entries:
            specs.append(SceneSpec(str(e["scene_file"]),
                                   _cli_or(start, int(e.get("start_frame_id", -1)), -1),
                                   _cli_or(max_frames, int(e.get("num_frames", -1)), -1),
                                   _cli_or(every, int(e.get("every_n_frames", 1)), 1)))
        if not specs:
            raise SceneSourceError(f"the scene list {path} is empty")
    else:
        raise SceneSourceError(f"--scene must be a {SCENE_SUFFIX} file or a .yaml/.yml scene list, got {path.name}")
    ids = [s.scene_id for s in specs]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise SceneSourceError(f"duplicate scene ids (the scene file stem names the bundle sequence): {dup}")
    missing = [s.path for s in specs if not Path(s.path).is_file()]
    if missing:
        more = f" (+{len(missing) - 5} more)" if len(missing) > 5 else ""
        raise SceneSourceError(f"scene file(s) not found: {missing[:5]}{more}")
    if reference and not getattr(args, "allow_data_read_from_reference", False):
        inside = [s.path for s in specs if _is_inside(s.path, reference)]
        if inside:
            raise SceneSourceError(f"scene file(s) inside the reference checkout (read-only): {inside[:3]}; copy "
                                   "the recording into the workspace data folder or pass "
                                   "--allow_data_read_from_reference")
    return select_specs(specs, getattr(args, "sequences", None), getattr(args, "scene_shuffle_seed", None))


def shuffled(specs: list[SceneSpec], seed: int | None) -> list[SceneSpec]:
    """The scenes in a random order of ``seed`` (None = unchanged). Independent of the process: ``random.Random(seed)``."""
    if seed is None:
        return list(specs)
    if not 0 <= seed <= MAX_SCENE_SEED:
        raise SceneSourceError(f"--scene-shuffle-seed must be between 0 and {MAX_SCENE_SEED}")
    out = list(specs)
    random.Random(seed).shuffle(out)
    return out


def select_specs(specs: list[SceneSpec], sequences: str | None, shuffle_seed: int | None = None) -> list[SceneSpec]:
    """``--sequences``: an integer = the first N scenes (of the shuffled order with ``shuffle_seed``), else comma-separated scene
    ids (all must exist; the seed then only changes their order)."""
    specs = shuffled(specs, shuffle_seed)
    if not sequences:
        return specs
    if str(sequences).isdigit():
        n = int(sequences)
        if n < 1:
            raise SceneSourceError("--sequences 0 selects nothing")
        return specs[:n]
    want = [s.strip() for s in str(sequences).split(",") if s.strip()]
    have = {s.scene_id: s for s in specs}
    unknown = [w for w in want if w not in have]
    if unknown:
        raise SceneSourceError(f"--sequences names that are not scene ids of --scene: {unknown} "
                               f"(scene ids: {sorted(have)[:10]})")
    return [have[w] for w in dict.fromkeys(want)]


# ----------------------------------------------------------------------------------------------------------------
# the reference (lazy)
# ----------------------------------------------------------------------------------------------------------------


def _import_problem(e: ImportError, what: str = "the Cassandra sequence reader") -> SceneSourceError:
    name = str(getattr(e, "name", "") or "")
    if name.split(".")[0] == "data_formats":
        return SceneSourceError(f"{NOT_INSTALLED} ({e}); it is needed to read raw recordings")
    return SceneSourceError(f"cannot import {what}: {type(e).__name__}: {e}. If the message names data_formats: "
                            f"{NOT_INSTALLED}")


def reference_api() -> SimpleNamespace:
    """The reference pieces the scene source uses (imported on first use, only in the model environment)."""
    try:
        from xcontract.data.definitions.inputs import CAMERA_FC1_TRIFOCAL_INPUT_IDS, InputDataId
        from xcontract.data.definitions.usage import ValueKey
        from xtorch_common.sequence_reader.cassandra_datamodule import CassandraSceneDataModule
        from xtorch_common.sequence_reader.cassandra_datamodule_config import CassandraSceneDataModuleConfig
        from xtorch_common.sequence_reader.cassandra_reader import OdometrySource, RadarSource
        from xtorch_common.sequence_reader.dataset import CassandraDataset
    except ImportError as e:
        raise _import_problem(e) from e

    def modalities(enabled: Sequence[Any]) -> tuple[Any, ...]:
        # the runner's own helper (identity for include_lidar_in_visualization=False); its module imports the whole
        # training stack, so it is only loaded when the capture really runs
        from xtorch_usecases.multimodal.scripts.sequence_runner_helpers import get_sequence_runner_input_modalities

        return tuple(get_sequence_runner_input_modalities(tuple(enabled), include_lidar_in_visualization=False))

    def trifocal_builder(input_views: Any, input_streams: Any) -> Any:
        from xtorch_usecases.multimodal.configs.model.release_temporal.model import (
            get_sequence_runner_data_config_trifocal,
        )

        return get_sequence_runner_data_config_trifocal(input_views, input_streams)

    return SimpleNamespace(
        InputDataId=InputDataId, ValueKey=ValueKey, DataModule=CassandraSceneDataModule,
        ConfigClass=CassandraSceneDataModuleConfig, Dataset=CassandraDataset, OdometrySource=OdometrySource,
        RadarSource=RadarSource, trifocal_ids=tuple(CAMERA_FC1_TRIFOCAL_INPUT_IDS), modalities=modalities,
        trifocal_builder=trifocal_builder, frame_meta=InputDataId.FRAME_META, data_key=ValueKey.DATA,
        dataset_class=dataset_class)


# ----------------------------------------------------------------------------------------------------------------
# data module config
# ----------------------------------------------------------------------------------------------------------------


def base_scene_config(config: Any, args: Any, ref: Any) -> tuple[Any, str]:
    """(CassandraSceneDataModuleConfig without the per-scene window, origin).

    origin ``config``: the run config's own ``seq_runner_data_config`` (deep-copied); ``trifocal_builder``: the config
    has no such field but takes trifocal inputs, so the release builder is used (it reads only the input streams: TV
    resize, ``trifocal_cams=[FC1]``, view occlusion masks); ``mono_default``: the release default
    (``load_view_occlusion_masks=True``, release_temporal/model.py:1829)."""
    own = getattr(config, "seq_runner_data_config", None)
    if own is not None:
        cfg, origin = copy.deepcopy(own), "config"
    else:
        enabled = tuple(getattr(config.training_config, "enabled_input_modalities", ()) or ())
        if any(i in enabled for i in ref.trifocal_ids):
            streams = getattr(getattr(config, "loomy_data_config", None), "input_stream_configs", None) or []
            cfg, origin = ref.trifocal_builder({}, streams), "trifocal_builder"
        else:
            cfg, origin = ref.ConfigClass(load_view_occlusion_masks=True), "mono_default"
    if getattr(args, "odometry_source", None):
        cfg.odometry_source = ref.OdometrySource(args.odometry_source)
    if getattr(args, "radar_source", None):
        cfg.radar_source = ref.RadarSource(args.radar_source)
    if getattr(args, "syscal", None):
        cfg.syscal_file = _require_absolute_file(args.syscal, "--syscal")
    if getattr(args, "mock_calstorage", False):
        cfg.mock_calstorage_reader_results = True
    if getattr(args, "camera_timesync", False):
        cfg.apply_camera_timesync = True
    ctx = getattr(args, "camera_context", None)
    if ctx:
        cfg.camera_context_filter = None if ctx == "none" else ctx
    cfg.batch_size_val = 1     # temporal models need batch 1; the reference worker count is exactly 1 (fact 3)
    cfg.num_workers_val = 1
    return cfg, origin


def config_for_scene(base: Any, spec: SceneSpec) -> Any:
    """The scene's own copy of the data module config (the reference does the same per scene)."""
    cfg = copy.deepcopy(base)
    cfg.scene_file = Path(spec.path)
    cfg.start_frame_id = spec.start_frame_id
    cfg.num_frames = spec.num_frames
    cfg.every_n_frames = spec.every_n_frames
    return cfg


@dataclass
class ScenePlan:
    specs: list[SceneSpec]
    base_config: Any
    origin: str
    radar_debug: RadarDebugOptions | None = None
    notes: list[str] = field(default_factory=list)


def ensure_plan(config: Any, args: Any, reference: str | Path | None = None, *, ref: Any = None,
                load_yaml: Callable[[Path, Path], list[dict]] | None = None) -> ScenePlan:
    """Validate the scenes and build the data module config once per run (cached on ``args._scene_plan``)."""
    plan = getattr(args, "_scene_plan", None)
    if plan is not None:
        return plan
    if reference is None:
        from . import safety

        reference = safety.resolve_layout().reference
    specs = scene_specs(args, reference=reference, load_yaml=load_yaml)
    api = ref if ref is not None else reference_api()
    base, origin = base_scene_config(config, args, api)
    dbg = parse_radar_debug(getattr(args, "radar_debug_fields", "off"))
    notes: list[str] = []
    if dbg is not None and getattr(base, "common_transforms", None):
        dbg = None
        notes.append("radar debug fields off: the data config has common_transforms, which may reorder radar "
                     "points, so the sidecar rows could not be matched to s0.radar.points")
    plan = ScenePlan(specs, base, origin, dbg, notes)
    args._scene_plan = plan
    return plan


def _enum_text(v: Any) -> Any:
    return getattr(v, "value", v) if v is not None else None


def scene_provenance(plan: ScenePlan, args: Any) -> dict:
    """``manifest.source.data`` of a scene run (no real paths are invented: they are the user's, as ``checkpoint``)."""
    cfg = plan.base_config
    syscal = getattr(cfg, "syscal_file", None)
    ctx = getattr(cfg, "camera_context_filter", None)
    return {
        "kind": DATA_KIND, "gt": False, "origin": plan.origin,
        "odometry_source": _enum_text(getattr(cfg, "odometry_source", None)),
        "radar_source": _enum_text(getattr(cfg, "radar_source", None)),
        "camera_context": ctx if ctx is not None else "none",
        "camera_timesync": bool(getattr(cfg, "apply_camera_timesync", False)),
        "mock_calstorage": bool(getattr(cfg, "mock_calstorage_reader_results", False)),
        "syscal_sha256": _hash_file(syscal),
        "radar_debug_fields": (list(plan.radar_debug.fields) if plan.radar_debug and plan.radar_debug.fields
                               else ("auto" if plan.radar_debug else None)),
        "scene_shuffle_seed": getattr(args, "scene_shuffle_seed", None),
        "scenes": [{"id": s.scene_id, "file": s.path, "index_sha256": _hash_file(s.path),
                    "start_frame_id": s.start_frame_id, "num_frames": s.num_frames,
                    "every_n_frames": s.every_n_frames} for s in plan.specs],
    }


# ----------------------------------------------------------------------------------------------------------------
# dataset subclass (first-frame flag + optional radar debug sidecar)
# ----------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DatasetKeys:
    """Sample keys and the flag constructor; real values come from the reference, fakes in the tests."""

    frame_meta: Any
    data: Any
    flag: Callable[[int], Any]


def reference_keys() -> DatasetKeys:
    ref = reference_api()

    def flag(v: int) -> Any:
        import torch

        return torch.tensor(v, dtype=torch.int8)

    return DatasetKeys(ref.frame_meta, ref.data_key, flag)


def _numeric_length(v: Any) -> int | None:
    """Length of a 1-D numeric sequence / array, else None."""
    dtype = getattr(v, "dtype", None)
    if dtype is not None:
        if getattr(dtype, "kind", "") not in ("f", "i", "u", "b") or len(getattr(v, "shape", ())) != 1:
            return None
        return int(v.shape[0])
    if isinstance(v, (list, tuple)) and all(isinstance(x, (int, float, bool)) for x in v):
        return len(v)
    return None


def extra_radar_fields(radar_dict: dict[str, Any], model_fields: Sequence[str],
                       options: RadarDebugOptions) -> list[str]:
    """Raw radar keys that are numeric, as long as ``x``, and neither a coordinate nor a model feature."""
    n = _numeric_length(radar_dict.get("x"))
    if n is None:
        return []
    skip = {*_XYZ, *model_fields}
    ok = [k for k, v in radar_dict.items() if k not in skip and _numeric_length(v) == n]
    if options.fields is not None:
        return [k for k in options.fields if k in ok]
    return sorted(ok)


def make_dataset_class(base: Any, keys: DatasetKeys | None = None, *, register: bool = False) -> Any:
    """``GtdebugCassandraDataset``: ``base`` (the reference ``CassandraDataset``) plus the first-frame flag and the
    optional debug sidecar. ``super().__iter__`` is called per frame and its sample is never modified in place.

    ``register=True`` installs the class as this module's ``GtdebugCassandraDataset`` so it pickles by name (spawn
    worker); see :func:`__getattr__`."""
    k = keys or reference_keys()

    class GtdebugCassandraDataset(base):
        def __init__(self, config: Any, enabled_input_modalities: Any, radar_debug: RadarDebugOptions | None = None):
            super().__init__(config, enabled_input_modalities)
            self._gtdebug_options = radar_debug
            self._gtdebug_radar: dict[str, Any] | None = None

        def _get_radar_data_dict(self, radar_dict: dict[str, Any] | None) -> Any:
            self._gtdebug_radar = radar_dict       # kept for the sidecar of the same frame; the model sample unchanged
            return super()._get_radar_data_dict(radar_dict)

        def _gtdebug_sidecar(self) -> dict[str, Any] | None:
            raw, options = self._gtdebug_radar, self._gtdebug_options
            self._gtdebug_radar = None
            if raw is None or options is None:
                return None
            names = extra_radar_fields(raw, self._radar_features, options)
            if not names:
                return None
            sub = {c: raw[c] for c in (*_XYZ, *names)}
            # the model's own cut and NaN padding (dataset.py:457-494): rows line up with s0.radar.points
            _pts, feats = self._process_point_cloud_data(data_dict=sub, max_num_points=self._max_num_radar_points,
                                                         num_features=len(names), feature_keys=names)
            return {"names": ",".join(names), "values": feats}

        def __iter__(self) -> Iterator[Any]:
            first = True
            for sample in super().__iter__():
                out = dict(sample)
                entry = dict(out[k.frame_meta])
                entry[k.data] = entry[k.data]._replace(first_frame_in_sequence=k.flag(1 if first else 0))
                out[k.frame_meta] = entry
                first = False
                side = self._gtdebug_sidecar()
                if side is not None:
                    out[SIDECAR_KEY] = side
                yield out

    GtdebugCassandraDataset.__name__ = GtdebugCassandraDataset.__qualname__ = DATASET_CLASS_NAME
    GtdebugCassandraDataset.__module__ = __name__
    if register:
        globals()[DATASET_CLASS_NAME] = GtdebugCassandraDataset
    return GtdebugCassandraDataset


def dataset_class() -> Any:
    """The module-level ``GtdebugCassandraDataset`` (built from the reference class on first use)."""
    cls = globals().get(DATASET_CLASS_NAME)
    return cls if cls is not None else make_dataset_class(reference_api().Dataset, register=True)


def __getattr__(name: str) -> Any:
    """Module attribute ``GtdebugCassandraDataset``, built on first access from the reference ``CassandraDataset``.

    A spawn worker unpickles the dataset by ``gtdebug_capture.scene_source.GtdebugCassandraDataset``; this builds the
    class there (and pickling in the parent finds the same registered object)."""
    if name == DATASET_CLASS_NAME:
        return dataset_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def split_sidecar(batch: Any) -> tuple[Any, dict | None]:
    """(batch without the debug sidecar, the sidecar or None). The returned batch has the base class' keys in the base
    class' order; nothing else of it is touched."""
    if not isinstance(batch, dict) or SIDECAR_KEY not in batch:
        return batch, None
    return {key: v for key, v in batch.items() if key != SIDECAR_KEY}, batch[SIDECAR_KEY]


def sidecar_names(sidecar: dict) -> list[str]:
    """Field names of a (collated) sidecar: the loader turns the comma-joined string into a list of B strings."""
    n = sidecar["names"]
    text = n[0] if isinstance(n, (list, tuple)) else n
    return [s for s in str(text).split(",") if s]


class SidecarHolder:
    """Hands the debug sidecar of the batch just yielded by :func:`iterate_scene_batches` to the capture loop."""

    def __init__(self) -> None:
        self.current: dict | None = None
        self.notes: list[str] = []
        self.frames = 0
        self.frames_with_fields = 0


# ----------------------------------------------------------------------------------------------------------------
# iteration
# ----------------------------------------------------------------------------------------------------------------


def iterate_scene_batches(config: Any, args: Any, sidecar_sink: SidecarHolder | None = None, *, ref: Any = None
                          ) -> Iterator[tuple[str, int, Any]]:
    """Yield (scene id, camera frame counter, batch) like ``run_capture.iterate_batches``, scene after scene.

    One datamodule per scene (stateful relative odometry, fact 2); ``--max_frames`` caps the frames per scene
    (also passed to the reader as ``num_frames``), ``--max_total_frames`` and ``--max-wall-s`` the whole run."""
    from . import run_capture as rc

    api = ref if ref is not None else reference_api()
    plan = ensure_plan(config, args, ref=api)
    if sidecar_sink is not None:
        sidecar_sink.notes.extend(plan.notes)
        if plan.radar_debug is None and parse_radar_debug(getattr(args, "radar_debug_fields", "off")) is not None:
            sidecar_sink.notes.append("radar debug fields requested but switched off (see the notes above)")
    modalities = api.modalities(tuple(getattr(config.training_config, "enabled_input_modalities", ()) or ()))
    cap = getattr(args, "max_wall_s", None)
    max_frames = getattr(args, "max_frames", None)
    max_total = getattr(args, "max_total_frames", None)
    every = int(getattr(args, "progress_every", 1) or 0)
    t_start = time.monotonic()
    planned = rc.plan_total(len(plan.specs), max_frames, max_total)
    rc.progress(f"plan: {len(plan.specs)} scene(s) ({plan.origin} data config), "
                + (f"up to {max_frames} frames each" if max_frames is not None else "all their frames")
                + (f" = up to {planned} frames" if planned is not None else ""))
    total = 0
    for si, spec in enumerate(plan.specs):
        if (max_total is not None and total >= max_total) or rc.wall_cap_reached(t_start, cap):
            break
        cfg = config_for_scene(plan.base_config, spec)
        factory = functools.partial(api.dataset_class(), radar_debug=plan.radar_debug)
        dm = api.DataModule(cfg, enabled_input_modalities=modalities, dataset_factory=factory)
        rc.progress(f"scene {si + 1}/{len(plan.specs)}: {spec.scene_id} (opening the recording)")
        t_setup = time.monotonic()
        with rc.prof_of(args).phase("scene_setup", scene=spec.scene_id):
            dm.setup("predict")
        rc.progress(f"scene setup done in {time.monotonic() - t_setup:.1f} s; waiting for the first batch")
        sidecars: deque[dict | None] = deque()

        def stripped(loader: Any, queue: deque = sidecars) -> Iterator[Any]:
            for raw in loader:
                clean, side = split_sidecar(raw)
                queue.append(side)
                yield clean

        in_scene = 0
        try:
            for batch in rc.prepare_batches(dm, stripped(dm.predict_dataloader())):
                side = sidecars.popleft()
                if rc.wall_cap_reached(t_start, cap):
                    args.wall_capped_s = round(time.monotonic() - t_start, 1)
                    print(f"--max-wall-s {cap:g}: stopping after {total} frames ({args.wall_capped_s} s)", flush=True)
                    return
                meta = batch[api.frame_meta][api.data_key]
                seq_name = str(meta.sequence_name[0])
                frame_idx = int(meta.frame_idx[0])
                in_scene += 1
                total += 1
                rc.prof_of(args).count("frames.read")
                if total == 1 or (every > 0 and total % every == 0):
                    rc.progress(rc.frame_text(total, planned, seq_name, frame_idx, si + 1, len(plan.specs), in_scene,
                                              max_frames, time.monotonic() - t_start))
                if sidecar_sink is not None:
                    sidecar_sink.current = side
                    sidecar_sink.frames += 1
                    sidecar_sink.frames_with_fields += side is not None
                yield seq_name, frame_idx, batch
                if (max_frames is not None and in_scene >= max_frames) or (max_total is not None
                                                                           and total >= max_total):
                    break
        finally:
            with contextlib.suppress(Exception):
                dm.teardown("predict")
        if in_scene == 0:
            rc.progress(f"scene {spec.scene_id}: no frames (frames without radar are skipped by the reference "
                        "reader; check --radar_source / --scene_start)")


# ----------------------------------------------------------------------------------------------------------------
# probe (commands/18_scene_probe.sh)
# ----------------------------------------------------------------------------------------------------------------


def _dtype_text(v: Any) -> str:
    d = getattr(v, "dtype", None)
    return str(d) if d is not None else type(v).__name__


def probe_scene(spec: SceneSpec, args: Any, ref: Any, *, frames: int = 1, scene_module: Any = None,
                reader_module: Any = None) -> dict:
    """What the reader finds in one scene: sensors, odometry, frame count, the raw radar keys of the first frames.

    ``scene_module`` / ``reader_module`` are injected by the tests; the real ones are the reference's
    ``CassandraScene`` and ``MultiModalCassandraReader``."""
    if scene_module is None or reader_module is None:
        try:
            from xtorch_common.sequence_reader import (
                CassandraScene,
                MultiModalCassandraReader,
                MultiRadarCassandraReader,
                ReaderConfig,
            )
            from xtorch_common.sequence_reader.definitions import CameraName
        except ImportError as e:
            raise _import_problem(e) from e
        scene_module = SimpleNamespace(Scene=CassandraScene, CameraName=CameraName)
        reader_module = SimpleNamespace(Reader=MultiModalCassandraReader, ReaderConfig=ReaderConfig,
                                        override=MultiRadarCassandraReader.RADAR_OVERRIDE_5R)
    cfg, _origin = base_scene_config(SimpleNamespace(training_config=SimpleNamespace(enabled_input_modalities=()),
                                                     loomy_data_config=None, seq_runner_data_config=None), args, ref)
    scene = scene_module.Scene(Path(spec.path), cfg.syscal_file, cfg.odometry_source, cfg.radar_source,
                               apply_camera_timesync=cfg.apply_camera_timesync)
    cams = [str(getattr(c, "value", c)) for c in scene.available_cameras]
    radars = [str(r) for r in scene.available_radars]
    lidars = [str(getattr(n, "value", n)) for n in scene.available_lidars]
    ego = scene.ego_motion
    out: dict[str, Any] = {
        "scene_id": spec.scene_id, "cameras": cams, "radars": radars, "lidars": lidars,
        "odometry_source": _enum_text(cfg.odometry_source), "radar_source": _enum_text(cfg.radar_source),
        "ego_samples": len(ego.ego_pose_timestamps_ns), "frames_available": None, "radar_frames": [],
    }
    lead = scene_module.CameraName.FC1 if scene_module.CameraName.FC1 in scene.available_cameras else (
        scene.available_cameras[0] if scene.available_cameras else None)
    if lead is None or not radars:
        out["note"] = "no camera or no radar stream: the model needs both"
        return out
    rcfg = reader_module.ReaderConfig(start_frame_id=spec.start_frame_id, num_frames=max(1, int(frames)),
                                      every_n_frames=spec.every_n_frames, camera_context_filter=cfg.camera_context_filter,
                                      camera_parameter_load_all=True,
                                      mock_calstorage_reader_results=cfg.mock_calstorage_reader_results)
    reader = reader_module.Reader(scene=scene, config=rcfg, camera_names=[lead], radar_names=list(scene.available_radars),
                                  lidar_names=[], lead_camera=lead, radar_override=reader_module.override)
    out["frames_available"] = int(reader.num_frames)
    for k, (_img, radar, _ego, _lidar) in enumerate(reader()):
        if k >= max(1, int(frames)):
            break
        out["radar_frames"].append(None if radar is None else {
            key: {"dtype": _dtype_text(v), "length": _numeric_length(v) if _numeric_length(v) is not None
                  else (len(v) if hasattr(v, "__len__") else None)} for key, v in radar.items()})
    return out


# ----------------------------------------------------------------------------------------------------------------
# stream listing (--probe --streams [--around T]): what the recording holds beside camera / radar / lidar, in particular
# the raw CAN / FlexRay messages of a .recbin stream (is there a vehicle-bus AEB / brake signal to compare with the
# surrogate AEB? The reference decodes only ego velocity / angular rates from "flexray_msg": cassandra_reader.py:268-269,
# 359-366; no DBC / FIBEX is available, so only raw ids, counts, rates and payload bytes are listed, never a signal name)
# ----------------------------------------------------------------------------------------------------------------

RECBIN_SUFFIX = ".recbin"
RECBIN_NEW_FORMAT = 11061           # version whose entries carry a float timestamp in seconds (cassandra_reader.py:241-245)
PAYLOAD_HEX_BYTES = 16              # bytes of a payload shown in the hex samples
SAMPLES_PER_ID = 3
MAX_IDS = 400                       # message ids listed per stream (the most frequent first)
MAX_MESSAGES = 5_000_000            # entries read per recbin
MAX_PAYLOADS_PER_ID = 64            # distinct payloads kept per message id, inside and outside the --around window each (a counter would fill memory)


def _entry_time_s(version: int, e: Any) -> float:
    t = float(e.timestamp)
    return t if version == RECBIN_NEW_FORMAT else t / 1e9


def _msgtype_name(e: Any) -> str:
    mt = getattr(e, "msgtype", None)
    return str(getattr(mt, "name", mt))


def recbin_summary(rec: Any, *, around_s: float | None = None, around_window_s: float = 1.0) -> dict:
    """Counts, rates and payload samples of the messages of one parsed recbin (``rec.version``, ``rec.header.entries``).

    ``around_s`` (seconds from the first message): per message id, whether the payload changes inside
    ``[around_s - w, around_s + w]`` (distinct payloads, the byte positions that differ, payloads not seen outside)."""
    version = int(getattr(rec, "version", 0))
    entries = rec.header.entries
    n_total = len(entries)
    types: dict[str, int] = {}
    ids: dict[tuple[str, int], dict] = {}
    t0 = None
    for k, e in enumerate(entries):
        if k >= MAX_MESSAGES:
            break
        t = _entry_time_s(version, e)
        t0 = t if t0 is None else t0
        mt = _msgtype_name(e)
        types[mt] = types.get(mt, 0) + 1
        row = ids.setdefault((mt, int(e.msgid)), {"count": 0, "first": t, "last": t, "samples": [], "payloads": {}, "kept": [0, 0],
                                                    "dropped": [0, 0]})
        row["count"] += 1
        row["last"] = t
        payload = bytes(getattr(e, "payload", b"") or b"")
        if len(row["samples"]) < SAMPLES_PER_ID:
            row["samples"].append(payload[:PAYLOAD_HEX_BYTES].hex())
        if around_s is not None and t0 is not None:
            inside = abs((t - t0) - around_s) <= around_window_s
            side = 0 if inside else 1
            if payload in row["payloads"] or row["kept"][side] < MAX_PAYLOADS_PER_ID:
                if payload not in row["payloads"]:
                    row["kept"][side] += 1
                row["payloads"].setdefault(payload, [0, 0])[side] += 1
            else:
                row["dropped"][side] += 1            # a new distinct payload beyond the cap: counted, not kept
    out_ids = []
    for (mt, mid), row in sorted(ids.items(), key=lambda kv: (-kv[1]["count"], kv[0]))[:MAX_IDS]:
        span = row["last"] - row["first"]
        item: dict[str, Any] = {"msgtype": mt, "msgid": mid, "msgid_hex": hex(mid), "count": row["count"],
                                "rate_hz": round((row["count"] - 1) / span, 3) if span > 0 and row["count"] > 1 else None,
                                "first_s": round(row["first"] - (t0 or 0.0), 3), "last_s": round(row["last"] - (t0 or 0.0), 3),
                                "samples_hex": row["samples"]}
        if around_s is not None:
            inside = {p: c[0] for p, c in row["payloads"].items() if c[0]}
            novel = [p for p, c in row["payloads"].items() if c[0] and not c[1]]
            diff_pos: list[int] = []
            if len(inside) > 1:
                ps = list(inside)
                width = max(len(p) for p in ps)
                diff_pos = [i for i in range(width) if len({p[i] if i < len(p) else None for p in ps}) > 1]
            item["around"] = {"messages_in_window": sum(inside.values()), "distinct_payloads": len(inside),
                              "changes": len(inside) > 1, "changed_byte_positions": diff_pos,
                              "payloads_not_seen_outside": len(novel),
                              "payloads_truncated": {"inside": row["dropped"][0], "outside": row["dropped"][1], "cap": MAX_PAYLOADS_PER_ID},
                              "novel_hex": [p[:PAYLOAD_HEX_BYTES].hex() for p in novel[:SAMPLES_PER_ID]]}
        out_ids.append(item)
    return {"version": version, "messages": n_total, "truncated": n_total > MAX_MESSAGES,
            "duration_s": round(max((r["last"] for r in ids.values()), default=0.0) - (t0 or 0.0), 3),
            "msgtype_counts": dict(sorted(types.items())), "ids": out_ids,
            "ids_listed": len(out_ids), "ids_total": len(ids)}


def scene_streams(spec: SceneSpec, *, around_s: float | None = None, around_window_s: float = 1.0,
                  load_scene: Callable[[Path], list[dict]] | None = None,
                  load_recbin: Callable[[Path], Any] | None = None) -> list[dict]:
    """Every stream of a .scene file: destination, file, size on disk, and for .recbin files the message summary.

    ``load_scene`` / ``load_recbin`` are the reference's loaders (injected by the tests)."""
    if load_scene is None or load_recbin is None:
        try:
            from xtorch_common.sequence_reader.cassandra_reader import cmsg_to_dict
            from xtorch_common.sequence_reader.cassandra_recbin_file import CassandraRecbinFile
        except ImportError as e:
            raise _import_problem(e) from e

        def _scene_loader(p: Path) -> list[dict]:
            doc = cmsg_to_dict(p.read_text())
            if not isinstance(doc, list):
                raise TypeError(f"expected a list of streams in {p}, got {type(doc).__name__}")
            return doc
        load_scene = load_scene or _scene_loader
        load_recbin = load_recbin or (lambda p: CassandraRecbinFile.from_file(str(p)))
    scene_path = Path(spec.path).resolve()
    out = []
    for stream in load_scene(scene_path):
        try:
            dest = str(stream["params"]["mapping"][0]["dest"])
        except (KeyError, IndexError, TypeError):
            dest = "?"
        fname = str(stream.get("filename", ""))
        f = scene_path.parent / fname if fname else None
        size = None
        if f is not None:
            with contextlib.suppress(OSError):
                size = f.stat().st_size
        row: dict[str, Any] = {"dest": dest, "file": fname, "size_bytes": size, "exists": size is not None}
        if fname.lower().endswith(RECBIN_SUFFIX) and f is not None and size is not None:
            try:
                row["recbin"] = recbin_summary(load_recbin(f), around_s=around_s, around_window_s=around_window_s)
            except Exception as e:   # a damaged recbin must not hide the other streams
                row["recbin_error"] = f"{type(e).__name__}: {e}"
        out.append(row)
    return out



def probe_main(argv: list[str] | None = None) -> int:
    """``python -m gtdebug_capture.scene_source --probe --scene FILE``: print what the reader finds (CPU, model env)."""
    p = argparse.ArgumentParser(prog="gtdebug_capture.scene_source", description=(__doc__ or "").split("\n")[0])
    p.add_argument("--probe", action="store_true", help="required: probe the scene(s) and exit")
    p.add_argument("--probe-frames", dest="probe_frames", type=int, default=1, help="frames whose radar keys are listed")
    p.add_argument("--streams", action="store_true",
                   help="also list every stream of the scene (destination, file, size) and, for .recbin files, the CAN / "
                        "FlexRay message types, ids, counts, rates and payload samples (no signal decoding)")
    p.add_argument("--around", type=float, default=None,
                   help="with --streams: seconds from the first message; per message id, does the payload change within "
                        "+-AROUND_WINDOW of it (what changed when the AEB / brake acted)")
    p.add_argument("--around-window", dest="around_window", type=float, default=1.0, help="half window in seconds (1.0)")
    p.add_argument("--max_frames", type=int, default=None)
    p.add_argument("--sequences", default=None)
    p.add_argument("--allow_data_read_from_reference", action="store_true")
    add_cli(p)
    args = p.parse_args(argv)
    if not args.probe:
        p.error("only --probe is supported")
    args.source = SOURCE_SCENE
    from . import safety

    layout = safety.resolve_layout()
    ws, reference = layout.output_root, layout.reference
    run_dir = ws / "artifacts" / "probes" / f"scene_probe_{time.strftime('%Y%m%dT%H%M%S')}"
    safety.assert_output_allowed(run_dir, reference=reference, workspace_root=ws)
    safety.apply_isolation(run_dir, reference=reference, workspace_root=ws)
    (run_dir / "_env" / "cwd").mkdir(parents=True, exist_ok=True)
    import os

    os.chdir(run_dir / "_env" / "cwd")
    safety.assert_bytecode_disabled()
    specs = scene_specs(args, reference=reference)
    ref = reference_api()
    results = []
    for spec in specs:
        res: dict[str, Any]
        try:
            res = probe_scene(spec, args, ref, frames=args.probe_frames)
        except SystemExit:
            raise
        except Exception as e:   # one broken scene must not hide the others
            res = {"scene_id": spec.scene_id, "error": f"{type(e).__name__}: {e}"}
        if args.streams:
            try:
                res["streams"] = scene_streams(spec, around_s=args.around, around_window_s=args.around_window)
            except SystemExit:
                raise
            except Exception as e:
                res["streams_error"] = f"{type(e).__name__}: {e}"
        results.append(res)
        print(f"scene {spec.scene_id}: " + json.dumps(res, default=str), flush=True)
    print("GTDEBUG_SCENE_PROBE " + json.dumps({"scenes": results}, default=str), flush=True)
    return 1 if any("error" in r or "streams_error" in r for r in results) else 0


if __name__ == "__main__":
    sys.exit(probe_main())
