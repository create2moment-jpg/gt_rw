"""AEB surrogate parameters: TOML profiles, strict validation, canonical form and cache key. Python stdlib only.

A profile is ``config/aeb/<name>.toml``. It may say ``extends = "default"`` and then lists only what differs. Unknown keys,
wrong types and out-of-range values are refused with the key path in the message (no silent defaults for typos).
All values are PROVISIONAL (owner decision 2026-12-19: calibrate on the A6000 against real recordings); SI units.

``Params.canonical()`` is what the behaviour depends on (name and description excluded); ``Params.key()`` its sha256, the
cache / artifact key of a report (``artifacts/aeb/<run>/<profile>_<key8>/``).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import tomllib
from dataclasses import dataclass, field
from typing import Any, get_args, get_origin, get_type_hints

from .model import GATE_MODES, STAGES, SURROGATE_LABEL

# Class-name groups of the relevance filter (substrings of the lower-cased manifest class name). Plain constants so this core
# stays free of the settings registry; the backend overrides them through the ``aeb.*_classes`` settings (aeb/settings.py).
DEFAULT_VEHICLE_NAMES: tuple[str, ...] = ("car", "truck", "bus", "van", "vehicle", "trailer", "motorcycle")
DEFAULT_PEDESTRIAN_NAMES: tuple[str, ...] = ("pedestrian", "person", "ped")
DEFAULT_CYCLIST_NAMES: tuple[str, ...] = ("cyclist", "bicycle", "bike", "rider")
PROFILE_RE = re.compile(r"^[a-z][a-z0-9_]{0,40}$")
CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
                          "config", "aeb")
_PACKAGED = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "gtwb_data", "config", "aeb")
if not os.path.isdir(CONFIG_DIR) and os.path.isdir(_PACKAGED):       # an installed gtwb ships it next to the package (path rule: no import out of this package)
    CONFIG_DIR = _PACKAGED


class ParamError(ValueError):
    """A profile that cannot be used; the message names the file and the key path."""


@dataclass(frozen=True)
class EgoCfg:
    length_m: float = 4.7                  # ref ego_geometry.py:22 (DEFAULT_VEHICLE_LENGTH_M)
    width_m: float = 2.0                   # ref ego_geometry.py:23
    rear_axle_to_front_m: float = 3.65     # rear axle to centre 1.3 (ref ego_geometry.py:45) + length / 2


@dataclass(frozen=True)
class CorridorCfg:
    path: str = "arc"                      # arc | straight (ego path from speed and yaw rate)
    margin_m: float = 0.25                 # per side, added to the ego half width -> 2.5 m corridor
    yaw_rate_straight_rad_s: float = 0.005
    max_range_m: float = 100.0             # evaluator corridor 100 m (numpyLoader.py:80)
    half_width_m: float = 0.0              # > 0: FIXED straight corridor |y| <= half_width (evaluator: 1.875)
    max_object_yaw_deg: float = 0.0        # > 0 with a fixed corridor: |yaw| <= this (evaluator: 45)


@dataclass(frozen=True)
class PredictCfg:
    model: str = "cv"                      # cv | ctrv (yaw rate from the track history)
    horizon_s: float = 4.0
    dt_s: float = 0.05
    safety_margin_m: float = 0.2           # ref hydra_mdp_planner/config.py:84
    target_overlap_ratio: float = 0.3      # ref config.py:83
    min_circles: int = 3                   # ref config.py:80
    max_circles: int = 12                  # ref config.py:81


@dataclass(frozen=True)
class RelevanceCfg:
    min_score: float = 0.35
    min_closing_m_s: float = 0.5
    require_in_corridor: bool = False      # evaluator profile: only objects in the fixed corridor count
    vehicle_names: tuple[str, ...] = DEFAULT_VEHICLE_NAMES
    pedestrian_names: tuple[str, ...] = DEFAULT_PEDESTRIAN_NAMES
    cyclist_names: tuple[str, ...] = DEFAULT_CYCLIST_NAMES


@dataclass(frozen=True)
class PersistenceCfg:
    min_confirm_s: float = 0.2             # a track must have been relevant for this long (consecutive frames; timestamps, not frame counts)
    min_track_age_s: float = 0.2           # and have existed for this long (first sighting of its id to now)


@dataclass(frozen=True)
class StagesCfg:
    fcw_ttc_s: float = 2.6
    partial_ttc_s: float = 1.6
    full_ttc_s: float = 0.9
    activation_stage: str = "partial"      # an event is a rising edge of stage >= this
    min_hold_s: float = 0.5


@dataclass(frozen=True)
class EgoSpeedCfg:
    min_m_s: float = 2.8
    max_m_s: float = 41.7


@dataclass(frozen=True)
class DopplerGate:
    mode: str = "observe"
    min_radial_m_s: float = 0.5            # only judged when the radial part of the velocity is at least this
    max_residual_m_s: float = 1.0
    min_points: int = 2


@dataclass(frozen=True)
class MotionGate:
    mode: str = "observe"
    window_s: float = 0.75
    max_speed_err_m_s: float = 1.0         # |velocity from the position change - reported velocity|
    max_heading_change_deg: float = 30.0   # yaw change over the window (yaw flip, MI-01)


@dataclass(frozen=True)
class SlowPedGate:
    mode: str = "observe"
    speed_m_s: float = 0.5                 # pedestrian below this = static: no predicted path into the corridor


@dataclass(frozen=True)
class RadarSupportGate:
    mode: str = "observe"
    min_points: int = 2
    min_range_m: float = 15.0              # nearer than this the camera alone is trusted less: judged from here on
    camera_sector_only: bool = True        # only objects in a camera sector (radar-only sector: radar is the sensor)


@dataclass(frozen=True)
class GatesCfg:
    doppler: DopplerGate = field(default_factory=DopplerGate)
    motion: MotionGate = field(default_factory=MotionGate)
    slow_ped_static: SlowPedGate = field(default_factory=SlowPedGate)
    radar_support: RadarSupportGate = field(default_factory=RadarSupportGate)


@dataclass(frozen=True)
class ReferenceCfg:
    decel_hard_m_s2: float = -4.0          # hard ego braking proxy: smoothed ax <= this for hard_min_duration_s
    hard_min_duration_s: float = 0.2
    ref_window_s: float = 1.0              # a reference (braking, bus signal) within this of an event confirms it
    smooth_window_s: float = 0.3


@dataclass(frozen=True)
class ClassifyCfg:
    match_window_s: float = 1.0
    assoc_dist_m: float = 2.5
    late_tol_s: float = 0.3


@dataclass(frozen=True)
class Params:
    name: str = "default"
    description: str = ""
    ego: EgoCfg = field(default_factory=EgoCfg)
    corridor: CorridorCfg = field(default_factory=CorridorCfg)
    predict: PredictCfg = field(default_factory=PredictCfg)
    relevance: RelevanceCfg = field(default_factory=RelevanceCfg)
    persistence: PersistenceCfg = field(default_factory=PersistenceCfg)
    stages: StagesCfg = field(default_factory=StagesCfg)
    ego_speed: EgoSpeedCfg = field(default_factory=EgoSpeedCfg)
    gates: GatesCfg = field(default_factory=GatesCfg)
    reference: ReferenceCfg = field(default_factory=ReferenceCfg)
    classify: ClassifyCfg = field(default_factory=ClassifyCfg)

    def canonical(self) -> dict[str, Any]:
        """Everything the behaviour depends on, JSON-able and ordered (name and description left out)."""
        d = _to_plain(self)
        d.pop("name"), d.pop("description")
        return d

    def to_dict(self) -> dict[str, Any]:
        return _to_plain(self)

    def key(self) -> str:
        return hashlib.sha256(json.dumps(self.canonical(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def key8(self) -> str:
        return self.key()[:8]

    def label(self) -> str:
        return f"{SURROGATE_LABEL}; profile {self.name} ({self.key8()}); provisional thresholds"


# (min, max) inclusive for numbers; choices for strings. Keys are dotted paths.
_RANGES: dict[str, tuple[float, float]] = {
    "ego.length_m": (0.5, 30.0), "ego.width_m": (0.3, 4.0), "ego.rear_axle_to_front_m": (0.1, 20.0),
    "corridor.margin_m": (0.0, 3.0), "corridor.yaw_rate_straight_rad_s": (0.0, 0.5),
    "corridor.max_range_m": (1.0, 500.0), "corridor.half_width_m": (0.0, 10.0),
    "corridor.max_object_yaw_deg": (0.0, 180.0),
    "predict.horizon_s": (0.1, 10.0), "predict.dt_s": (0.005, 1.0), "predict.safety_margin_m": (0.0, 3.0),
    "predict.target_overlap_ratio": (0.0, 0.95), "predict.min_circles": (1, 20), "predict.max_circles": (1, 40),
    "relevance.min_score": (0.0, 1.0), "relevance.min_closing_m_s": (0.0, 50.0),
    "persistence.min_confirm_s": (0.0, 5.0), "persistence.min_track_age_s": (0.0, 5.0),
    "stages.fcw_ttc_s": (0.0, 10.0), "stages.partial_ttc_s": (0.0, 10.0), "stages.full_ttc_s": (0.0, 10.0),
    "stages.min_hold_s": (0.0, 5.0),
    "ego_speed.min_m_s": (0.0, 100.0), "ego_speed.max_m_s": (0.0, 100.0),
    "gates.doppler.min_radial_m_s": (0.0, 50.0), "gates.doppler.max_residual_m_s": (0.0, 50.0),
    "gates.doppler.min_points": (1, 1000),
    "gates.motion.window_s": (0.1, 5.0), "gates.motion.max_speed_err_m_s": (0.0, 50.0),
    "gates.motion.max_heading_change_deg": (0.0, 180.0),
    "gates.slow_ped_static.speed_m_s": (0.0, 5.0),
    "gates.radar_support.min_points": (1, 1000), "gates.radar_support.min_range_m": (0.0, 500.0),
    "reference.decel_hard_m_s2": (-30.0, 0.0), "reference.hard_min_duration_s": (0.0, 5.0),
    "reference.ref_window_s": (0.0, 10.0), "reference.smooth_window_s": (0.0, 5.0),
    "classify.match_window_s": (0.0, 30.0), "classify.assoc_dist_m": (0.0, 50.0), "classify.late_tol_s": (0.0, 10.0),
}
_CHOICES: dict[str, tuple[str, ...]] = {
    "corridor.path": ("arc", "straight"), "predict.model": ("cv", "ctrv"), "stages.activation_stage": STAGES[1:],
    "gates.doppler.mode": GATE_MODES, "gates.motion.mode": GATE_MODES, "gates.slow_ped_static.mode": GATE_MODES,
    "gates.radar_support.mode": GATE_MODES,
}


def _to_plain(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _to_plain(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, tuple):
        return [_to_plain(v) for v in obj]
    return obj


def _build(cls: type, data: dict[str, Any], path: str, where: str) -> Any:
    hints = get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - names)
    if unknown:
        raise ParamError(f"{where}: unknown key {path + unknown[0]!r} (allowed here: {', '.join(sorted(names))})")
    kw: dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        if f.name not in data:
            continue
        key, val, tp = path + f.name, data[f.name], hints[f.name]
        if dataclasses.is_dataclass(tp):
            if not isinstance(val, dict):
                raise ParamError(f"{where}: {key!r} must be a table")
            kw[f.name] = _build(tp, val, key + ".", where)
            continue
        kw[f.name] = _check(key, val, tp, where)
    return cls(**kw)


def _check(key: str, val: Any, tp: Any, where: str) -> Any:
    if get_origin(tp) is tuple:
        if not isinstance(val, list) or not all(isinstance(s, str) and s for s in val):
            raise ParamError(f"{where}: {key!r} must be a list of non-empty strings")
        return tuple(s.lower() for s in val)
    if tp is bool:
        if not isinstance(val, bool):
            raise ParamError(f"{where}: {key!r} must be true or false, got {val!r}")
        return val
    if tp is str:
        if not isinstance(val, str):
            raise ParamError(f"{where}: {key!r} must be a string, got {val!r}")
        if key in _CHOICES and val not in _CHOICES[key]:
            raise ParamError(f"{where}: {key!r} must be one of {', '.join(_CHOICES[key])}, got {val!r}")
        return val
    if tp in (int, float):
        if isinstance(val, bool) or not isinstance(val, int | float) or (tp is int and not isinstance(val, int)):
            raise ParamError(f"{where}: {key!r} must be {'an integer' if tp is int else 'a number'}, got {val!r}")
        v = tp(val)
        if v != v or v in (float("inf"), float("-inf")):
            raise ParamError(f"{where}: {key!r} must be finite")
        rng = _RANGES.get(key)
        if rng is not None and not rng[0] <= v <= rng[1]:
            raise ParamError(f"{where}: {key!r} = {v} is outside [{rng[0]}, {rng[1]}]")
        return v
    raise ParamError(f"{where}: {key!r} has an unsupported type {get_args(tp) or tp}")  # pragma: no cover


def _merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def from_mapping(data: dict[str, Any], where: str = "profile") -> Params:
    """Validate a plain mapping (a parsed profile without ``extends``) and return the Params."""
    p = _build(Params, data, "", where)
    s = p.stages
    if not s.full_ttc_s <= s.partial_ttc_s <= s.fcw_ttc_s:
        raise ParamError(f"{where}: stages must satisfy full_ttc_s <= partial_ttc_s <= fcw_ttc_s")
    if p.ego_speed.min_m_s > p.ego_speed.max_m_s:
        raise ParamError(f"{where}: ego_speed.min_m_s must not exceed ego_speed.max_m_s")
    if p.predict.min_circles > p.predict.max_circles:
        raise ParamError(f"{where}: predict.min_circles must not exceed predict.max_circles")
    if p.predict.dt_s > p.predict.horizon_s:
        raise ParamError(f"{where}: predict.dt_s must not exceed predict.horizon_s")
    return p


def _read(name: str, config_dir: str) -> dict[str, Any]:
    if not PROFILE_RE.match(name):
        raise ParamError(f"profile name {name!r}: use lower-case letters, digits and _ (max 41 characters)")
    path = os.path.join(config_dir, name + ".toml")
    if not os.path.isfile(path):
        raise ParamError(f"unknown AEB profile {name!r} (no {path}); available: {', '.join(profile_names(config_dir))}")
    try:
        with open(path, "rb") as f:
            return tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        raise ParamError(f"{path}: invalid TOML: {e}") from e


def load_profile(name: str = "default", config_dir: str | None = None) -> Params:
    """Params of ``config/aeb/<name>.toml`` (``extends`` chain resolved, at most 3 deep)."""
    cdir = config_dir or CONFIG_DIR
    chain, seen = [], []
    cur = name
    while cur is not None:
        if cur in seen or len(seen) > 3:
            raise ParamError(f"profile {name!r}: 'extends' loops or is deeper than 3")
        seen.append(cur)
        raw = _read(cur, cdir)
        parent = raw.pop("extends", None)
        if parent is not None and not isinstance(parent, str):
            raise ParamError(f"{cur}.toml: 'extends' must be a profile name")
        chain.append(raw)
        cur = parent
    merged: dict[str, Any] = {}
    for raw in reversed(chain):
        merged = _merge(merged, raw)
    merged["name"] = name
    return from_mapping(merged, f"{name}.toml")


def profile_names(config_dir: str | None = None) -> list[str]:
    cdir = config_dir or CONFIG_DIR
    try:
        return sorted(f[:-5] for f in os.listdir(cdir) if f.endswith(".toml") and PROFILE_RE.match(f[:-5]))
    except OSError:
        return []


def class_kind(name: str, rel: RelevanceCfg) -> str:
    """vehicle | pedestrian | cyclist | other, by substring of the lower-cased manifest class name."""
    n = name.lower()
    for kind, names in (("pedestrian", rel.pedestrian_names), ("cyclist", rel.cyclist_names),
                        ("vehicle", rel.vehicle_names)):
        if any(s in n for s in names):
            return kind
    return "other"
