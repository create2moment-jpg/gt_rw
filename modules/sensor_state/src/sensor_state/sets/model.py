"""A sensor set: which sensors count when an object is asked about (docs/architecture/SENSOR_SETS.md, section 2).

A set is a small TOML file read like a rule file (values plus a fingerprint, DR-10). Nothing here touches a store.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import tomllib
from dataclasses import dataclass, field
from typing import Any

from sensor_state.core.errors import UsageError

BORDER_TEXT = (
    "A sensor set says what the sensors COULD see of an object. It never changes what the model computed: boxes, scores "
    "and matches stay the same. \"What would the model do without radar X?\" needs a new model run; that is the "
    "What-if / evaluation task (DR-11)."
)

NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")
_SENSOR_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_RESERVED = {"con", "prn", "aux", "nul", "as_built", "as-built", "own", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
SET_FORMAT = 1
ALL = "all"


class SetError(UsageError):
    """A set file or a set name that cannot be used; the text says which key or value."""

    code = "SET_INVALID"


class UnknownSet(SetError):
    code = "SET_UNKNOWN"


def check_name(name: object) -> str:
    """A set name is a file name: lower-case letters, digits, ``_`` and ``-``, at most 40 characters, never a device name."""
    if not isinstance(name, str) or NAME_PATTERN.match(name) is None or name in _RESERVED:
        raise SetError(f"'{name}' is not a usable set name: use 1 to 40 characters from a-z, 0-9, '_' and '-', "
                       "starting with a letter or digit")
    return name


@dataclass(frozen=True)
class Thresholds:
    """The classes of ``object_visibility``; the defaults are those of its parameters (a test keeps them equal)."""

    outside_view_share: float = 0.9
    hidden_traffic_share: float = 0.8
    partly_share: float = 0.2
    min_lidar_points: int = 5
    min_radar_points: int = 3

    def as_dict(self) -> dict[str, float | int]:
        return {"outside_view_share": self.outside_view_share, "hidden_traffic_share": self.hidden_traffic_share,
                "partly_share": self.partly_share, "min_lidar_points": self.min_lidar_points,
                "min_radar_points": self.min_radar_points}


_SHARES = ("outside_view_share", "hidden_traffic_share", "partly_share")
_COUNTS = ("min_lidar_points", "min_radar_points")


@dataclass(frozen=True)
class SensorSet:
    """Which sensors count. ``cameras`` and ``radars`` are ``"all"`` or a non-empty sorted tuple of names / ids.
    ``camera_range_m`` / ``radar_max_age_ms`` ``None`` = no limit of the set. An object with ``distance_m`` above
    ``camera_range_m`` is ``outside_view``. ``radar_max_age_ms`` is compared with ``age_ms``, the time of a point before the label. Unknown stays unknown: a set never turns a missing sensor into 0."""

    name: str
    cameras: str | tuple[str, ...]
    radars: str | tuple[int, ...]
    lidar: bool
    camera_range_m: float | None = None
    radar_max_age_ms: float | None = None
    thresholds: Thresholds = field(default_factory=Thresholds)
    description: str = ""

    def values(self) -> dict[str, Any]:
        """What the set says, without its name and description (the part the fingerprint covers)."""
        return {"format": SET_FORMAT, "cameras": self.cameras if isinstance(self.cameras, str) else list(self.cameras),
                "radars": self.radars if isinstance(self.radars, str) else list(self.radars), "lidar": self.lidar,
                "camera_range_m": self.camera_range_m, "radar_max_age_ms": self.radar_max_age_ms,
                "thresholds": self.thresholds.as_dict()}

    @property
    def fingerprint(self) -> str:
        """Same values, same fingerprint, whatever the name, the description or the order of the lists."""
        return hashlib.sha256(json.dumps(self.values(), sort_keys=True).encode()).hexdigest()[:32]

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "fingerprint": self.fingerprint, "description": self.description, **self.values()}

    def to_toml(self) -> str:
        """The file text; ``parse_set(set.to_toml(), set.name) == set``."""
        v = self.values()
        lines = ["[sensor_set]", f"description = {json.dumps(self.description)}",
                 f"cameras = {json.dumps(v['cameras'])}", f"radars = {json.dumps(v['radars'])}",
                 f"lidar = {'true' if self.lidar else 'false'}"]
        lines += [f"{k} = {json.dumps(v[k])}" for k in ("camera_range_m", "radar_max_age_ms") if v[k] is not None]
        lines += ["", "[sensor_set.thresholds]", *(f"{k} = {json.dumps(x)}" for k, x in v["thresholds"].items())]
        return "\n".join(lines) + "\n"


def _number(where: str, value: object, low: float, high: float | None, *, strict_low: bool = False) -> float:
    ok = isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)
    if ok and (value > low if strict_low else value >= low) and (high is None or value <= high):  # type: ignore[operator]
        return float(value)  # type: ignore[arg-type]
    span = f"above {low:g}" if strict_low else f"from {low:g} to {high:g}" if high is not None else f"at least {low:g}"
    raise SetError(f"{where} must be a number {span}")


def _names(where: str, value: object) -> str | tuple[str, ...]:
    if value == ALL:
        return ALL
    if isinstance(value, str):
        raise SetError(f"{where} must be \"all\" or a list of names, not the text '{value}'")
    if not isinstance(value, list) or not value:
        raise SetError(f"{where} must be \"all\" or a non-empty list of names (an empty list would mean no sensor at all)")
    if not all(isinstance(x, str) and _SENSOR_NAME.match(x) for x in value):
        raise SetError(f"{where}: every name must be text of letters, digits, '_', '.' or '-'")
    if len(set(value)) != len(value):
        raise SetError(f"{where} names a sensor twice")
    return tuple(sorted(value))


def _ids(where: str, value: object) -> str | tuple[int, ...]:
    if value == ALL:
        return ALL
    if isinstance(value, str):
        raise SetError(f"{where} must be \"all\" or a list of whole numbers, not the text '{value}'")
    if not isinstance(value, list) or not value:
        raise SetError(f"{where} must be \"all\" or a non-empty list of radar ids (an empty list would mean no sensor at all)")
    if not all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in value):
        raise SetError(f"{where}: every id must be a whole number from 0")
    if len(set(value)) != len(value):
        raise SetError(f"{where} names a radar twice")
    return tuple(sorted(value))


def _only(where: str, table: dict[str, Any], allowed: set[str], required: set[str] = frozenset()) -> None:  # type: ignore[assignment]
    unknown = sorted(set(table) - allowed)
    if unknown:
        raise SetError(f"{where}: unknown key '{unknown[0]}'; allowed: {', '.join(sorted(allowed))}")
    missing = sorted(required - set(table))
    if missing:
        raise SetError(f"{where}: missing key '{missing[0]}'")


def parse_set(text: str, name: str) -> SensorSet:
    """Read a set file. Strict: an unknown key, a wrong type, an empty list or an empty file is an error naming the key."""
    check_name(name)
    try:
        doc = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise SetError(f"set '{name}' is not valid TOML: {exc}") from exc
    if not doc:
        raise SetError(f"set '{name}' is empty: it needs a [sensor_set] table with cameras, radars and lidar")
    _only(f"set '{name}'", doc, {"sensor_set"}, {"sensor_set"})
    body = doc["sensor_set"]
    if not isinstance(body, dict):
        raise SetError(f"set '{name}': sensor_set must be a table")
    where = f"set '{name}'"
    _only(where, body, {"description", "cameras", "radars", "lidar", "camera_range_m", "radar_max_age_ms", "thresholds"},
          {"cameras", "radars", "lidar"})
    if not isinstance(body["lidar"], bool):
        raise SetError(f"{where}: lidar must be true or false")
    description = body.get("description", "")
    if not isinstance(description, str) or len(description) > 300:
        raise SetError(f"{where}: description must be text of at most 300 characters")
    cam_range = body.get("camera_range_m")
    max_age = body.get("radar_max_age_ms")
    raw = body.get("thresholds", {})
    if not isinstance(raw, dict):
        raise SetError(f"{where}: thresholds must be a table")
    _only(f"{where}, thresholds", raw, {*_SHARES, *_COUNTS})
    shares: dict[str, float] = {}
    counts: dict[str, int] = {}
    d = Thresholds()
    for k in _SHARES:
        if k in raw:
            shares[k] = _number(f"{where}: thresholds.{k}", raw[k], 0.0, 1.0)
    for k in _COUNTS:
        if k in raw:
            if isinstance(raw[k], bool) or not isinstance(raw[k], int) or raw[k] < 0:
                raise SetError(f"{where}: thresholds.{k} must be a whole number from 0")
            counts[k] = raw[k]
    return SensorSet(
        name=name, cameras=_names(f"{where}: cameras", body["cameras"]), radars=_ids(f"{where}: radars", body["radars"]),
        lidar=body["lidar"],
        camera_range_m=None if cam_range is None else _number(f"{where}: camera_range_m", cam_range, 0.0, None, strict_low=True),
        radar_max_age_ms=None if max_age is None else _number(f"{where}: radar_max_age_ms", max_age, 0.0, None, strict_low=True),
        thresholds=Thresholds(
            outside_view_share=shares.get("outside_view_share", d.outside_view_share),
            hidden_traffic_share=shares.get("hidden_traffic_share", d.hidden_traffic_share),
            partly_share=shares.get("partly_share", d.partly_share),
            min_lidar_points=counts.get("min_lidar_points", d.min_lidar_points),
            min_radar_points=counts.get("min_radar_points", d.min_radar_points)), description=description)
