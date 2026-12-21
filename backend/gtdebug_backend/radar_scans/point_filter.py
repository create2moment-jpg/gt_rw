"""Experimental radar point filter: drop radar points by simple rules before the model sees them (decision 0012).

One rule language, two users:

* the capture (``adapters/capture/gtdebug_capture/radar_point_filter.py``) evaluates the rules on the voxelizer's point
  tensor and ANDs the result into the model's own validity mask (``--radar-point-filter``);
* the workbench (``radar_scans.kernel``) applies the rules recorded in ``manifest.source.radar_point_filter`` to its
  ``model_used`` column, so the Sensor Player shows the dropped points as "not used by the model".

Stdlib only; numpy is used when the caller passes numpy arrays (``drop_np``), else pure Python (``drop_py``). Imports
nothing from the backend (the capture imports this file in the model environment).

Spec (one line; what the GUI field takes)::

    rule ; rule ; ...           a point is DROPPED when it matches any rule
    rule = cond & cond & ...    a rule matches when every condition holds
    cond = FIELD OP NUMBER      OP: < <= > >= == !=   FIELD: a name below, or abs(NAME)
    rule = PRESET               a name from PRESETS

Example: ``is_static == 1 & z < -0.3 ; rcs < -20 & scan_age >= 3``. A NaN value never matches (the point is kept).

Fields: the model's point columns (``BASE_FIELDS``) and derived ones (``DERIVED``). Extending:

* a new derived field = one entry in ``DERIVED`` (a numpy and a pure-Python function over the column dict);
* a new model input column (a new radar feature in ``RadarPointFeatureIndex``) is picked up by the capture
  automatically under its lower-case enum name; add the name to ``EXTRA_FIELDS`` so the GUI accepts it before a run
  (``parse(strict=False)`` accepts any identifier, a missing column then fails loudly at the first radar frame).
"""
from __future__ import annotations

import math
import re
from array import array
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

VERSION = 1
STATIC_VR_OG = 0.5          # m/s, same threshold as the Sensor Player's is_static (sensors/derived.py)
MAX_RULES = 8
MAX_CONDS = 6
MAX_LEN = 600

BASE_FIELDS = ("x", "y", "z", "radial_velocity_over_ground", "rcs", "delta_t", "device_role", "device_model")
ALIASES = {"vr_og": "radial_velocity_over_ground", "v_r_og": "radial_velocity_over_ground", "sensor_id": "device_role",
           "sensor_generation": "device_model"}
EXTRA_FIELDS: tuple[str, ...] = ()   # future model input columns, accepted by the GUI check (see the module doc)

PRESETS = {
    "static_below_ground": "is_static == 1 & z < -0.3",
    "static_weak": "is_static == 1 & rcs < -15",
    "static_side": "is_static == 1 & abs(azimuth_deg) > 45",
    "old_scans": "scan_age >= 3",
}

OPS: dict[str, Callable[[float, float], bool]] = {
    "<": lambda a, b: a < b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b, ">=": lambda a, b: a >= b,
    "==": lambda a, b: a == b, "!=": lambda a, b: a != b,
}
_COND = re.compile(r"^\s*(abs\(\s*([a-z_][a-z0-9_]*)\s*\)|([a-z_][a-z0-9_]*))\s*(<=|>=|==|!=|<|>)\s*"
                   r"([-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?)\s*$", re.I)


class FilterError(ValueError):
    """The spec cannot be parsed, or a field it needs is not in the point cloud."""


@dataclass(frozen=True)
class Cond:
    field: str
    op: str
    value: float
    absolute: bool = False

    def text(self) -> str:
        f = f"abs({self.field})" if self.absolute else self.field
        v = self.value
        num = str(int(v)) if v.is_integer() and abs(v) < 1e15 else repr(v)   # exact: parse(text) gives the same float
        return f"{f} {self.op} {num}"


Rule = tuple[Cond, ...]


# ------------------------------------------------------------------------------------------------ derived fields
def _np_scan_age(np: Any, c: Mapping[str, Any]) -> Any:
    role = np.asarray(c["device_role"], dtype=np.float32)
    dt = np.asarray(c["delta_t"], dtype=np.float32)
    age = np.full(dt.shape[0], np.nan, dtype=np.float32)
    fin = np.isfinite(role) & np.isfinite(dt)
    for r in np.unique(role[fin]):
        m = fin & (role == r)
        u = np.unique(dt[m])[::-1]                        # newest (largest delta_t) first
        age[m] = np.searchsorted(-u, -dt[m]).astype(np.float32)
    return age


def _py_scan_age(c: Mapping[str, Any]) -> list[float]:
    role, dt = c["device_role"], c["delta_t"]
    by: dict[float, set[float]] = {}
    for r, d in zip(role, dt, strict=True):
        if math.isfinite(r) and math.isfinite(d):
            by.setdefault(float(r), set()).add(float(d))
    rank = {r: {d: i for i, d in enumerate(sorted(ds, reverse=True))} for r, ds in by.items()}
    return [float(rank[float(r)][float(d)]) if math.isfinite(r) and math.isfinite(d) else math.nan
            for r, d in zip(role, dt, strict=True)]


def _vr(c: Mapping[str, Any]) -> Any:
    return c["radial_velocity_over_ground"]


# name -> (numpy fn(np, cols), python fn(cols) -> list, needed base columns, help)
DERIVED: dict[str, tuple[Callable[..., Any], Callable[..., list[float]], tuple[str, ...], str]] = {
    "range_m": (lambda np, c: np.hypot(np.asarray(c["x"], np.float32), np.asarray(c["y"], np.float32)),
                lambda c: [math.hypot(x, y) for x, y in zip(c["x"], c["y"], strict=True)], ("x", "y"),
                "ground range from the vehicle origin, m"),
    "azimuth_deg": (lambda np, c: np.degrees(np.arctan2(np.asarray(c["y"], np.float32), np.asarray(c["x"], np.float32))),
                    lambda c: [math.degrees(math.atan2(y, x)) for x, y in zip(c["x"], c["y"], strict=True)], ("x", "y"),
                    "direction from the vehicle origin, deg (0 = ahead, + = left)"),
    "abs_vr_og": (lambda np, c: np.abs(np.asarray(_vr(c), np.float32)),
                  lambda c: [abs(v) for v in _vr(c)], ("radial_velocity_over_ground",), "|radial velocity over ground|, m/s"),
    "is_static": (lambda np, c: np.where(np.isnan(np.asarray(_vr(c), np.float32)), np.nan,
                                         (np.abs(np.asarray(_vr(c), np.float32)) < STATIC_VR_OG).astype(np.float32)),
                  lambda c: [math.nan if math.isnan(v) else float(abs(v) < STATIC_VR_OG) for v in _vr(c)],
                  ("radial_velocity_over_ground",), f"1 when |v_r_og| < {STATIC_VR_OG} m/s"),
    "scan_age": (_np_scan_age, _py_scan_age, ("device_role", "delta_t"),
                 "0 = newest scan of the point's sensor in the cloud, 1 = the one before, ...; counts every scan the "
                 "cloud holds, also those the model's own filter drops (newer than the latency, outside the window)"),
}


def known_fields() -> tuple[str, ...]:
    return (*BASE_FIELDS, *EXTRA_FIELDS, *DERIVED)


# ------------------------------------------------------------------------------------------------ parse
def _canon(name: str) -> str:
    n = name.lower()
    return ALIASES.get(n, n)


def parse(spec: str | None, *, strict: bool = True) -> list[Rule]:
    """Rules of ``spec`` (empty / None = no rule). ``strict``: only ``known_fields()`` are accepted (the GUI check)."""
    text = (spec or "").strip()
    if not text:
        return []
    if len(text) > MAX_LEN or any(ch in text for ch in "\0\n\r"):
        raise FilterError(f"radar point filter: one line of at most {MAX_LEN} characters")
    rules: list[Rule] = []
    for part in (p.strip() for p in text.split(";")):
        if not part:
            continue
        if part.lower() in PRESETS:
            part = PRESETS[part.lower()]
        conds: list[Cond] = []
        for ct in part.split("&"):
            m = _COND.match(ct)
            if not m:
                raise FilterError(f"radar point filter: cannot read {ct.strip()!r}; write FIELD OP NUMBER, e.g. "
                                  f"'z < -0.3', or a preset ({', '.join(PRESETS)})")
            field = _canon(m.group(2) or m.group(3))
            if strict and field not in known_fields():
                raise FilterError(f"radar point filter: unknown field {field!r}; fields: {', '.join(known_fields())}")
            value = float(m.group(5))
            if not math.isfinite(value):
                raise FilterError(f"radar point filter: {ct.strip()!r} needs a finite number")
            conds.append(Cond(field, m.group(4), value, bool(m.group(2))))
        if len(conds) > MAX_CONDS:
            raise FilterError(f"radar point filter: at most {MAX_CONDS} conditions per rule")
        rules.append(tuple(conds))
    if len(rules) > MAX_RULES:
        raise FilterError(f"radar point filter: at most {MAX_RULES} rules")
    return rules


def to_text(rules: Sequence[Rule]) -> str:
    """Canonical spec (presets expanded, aliases resolved); ``parse(to_text(r)) == r``."""
    return " ; ".join(" & ".join(c.text() for c in r) for r in rules)


def to_json(rules: Sequence[Rule]) -> list[list[list[Any]]]:
    return [[[c.field, c.op, c.value, c.absolute] for c in r] for r in rules]


def from_json(obj: Any) -> list[Rule]:
    """Rules from ``to_json`` output (the manifest); FilterError when malformed."""
    if not isinstance(obj, list):
        raise FilterError("radar point filter: rules must be a list")
    out: list[Rule] = []
    for r in obj:
        if not isinstance(r, list) or not r:
            raise FilterError("radar point filter: a rule must be a non-empty list")
        conds = []
        for c in r:
            if (not isinstance(c, list) or len(c) != 4 or not isinstance(c[0], str) or c[1] not in OPS
                    or isinstance(c[2], bool) or not isinstance(c[2], (int, float)) or not isinstance(c[3], bool)):
                raise FilterError(f"radar point filter: malformed condition {c!r}")
            conds.append(Cond(_canon(c[0]), c[1], float(c[2]), c[3]))
        out.append(tuple(conds))
    return out


def needed(rules: Sequence[Rule]) -> set[str]:
    """Base columns the rules read (derived fields expanded)."""
    out: set[str] = set()
    for r in rules:
        for c in r:
            out.update(DERIVED[c.field][2] if c.field in DERIVED else (c.field,))
    return out


def missing(rules: Sequence[Rule], cols: Mapping[str, Any]) -> list[str]:
    return sorted(n for n in needed(rules) if n not in cols)


# ------------------------------------------------------------------------------------------------ evaluate
def _check(rules: Sequence[Rule], cols: Mapping[str, Any]) -> None:
    gone = missing(rules, cols)
    if gone:
        raise FilterError(f"radar point filter: the point cloud has no {', '.join(gone)} (columns: {', '.join(cols)})")


def drop_np(np: Any, cols: Mapping[str, Any], rules: Sequence[Rule]) -> tuple[Any, list[Any]]:
    """(drop mask, per-rule match masks) as numpy bool arrays. ``cols``: name -> 1-D array, all the same length."""
    _check(rules, cols)
    n = len(next(iter(cols.values()))) if cols else 0
    cache: dict[str, Any] = {}

    def col(f: str) -> Any:
        if f not in cache:
            cache[f] = DERIVED[f][0](np, cols) if f in DERIVED else np.asarray(cols[f], dtype=np.float32)
        return cache[f]

    per: list[Any] = []
    drop = np.zeros(n, dtype=bool)
    for r in rules:
        m = np.ones(n, dtype=bool)
        for c in r:
            v = col(c.field)
            if c.absolute:
                v = np.abs(v)
            with np.errstate(invalid="ignore"):
                m &= OPS[c.op](v, np.float32(c.value)) & ~np.isnan(v)
        per.append(m)
        drop |= m
    return drop, per


def _f32(x: float) -> float:
    return array("f", [x])[0]


def drop_py(cols: Mapping[str, Sequence[float]], rules: Sequence[Rule]) -> tuple[list[bool], list[list[bool]]]:
    """Pure-Python ``drop_np`` (lists of bools). Values and thresholds are rounded to float32 like the numpy path (a derived
    value can still differ from numpy's float32 arithmetic in the last bit)."""
    _check(rules, cols)
    n = len(next(iter(cols.values()))) if cols else 0
    cache: dict[str, list[float]] = {}

    def col(f: str) -> list[float]:
        if f not in cache:
            raw = DERIVED[f][1](cols) if f in DERIVED else cols[f]
            cache[f] = [_f32(float(x)) for x in raw]
        return cache[f]

    per: list[list[bool]] = []
    drop = [False] * n
    for r in rules:
        m = [True] * n
        for c in r:
            v = col(c.field)
            op, ref = OPS[c.op], _f32(c.value)
            for i in range(n):
                if m[i]:
                    x = abs(v[i]) if c.absolute else v[i]
                    m[i] = not math.isnan(x) and op(x, ref)
        per.append(m)
        drop = [a or b for a, b in zip(drop, m, strict=True)]
    return drop, per


def rules_of(manifest: Any) -> tuple[list[Rule], str | None]:
    """(rules, note) recorded in ``manifest.source.radar_point_filter``; ([], None) when the run had no filter."""
    src = manifest.get("source") if isinstance(manifest, dict) else None
    rec = src.get("radar_point_filter") if isinstance(src, dict) else None
    if not rec:
        return [], None
    try:
        return from_json(rec.get("rules") if isinstance(rec, dict) else None), None
    except FilterError as e:
        return [], f"{e}: the recorded filter is ignored in model_used"


def help_text() -> str:
    """One paragraph for the GUI field."""
    d = "; ".join(f"{k} ({v[3]})" for k, v in DERIVED.items())
    p = "; ".join(f"{k} = {v}" for k, v in PRESETS.items())
    return (f"Fields: {', '.join((*BASE_FIELDS, *EXTRA_FIELDS))}; derived: {d}. abs(FIELD) works too. "
            f"Presets: {p}.")
