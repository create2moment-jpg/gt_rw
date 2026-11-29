"""Sensor specs (manifest.model.sensors, schema 1.2) and columnar point clouds (``s0.<sensor>.points [K, F]``)."""
from __future__ import annotations

import math
import re

from ..store import LRU, CostLRU, NotFound, Run, SchemaError
from .fields import KNOWN_FIELDS, canonical

SENSOR_KINDS = ("lidar", "radar", "camera")
_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
_TENSOR_RE = re.compile(r"^s0\.([A-Za-z0-9_\-]+)\.points$")


def _norm_fields(fields) -> list[dict]:
    out = []
    for f in fields or []:
        if isinstance(f, str):
            f = {"name": f}
        if not isinstance(f, dict) or not isinstance(f.get("name"), str):
            continue
        k = KNOWN_FIELDS.get(f["name"], {})
        out.append({"name": f["name"], "unit": f.get("unit") or k.get("unit", ""),
                    "description": f.get("description") or k.get("description", "")})
    return out


def sensor_problems(model: dict) -> list[str]:
    """Schema-1.2 problems in manifest.model.sensors (empty = OK or absent)."""
    sensors = model.get("sensors")
    if sensors is None:
        return []
    if not isinstance(sensors, list):
        return ["model.sensors: expected list"]
    p, seen = [], set()
    for i, s in enumerate(sensors):
        if not isinstance(s, dict):
            p.append(f"model.sensors[{i}]: expected object")
            continue
        sid = s.get("id")
        if not isinstance(sid, str) or not _ID_RE.match(sid):
            p.append(f"model.sensors[{i}].id: expected [A-Za-z0-9_-] string")
        elif sid in seen:
            p.append(f"model.sensors[{i}].id: duplicate {sid!r}")
        seen.add(sid)
        if s.get("kind") not in SENSOR_KINDS:
            p.append(f"model.sensors[{i}].kind: expected one of {SENSOR_KINDS}")
        if s.get("kind") != "camera":
            names = [f if isinstance(f, str) else (f or {}).get("name") for f in s.get("fields") or []]
            if not names or not all(isinstance(n, str) for n in names):
                p.append(f"model.sensors[{i}].fields: expected list of {{name, unit, description}}")
            elif len(set(names)) != len(names):
                p.append(f"model.sensors[{i}].fields: duplicate field names")
            elif names[:3] != ["x", "y", "z"]:
                p.append(f"model.sensors[{i}].fields: the first three fields must be x, y, z")
    return p


def sensor_specs(run: Run) -> list[dict]:
    """Normalised sensor list. Point sensors without a manifest entry are discovered from the first frame's tensors."""
    model = run.model
    out = []
    for s in model.get("sensors") or []:
        if not isinstance(s, dict) or s.get("kind") not in SENSOR_KINDS or not isinstance(s.get("id"), str):
            continue
        spec = dict(s)
        spec["fields"] = _norm_fields(s.get("fields"))
        if s["kind"] != "camera":
            spec["tensor"] = s.get("tensor") or f"s0.{s['id']}.points"
        spec.setdefault("frame", "vehicle")
        out.append(spec)
    known = {s.get("tensor") for s in out}
    for name in _first_frame_tensor_names(run):
        m = _TENSOR_RE.match(name)
        if m and name not in known:
            sid = m.group(1)
            kind = "radar" if "radar" in sid.lower() else "lidar"
            out.append({"id": sid, "kind": kind, "fields": [], "frame": "vehicle", "tensor": name,
                        "discovered": True})
    return out


def _first_frame_tensor_names(run: Run) -> list[str]:
    for seq, idxs in run.seq_frames.items():
        for index in idxs[:2]:
            try:
                return list(run.idx(seq, index)["tensors"])
            except (NotFound, SchemaError):
                continue
    return []


def get_spec(run: Run, sensor_id: str) -> dict:
    for s in sensor_specs(run):
        if s["id"] == sensor_id:
            return s
    raise NotFound(f"run {run.key!r}: no sensor {sensor_id!r} (have {[s['id'] for s in sensor_specs(run)]})")


class PointCloud:
    """Columnar points of one sensor in one frame. ``cols[name]`` is an indexable sequence of floats (NaN = missing)."""

    __slots__ = ("spec", "names", "k", "cols", "dtype", "extra")

    def __init__(self, spec: dict, names: list[str], cols: dict, k: int, dtype: str, extra: dict | None = None):
        self.spec, self.names, self.cols, self.k, self.dtype = spec, names, cols, k, dtype
        self.extra = extra or {}

    @property
    def kind(self) -> str:
        return self.spec.get("kind", "lidar")

    def col(self, name: str):
        """Column by raw name or alias; None when absent."""
        c = self.cols.get(name)
        if c is None:
            c = self.cols.get(canonical(name))
        return c

    def value(self, name: str, i: int) -> float | None:
        c = self.col(name)
        if c is None:
            return None
        v = float(c[i])
        return v if math.isfinite(v) else None

    def row(self, i: int) -> dict:
        return {n: self.value(n, i) for n in self.names}


CLOUD_POINT_BUDGET = 4_000_000  # ~10 real lidar frames (2 x 4 B x K x F each: tensor + columns)


def _cloud_cache(run: Run) -> LRU:
    c = getattr(run, "_player_clouds", None)
    if c is None:
        c = CostLRU(48, CLOUD_POINT_BUDGET, lambda pc: pc.k if pc is not None else 0)
        run._player_clouds = c  # per Run object: a reloaded run (new mtime) gets a fresh cache
    return c


def load_cloud(run: Run, seq: str, index: int, sensor_id: str) -> PointCloud | None:
    """The sensor's points in this frame, or None when the frame has no such tensor."""
    spec = get_spec(run, sensor_id)
    if spec["kind"] == "camera":
        raise NotFound(f"sensor {sensor_id!r} is a camera (no points)")

    def build():
        t = run.tensor(seq, index, spec["tensor"])
        if t is None:
            return None
        if len(t.shape) != 2:
            raise SchemaError(spec["tensor"], [f"expected rank 2 [K, F], got shape {t.shape}"])
        k, f = int(t.shape[0]), int(t.shape[1])
        names = [x["name"] for x in spec["fields"]]
        if not names:
            names = ["x", "y", "z"][:f] + [f"f{j}" for j in range(3, f)]
        if len(names) != f:
            raise SchemaError(spec["tensor"], [f"{f} columns but manifest lists {len(names)} fields {names}"])
        data = t.data
        cols = {n: data[j::f] for j, n in enumerate(names)}
        extra = {}
        tag = run.tensor(seq, index, f"synthetic.{spec['tensor']}.tag")
        if tag is not None and len(tag.data) == k:
            extra["synthetic_tag"] = tag.data
        return PointCloud(spec, names, cols, k, t.dtype, extra)

    return _cloud_cache(run).get((seq, index, sensor_id), build)


def frame_clouds(run: Run, seq: str, index: int) -> dict[str, PointCloud]:
    out = {}
    for s in sensor_specs(run):
        if s["kind"] == "camera":
            continue
        c = load_cloud(run, seq, index, s["id"])
        if c is not None:
            out[s["id"]] = c
    return out
