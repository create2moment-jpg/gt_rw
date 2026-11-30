"""Sensor specs (manifest.model.sensors, schema 1.2) and columnar point clouds (``s0.<sensor>.points [K, F]``)."""
from __future__ import annotations

import math
import re

from ..store import NotFound, Run, SchemaError
from . import vec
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


def cloud_nbytes(pc: PointCloud | None) -> int:
    if pc is None:
        return 0
    n = 0
    seen: set[int] = set()
    for col in list(pc.cols.values()) + list(pc.extra.values()):
        base = getattr(col, "base", None)
        if vec.is_array(col) and base is not None and vec.is_array(base):
            if id(base) not in seen:          # numpy column views share one [K, F] block
                seen.add(id(base))
                n += int(base.nbytes)
        else:
            n += int(getattr(col, "nbytes", 0) or (len(col) * getattr(col, "itemsize", 8)))
    return n


def _decode_np(run: Run, seq: str, index: int, tensor: str):
    """[K, F] numpy view of a point tensor (little-endian, zero copy for f32 / i32 / u8; f16 widened to f32)."""
    got = run.tensor_bytes(seq, index, tensor)
    if got is None:
        return None, None
    t, raw = got
    np = vec.np
    dt = vec.LE_DTYPES.get(t["dtype"])
    if dt is None:
        raise SchemaError(tensor, [f"unsupported dtype {t['dtype']!r}"])
    arr = np.frombuffer(raw, dtype=dt)
    if t["dtype"] == "f16":
        arr = arr.astype("<f4")
    return arr.reshape([int(x) for x in t["shape"]]), t["dtype"]


def load_cloud(run: Run, seq: str, index: int, sensor_id: str) -> PointCloud | None:
    """The sensor's points in this frame, or None when the frame has no such tensor.

    Not cached here: the frame context (sensors/derived.py, a registered byte-bounded cache) holds the clouds.
    numpy path: columns are strided views of one read-only [K, F] block; stdlib path: ``array`` slices.
    """
    spec = get_spec(run, sensor_id)
    if spec["kind"] == "camera":
        raise NotFound(f"sensor {sensor_id!r} is a camera (no points)")
    names = [x["name"] for x in spec["fields"]]
    if vec.enabled():
        arr, dtype = _decode_np(run, seq, index, spec["tensor"])
        if arr is None:
            return None
        if arr.ndim != 2:
            raise SchemaError(spec["tensor"], [f"expected rank 2 [K, F], got shape {list(arr.shape)}"])
        k, f = int(arr.shape[0]), int(arr.shape[1])
        names = names or ["x", "y", "z"][:f] + [f"f{j}" for j in range(3, f)]
        if len(names) != f:
            raise SchemaError(spec["tensor"], [f"{f} columns but manifest lists {len(names)} fields {names}"])
        cols = {n: arr[:, j] for j, n in enumerate(names)}
        extra = {}
        tag, _ = _decode_np(run, seq, index, f"synthetic.{spec['tensor']}.tag")
        if tag is not None and tag.size == k:
            extra["synthetic_tag"] = tag.reshape(-1)
        return PointCloud(spec, names, cols, k, str(dtype), extra)
    t = run.tensor(seq, index, spec["tensor"])
    if t is None:
        return None
    if len(t.shape) != 2:
        raise SchemaError(spec["tensor"], [f"expected rank 2 [K, F], got shape {t.shape}"])
    k, f = int(t.shape[0]), int(t.shape[1])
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


def frame_clouds(run: Run, seq: str, index: int) -> dict[str, PointCloud]:
    out = {}
    for s in sensor_specs(run):
        if s["kind"] == "camera":
            continue
        c = load_cloud(run, seq, index, s["id"])
        if c is not None:
            out[s["id"]] = c
    return out
