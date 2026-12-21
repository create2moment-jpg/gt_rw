"""Pure-stdlib writer for gtdebug artifact bundles, schema v1 (see schemas/README.md).

Layout written::

    <run_dir>/manifest.json
    <run_dir>/frames/<seq_id>/<index:06d>.json
    <run_dir>/tensors/<seq_id>/<index:06d>.bin
    <run_dir>/tensors/<seq_id>/<index:06d>.idx.json
    <run_dir>/images/<seq_id>/<index:06d>/<camera_id>.png      (optional, PNG pass-through)
    <run_dir>/images/<seq_id>/<index:06d>/<camera_id>.jpeg     (optional, capture camera images; cameras.py)
    <run_dir>/progress.json, <run_dir>/frames.jsonl              (optional, ``live=True``; schema 1.4)
    <run_dir>/events.jsonl                                       (optional, flight recorder; schema 1.4)

Streaming safety (schema 1.4): every file is written to ``<name>.part`` and renamed (``os.replace``, retried while a
reader holds the target open on Windows); per frame the tensor blob and index are written before the frame JSON, so a
frame JSON that exists is complete. With ``live=True`` each written frame is appended to ``frames.jsonl`` (one line
``{"n", "seq_id", "index", "level", "t"}``, ``n`` = 0-based write counter) and ``progress.json`` is replaced
(``{"state": "running|finished|failed", "frames_written", "last", "events", "updated", ...}``). Readers following a
running capture poll ``progress.json`` and read ``frames.jsonl`` lines with ``n >= since``; a trailing line without a
newline is still being written and must be ignored.

Tensor values may be nested Python lists/tuples/scalars, or array-like objects exposing ``__array_interface__``
(numpy arrays; numpy is never imported here). Each frame is written to disk immediately; the writer only keeps
the per-sequence frame index in memory (bounded memory).
"""

from __future__ import annotations

import array
import datetime as _dt
import json
import math
import os
import re
import shutil
import struct
import sys
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

SCHEMA = "gtdebug.artifact"
SCHEMA_VERSION_15 = "1.5.0"   # radar-aware optional manifest.model fields (RADAR_MODEL_FIELDS)
EXTRA_SECTIONS = ("reference_metrics",)   # optional top-level manifest sections (schema 1.5)
RADAR_MODEL_FIELDS = ("fov_metric_ranges_deg", "fov_sector_cameras", "label_stream", "radar_detection_range", "radar_proposals")


def _minor(version: str) -> tuple[int, int]:
    major, minor, *_ = (version + ".0.0").split(".")
    return int(major), int(minor)


SCHEMA_VERSION = "1.1.0"  # config-agnostic additions (slot groups, capabilities, notes, task ids)
ALIGNMENT = 8

# dtype -> (numpy typestr little-endian, itemsize)
DTYPES: dict[str, tuple[str, int]] = {
    "u8": ("|u1", 1),
    "i32": ("<i4", 4),
    "f16": ("<f2", 2),
    "f32": ("<f4", 4),
}
_TYPESTR_ALIASES = {"|u1": "u8", "<u1": "u8", "<i4": "i32", "<f2": "f16", "<f4": "f32"}
_SAFE_ID = re.compile(r"^[A-Za-z0-9_.\-]+$")
_PNG_SIG = b"\x89PNG\r\n\x1a\n"
_JPEG_SIG = b"\xff\xd8\xff"
_F16_MAX = 65504.0


class BundleError(ValueError):
    """Invalid input for the bundle writer."""


def _check_id(value: str, what: str) -> str:
    if not isinstance(value, str) or not _SAFE_ID.match(value) or value in (".", ".."):
        raise BundleError(f"invalid {what} {value!r}: use [A-Za-z0-9_.-]")
    return value


def align_up(n: int, alignment: int = ALIGNMENT) -> int:
    return (n + alignment - 1) // alignment * alignment


# ---------------------------------------------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------------------------------------------


def _flatten(value: Any) -> tuple[list[Any], list[int]]:
    """Flatten nested lists/tuples into (flat values, shape). Raises on ragged input."""
    if not isinstance(value, (list, tuple)):
        return [value], []
    if len(value) == 0:
        return [], [0]
    flats: list[Any] = []
    sub_shape: list[int] | None = None
    for item in value:
        f, s = _flatten(item)
        if sub_shape is None:
            sub_shape = s
        elif s != sub_shape:
            raise BundleError("ragged nested list")
        flats.extend(f)
    return flats, [len(value), *(sub_shape or [])]


def _f16_safe(x: float) -> float:
    x = float(x)
    if math.isnan(x) or math.isinf(x):
        return x
    if x > _F16_MAX:
        return math.inf
    if x < -_F16_MAX:
        return -math.inf
    return x


def _encode_flat(values: list[Any], dtype: str) -> bytes:
    n = len(values)
    if dtype == "f16":
        return struct.pack(f"<{n}e", *(_f16_safe(v) for v in values))
    if dtype == "f32":
        arr = array.array("f", (float(v) for v in values))
    elif dtype == "i32":
        code = "i" if array.array("i").itemsize == 4 else "l"
        ints = [int(v) for v in values]
        for v in ints:
            if not -(2**31) <= v < 2**31:
                raise BundleError(f"value {v} out of i32 range")
        arr = array.array(code, ints)
    elif dtype == "u8":
        ints = [int(v) for v in values]
        for v in ints:
            if not 0 <= v <= 255:
                raise BundleError(f"value {v} out of u8 range")
        return bytes(ints)
    else:
        raise BundleError(f"unsupported dtype {dtype!r}")
    if sys.byteorder == "big":
        arr.byteswap()
    return arr.tobytes()


def encode_tensor(value: Any, dtype: str, shape: Iterable[int] | None = None) -> tuple[bytes, list[int]]:
    """Encode ``value`` as little-endian ``dtype`` bytes; returns (bytes, shape)."""
    if dtype not in DTYPES:
        raise BundleError(f"unsupported dtype {dtype!r}; allowed: {sorted(DTYPES)}")
    typestr, itemsize = DTYPES[dtype]
    iface = getattr(value, "__array_interface__", None)
    if isinstance(value, (bytes, bytearray, memoryview)):  # raw little-endian payload (e.g. u8 image crops)
        if shape is None:
            raise BundleError("raw bytes need an explicit shape")
        data, arr_shape = bytes(value), [len(value) // itemsize]
        if len(data) % itemsize:
            raise BundleError("raw bytes length is not a multiple of the dtype size")
    elif iface is not None:
        arr_shape = [int(s) for s in value.shape]
        src = iface.get("typestr")
        if src in _TYPESTR_ALIASES and _TYPESTR_ALIASES[src] == dtype:
            data = value.tobytes(order="C")
        elif hasattr(value, "astype"):
            # numpy casts out-of-range floats to +-inf for f16, matching the list path (_f16_safe)
            data = value.astype(typestr).tobytes(order="C")
        else:  # pragma: no cover - exotic array-likes
            raise BundleError(f"cannot convert array of typestr {src!r} to {dtype}")
    else:
        flat, arr_shape = _flatten(value)
        data = _encode_flat(flat, dtype)
    if shape is not None:
        want = [int(s) for s in shape]
        if math.prod(want) != math.prod(arr_shape):
            raise BundleError(f"shape {want} incompatible with data of shape {arr_shape}")
        arr_shape = want
    if len(data) != math.prod(arr_shape) * itemsize:
        raise BundleError("encoded size mismatch")
    return data, arr_shape


def _json_safe(obj: Any) -> Any:
    """Recursively replace non-finite floats by None (strict JSON) and convert tuples to lists."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item) and not isinstance(obj, (str, bytes)):
        try:
            return _json_safe(obj.item())  # numpy scalar
        except (TypeError, ValueError):
            pass
    return obj


IOObserver = Callable[[int, float, int], None]   # (bytes, seconds, replace retries); see BundleWriter(io_observer=)


def _atomic_write_bytes(path: Path, data: bytes, retries: int = 20, observe: IOObserver | None = None) -> None:
    t0 = time.perf_counter() if observe else 0.0
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as fh:
        fh.write(data)
    for attempt in range(retries):
        try:
            os.replace(tmp, path)
            break
        except PermissionError:  # Windows: a reader (live workbench) has the target open; retry briefly
            if attempt == retries - 1:
                raise
            time.sleep(0.01 * (attempt + 1))
    if observe:
        observe(len(data), time.perf_counter() - t0, attempt)


def _atomic_write_json(path: Path, obj: Any, observe: IOObserver | None = None) -> None:
    text = json.dumps(_json_safe(obj), indent=None, separators=(",", ":"), allow_nan=False)
    _atomic_write_bytes(path, text.encode("utf-8"), observe=observe)


def write_tensor_blob(bin_path: Path, idx_path: Path, tensors: Mapping[str, tuple],
                      observe: IOObserver | None = None) -> dict:
    """Write one ``.bin`` + ``.idx.json`` pair.

    ``tensors`` maps name -> (dtype, value) or (dtype, value, shape). Returns the index dict.
    """
    index: dict[str, Any] = {"byte_order": "little", "tensors": {}}
    chunks: list[bytes] = []
    offset = 0
    for name, spec in tensors.items():
        if not isinstance(name, str) or not name:
            raise BundleError(f"invalid tensor name {name!r}")
        if len(spec) == 2:
            dtype, value = spec
            shape = None
        elif len(spec) == 3:
            dtype, value, shape = spec
        else:
            raise BundleError(f"tensor spec for {name} must be (dtype, value[, shape])")
        data, arr_shape = encode_tensor(value, dtype, shape)
        pad = align_up(offset) - offset
        if pad:
            chunks.append(b"\x00" * pad)
            offset += pad
        index["tensors"][name] = {"dtype": dtype, "shape": arr_shape, "offset": offset, "nbytes": len(data)}
        chunks.append(data)
        offset += len(data)
    tail = align_up(offset) - offset
    if tail:
        chunks.append(b"\x00" * tail)
    _atomic_write_bytes(bin_path, b"".join(chunks), observe=observe)
    _atomic_write_json(idx_path, index, observe=observe)
    return index


# ---------------------------------------------------------------------------------------------------------------
# Bundle writer
# ---------------------------------------------------------------------------------------------------------------


class BundleWriter:
    """Writes a schema-v1 bundle frame by frame.

    Args:
        run_dir: target directory (must not exist or be empty unless ``overwrite``).
        run_id: unique run id (defaults to the run dir name).
        source: ``manifest.source`` block (missing keys are filled with None).
        model: ``manifest.model`` block (may be completed later via :meth:`update_model`).
        forbidden_roots: directories the writer must never write into (e.g. the reference project).
    """

    REQUIRED_SOURCE_KEYS = (
        "kind",
        "config_name",
        "checkpoint",
        "checkpoint_sha256",
        "reference_baseline_manifest_sha256",
        "capture_level",
        "capture_code_version",
        "notes",
        "task_id",
        "profile",
        "unsupported_tasks",
    )

    def __init__(
        self,
        run_dir: Path | str,
        *,
        run_id: str | None = None,
        source: Mapping[str, Any] | None = None,
        model: Mapping[str, Any] | None = None,
        forbidden_roots: Iterable[Path | str] = (),
        overwrite: bool = False,
        schema_version: str | None = None,
        live: bool = False,
        io_observer: IOObserver | None = None,
    ) -> None:
        from .safety import is_inside  # local import keeps this module usable standalone

        self.schema_version = schema_version or SCHEMA_VERSION  # e.g. "1.3.0" for explain captures
        self.run_dir = Path(run_dir)
        for root in forbidden_roots:
            if is_inside(self.run_dir, root):
                raise BundleError(f"refusing to write bundle inside forbidden root {root}")
        if (self.run_dir.exists() and any(self.run_dir.iterdir()) and not overwrite
                and ((self.run_dir / "manifest.json").exists() or (self.run_dir / "frames").exists())):
            raise BundleError(f"run dir {self.run_dir} already contains a bundle (use overwrite=True)")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = _check_id(run_id or self.run_dir.name, "run_id")
        src = {k: None for k in self.REQUIRED_SOURCE_KEYS}
        src.update(dict(source or {}))
        src["kind"] = src["kind"] or "capture"
        src["notes"] = src["notes"] or ""
        self.source = src
        self.model: dict[str, Any] = dict(model or {})
        self.extra: dict[str, Any] = {}   # optional top-level manifest sections (EXTRA_SECTIONS)
        self.created = _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")
        self._sequences: dict[str, dict[str, Any]] = {}
        self._finalized = False
        self.live = bool(live)
        self._obs = io_observer   # profiling (perf, L0): called once per file written; None = no cost
        self.frames_written = 0
        self.events_written = 0
        self.progress_extra: dict[str, Any] = {}
        self._last: dict | None = None
        if self.live:
            (self.run_dir / "frames.jsonl").write_text("", encoding="utf-8")
            self.write_progress("running")

    # -- paths ---------------------------------------------------------------------------------------------------
    @staticmethod
    def frame_relpath(seq_id: str, index: int) -> str:
        return f"frames/{seq_id}/{index:06d}.json"

    @staticmethod
    def tensor_relpath(seq_id: str, index: int) -> str:
        return f"tensors/{seq_id}/{index:06d}.bin"

    @staticmethod
    def image_relpath(seq_id: str, index: int, camera_id: str) -> str:
        return f"images/{seq_id}/{index:06d}/{camera_id}.png"

    # -- api -----------------------------------------------------------------------------------------------------
    def update_model(self, **fields: Any) -> None:
        self.model.update(fields)

    def set_extra(self, key: str, value: Any) -> None:
        """An optional top-level manifest section (only ``EXTRA_SECTIONS``; schema 1.5)."""
        if key not in EXTRA_SECTIONS:
            raise BundleError(f"unknown manifest section {key!r}; allowed: {', '.join(EXTRA_SECTIONS)}")
        self.extra[key] = value

    def add_note(self, note: str) -> None:
        self.source["notes"] = (self.source["notes"] + "\n" + note).strip()

    def begin_sequence(self, seq_id: str, name: str | None = None) -> None:
        _check_id(seq_id, "seq_id")
        self._sequences.setdefault(seq_id, {"id": seq_id, "name": name, "frames": []})

    def write_image(self, seq_id: str, index: int, camera_id: str, png: bytes | Path | str) -> str:
        """PNG pass-through. ``png`` is PNG bytes or a path to an existing .png file. Returns the relative path."""
        _check_id(seq_id, "seq_id")
        _check_id(camera_id, "camera_id")
        rel = self.image_relpath(seq_id, index, camera_id)
        dst = self.run_dir / rel
        if isinstance(png, (bytes, bytearray)):
            if not bytes(png[:8]) == _PNG_SIG:
                raise BundleError("image bytes are not a PNG")
            _atomic_write_bytes(dst, bytes(png), observe=self._obs)
        else:
            src = Path(png)
            with open(src, "rb") as fh:
                if fh.read(8) != _PNG_SIG:
                    raise BundleError(f"{src} is not a PNG")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        return rel

    def write_image_bytes(self, seq_id: str, index: int, camera_id: str, data: bytes, ext: str) -> str:
        """Encoded camera image (``ext`` jpeg | png, signature checked) -> ``images/<seq>/<index:06d>/<camera>.<ext>``
        (atomic). Returns the relative path."""
        _check_id(seq_id, "seq_id")
        _check_id(camera_id, "camera_id")
        sig = {"png": _PNG_SIG, "jpeg": _JPEG_SIG}.get(ext)
        if sig is None:
            raise BundleError(f"unsupported image extension {ext!r} (jpeg | png)")
        if bytes(data[:len(sig)]) != sig:
            raise BundleError(f"image bytes are not a {ext.upper()}")
        rel = f"images/{seq_id}/{int(index):06d}/{camera_id}.{ext}"
        _atomic_write_bytes(self.run_dir / rel, bytes(data), observe=self._obs)
        return rel

    def write_frame(
        self,
        seq_id: str,
        index: int,
        *,
        timestamp_ns: int,
        frame: Mapping[str, Any],
        tensors: Mapping[str, tuple] | None = None,
    ) -> dict:
        """Write frame JSON (+ tensor blob). ``frame`` holds the schema fields; ids/paths are filled in here."""
        if self._finalized:
            raise BundleError("writer already finalized")
        _check_id(seq_id, "seq_id")
        index = int(index)
        if index < 0:
            raise BundleError("frame index must be >= 0")
        self.begin_sequence(seq_id)
        seq = self._sequences[seq_id]
        if any(f["index"] == index for f in seq["frames"]):
            raise BundleError(f"frame {seq_id}/{index} written twice")

        record = {
            "seq_id": seq_id,
            "index": index,
            "timestamp_ns": int(timestamp_ns),
            "ego_pose": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            "cameras": [],
            "gt": [],
            "detections": [],
            "memory_selected_slots": [],
            "tensors": None,
            "dn": None,
        }
        for key, value in frame.items():
            if key in ("seq_id", "index", "timestamp_ns", "tensors"):
                continue
            record[key] = value
        if tensors:
            bin_rel = self.tensor_relpath(seq_id, index)
            write_tensor_blob(
                self.run_dir / bin_rel, self.run_dir / bin_rel.replace(".bin", ".idx.json"), tensors,
                observe=self._obs)
            record["tensors"] = bin_rel
        _atomic_write_json(self.run_dir / self.frame_relpath(seq_id, index), record, observe=self._obs)
        seq["frames"].append({"index": index, "timestamp_ns": int(timestamp_ns)})
        if self.live:
            level = (record.get("recorder") or {}).get("level")
            self.append_jsonl("frames.jsonl", {"n": self.frames_written, "seq_id": seq_id, "index": index,
                                               "level": level, "t": round(time.time(), 3)})
            self._last = {"seq_id": seq_id, "index": index}
        self.frames_written += 1
        if self.live:
            self.write_progress("running")
        return record

    # -- live following (schema 1.4) -------------------------------------------------------------------------------
    def append_jsonl(self, name: str, obj: Any) -> None:
        """Append one complete JSON line (single write + flush) to ``<run_dir>/<name>``."""
        line = json.dumps(_json_safe(obj), separators=(",", ":"), allow_nan=False) + "\n"
        t0 = time.perf_counter() if self._obs else 0.0
        with open(self.run_dir / name, "a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
        if self._obs:
            self._obs(len(line), time.perf_counter() - t0, 0)

    def write_event(self, event: Mapping[str, Any]) -> None:
        """Flight-recorder event -> ``events.jsonl``."""
        self.append_jsonl("events.jsonl", dict(event))
        self.events_written += 1

    def write_progress(self, state: str) -> None:
        _atomic_write_json(self.run_dir / "progress.json", observe=self._obs, obj={
            "schema": "gtdebug.progress", "run_id": self.run_id, "state": state, "schema_version": self.schema_version,
            "frames_written": self.frames_written, "events": self.events_written, "last": self._last,
            "updated": _dt.datetime.now(_dt.UTC).isoformat(timespec="milliseconds"), **self.progress_extra})

    def _schema_for_model(self) -> str:
        """``schema_version``, raised to 1.5.0 when the model block carries a radar-aware field (minor bump: every
        addition is optional, older readers ignore it)."""
        cur = self.schema_version
        if (any(k in self.model for k in RADAR_MODEL_FIELDS) or any(k in self.extra for k in EXTRA_SECTIONS)) \
                and _minor(cur) < _minor(SCHEMA_VERSION_15):
            return SCHEMA_VERSION_15
        return cur

    def manifest(self) -> dict:
        seqs = []
        for seq in self._sequences.values():
            frames = sorted(seq["frames"], key=lambda f: f["index"])
            seqs.append({"id": seq["id"], "name": seq["name"], **({"split_sha": seq["split_sha"]} if seq.get("split_sha") else {}),
                         "frames": frames})
        return {
            "schema": SCHEMA,
            "schema_version": self._schema_for_model(),
            "run_id": self.run_id,
            "created": self.created,
            "source": self.source,
            "model": self.model,
            **self.extra,
            "sequences": seqs,
        }

    def flush_manifest(self) -> None:
        """Write the manifest as it is now (safe to call periodically so a crashed run stays readable)."""
        _atomic_write_json(self.run_dir / "manifest.json", self.manifest(), observe=self._obs)

    def finalize(self, state: str = "finished") -> Path:
        self.flush_manifest()
        self._finalized = True
        if self.live:
            self.write_progress(state)
        return self.run_dir / "manifest.json"
