"""A recording dataset as a read-only run (card S4.1): the shapes and routes of a bundle, nothing written to disk.

``VirtualRun`` is a ``store.Run`` whose manifest, frames, point tensors and images come from an ``api.protocols.RecordingSource``
(an integration's adapter for its dataset) instead of files. One run holds the whole dataset split: its sequences are the recordings,
with the recording key as ``split_sha``. Everything above the store (frame analysis, sensor player, camera views, playback) takes it
like any other run; code that needs the files of a bundle asks ``run.virtual`` and says so.

Memory: the point tensors of a frame are one block in ``POINTS`` (process-wide, byte-bounded, registered with the RAM budget); decoded
frames, labels and contexts use the caches every run has. Freshness: ``identity`` (the dataset's version) is part of every cache key,
and a new version is a new ``VirtualRun``. Nothing here goes to the persistent tier (``resources.persist.tier_for``).
"""
from __future__ import annotations

import array
import math
import os
import re
import sys
import zlib
from typing import Any

from . import SCHEMA_NAME, SCHEMA_VERSION
from .api.errors import NotFound
from .api.protocols import RecordingSource, ScenePoints
from .bundle import check_frame
from .store import SHARED_RUN_CACHES, CostLRU, Run

KIND = "original"                    # manifest.source.kind
ID_CHARS = 12                        # sequence id: rec_<first characters of the recording key>
_IMAGE_RE = re.compile(r"^images/([A-Za-z0-9_.\-]{1,128})/(\d{6,9})/([A-Za-z0-9_\-]{1,64})\.jpeg$")

# One entry = the point tensors of one frame (a lidar frame of 380k points + radar: about 13 MB)
POINTS = CostLRU(256, 256 * 2**20, lambda e: len(e[1]), min_entries=1, name="original.points")
POINTS.shared_by_run = True
SHARED_RUN_CACHES.append(POINTS)


def set_points_budget(nbytes: int) -> None:
    POINTS.max_bytes = int(nbytes)
    POINTS.max_cost = float(nbytes)


def _pack(points: ScenePoints, fields: list[str]) -> tuple[int, Any]:
    """(K, row-major little-endian float32 [K, F]) in the field order of the manifest; a field the sample lacks is NaN."""
    k = len(points.columns["x"])
    try:
        import numpy as np
    except ImportError:
        rows = array.array("f", bytes(4 * k * len(fields)))
        for j, name in enumerate(fields):
            col = points.columns.get(name)
            rows[j::len(fields)] = array.array("f", col if col is not None else [math.nan] * k)
        if sys.byteorder != "little":
            rows.byteswap()
        return k, rows.tobytes()
    block = np.empty((k, len(fields)), "<f4")
    for j, name in enumerate(fields):
        col = points.columns.get(name)
        block[:, j] = math.nan if col is None else np.asarray(col, np.float32)
    return k, block.tobytes()


class VirtualRun(Run):
    virtual = True

    def __init__(self, run_key: str, source: RecordingSource, label: str, runs_dir: str):
        """``label``: where the data comes from, for the user (no path). ``runs_dir``: only to give ``path`` a place that is inside the
        workspace and does not exist."""
        self.source = source
        self.identity = f"{KIND}:{source.version()}"
        self._label = label
        self._keys: dict[str, str] = {}                      # sequence id -> recording key
        self._times: dict[str, tuple[int, ...]] = {}
        super().__init__(os.path.join(runs_dir, ".original", run_key), run_key)
        self._fields = {s["id"]: [f["name"] if isinstance(f, dict) else f for f in s.get("fields") or []]
                        for s in self.model.get("sensors") or [] if s.get("kind") != "camera"}

    # ---------------------------------------------------------------- manifest, frames
    def _open_manifest(self) -> tuple[dict, float]:
        seqs = []
        for r in self.source.recordings():
            sid = next(s for s in (f"rec_{r.key[:n]}" for n in range(ID_CHARS, len(r.key) + ID_CHARS, 8)) if s not in self._keys)
            self._keys[sid], self._times[sid] = r.key, tuple(int(t) for t in r.frame_times_ns)
            seqs.append({"id": sid, "name": r.title or None, "split_sha": r.key,
                         "frames": [{"index": i, "timestamp_ns": t} for i, t in enumerate(self._times[sid])]})
        manifest = {
            "schema": SCHEMA_NAME, "schema_version": SCHEMA_VERSION, "run_id": self.key, "created": None,
            "source": {"kind": KIND, "config_name": None, "task_id": "sensor_view", "checkpoint": None, "capture_level": "sensors",
                       "label": self._label, "read_only": True,
                       "notes": "Read on demand from the original dataset; nothing is copied. No model output."},
            "model": {"num_learned_queries": 1, "num_memory_tokens": 0, "num_layers": 1, "embed_dim": 0, "feature_maps": [],
                      "task_id": "sensor_view", "head_type": "none", **self.source.model()},
            "sequences": seqs}
        return manifest, float(zlib.crc32(self.identity.encode()))

    def recording(self, seq: str) -> str:
        if seq not in self._keys:
            raise NotFound(f"run {self.key!r}: unknown sequence {seq!r}")
        return self._keys[seq]

    def _at(self, seq: str, index: int) -> tuple[str, int]:
        self.check_frame(seq, index)
        return self._keys[seq], self._times[seq][index]

    def refresh_frames(self) -> list[tuple[str, int]]:
        return []

    def _load_frame(self, seq: str, index: int) -> dict:
        key, t = self._at(seq, index)
        fr: dict[str, Any] = {"seq_id": seq, "index": index, "timestamp_ns": t, "detections": [], "memory_selected_slots": None,
              "tensors": f"tensors/{seq}/{index:06d}.bin", **self.source.frame(key, t)}
        fr["cameras"] = [{**c, "image": f"images/{seq}/{index:06d}/{c['id']}.jpeg"} for c in fr.get("cameras") or []]
        check_frame(fr, f"{self.key}/{seq}/{index}", self, seq, index)
        for b in self.namespaces:
            b.call("prepare_frame", fr)
        return fr

    # ---------------------------------------------------------------- point tensors
    def _points(self, seq: str, index: int) -> tuple[dict, bytes]:
        """(tensor index, blob) of a frame, decoded once and shared by everyone who asks (``LRU.get`` is single-flight)."""
        key, t = self._at(seq, index)

        def load() -> tuple[dict, bytes]:
            tensors: dict[str, dict] = {}
            parts: list[bytes] = []
            at = 0
            for sid, fields in self._fields.items():
                pts = self.source.points(key, t, sid)
                if pts is None:
                    continue                                 # this frame has no sample of the sensor: no tensor, as in a bundle
                k, raw = _pack(pts, fields)
                tensors[f"s0.{sid}.points"] = {"dtype": "f32", "shape": [k, len(fields)], "offset": at, "nbytes": len(raw)}
                pad = -len(raw) % 8
                parts += [raw, bytes(pad)]
                at += len(raw) + pad
            return {"byte_order": "little", "tensors": tensors}, b"".join(parts)
        return POINTS.get((*self.cache_key, seq, index), load)

    def has_tensors(self, seq: str, index: int) -> bool:
        return bool(self.idx(seq, index)["tensors"])

    def idx(self, seq: str, index: int) -> dict:
        self.check_frame(seq, index)
        return self._idx.get((seq, index), lambda: self._points(seq, index)[0])

    def blob(self, seq: str, index: int) -> bytes:
        return self._points(seq, index)[1]

    def _read_range(self, seq: str, index: int, name: str, t: dict) -> memoryview:
        return memoryview(self._points(seq, index)[1])[t["offset"]:t["offset"] + t["nbytes"]]

    def tensor_bytes(self, seq: str, index: int, name: str) -> tuple[dict, bytes | memoryview] | None:
        t = self.idx(seq, index)["tensors"].get(name)
        return None if t is None else (t, self._read_range(seq, index, name, t))

    # ---------------------------------------------------------------- images
    def artifact(self, rel: str) -> tuple[bytes, str]:
        """(bytes, content type) behind ``/artifacts/<run>/<rel>``: the stored camera images, not re-encoded."""
        m = _IMAGE_RE.match(rel) if isinstance(rel, str) else None
        if m is None:
            raise NotFound("not found")                      # only the image names of a frame exist here; nothing is looked up as a path
        key, t = self._at(m.group(1), int(m.group(2)))
        return self.source.image(key, t, m.group(3)), "image/jpeg"
