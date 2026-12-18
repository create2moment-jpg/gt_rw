"""DatasetAdapter for workbench bundles (schema 1.0/1.1/1.2, schemas/README.md).

Data enters only via bundles (design §0). A bundle is read through the core `store.Run` (validation,
LRU caches, tensor decoding), so the evidence platform reuses the backend's reader instead of parsing
bundles itself. Run references are run ids under a runs directory, or bundle directories.
"""
from __future__ import annotations

import hashlib
import os
from typing import Sequence

from ..analysis import cam_valid_last_fn, layer_scores_fn
from ..fov import camera_edges
from ..store import Run, SchemaError, Store
from .domain import EvidenceError, NotFoundError, SensorPoints, canonical_json

HASH_MODES = ("full", "stat")


class RunBundle:
    """SourceBundle over one store.Run."""

    def __init__(self, run: Run, model_id: str, hash_mode: str = "full"):
        if hash_mode not in HASH_MODES:
            raise EvidenceError(f"hash mode {hash_mode!r} not in {HASH_MODES}")
        self.run = run
        self.model_id = model_id
        self.path = run.path
        self.hash_mode = hash_mode
        self._content: dict | None = None
        self._sensors = _sensor_specs(run.manifest)

    # ---- metadata
    def manifest(self) -> dict:
        return self.run.manifest

    def classes(self) -> list[str]:
        return list(self.run.classes)

    def camera_ids(self) -> list[str]:
        return list(self.run.camera_ids)

    def sequences(self) -> list[str]:
        return sorted(self.run.seq_frames)

    def frame_indices(self, seq: str) -> list[int]:
        return list(self.run.seq_frames[seq])

    def frame(self, seq: str, index: int) -> dict:
        return self.run.frame(seq, index)

    def slot_kind(self, slot: int) -> str:
        try:
            return self.run.slot_kind(int(slot))
        except Exception:
            return "other"

    def sensor_specs(self) -> list[dict]:
        return list(self._sensors)

    # ---- sensors (schema 1.2: s0.<sensor>.points [K, F])
    def sensor_points(self, seq: str, index: int) -> list[SensorPoints]:
        out = []
        if not self._sensors:
            return out
        for spec in self._sensors:
            t = self.run.tensor(seq, index, f"s0.{spec['id']}.points")
            if t is None or len(t.shape) != 2:
                continue
            K, F = t.shape
            fields = spec["fields"] if len(spec["fields"]) == F else (
                ["x", "y", "z"] + [f"f{i}" for i in range(3, F)])[:F]
            out.append(SensorPoints(spec["id"], spec["kind"], fields, t.data, K, spec.get("mounts") or {}))
        return out

    def _sensor_tensor_digest(self, seq: str, index: int) -> dict:
        if not self._sensors:
            return {}
        out = {}
        try:
            ix = self.run.idx(seq, index)
        except Exception:
            return {}
        b, _ = self.run.tensor_paths(seq, index)
        for spec in self._sensors:
            t = ix["tensors"].get(f"s0.{spec['id']}.points")
            if t is None:
                continue
            with open(b, "rb") as f:
                f.seek(t["offset"])
                out[spec["id"]] = hashlib.sha256(f.read(t["nbytes"])).hexdigest()
        return out

    # ---- identity / caching
    def scene_hash(self, seq: str, index: int) -> str:
        """sha256 of everything dataset-derived state depends on in this frame (not the predictions)."""
        fr = self.frame(seq, index)
        cams = [{k: c.get(k) for k in ("id", "image_size", "intrinsics", "R", "t")} for c in fr.get("cameras") or []]
        gts = sorted(fr["gt"], key=lambda g: g["id"])
        payload = {"timestamp_ns": fr.get("timestamp_ns"), "ego_pose": fr.get("ego_pose"), "cameras": cams,
                   "gt": gts, "classes": self.classes(), "sensors": self._sensor_tensor_digest(seq, index)}
        return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()

    def content_hash(self) -> dict:
        """Hash of the bundle files the evidence platform reads (manifest, frames/, tensors/; not images).

        mode 'full' hashes file contents; 'stat' hashes (relative path, size, mtime) for very large datasets.
        """
        if self._content is not None:
            return self._content
        h = hashlib.sha256()
        files = 0
        total = 0
        paths = [os.path.join(self.path, "manifest.json")]
        for sub in ("frames", "tensors"):
            root = os.path.join(self.path, sub)
            for dp, dn, fn in os.walk(root):
                dn.sort()
                for f in sorted(fn):
                    paths.append(os.path.join(dp, f))
        for p in sorted(paths, key=lambda x: os.path.relpath(x, self.path).replace(os.sep, "/")):
            rel = os.path.relpath(p, self.path).replace(os.sep, "/")
            st = os.stat(p)
            h.update(rel.encode("utf-8") + b"\0")
            if self.hash_mode == "stat":
                h.update(f"{st.st_size}:{int(st.st_mtime_ns)}".encode())
            else:
                fh = hashlib.sha256()
                with open(p, "rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        fh.update(chunk)
                h.update(fh.digest())
            files += 1
            total += st.st_size
        self._content = {"sha256": h.hexdigest(), "files": files, "bytes": total, "mode": self.hash_mode}
        return self._content

    # ---- FP hypothesis inputs (hypotheses.py)
    def hypothesis_inputs(self, seq: str, index: int) -> dict:
        r = self.run
        return {"layer_scores": layer_scores_fn(r, seq, index), "cam_valid_last": cam_valid_last_fn(r, seq, index),
                "num_learned": r.num_learned, "memory_start": r.memory_start, "memory_size": r.num_memory,
                "temporal": r.temporal, "camera_ids": r.camera_ids,
                "fov_edges_deg": camera_edges(r.fov_sectors, r.camera_ids, r.fov_sector_cameras)}

    def describe(self) -> dict:
        m = self.run.manifest
        src = m.get("source") or {}
        pr = self.run.profile
        return {"model_id": self.model_id, "manifest_run_id": m.get("run_id"), "source_path": self.path,
                "created": m.get("created"), "source_kind": src.get("kind"), "capture_level": src.get("capture_level"),
                "bundle_schema_version": m.get("schema_version"), "config_name": pr.get("config_name"),
                "task_id": pr.get("task_id"), "head_type": pr.get("head_type"), "checkpoint": src.get("checkpoint"),
                "checkpoint_sha256": src.get("checkpoint_sha256"), "classes_json": self.classes()}


def _sensor_specs(manifest: dict) -> list[dict]:
    """Sensors with point tensors: manifest.model.sensors[] (design §1) or manifest.sensors[] (sensor explorer)."""
    raw = (manifest.get("model") or {}).get("sensors")
    if raw is None:
        raw = manifest.get("sensors")
    out = []
    for s in raw or []:
        if not isinstance(s, dict) or not isinstance(s.get("id"), str):
            continue
        fields = []
        for f in s.get("fields") or []:
            if isinstance(f, str):
                fields.append(f)
            elif isinstance(f, dict) and isinstance(f.get("name"), str):
                fields.append(f["name"])
        kind = str(s.get("kind") or "").lower()
        if kind not in ("lidar", "radar", "camera"):
            low = s["id"].lower()
            kind = "lidar" if "lidar" in low else "radar" if "radar" in low else "other"
        if kind == "camera":
            continue
        mounts = {}
        for d in s.get("devices") or []:
            if isinstance(d, dict) and isinstance(d.get("role"), int) and isinstance(d.get("mount"), list) and len(d["mount"]) >= 2:
                mounts[d["role"]] = (float(d["mount"][0]), float(d["mount"][1]))
        out.append({"id": s["id"], "kind": kind, "fields": fields, "mounts": mounts})
    return out


class BundleDatasetAdapter:
    """Resolves run references: a directory containing manifest.json, or a run id under `runs_dir`."""
    name = "gtdebug-bundles"

    def __init__(self, runs_dir: str | None, hash_mode: str = "full"):
        self.runs_dir = runs_dir
        self.hash_mode = hash_mode
        self._store = Store(runs_dir) if runs_dir else None

    def resolve(self, refs: Sequence[str]) -> list[RunBundle]:
        if not refs:
            raise EvidenceError("no runs given")
        out: list[RunBundle] = []
        seen = set()
        for ref in refs:
            b = self._resolve_one(ref)
            if b.model_id in seen:
                raise EvidenceError(f"run {b.model_id!r} given twice")
            seen.add(b.model_id)
            out.append(b)
        return out

    def _resolve_one(self, ref: str) -> RunBundle:
        try:
            if os.path.isfile(os.path.join(ref, "manifest.json")):
                path = os.path.realpath(ref)
                key = os.path.basename(path.rstrip("\\/"))
                return RunBundle(Run(path, key), key, self.hash_mode)
            if self._store is None:
                raise NotFoundError(f"run {ref!r}: not a bundle directory and no runs directory configured")
            run = self._store.get(ref)
        except SchemaError as e:
            raise EvidenceError(f"run {ref!r}: invalid bundle: {e.message}", e.problems)
        except EvidenceError:
            raise
        except Exception as e:
            raise NotFoundError(f"run {ref!r}: {getattr(e, 'message', e)}")
        return RunBundle(run, run.key, self.hash_mode)
