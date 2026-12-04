"""Save the fusion-head inputs of a full run, for head-only re-runs (owner request 2026-12-04; W28).

A full capture (``--save-head-inputs``) runs the whole model; this module keeps, per frame, exactly what the fusion
head received: ``FusionHeadInput`` (encoder features of the strides the head uses, camera models, relative ego
motion, radar queries) and, on the first frame of every sequence, the memory state it started from. A head-only
re-run (``gtdebug_live.head_replay``) loads these files, runs only ``fusion_head(input, memory)`` + the box decoder
with changed settings, chains the memory frame to frame like the full run, and writes a new bundle.

Layout (inside the run's bundle, so it travels and is deleted with it)::

    <run>/head_inputs/head_inputs.json            manifest: config, checkpoint sha256, dtype, frames, bytes
    <run>/head_inputs/<seq_id>/<index:06d>.pt      torch.save({"inp", "mem" (first frame only), "gt", "ts",
                                                              "ego", "src_idx", "first", "seq_name"})

Boundary choice (review studies/head/head_only_recompute/review.md, sections 1 and 4): the cache is taken at the
input of ``_fusion_head`` (after ``MultiModalDataHook`` and the radar-query selection), the same boundary the What-if
model server replays. So settings decided *before* the fusion head (radar-query score threshold, encoder, data) are
fixed by the full run; everything inside the fusion head and after it can change (see head_replay.RUN_WIDE_OPS).
Inputs are stored in the dtype the head received (parity with the full run); ``fp16=True`` halves the size and
breaks bit-exact parity (recorded in the manifest).
"""
from __future__ import annotations

import datetime as _dt
import json
import os
from pathlib import Path
from typing import Any

SCHEMA = "gtdebug.head_inputs"
VERSION = "1.0"
DIRNAME = "head_inputs"
MANIFEST = "head_inputs.json"


def frame_path(run_dir: Path, seq_id: str, index: int) -> Path:
    return Path(run_dir) / DIRNAME / seq_id / f"{int(index):06d}.pt"


def tree_map(x: Any, fn: Any) -> Any:
    """Apply ``fn`` to every tensor of a pytree (NamedTuples / dataclasses / containers); other leaves kept."""
    import dataclasses

    import torch

    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return fn(x)
    if isinstance(x, tuple) and hasattr(x, "_fields"):
        return type(x)(*(tree_map(v, fn) for v in x))
    if isinstance(x, (list, tuple)):
        return type(x)(tree_map(v, fn) for v in x)
    if isinstance(x, dict):
        return {k: tree_map(v, fn) for k, v in x.items()}
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return dataclasses.replace(x, **{f.name: tree_map(getattr(x, f.name), fn)
                                         for f in dataclasses.fields(x) if f.init})
    return x


def to_storage(x: Any, fp16: bool = False) -> Any:
    """Detached CPU copy (float tensors optionally fp16)."""
    import torch

    def one(t: Any) -> Any:
        t = t.detach().to("cpu")
        if fp16 and t.is_floating_point() and t.dtype in (torch.float32, torch.float64, torch.bfloat16):
            t = t.half()
        return t.clone()

    return tree_map(x, one)


def dtypes_of(x: Any) -> list[str]:
    seen: set[str] = set()
    tree_map(x, lambda t: seen.add(str(t.dtype)) or t)
    return sorted(seen)


class HeadInputSaver:
    """Hooks ``fusion_head`` of one sparse-detection head and writes its input per frame (B = 1)."""

    def __init__(self, run_dir: Path, fusion_head: Any, *, meta: dict, fp16: bool = False) -> None:
        self.run_dir = Path(run_dir)
        self.fh = fusion_head
        self.fp16 = fp16
        self.meta = dict(meta)
        self.frames = 0
        self.bytes = 0
        self.dtypes: set[str] = set()
        self._buf: dict[str, Any] = {}
        self._handle: Any = None
        self._seq_started: set[str] = set()

    def register(self) -> HeadInputSaver:
        def pre(_module: Any, args: tuple) -> None:
            if "inp" in self._buf:   # explain replays call the head again within the frame: keep the real forward
                return
            self._buf["inp"] = args[0]
            self._buf["mem"] = args[1] if len(args) > 1 else None
        self._handle = self.fh.register_forward_pre_hook(pre)
        (self.run_dir / DIRNAME).mkdir(parents=True, exist_ok=True)
        return self

    def remove(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def write(self, seq_id: str, index: int, *, seq_name: str, src_idx: int, gt: list, ts: int,
              ego: dict | None) -> None:
        """After the forward of frame ``index`` of ``seq_id``: save what the fusion head received."""
        import torch

        if "inp" not in self._buf:
            raise RuntimeError("fusion head was not called for this frame (no head input to save)")
        first = seq_id not in self._seq_started
        self._seq_started.add(seq_id)
        inp = to_storage(self._buf["inp"], self.fp16)
        rec = {"inp": inp, "mem": to_storage(self._buf["mem"], self.fp16) if first else None, "gt": gt,
               "ts": int(ts or 0), "ego": ego, "src_idx": int(src_idx), "first": first, "seq_name": seq_name}
        if self.frames == 0:
            self.dtypes.update(dtypes_of(inp))
        path = frame_path(self.run_dir, seq_id, index)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".part")
        torch.save(rec, tmp)
        os.replace(tmp, path)
        self.frames += 1
        self.bytes += path.stat().st_size
        self._buf.clear()
        if self.frames % 20 == 1:
            self.flush()

    def manifest(self) -> dict:
        return {"schema": SCHEMA, "version": VERSION, "boundary": "fusion_head input (FusionHeadInput, MemoryState)",
                "frames": self.frames, "bytes": self.bytes, "fp16": self.fp16, "dtypes": sorted(self.dtypes),
                "updated": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"), **self.meta}

    def flush(self) -> None:
        p = self.run_dir / DIRNAME / MANIFEST
        tmp = p.with_name(p.name + ".part")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.manifest(), fh, indent=1)
        os.replace(tmp, p)


def read_manifest(run_dir: Path) -> dict | None:
    p = Path(run_dir) / DIRNAME / MANIFEST
    if not p.is_file():
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def saved_frames(run_dir: Path) -> dict[str, list[int]]:
    """{seq_id: sorted frame indices} of the saved head inputs (stdlib)."""
    root = Path(run_dir) / DIRNAME
    out: dict[str, list[int]] = {}
    if not root.is_dir():
        return out
    for d in sorted(root.iterdir()):
        if d.is_dir():
            idx = sorted(int(f.stem) for f in d.glob("*.pt") if f.stem.isdigit())
            if idx:
                out[d.name] = idx
    return out
