"""Shared helpers of the synth tests: temporary run directories, the generator CLI, bundle readers."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]

np: Any = None
try:
    import numpy

    np = numpy
except ImportError:  # pragma: no cover
    pass

HAVE_NUMPY = np is not None
DT = {"f32": "<f4", "f16": "<f2", "u8": "u1", "i32": "<i4"}


def tmpdir(prefix: str) -> str:
    return tempfile.mkdtemp(prefix=f"gtsynth_{prefix}_")


def rmtree(path: str) -> None:
    shutil.rmtree(path, ignore_errors=True)


def run_cli(args: list[str]) -> int:
    import make_synthetic_run

    return make_synthetic_run.main(args)


def tree_hashes(root: str) -> dict[str, str]:
    out = {}
    for dp, _dn, fn in os.walk(root):
        for f in fn:
            p = os.path.join(dp, f)
            with open(p, "rb") as fh:
                out[os.path.relpath(p, root).replace(os.sep, "/")] = hashlib.sha256(fh.read()).hexdigest()
    return out


def manifest(run: str) -> dict:
    with open(os.path.join(run, "manifest.json"), encoding="utf-8") as f:
        return json.load(f)


def frame(run: str, seq: str, i: int) -> tuple[dict, dict]:
    """(frame JSON, {tensor name: numpy array})."""
    with open(os.path.join(run, "frames", seq, f"{i:06d}.json"), encoding="utf-8") as f:
        fr = json.load(f)
    with open(os.path.join(run, "tensors", seq, f"{i:06d}.idx.json"), encoding="utf-8") as f:
        idx = json.load(f)
    raw = Path(run, "tensors", seq, f"{i:06d}.bin").read_bytes()
    out = {}
    for k, v in idx["tensors"].items():
        n = 1
        for s in v["shape"]:
            n *= s
        out[k] = np.frombuffer(raw, DT[v["dtype"]], count=n, offset=v["offset"]).reshape(v["shape"])
    return fr, out
