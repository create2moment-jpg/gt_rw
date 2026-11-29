"""Minimal independent schema-v1 reader used by the tests (stdlib only)."""
import json
import struct
from pathlib import Path

_FMT = {"u8": ("B", 1), "i32": ("i", 4), "f16": ("e", 2), "f32": ("f", 4)}


def read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def read_frame(run_dir, seq_id, index):
    run_dir = Path(run_dir)
    return read_json(run_dir / "frames" / seq_id / f"{index:06d}.json")


def _reshape(flat, shape):
    if not shape:
        return flat[0]
    if len(shape) == 1:
        return list(flat)
    step = len(flat) // shape[0] if shape[0] else 0
    return [_reshape(flat[i * step:(i + 1) * step], shape[1:]) for i in range(shape[0])]


def read_tensors(run_dir, bin_rel):
    run_dir = Path(run_dir)
    index = read_json(run_dir / bin_rel.replace(".bin", ".idx.json"))
    assert index["byte_order"] == "little"
    data = (run_dir / bin_rel).read_bytes()
    out = {}
    for name, meta in index["tensors"].items():
        code, size = _FMT[meta["dtype"]]
        n = 1
        for s in meta["shape"]:
            n *= s
        assert meta["nbytes"] == n * size, name
        raw = data[meta["offset"]: meta["offset"] + meta["nbytes"]]
        flat = list(struct.unpack(f"<{n}{code}", raw))
        out[name] = _reshape(flat, meta["shape"])
    return index, out
