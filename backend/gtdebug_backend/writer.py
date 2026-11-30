"""Bundle writing helpers (used by tools/synth and by tests). Stdlib only."""
from __future__ import annotations

import json
import os
import struct
import sys
import zlib
from array import array
from typing import Iterable, Sequence

DTYPE_CODES = {"u8": "B", "i32": "i", "f32": "f"}
DTYPE_SIZES = {"u8": 1, "i32": 4, "f16": 2, "f32": 4}


def _prod(shape: Sequence[int]) -> int:
    n = 1
    for s in shape:
        n *= int(s)
    return n


def encode_tensor(dtype: str, values) -> bytes:
    """Little-endian bytes for a flat sequence of values (or pass-through bytes)."""
    if isinstance(values, (bytes, bytearray, memoryview)):
        return bytes(values)
    if dtype == "f16":
        vals = list(values)
        return struct.pack("<%de" % len(vals), *vals)
    arr = array(DTYPE_CODES[dtype], values)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr.tobytes()


def write_tensor_bundle(bin_path: str, idx_path: str, tensors: Iterable[tuple[str, str, Sequence[int], object]]) -> dict:
    """Write `tensors` = [(name, dtype, shape, flat_values_or_bytes)] as .bin + .idx.json.

    Offsets are 8-byte aligned. Returns the index dict.
    """
    os.makedirs(os.path.dirname(bin_path), exist_ok=True)
    index = {"byte_order": "little", "tensors": {}}
    chunks = []
    offset = 0
    for name, dtype, shape, values in tensors:
        data = encode_tensor(dtype, values)
        expected = _prod(shape) * DTYPE_SIZES[dtype]
        if len(data) != expected:
            raise ValueError(f"tensor {name}: {len(data)} bytes, expected {expected} for shape {list(shape)} {dtype}")
        pad = (-offset) % 8
        if pad:
            chunks.append(b"\x00" * pad)
            offset += pad
        index["tensors"][name] = {"dtype": dtype, "shape": [int(s) for s in shape], "offset": offset, "nbytes": len(data)}
        chunks.append(data)
        offset += len(data)
    with open(bin_path, "wb") as f:
        f.write(b"".join(chunks))
    write_json(idx_path, index)
    return index


def write_json(path: str, obj, indent=None) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=indent, separators=(",", ":") if indent is None else None, allow_nan=False)
    os.replace(tmp, path)


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def encode_png_rgb(width: int, height: int, rows: Sequence[bytes | bytearray], level: int = 6) -> bytes:
    """Encode 8-bit RGB rows (each width*3 bytes) as PNG (filter type 0). Timed as stage ``encode`` (W31)."""
    from .stages import stage
    with stage("encode", f"png {width}x{height}"):
        raw = b"".join(b"\x00" + bytes(r) for r in rows)
        ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
        return (b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr)
                + _png_chunk(b"IDAT", zlib.compress(raw, level)) + _png_chunk(b"IEND", b""))
