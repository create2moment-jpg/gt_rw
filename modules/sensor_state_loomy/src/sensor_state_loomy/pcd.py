"""PCD point clouds (PCL format) with ``DATA binary`` or ``DATA binary_compressed`` (LZF).

Adapted from the workspace's ``gtdebug_loomy_direct.pcd`` (same header rules), returning numpy arrays.
"""

from __future__ import annotations

import struct
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from sensor_state_loomy import lzf
from sensor_state_loomy.paths import read_bytes, read_head

_DTYPES = {("F", 4): "<f4", ("F", 8): "<f8", ("I", 1): "i1", ("I", 2): "<i2", ("I", 4): "<i4", ("I", 8): "<i8",
           ("U", 1): "u1", ("U", 2): "<u2", ("U", 4): "<u4", ("U", 8): "<u8"}


class PcdError(ValueError):
    pass


@dataclass(frozen=True)
class Cloud:
    columns: dict[str, np.ndarray]
    n: int


def _header(buf: bytes) -> tuple[dict[str, list[str]], int]:
    hdr: dict[str, list[str]] = {}
    pos = 0
    while True:
        nl = buf.find(b"\n", pos)
        if nl < 0:
            raise PcdError("PCD header without a DATA line")
        line = buf[pos:nl].decode("ascii", errors="replace").strip()
        pos = nl + 1
        if not line or line.startswith("#"):
            continue
        key, *rest = line.split()
        hdr[key.upper()] = rest
        if key.upper() == "DATA":
            return hdr, pos


def parse(buf: bytes, fields: Sequence[str] | None = None) -> Cloud:
    """The columns of a PCD file; with ``fields`` only those (a compressed file is then decompressed only up to the
    end of the last of them, and still checked to its end)."""
    hdr, pos = _header(buf)
    names = hdr.get("FIELDS")
    if not names:
        raise PcdError("PCD header has no FIELDS")
    sizes = [int(s) for s in hdr.get("SIZE", [])]
    types = hdr.get("TYPE", [])
    counts = [int(c) for c in hdr.get("COUNT", ["1"] * len(names))]
    if not len(sizes) == len(types) == len(counts) == len(names):
        raise PcdError("FIELDS, SIZE, TYPE and COUNT differ in length")
    if any(c != 1 for c in counts):
        raise PcdError("fields with COUNT > 1 are not supported")
    n = int(hdr["POINTS"][0]) if "POINTS" in hdr else int(hdr["WIDTH"][0]) * int(hdr.get("HEIGHT", ["1"])[0])
    try:
        dtypes = [np.dtype(_DTYPES[(t.upper(), s)]) for t, s in zip(types, sizes, strict=True)]
    except KeyError as exc:
        raise PcdError(f"unsupported PCD field type {exc}") from exc
    kind = hdr["DATA"][0].lower()
    cols: dict[str, np.ndarray] = {}
    wanted = set(names) if fields is None else set(fields)
    if kind == "binary_compressed":
        csize, usize = struct.unpack_from("<II", buf, pos)
        ends = np.cumsum([d.itemsize * n for d in dtypes]).tolist()  # end of every column
        keep = max((e for name, e in zip(names, ends, strict=True) if name in wanted), default=0)
        raw = lzf.decompress(buf[pos + 8 : pos + 8 + csize], usize, keep) if csize else b""
        if (usize if csize else 0) < sum(d.itemsize for d in dtypes) * n:
            raise PcdError("binary_compressed data is shorter than the header says")
        off = 0
        for name, dt in zip(names, dtypes, strict=True):  # column after column
            if name in wanted:
                cols[name] = np.frombuffer(raw, dtype=dt, count=n, offset=off)
            off += dt.itemsize * n
    elif kind == "binary":
        rec = np.dtype([(nm, dt) for nm, dt in zip(names, dtypes, strict=True)])
        if len(buf) - pos < rec.itemsize * n:
            raise PcdError("binary PCD data is truncated")
        arr = np.frombuffer(buf, dtype=rec, count=n, offset=pos)
        cols = {nm: arr[nm] for nm in names if nm in wanted}
    else:
        raise PcdError(f"unsupported PCD DATA kind '{kind}'")
    return Cloud(cols, n)


def read_pcd(path: str, fields: Sequence[str] | None = None) -> Cloud:
    return parse(read_bytes(path), fields)


def count_points(path: str) -> int:
    """Number of points from the header only (the file is not decompressed)."""
    hdr, _ = _header(read_head(path, 4096))
    return int(hdr["POINTS"][0]) if "POINTS" in hdr else int(hdr["WIDTH"][0]) * int(hdr.get("HEIGHT", ["1"])[0])
