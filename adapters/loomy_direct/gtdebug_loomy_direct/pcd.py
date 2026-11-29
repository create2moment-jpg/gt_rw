"""PCD (Point Cloud Library format, v0.7 and older) reader: DATA ascii / binary / binary_compressed (LZF).

Returns columns (one ``array.array('d')``-like list of floats per field; COUNT > 1 fields are split into
``name_0..name_{n-1}``). Integer fields are converted to float (uint64 per-point timestamps lose precision below
~256 ns at epoch scale; :func:`read_pcd` keeps them exact as Python ints when ``exact_ints`` is set).
"""
from __future__ import annotations

import array
import struct
import sys
from dataclasses import dataclass, field

from . import lzf
from .paths import read_bytes

_TYPECODES = {("F", 4): "f", ("F", 8): "d", ("I", 1): "b", ("I", 2): "h", ("I", 4): "i", ("I", 8): "q",
              ("U", 1): "B", ("U", 2): "H", ("U", 4): "I", ("U", 8): "Q"}


class PcdError(ValueError):
    pass


@dataclass
class PointCloud:
    fields: list[str]
    columns: dict[str, list]  # field -> values (float or int)
    width: int
    height: int
    viewpoint: list[float] = field(default_factory=list)
    data_kind: str = ""
    types: dict[str, str] = field(default_factory=dict)  # field -> "F4" / "U4" / ...

    @property
    def num_points(self) -> int:
        return self.width * self.height


def _array(tc: str, raw: bytes) -> array.array:
    if tc in ("q", "Q") and array.array(tc).itemsize != 8:  # pragma: no cover - exotic platforms
        raise PcdError("8-byte integer arrays not available on this platform")
    a = array.array(tc)
    a.frombytes(raw)
    if sys.byteorder == "big":  # pragma: no cover
        a.byteswap()
    return a


def parse(buf: bytes) -> PointCloud:
    hdr: dict[str, list[str]] = {}
    pos = 0
    while True:
        nl = buf.find(b"\n", pos)
        if nl < 0:
            raise PcdError("PCD header without DATA line")
        line = buf[pos:nl].decode("ascii", errors="replace").strip()
        pos = nl + 1
        if not line or line.startswith("#"):
            continue
        key, *fields = line.split()
        hdr[key.upper()] = fields
        if key.upper() == "DATA":
            break
    names = hdr.get("FIELDS") or hdr.get("COLUMNS")
    if not names:
        raise PcdError("PCD header has no FIELDS")
    n = len(names)
    sizes = [int(s) for s in hdr.get("SIZE", ["4"] * n)]
    types = hdr.get("TYPE", ["F"] * n)
    counts = [int(c) for c in hdr.get("COUNT", ["1"] * n)]
    if not len(sizes) == len(types) == len(counts) == n:
        raise PcdError("FIELDS / SIZE / TYPE / COUNT lengths differ")
    width = int(hdr.get("WIDTH", ["0"])[0])
    height = int(hdr.get("HEIGHT", ["1"])[0])
    npts = int(hdr.get("POINTS", [str(width * height)])[0])
    if npts != width * height:
        raise PcdError(f"POINTS {npts} != WIDTH*HEIGHT {width * height}")
    kind = hdr["DATA"][0].lower()
    flat: list[tuple[str, str, int]] = []  # (name, typecode, size)
    for name, sz, tp, cnt in zip(names, sizes, types, counts, strict=True):
        tc = _TYPECODES.get((tp.upper(), sz))
        if tc is None:
            raise PcdError(f"unsupported PCD field type {tp}{sz} ({name})")
        for k in range(cnt):
            flat.append((name if cnt == 1 else f"{name}_{k}", tc, sz))
    cols: dict[str, list] = {}
    tinfo = {nm: f"{tp.upper()}{sz}" for nm, sz, tp in zip(names, sizes, types, strict=True)}
    if kind == "ascii":
        rows = buf[pos:].decode("ascii", errors="replace").split("\n")
        vals: list[list] = [[] for _ in flat]
        got = 0
        for row in rows:
            parts = row.split()
            if not parts:
                continue
            if len(parts) != len(flat):
                raise PcdError(f"ascii row has {len(parts)} values, expected {len(flat)}")
            for i, (p, (_, tc, _)) in enumerate(zip(parts, flat, strict=True)):
                vals[i].append(float(p) if tc in "fd" or p.lower() == "nan" else int(p))
            got += 1
        if got != npts:
            raise PcdError(f"ascii data has {got} rows, expected {npts}")
        cols = {nm: v for (nm, _, _), v in zip(flat, vals, strict=True)}
    elif kind == "binary":
        stride = sum(sz for _, _, sz in flat)
        body = buf[pos:pos + stride * npts]
        if len(body) != stride * npts:
            raise PcdError("binary PCD data truncated")
        fmt = "<" + "".join(tc for _, tc, _ in flat)
        if struct.calcsize(fmt) != stride:
            raise PcdError("unexpected struct padding")
        per = list(zip(*struct.iter_unpack(fmt, body), strict=True)) if npts else [() for _ in flat]
        cols = {nm: list(v) for (nm, _, _), v in zip(flat, per, strict=True)}
    elif kind == "binary_compressed":
        csize, usize = struct.unpack_from("<II", buf, pos)
        raw = lzf.decompress(buf[pos + 8:pos + 8 + csize], usize) if csize else b""
        off = 0
        for nm, tc, sz in flat:  # column-major after decompression
            nb = sz * npts
            if off + nb > len(raw):
                raise PcdError("binary_compressed data shorter than header implies")
            cols[nm] = _array(tc, raw[off:off + nb]).tolist()
            off += nb
    else:
        raise PcdError(f"unsupported PCD DATA kind {kind!r}")
    return PointCloud(fields=[f[0] for f in flat], columns=cols, width=width, height=height,
                      viewpoint=[float(v) for v in hdr.get("VIEWPOINT", [])], data_kind=kind, types=tinfo)


def read_pcd(path: str) -> PointCloud:
    return parse(read_bytes(path))


def write_pcd(fields: list[tuple[str, str, int]], rows: list[list], kind: str = "binary_compressed") -> bytes:
    """Build a PCD file (test fixtures). ``fields`` = [(name, 'F'|'U'|'I', size)]."""
    n = len(rows)
    head = ("# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n"
            f"FIELDS {' '.join(f[0] for f in fields)}\nSIZE {' '.join(str(f[2]) for f in fields)}\n"
            f"TYPE {' '.join(f[1] for f in fields)}\nCOUNT {' '.join('1' for _ in fields)}\n"
            f"WIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA {kind}\n").encode("ascii")
    tcs = [_TYPECODES[(t, s)] for _, t, s in fields]
    if kind == "ascii":
        return head + "".join(" ".join(repr(v) if isinstance(v, float) else str(v) for v in r) + "\n"
                              for r in rows).encode("ascii")
    if kind == "binary":
        return head + b"".join(struct.pack("<" + "".join(tcs), *r) for r in rows)
    raw = b"".join(array.array(tc, [r[i] for r in rows]).tobytes() for i, tc in enumerate(tcs))
    comp = lzf.compress_literal(raw)
    return head + struct.pack("<II", len(comp), len(raw)) + comp
