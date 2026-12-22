"""Fast PCD columns (numpy + pyarrow): the fields asked for, as float32. Used by the on-demand view, which plays recordings; the bundle
export keeps the exact, dependency-free reader in ``pcd.py``.

Nearly all of the time of ``pcd.parse`` is the LZF loop in Python: about a million tokens per lidar cloud, each copied as a slice. LZF
and Snappy describe the same thing with different token bytes (literal runs, and copies "length, distance" from earlier output), so
the stream is re-encoded with array operations, a block at a time, and unpacked by pyarrow's native Snappy decoder. The result is
byte for byte the one of ``lzf.decompress``; every length and distance is checked before the native decoder sees it.

numpy and pyarrow are imported here only: without them the caller falls back to ``pcd.py`` (``available()``).
"""
from __future__ import annotations

import contextlib
import struct
from collections.abc import Sequence
from typing import Any

from .lzf import LzfError
from .paths import read_bytes
from .pcd import PcdError

np: Any = None
pa: Any = None
with contextlib.suppress(ImportError):       # the adapter also runs without them (pcd.py)
    import numpy
    import pyarrow
    np, pa = numpy, pyarrow

_DTYPES = {("F", 4): "<f4", ("F", 8): "<f8", ("I", 1): "i1", ("I", 2): "<i2", ("I", 4): "<i4", ("I", 8): "<i8",
           ("U", 1): "u1", ("U", 2): "<u2", ("U", 4): "<u4", ("U", 8): "<u8"}
# input bytes of a token by its first byte: literal run (n + 1 bytes follow), short and long back reference
_STEP = [c + 2 if c < 32 else 3 if c >= 224 else 2 for c in range(256)]
_COPY_MAX = 64                      # longest copy of one Snappy token
_BLOCK = 1 << 16                    # input bytes re-encoded at a time (the arrays stay in the processor cache)
_OVER = 40                          # room behind a block for the start of the next token (a token has at most 33 bytes)


def available() -> bool:
    return np is not None and bool(pa.Codec.is_available("snappy"))


def _varint(n: int) -> bytes:
    out = bytearray()
    while n > 127:
        out.append(n & 127 | 128)
        n >>= 7
    return bytes([*out, n])


def _tokens(step: Any, size: int) -> tuple[Any, int]:
    """Positions of the tokens that start in ``step[:size]`` (one starts at 0) and the start of the token after them.
    ``step``: bytes to the next token, for every byte as if a token started there. The jump table is squared three times (a jump over
    8 tokens), only those jumps are walked one by one, and the tokens between are filled in from the smaller jumps."""
    one = np.arange(size + _OVER, dtype=np.intp)                 # behind the block: stay
    one[:size] += step
    two = one[one]
    four = two[two]
    eight = memoryview(four[four])
    heads, p = [], 0
    while p < size:
        heads.append(p)
        p = eight[p]
    h = np.array(heads, np.intp)
    at = np.empty((len(h), 8), np.intp)
    at[:, 0], at[:, 4] = h, four[h]
    at[:, 2::4] = two[at[:, 0::4]]
    at[:, 1::2] = one[at[:, 0::2]]
    flat = at.ravel()
    n = int(np.searchsorted(flat, size))
    return flat[:n], int(flat[n]) if n < len(flat) else p


def _block(src: Any, t: Any, done: int) -> tuple[Any, int]:
    """The Snappy bytes of the tokens at ``t`` (input ``src``, which ends with the last of them) and the output length after them;
    ``done`` = the length before."""
    c = src[t].astype(np.int32)
    lit = c < 32
    il, ir = np.flatnonzero(lit), np.flatnonzero(~lit)
    cl, cr, tr = c[il], c[ir], t[ir]
    far = cr >= 224
    size_r = (cr >> 5) + 2                                       # output bytes of a back reference
    size_r[far] += src[tr[far] + 1]
    dist = ((cr & 31) << 8) + src[tr + 1 + far] + 1
    size = np.empty(len(t), np.int64)
    size[il], size[ir] = cl + 1, size_r
    end = np.cumsum(size)
    if bool((end[ir] - size_r + done < dist).any()):
        raise LzfError("back reference before start of output")
    parts = (size_r + _COPY_MAX - 1) // _COPY_MAX                # a long copy becomes several
    wide = np.empty(len(t), np.intp)
    wide[il], wide[ir] = cl + 2, 3 * parts                       # a literal token has the same size in both formats
    at = np.cumsum(wide)
    out = np.empty(int(at[-1]), np.uint8)
    at -= wide
    used = np.diff(t, append=len(src))
    out[np.repeat(lit, wide)] = src[np.repeat(lit, used)]
    out[at[il]] = cl << 2
    if len(ir):
        o = at[ir]
        if int(parts.max()) > 1:
            first = np.cumsum(parts) - parts
            k = np.arange(int(parts.sum())) - np.repeat(first, parts)      # number of the part within its copy
            o = np.repeat(o, parts) + 3 * k
            size_r = np.minimum(np.repeat(size_r, parts) - _COPY_MAX * k, _COPY_MAX)
            dist = np.repeat(dist, parts)
        out[o] = (size_r - 1) << 2 | 2
        out[o + 1] = dist & 255
        out[o + 2] = dist >> 8
    return out, done + int(end[-1])


def to_snappy(data: bytes, total: int) -> bytes:
    """The LZF stream ``data`` (unpacks to ``total`` bytes) as a Snappy block. ``LzfError`` on a damaged stream."""
    buf = np.frombuffer(data, np.uint8)
    table = np.array(_STEP, np.uint8)
    stop, p, done = len(data), 0, 0
    out: list[Any] = [_varint(total)]
    while p < stop:
        size = min(_BLOCK, stop - p)
        t, after = _tokens(table[buf[p:p + size]], size)
        if p + after > stop:
            raise LzfError("the stream ends inside a token")
        part, done = _block(buf[p:p + after], t, done)
        out.append(part)
        p += after
    if done != total:
        raise LzfError(f"decompressed {done} bytes, header says {total}")
    return b"".join(out)


def lzf_decompress(data: bytes, total: int) -> Any:
    """``lzf.decompress`` as a uint8 array."""
    if not total:
        if data:
            raise LzfError("data where the header says none")
        return np.zeros(0, np.uint8)
    if len(data) == 0:
        raise LzfError(f"decompressed 0 bytes, header says {total}")
    raw = pa.decompress(pa.py_buffer(to_snappy(data, total)), decompressed_size=total, codec="snappy")
    return np.frombuffer(raw, np.uint8)


def _header(buf: bytes) -> tuple[dict[str, list[str]], int]:
    hdr: dict[str, list[str]] = {}
    pos = 0
    while True:
        nl = buf.find(b"\n", pos, pos + 4096)
        if nl < 0:
            raise PcdError("PCD header without DATA line")
        line = buf[pos:nl].decode("ascii", errors="replace").strip()
        pos = nl + 1
        if not line or line.startswith("#"):
            continue
        key, *fields = line.split()
        hdr[key.upper()] = fields
        if key.upper() == "DATA":
            return hdr, pos


def parse(buf: bytes, wanted: Sequence[str] | None = None) -> tuple[dict[str, Any], int]:
    """``({field: float32 column}, number of points)``; ``wanted`` None = every field. Fields the cloud lacks are left out.
    Clouds this reader does not cover (ascii, fields with COUNT > 1) raise ``NotImplementedError``: use ``pcd.parse``."""
    hdr, pos = _header(buf)
    names = hdr.get("FIELDS") or hdr.get("COLUMNS")
    if not names:
        raise PcdError("PCD header has no FIELDS")
    kind = (hdr["DATA"] or [""])[0].lower()
    if kind not in ("binary", "binary_compressed") or any(c != "1" for c in hdr.get("COUNT", [])):
        raise NotImplementedError(kind)
    sizes, types = [int(s) for s in hdr.get("SIZE", [])], hdr.get("TYPE", [])
    if not len(sizes) == len(types) == len(names):
        raise PcdError("FIELDS / SIZE / TYPE lengths differ")
    try:
        dts = [np.dtype(_DTYPES[(t.upper(), s)]) for t, s in zip(types, sizes, strict=True)]
    except KeyError as e:
        raise PcdError(f"unsupported PCD field type {e}") from e
    n = int(hdr.get("WIDTH", ["0"])[0]) * int(hdr.get("HEIGHT", ["1"])[0])
    if int(hdr.get("POINTS", [str(n)])[0]) != n:
        raise PcdError("POINTS differs from WIDTH * HEIGHT")
    want = [x for x in names if wanted is None or x in wanted]
    cols: dict[str, Any] = {}
    if kind == "binary":
        rec = np.dtype([(nm, dt) for nm, dt in zip(names, dts, strict=True)])
        if len(buf) - pos < rec.itemsize * n:
            raise PcdError("binary PCD data truncated")
        arr = np.frombuffer(buf, dtype=rec, count=n, offset=pos)
        cols = {nm: arr[nm].astype(np.float32) for nm in want}
        return cols, n
    offs, off = {}, 0
    for nm, dt in zip(names, dts, strict=True):                  # column after column
        offs[nm] = (off, dt)
        off += dt.itemsize * n
    csize, usize = struct.unpack_from("<II", buf, pos)
    if usize < off:
        raise PcdError("binary_compressed data shorter than header implies")
    raw = lzf_decompress(buf[pos + 8:pos + 8 + csize], usize)
    for nm in want:
        o, dt = offs[nm]
        cols[nm] = raw[o:o + dt.itemsize * n].view(dt).astype(np.float32)
    return cols, n


def read_columns(path: str, wanted: Sequence[str] | None = None) -> tuple[dict[str, Any], int]:
    return parse(read_bytes(path), wanted)

