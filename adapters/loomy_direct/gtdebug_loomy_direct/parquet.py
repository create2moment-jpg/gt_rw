"""Minimal stdlib parquet reader.

Supported: codecs UNCOMPRESSED / SNAPPY / GZIP; pages DATA_PAGE (v1), DATA_PAGE_V2, DICTIONARY_PAGE; encodings PLAIN,
PLAIN_DICTIONARY / RLE_DICTIONARY, RLE / BIT_PACKED levels (RLE hybrid), RLE booleans; physical types BOOLEAN, INT32,
INT64, INT96, FLOAT, DOUBLE, BYTE_ARRAY, FIXED_LEN_BYTE_ARRAY; nested groups (structs), LIST and MAP annotations
(any of the legacy / 3-level layouts) via Dremel record assembly. Anything else raises :class:`ParquetError` naming
the feature. Strings (UTF8 / STRING) are decoded to ``str``; other BYTE_ARRAY stays ``bytes``.
"""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field
from typing import Any

from . import arrow_engine, snappy, thrift
from .paths import read_bytes

MAGIC = b"PAR1"
PHYS = {0: "BOOLEAN", 1: "INT32", 2: "INT64", 3: "INT96", 4: "FLOAT", 5: "DOUBLE", 6: "BYTE_ARRAY", 7: "FIXED_LEN_BYTE_ARRAY"}
REQUIRED, OPTIONAL, REPEATED = 0, 1, 2
CONV_UTF8, CONV_MAP, CONV_MAP_KV, CONV_LIST, CONV_ENUM, CONV_JSON = 0, 1, 2, 3, 4, 19
ENC_PLAIN, ENC_PLAIN_DICT, ENC_RLE, ENC_BIT_PACKED, ENC_RLE_DICT = 0, 2, 3, 4, 8
PAGE_DATA, PAGE_INDEX, PAGE_DICT, PAGE_DATA_V2 = 0, 1, 2, 3


class ParquetError(ValueError):
    pass


@dataclass
class Node:
    name: str
    repetition: int
    phys: int | None = None  # None for groups
    type_length: int = 0
    converted: int | None = None
    logical: dict | None = None
    children: list[Node] = field(default_factory=list)
    max_def: int = 0
    max_rep: int = 0

    @property
    def is_leaf(self) -> bool:
        return self.phys is not None

    @property
    def is_string(self) -> bool:
        if self.converted in (CONV_UTF8, CONV_ENUM, CONV_JSON):
            return True
        lg = self.logical or {}
        return any(k in lg for k in (1, 4, 12))  # STRING, ENUM, JSON

    @property
    def is_list(self) -> bool:
        return self.converted == CONV_LIST or 3 in (self.logical or {})

    @property
    def is_map(self) -> bool:
        return self.converted in (CONV_MAP, CONV_MAP_KV) or 2 in (self.logical or {})


def _build_schema(elements: list[dict]) -> Node:
    pos = 0

    def make(defl: int, repl: int) -> Node:
        nonlocal pos
        e = elements[pos]
        pos += 1
        rep = e.get(3, REQUIRED)
        n = Node(name=e[4].decode("utf-8"), repetition=rep, phys=e.get(1) if e.get(5) is None else None,
                 type_length=e.get(2, 0), converted=e.get(6), logical=e.get(10))
        n.max_def = defl + (1 if rep in (OPTIONAL, REPEATED) else 0)
        n.max_rep = repl + (1 if rep == REPEATED else 0)
        for _ in range(e.get(5) or 0):
            n.children.append(make(n.max_def, n.max_rep))
        return n

    root_e = elements[0]
    pos = 1
    root = Node(name=root_e[4].decode("utf-8"), repetition=REQUIRED)
    for _ in range(root_e.get(5) or 0):
        root.children.append(make(0, 0))
    return root


def _leaves(node: Node, path: tuple[Node, ...] = ()) -> list[tuple[Node, ...]]:
    out = []
    for c in node.children:
        p = (*path, c)
        out.extend([p] if c.is_leaf else _leaves(c, p))
    return out


# ---- decoding primitives -----------------------------------------------------------------------------------------


def _uvarint(buf: bytes, pos: int) -> tuple[int, int]:
    result = shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, pos
        shift += 7


def rle_hybrid(buf: bytes, pos: int, end: int, bit_width: int, count: int) -> list[int]:
    """RLE / bit-packed hybrid decoding of ``count`` values from ``buf[pos:end]``."""
    out: list[int] = []
    if bit_width == 0:
        return [0] * count
    byte_w = (bit_width + 7) // 8
    mask = (1 << bit_width) - 1
    while len(out) < count:
        if pos >= end:
            raise ParquetError("RLE data exhausted")
        header, pos = _uvarint(buf, pos)
        if header & 1:  # bit-packed groups of 8
            groups = header >> 1
            nbytes = groups * bit_width
            chunk = int.from_bytes(buf[pos:pos + nbytes], "little")
            pos += nbytes
            for i in range(groups * 8):
                out.append((chunk >> (i * bit_width)) & mask)
        else:
            run = header >> 1
            v = int.from_bytes(buf[pos:pos + byte_w], "little")
            pos += byte_w
            out.extend([v] * run)
    return out[:count]


def _plain(buf: bytes, pos: int, phys: int, n: int, type_length: int) -> tuple[list[Any], int]:
    if phys == 1:
        return list(struct.unpack_from(f"<{n}i", buf, pos)), pos + 4 * n
    if phys == 2:
        return list(struct.unpack_from(f"<{n}q", buf, pos)), pos + 8 * n
    if phys == 4:
        return list(struct.unpack_from(f"<{n}f", buf, pos)), pos + 4 * n
    if phys == 5:
        return list(struct.unpack_from(f"<{n}d", buf, pos)), pos + 8 * n
    if phys == 0:
        bits = int.from_bytes(buf[pos:pos + (n + 7) // 8], "little")
        return [bool((bits >> i) & 1) for i in range(n)], pos + (n + 7) // 8
    if phys == 6:
        out = []
        for _ in range(n):
            ln = struct.unpack_from("<I", buf, pos)[0]
            pos += 4
            out.append(bytes(buf[pos:pos + ln]))
            pos += ln
        return out, pos
    if phys == 7:
        out = [bytes(buf[pos + i * type_length:pos + (i + 1) * type_length]) for i in range(n)]
        return out, pos + n * type_length
    if phys == 3:  # INT96 timestamp: 8 bytes nanos-of-day + 4 bytes julian day -> ns since epoch
        out = []
        for i in range(n):
            nanos, jd = struct.unpack_from("<qi", buf, pos + 12 * i)
            out.append((jd - 2440588) * 86400 * 10**9 + nanos)
        return out, pos + 12 * n
    raise ParquetError(f"unsupported physical type {phys}")


def _decompress(codec: int, data: bytes, size: int) -> bytes:
    if codec == 0:
        return data
    if codec == 1:
        return snappy.decompress(data)
    if codec == 2:
        return zlib.decompress(data, 47)
    names = {3: "LZO", 4: "BROTLI", 5: "LZ4", 6: "ZSTD", 7: "LZ4_RAW"}
    raise ParquetError(f"unsupported compression codec {names.get(codec, codec)}")


# ---- column chunk -> (rep, def, values) --------------------------------------------------------------------------


def _read_column(buf: bytes, meta: dict, leaf: Node) -> tuple[list[int], list[int], list[Any]]:
    codec = meta[4]
    num_values = meta[5]
    start: int = meta[11] if meta.get(11) is not None else meta[9]
    if meta.get(11) is not None and meta[9] < start:
        start = meta[9]
    pos = start
    dictionary: list[Any] | None = None
    reps: list[int] = []
    defs: list[int] = []
    vals: list[Any] = []
    rep_bw = leaf.max_rep.bit_length()
    def_bw = leaf.max_def.bit_length()
    seen = 0
    while seen < num_values:
        header, pos = thrift.read_struct(buf, pos)
        ptype, usize, csize = header[1], header[2], header[3]
        raw = buf[pos:pos + csize]
        pos += csize
        if ptype == PAGE_DICT:
            dh = header[7]
            page = _decompress(codec, raw, usize)
            if dh.get(2, ENC_PLAIN) not in (ENC_PLAIN, ENC_PLAIN_DICT):
                raise ParquetError(f"unsupported dictionary encoding {dh.get(2)}")
            dictionary, _ = _plain(page, 0, leaf.phys or 0, dh[1], leaf.type_length)
            continue
        if ptype == PAGE_INDEX:
            continue
        if ptype == PAGE_DATA:
            dh = header[5]
            n, enc = dh[1], dh[2]
            page = _decompress(codec, raw, usize)
            p = 0
            if leaf.max_rep:
                ln = struct.unpack_from("<I", page, p)[0]
                r = rle_hybrid(page, p + 4, p + 4 + ln, rep_bw, n)
                p += 4 + ln
            else:
                r = [0] * n
            if leaf.max_def:
                if dh.get(3, ENC_RLE) == ENC_BIT_PACKED:
                    raise ParquetError("deprecated BIT_PACKED definition levels are not supported")
                ln = struct.unpack_from("<I", page, p)[0]
                d = rle_hybrid(page, p + 4, p + 4 + ln, def_bw, n)
                p += 4 + ln
            else:
                d = [0] * n
            body, bstart = page, p
        elif ptype == PAGE_DATA_V2:
            dh = header[8]
            n, enc = dh[1], dh[4]
            rl, dl = dh[6], dh[5]
            r = rle_hybrid(raw, 0, rl, rep_bw, n) if leaf.max_rep else [0] * n
            d = rle_hybrid(raw, rl, rl + dl, def_bw, n) if leaf.max_def else [0] * n
            rest = raw[rl + dl:]
            compressed = dh.get(7, True)
            body = _decompress(codec, rest, usize - rl - dl) if compressed else rest
            bstart = 0
        else:
            raise ParquetError(f"unsupported page type {ptype}")
        nn = sum(1 for x in d if x == leaf.max_def)
        if enc == ENC_PLAIN:
            v, _ = _plain(body, bstart, leaf.phys or 0, nn, leaf.type_length)
        elif enc in (ENC_PLAIN_DICT, ENC_RLE_DICT):
            if dictionary is None:
                raise ParquetError("dictionary-encoded page without dictionary page")
            bw = body[bstart]
            idx = rle_hybrid(body, bstart + 1, len(body), bw, nn)
            v = [dictionary[i] for i in idx]
        elif enc == ENC_RLE and leaf.phys == 0:
            ln = struct.unpack_from("<I", body, bstart)[0]
            v = [bool(x) for x in rle_hybrid(body, bstart + 4, bstart + 4 + ln, 1, nn)]
        else:
            raise ParquetError(f"unsupported value encoding {enc} for {PHYS.get(leaf.phys or 0)} column {leaf.name}")
        reps += r
        defs += d
        vals += v
        seen += n
    if leaf.is_string:
        vals = [x.decode("utf-8") if isinstance(x, bytes) else x for x in vals]
    return reps, defs, vals


# ---- record assembly ---------------------------------------------------------------------------------------------


def _shape_leaf(path: tuple[Node, ...], reps: list[int], defs: list[int], vals: list[Any]) -> list[dict]:
    """One dict per record holding only this leaf (nested dicts for groups, lists for repeated nodes)."""
    records: list[dict] = []
    vi = 0
    last = len(path) - 1
    for r, d in zip(reps, defs, strict=True):
        if r == 0:
            records.append({})
        if not records:
            raise ParquetError("repetition level > 0 at the start of a column")
        parent: Any = records[-1]
        rep_seen = 0
        for i, node in enumerate(path):
            if d < node.max_def:
                if node.name not in parent:
                    parent[node.name] = [] if node.repetition == REPEATED else None
                break
            is_leaf = i == last
            if node.repetition == REPEATED:
                rep_seen += 1
                lst = parent.setdefault(node.name, [])
                if rep_seen < r and lst:
                    if is_leaf:  # cannot happen for a leaf (it would be its own repetition level)
                        raise ParquetError("inconsistent repetition levels")
                    parent = lst[-1]
                else:
                    if is_leaf:
                        lst.append(vals[vi])
                        vi += 1
                    else:
                        lst.append({})
                        parent = lst[-1]
            elif is_leaf:
                parent[node.name] = vals[vi]
                vi += 1
            else:
                nxt = parent.get(node.name)
                if not isinstance(nxt, dict):
                    nxt = {}
                    parent[node.name] = nxt
                parent = nxt
    return records


def _merge(a: Any, b: Any) -> Any:
    if isinstance(a, dict) and isinstance(b, dict):
        out = dict(a)
        for k, v in b.items():
            out[k] = _merge(out[k], v) if k in out else v
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            raise ParquetError("sibling columns disagree on list length")
        return [_merge(x, y) for x, y in zip(a, b, strict=True)]
    if a is None and b is None:
        return None
    if a is None or b is None:
        return a if b is None else b
    raise ParquetError("cannot merge sibling column values")


def _finish(node: Node, v: Any) -> Any:
    """Apply LIST / MAP annotations and strip the synthetic group layers."""
    if v is None:
        return None
    if node.is_leaf:
        return v
    if node.repetition == REPEATED and isinstance(v, list):
        inner = Node(node.name, REQUIRED, node.phys, node.type_length, node.converted, node.logical, node.children)
        return [_finish(inner, x) for x in v]
    if node.is_list and len(node.children) == 1:
        rep = node.children[0]
        items = v.get(rep.name) or []
        if rep.is_leaf:
            return items
        if len(rep.children) == 1 and rep.name not in ("array",) and not rep.name.endswith("_tuple"):
            el = rep.children[0]
            return [_finish(el, x.get(el.name)) if isinstance(x, dict) else x for x in items]
        sub = Node(rep.name, REQUIRED, None, 0, None, None, rep.children)
        return [_finish(sub, x) for x in items]
    if node.is_map and len(node.children) == 1:
        kv = node.children[0]
        items = v.get(kv.name) or []
        kn, vn = kv.children[0], (kv.children[1] if len(kv.children) > 1 else None)
        out = {}
        for x in items:
            k = _finish(kn, x.get(kn.name))
            out[k] = _finish(vn, x.get(vn.name)) if vn is not None else None
        return out
    return {c.name: _finish(c, v.get(c.name)) for c in node.children}


@dataclass
class ParquetFile:
    path: str
    schema: Node
    num_rows: int
    meta: dict

    @property
    def columns(self) -> list[str]:
        return [c.name for c in self.schema.children]


def open_file(path: str) -> tuple[ParquetFile, bytes]:
    buf = read_bytes(path)
    if len(buf) < 12 or buf[:4] != MAGIC or buf[-4:] != MAGIC:
        raise ParquetError(f"{path}: not a parquet file")
    flen = struct.unpack_from("<I", buf, len(buf) - 8)[0]
    meta, _ = thrift.read_struct(buf, len(buf) - 8 - flen)
    schema = _build_schema(meta[2])
    return ParquetFile(path=str(path), schema=schema, num_rows=meta[3], meta=meta), buf


def read_table(path: str, columns: list[str] | None = None) -> list[dict[str, Any]]:
    """All rows of a parquet file as dicts (top-level columns, nested values assembled).

    Uses pyarrow when installed (every codec and encoding; decision 0003 U1) and this stdlib reader otherwise or
    with ``$GTDEBUG_PARQUET_ENGINE=stdlib``. Both return the same values (see ``arrow_engine``).
    """
    if arrow_engine.engine() == "arrow":
        buf = read_bytes(path)
        if len(buf) < 12 or buf[:4] != MAGIC or buf[-4:] != MAGIC:
            raise ParquetError(f"{path}: not a parquet file")
        try:
            return arrow_engine.read_parquet_bytes(buf, columns or None)
        except arrow_engine.ArrowReadError as exc:
            raise ParquetError(f"{path}: {exc}") from exc
    return read_table_stdlib(path, columns)


def read_table_stdlib(path: str, columns: list[str] | None = None) -> list[dict[str, Any]]:
    """The hand-written reader (fallback and reference for the equivalence tests)."""
    pf, buf = open_file(path)
    want = set(columns) if columns else None
    tops = [c for c in pf.schema.children if want is None or c.name in want]
    leaves = [p for p in _leaves(pf.schema) if p[0] in tops]
    rows: list[dict[str, Any]] = []
    for rg in pf.meta.get(4, []):
        n_rows = rg[3]
        chunks = {tuple(cc[3][3][i].decode("utf-8") for i in range(len(cc[3][3]))): cc for cc in rg[1]}
        merged: list[dict] = [{} for _row in range(n_rows)]
        for leaf_path in leaves:
            key = tuple(node.name for node in leaf_path)
            cc = chunks.get(key)
            if cc is None:
                raise ParquetError(f"{pf.path}: column chunk {'.'.join(key)} missing")
            if cc.get(1):
                raise ParquetError("column chunks in external files are not supported")
            reps, defs, vals = _read_column(buf, cc[3], leaf_path[-1])
            shaped = _shape_leaf(leaf_path, reps, defs, vals)
            if len(shaped) != n_rows:
                raise ParquetError(f"{pf.path}: column {'.'.join(key)} has {len(shaped)} records, expected {n_rows}")
            merged = [_merge(a, b) for a, b in zip(merged, shaped, strict=True)]
        for rec in merged:
            rows.append({c.name: _finish(c, rec.get(c.name)) for c in tops})
    return rows
