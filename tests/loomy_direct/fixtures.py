"""Tiny hand-built parquet / Delta / PCD fixtures (no real data, no pyarrow)."""
from __future__ import annotations

import json
import os
import struct

from gtdebug_loomy_direct import snappy
from gtdebug_loomy_direct.thrift import T_BINARY, T_I32, T_I64, T_LIST, T_STRUCT, T_TRUE, write_struct


def uvarint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def rle_hybrid(values: list[int], bw: int, runs: bool = False) -> bytes:
    """Encode with bit-packed groups (or, with ``runs``, one RLE run per distinct consecutive value)."""
    if runs:
        out = bytearray()
        i = 0
        while i < len(values):
            j = i
            while j < len(values) and values[j] == values[i]:
                j += 1
            out += uvarint((j - i) << 1) + values[i].to_bytes((bw + 7) // 8 or 1, "little")[: (bw + 7) // 8]
            i = j
        return bytes(out)
    vals = list(values) + [0] * ((-len(values)) % 8)
    groups = len(vals) // 8
    acc = 0
    for k, v in enumerate(vals):
        acc |= v << (k * bw)
    return uvarint((groups << 1) | 1) + acc.to_bytes(groups * bw, "little")


def plain(phys: int, vals: list) -> bytes:
    if phys == 1:
        return struct.pack(f"<{len(vals)}i", *vals)
    if phys == 2:
        return struct.pack(f"<{len(vals)}q", *vals)
    if phys == 5:
        return struct.pack(f"<{len(vals)}d", *vals)
    if phys == 6:
        return b"".join(struct.pack("<I", len(v)) + v for v in (x.encode() if isinstance(x, str) else x for x in vals))
    raise ValueError(phys)


def page_v1(n: int, enc: int, body: bytes, codec: int, reps: bytes = b"", defs: bytes = b"") -> bytes:
    raw = (struct.pack("<I", len(reps)) + reps if reps else b"") + (struct.pack("<I", len(defs)) + defs if defs else b"") + body
    comp = snappy.compress_literal(raw) if codec == 1 else raw
    hdr = write_struct({1: (T_I32, 0), 2: (T_I32, len(raw)), 3: (T_I32, len(comp)),
                        5: (T_STRUCT, {1: (T_I32, n), 2: (T_I32, enc), 3: (T_I32, 3), 4: (T_I32, 3)})})
    return hdr + comp


def page_v2(n: int, nulls: int, rows: int, enc: int, body: bytes, codec: int, reps: bytes, defs: bytes) -> bytes:
    comp = snappy.compress_literal(body) if codec == 1 else body
    hdr = write_struct({1: (T_I32, 3), 2: (T_I32, len(reps) + len(defs) + len(body)),
                        3: (T_I32, len(reps) + len(defs) + len(comp)),
                        8: (T_STRUCT, {1: (T_I32, n), 2: (T_I32, nulls), 3: (T_I32, rows), 4: (T_I32, enc),
                                       5: (T_I32, len(defs)), 6: (T_I32, len(reps)), 7: (T_TRUE, codec == 1)})})
    return hdr + reps + defs + comp


def dict_page(phys: int, vals: list, codec: int) -> bytes:
    raw = plain(phys, vals)
    comp = snappy.compress_literal(raw) if codec == 1 else raw
    hdr = write_struct({1: (T_I32, 2), 2: (T_I32, len(raw)), 3: (T_I32, len(comp)),
                        7: (T_STRUCT, {1: (T_I32, len(vals)), 2: (T_I32, 0)})})
    return hdr + comp


def schema_el(name: str, phys: int | None = None, rep: int = 0, children: int | None = None,
              conv: int | None = None) -> tuple:
    f = {4: (T_BINARY, name), 3: (T_I32, rep)}
    if phys is not None:
        f[1] = (T_I32, phys)
    if children is not None:
        f[5] = (T_I32, children)
    if conv is not None:
        f[6] = (T_I32, conv)
    return (T_STRUCT, f)


def build_parquet() -> tuple[bytes, list[dict]]:
    """3 rows: id INT64 (plain, v1), name STRING (dictionary, snappy, one null), s struct{x DOUBLE},
    l LIST<INT32> (3-level, data page v2). Returns (file bytes, expected rows)."""
    expected = [{"id": 1, "name": "a", "s": {"x": 1.5}, "l": [1, 2]},
                {"id": 2, "name": None, "s": None, "l": None},
                {"id": 3, "name": "a", "s": {"x": -2.0}, "l": [None]},
                {"id": 4, "name": "bb", "s": {"x": 0.0}, "l": []}]
    out = bytearray(b"PAR1")
    chunks = []

    def add(path: list[str], phys: int, data: bytes, nvals: int, codec: int, dict_off: int | None = None) -> None:
        off = len(out)
        out.extend(data)
        md = {1: (T_I32, phys), 2: (T_LIST, (T_I32, [0, 3, 8])), 3: (T_LIST, (T_BINARY, path)), 4: (T_I32, codec),
              5: (T_I64, nvals), 6: (T_I64, len(data)), 7: (T_I64, len(data)), 9: (T_I64, off)}
        if dict_off is not None:
            md[11] = (T_I64, off)
        chunks.append((T_STRUCT, {2: (T_I64, off), 3: (T_STRUCT, md)}))

    add(["id"], 2, page_v1(4, 0, plain(2, [1, 2, 3, 4]), 0), 4, 0)
    # name: optional, dictionary ["a", "bb"], indices [0, 1, 0] for the non-null rows, def levels [1,0,1,1]
    body = bytes([1]) + rle_hybrid([0, 0, 1], 1)
    add(["name"], 6, dict_page(6, ["a", "bb"], 1) + page_v1(4, 8, body, 1, defs=rle_hybrid([1, 0, 1, 1], 1, runs=True)),
        4, 1, dict_off=0)
    # s.x: s optional (def 1), x required -> max_def 1
    add(["s", "x"], 5, page_v1(4, 0, plain(5, [1.5, -2.0, 0.0]), 0, defs=rle_hybrid([1, 0, 1, 1], 1)), 4, 0)
    # l: optional group (LIST) {repeated group list {optional int32 element}} -> max_def 3, max_rep 1
    # rows: [1,2] -> (r0,d3)(r1,d3); None -> (r0,d0); [None] -> (r0,d2); [] -> (r0,d1)
    reps, defs = [0, 1, 0, 0, 0], [3, 3, 0, 2, 1]
    add(["l", "list", "element"], 1,
        page_v2(5, 3, 4, 0, plain(1, [1, 2]), 1, rle_hybrid(reps, 1), rle_hybrid(defs, 2)), 5, 1)
    schema = [schema_el("schema", children=4), schema_el("id", 2, 0), schema_el("name", 6, 1, conv=0),
              schema_el("s", None, 1, children=1), schema_el("x", 5, 0),
              schema_el("l", None, 1, children=1, conv=3), schema_el("list", None, 2, children=1),
              schema_el("element", 1, 1)]
    meta = write_struct({1: (T_I32, 1), 2: (T_LIST, (T_STRUCT, [s[1] for s in schema])), 3: (T_I64, 4),
                         4: (T_LIST, (T_STRUCT, [{1: (T_LIST, (T_STRUCT, [c[1] for c in chunks])),
                                                  2: (T_I64, len(out)), 3: (T_I64, 4)}]))})
    out += meta + struct.pack("<I", len(meta)) + b"PAR1"
    return bytes(out), expected


def write_delta_table(root: str, files: dict[str, bytes], commits: list[list[dict]]) -> None:
    os.makedirs(os.path.join(root, "_delta_log"), exist_ok=True)
    for rel, data in files.items():
        p = os.path.join(root, *rel.split("/"))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as fh:
            fh.write(data)
    for v, acts in enumerate(commits):
        with open(os.path.join(root, "_delta_log", f"{v:020d}.json"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(json.dumps(a) for a in acts) + "\n")
