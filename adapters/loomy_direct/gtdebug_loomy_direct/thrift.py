"""Thrift compact protocol decoder (generic: structs become ``{field_id: value}`` dicts).

Enough for the parquet footer (FileMetaData) and page headers. Writer helpers exist only to build test fixtures.
"""
from __future__ import annotations

import struct
from typing import Any

T_STOP, T_TRUE, T_FALSE, T_BYTE, T_I16, T_I32, T_I64, T_DOUBLE, T_BINARY, T_LIST, T_SET, T_MAP, T_STRUCT = range(13)


class ThriftError(ValueError):
    pass


class Reader:
    def __init__(self, buf: bytes, pos: int = 0) -> None:
        self.buf = buf
        self.pos = pos

    def _byte(self) -> int:
        if self.pos >= len(self.buf):
            raise ThriftError("unexpected end of thrift data")
        b = self.buf[self.pos]
        self.pos += 1
        return b

    def varint(self) -> int:
        result = shift = 0
        while True:
            b = self._byte()
            result |= (b & 0x7F) << shift
            if not b & 0x80:
                return result
            shift += 7
            if shift > 70:
                raise ThriftError("varint too long")

    def zigzag(self) -> int:
        n = self.varint()
        return (n >> 1) ^ -(n & 1)

    def value(self, t: int) -> Any:
        if t == T_TRUE:
            return True
        if t == T_FALSE:
            return False
        if t == T_BYTE:
            b = self._byte()
            return b - 256 if b > 127 else b
        if t in (T_I16, T_I32, T_I64):
            return self.zigzag()
        if t == T_DOUBLE:
            v = struct.unpack_from("<d", self.buf, self.pos)[0]
            self.pos += 8
            return v
        if t == T_BINARY:
            n = self.varint()
            v = self.buf[self.pos:self.pos + n]
            if len(v) != n:
                raise ThriftError("truncated binary")
            self.pos += n
            return bytes(v)
        if t in (T_LIST, T_SET):
            h = self._byte()
            n, et = h >> 4, h & 0x0F
            if n == 15:
                n = self.varint()
            if et in (T_TRUE, T_FALSE):  # bools in containers: one byte each
                return [self._byte() == 1 for _ in range(n)]
            return [self.value(et) for _ in range(n)]
        if t == T_MAP:
            n = self.varint()
            if n == 0:
                return {}
            kv = self._byte()
            kt, vt = kv >> 4, kv & 0x0F
            return {self.value(kt): self.value(vt) for _ in range(n)}
        if t == T_STRUCT:
            return self.struct()
        raise ThriftError(f"unsupported thrift compact type {t}")

    def struct(self) -> dict[int, Any]:
        out: dict[int, Any] = {}
        last = 0
        while True:
            h = self._byte()
            if h == T_STOP:
                return out
            delta, t = h >> 4, h & 0x0F
            fid = last + delta if delta else self.zigzag()
            out[fid] = self.value(t)
            last = fid


def read_struct(buf: bytes, pos: int = 0) -> tuple[dict[int, Any], int]:
    r = Reader(buf, pos)
    s = r.struct()
    return s, r.pos


# ---- writer (fixtures only) ------------------------------------------------------------------------------------


def _uvarint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _zz(n: int) -> bytes:
    return _uvarint((n << 1) ^ (n >> 63))


def write_struct(fields: dict[int, tuple[int, Any]]) -> bytes:
    """``{field_id: (type, value)}``; list values are ``(elem_type, [items])``; nested structs are such dicts."""
    out = bytearray()
    last = 0
    for fid in sorted(fields):
        t, v = fields[fid]
        wt = (T_TRUE if v else T_FALSE) if t in (T_TRUE, T_FALSE) else t
        delta = fid - last
        if 0 < delta <= 15:
            out.append((delta << 4) | wt)
        else:
            out.append(wt)
            out += _zz(fid)
        if t not in (T_TRUE, T_FALSE):
            out += _write_value(t, v)
        last = fid
    out.append(T_STOP)
    return bytes(out)


def _write_value(t: int, v: Any) -> bytes:
    if t in (T_I16, T_I32, T_I64):
        return _zz(int(v))
    if t == T_BINARY:
        b = v.encode("utf-8") if isinstance(v, str) else bytes(v)
        return _uvarint(len(b)) + b
    if t == T_DOUBLE:
        return struct.pack("<d", v)
    if t == T_LIST:
        et, items = v
        head = bytes([(len(items) << 4) | et]) if len(items) < 15 else bytes([0xF0 | et]) + _uvarint(len(items))
        return head + b"".join(_write_value(et, x) for x in items)
    if t == T_STRUCT:
        return write_struct(v)
    raise ThriftError(f"writer: unsupported type {t}")
