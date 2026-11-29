"""LZF decompression (liblzf format, used by PCD ``DATA binary_compressed``)."""
from __future__ import annotations


class LzfError(ValueError):
    pass


def decompress(buf: bytes, expected_size: int) -> bytes:
    out = bytearray()
    pos, end = 0, len(buf)
    while pos < end:
        ctrl = buf[pos]
        pos += 1
        if ctrl < 32:  # literal run of ctrl + 1 bytes
            ln = ctrl + 1
            if pos + ln > end:
                raise LzfError("literal past end of input")
            out += buf[pos:pos + ln]
            pos += ln
            continue
        ln = ctrl >> 5
        if ln == 7:
            if pos >= end:
                raise LzfError("truncated length")
            ln += buf[pos]
            pos += 1
        if pos >= end:
            raise LzfError("truncated back reference")
        ref = len(out) - ((ctrl & 0x1F) << 8) - buf[pos] - 1
        pos += 1
        ln += 2
        if ref < 0:
            raise LzfError("back reference before start of output")
        off = len(out) - ref
        if off >= ln:
            out += out[ref:ref + ln]
        else:  # overlapping
            for i in range(ln):
                out.append(out[ref + i])
    if len(out) != expected_size:
        raise LzfError(f"decompressed {len(out)} bytes, header says {expected_size}")
    return bytes(out)


def compress_literal(data: bytes) -> bytes:
    """Valid LZF stream made only of literal runs (test fixtures)."""
    out = bytearray()
    for i in range(0, len(data), 32):
        chunk = data[i:i + 32]
        out.append(len(chunk) - 1)
        out += chunk
    return bytes(out)
