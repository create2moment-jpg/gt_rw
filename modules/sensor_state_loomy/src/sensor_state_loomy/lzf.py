"""LZF decompression (liblzf format), used by PCD ``DATA binary_compressed``.

Adapted from the workspace's ``gtdebug_loomy_direct.lzf`` (same format and checks), rewritten to fill a
preallocated buffer with slice copies, which is much faster in Python.
"""

from __future__ import annotations


class LzfError(ValueError):
    pass


def decompress(buf: bytes, expected_size: int) -> bytes:
    out = bytearray(expected_size)
    ip, op, end = 0, 0, len(buf)
    while ip < end:
        ctrl = buf[ip]
        ip += 1
        if ctrl < 32:  # literal run of ctrl + 1 bytes
            ln = ctrl + 1
            if ip + ln > end or op + ln > expected_size:
                raise LzfError("literal run past the end")
            out[op : op + ln] = buf[ip : ip + ln]
            ip += ln
            op += ln
            continue
        ln = ctrl >> 5
        if ln == 7:
            if ip >= end:
                raise LzfError("truncated length")
            ln += buf[ip]
            ip += 1
        if ip >= end:
            raise LzfError("truncated back reference")
        ref = op - ((ctrl & 0x1F) << 8) - buf[ip] - 1
        ip += 1
        ln += 2
        if ref < 0 or op + ln > expected_size:
            raise LzfError("bad back reference")
        if ref + ln <= op:
            out[op : op + ln] = out[ref : ref + ln]
        else:  # the copy overlaps itself: the pattern repeats
            pattern = bytes(out[ref:op])
            out[op : op + ln] = (pattern * (ln // len(pattern) + 1))[:ln]
        op += ln
    if op != expected_size:
        raise LzfError(f"decompressed {op} bytes, header says {expected_size}")
    return bytes(out)


def compress_literal(data: bytes) -> bytes:
    """A valid LZF stream made only of literal runs (for test files)."""
    out = bytearray()
    for i in range(0, len(data), 32):
        chunk = data[i : i + 32]
        out.append(len(chunk) - 1)
        out += chunk
    return bytes(out)
