"""LZF decompression (liblzf format), used by PCD ``DATA binary_compressed``.

Adapted from the workspace's ``gtdebug_loomy_direct.lzf`` (same format and checks).

``decompress`` does not copy byte by byte in Python. LZF is LZ77 with a window of 8 KiB, which ``deflate`` can express
exactly: the tokens are found with numpy, written again as one deflate block with the fixed Huffman codes, and the
standard library's ``zlib`` expands that block. A stream that does not pass every check of the reference decoder is
handed to it (``decompress_reference``), so the errors and their messages stay the same.
"""

from __future__ import annotations

import zlib

import numpy as np


class LzfError(ValueError):
    pass


def decompress_reference(buf: bytes, expected_size: int) -> bytes:
    """Plain Python decoder: the definition of the result and of every error (slow: some us per token)."""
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


# -- deflate (RFC 1951): one final block with the fixed Huffman codes ------------------------------------------------
_LEN_BASE = (3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195,
             227, 258)
_LEN_EXTRA = (0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0)
_DIST_BASE = (1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073,
              4097, 6145)  # enough for LZF's largest distance, 8192
_DIST_EXTRA = (0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11)


def _reversed_bits(code: int, n: int) -> int:
    return int(format(code, f"0{n}b")[::-1], 2)


def _tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bits in the order deflate reads them (first bit lowest) and their count: per literal byte, per match length
    (3-258: code and extra bits) and per distance (1-8192: code and extra bits)."""
    sym_bits, sym_n = np.zeros(286, np.uint64), np.zeros(286, np.uint8)
    for s in range(286):
        if s < 144:
            code, n = 0x30 + s, 8
        elif s < 256:
            code, n = 0x190 + s - 144, 9
        elif s < 280:
            code, n = s - 256, 7
        else:
            code, n = 0xC0 + s - 280, 8
        sym_bits[s], sym_n[s] = _reversed_bits(code, n), n
    len_bits, len_n = np.zeros(259, np.uint64), np.zeros(259, np.uint8)
    for ln in range(3, 259):
        k = 28 if ln == 258 else max(i for i, base in enumerate(_LEN_BASE[:28]) if base <= ln)
        s = 257 + k
        len_bits[ln] = int(sym_bits[s]) | ((ln - _LEN_BASE[k]) << int(sym_n[s]))
        len_n[ln] = int(sym_n[s]) + _LEN_EXTRA[k]
    dist_bits, dist_n = np.zeros(8193, np.uint64), np.zeros(8193, np.uint8)
    for d in range(1, 8193):
        k = max(i for i, base in enumerate(_DIST_BASE) if base <= d)
        dist_bits[d] = _reversed_bits(k, 5) | ((d - _DIST_BASE[k]) << 5)
        dist_n[d] = 5 + _DIST_EXTRA[k]
    return sym_bits, sym_n, len_bits, len_n, dist_bits, dist_n


_SYM_BITS, _SYM_N, _LEN_BITS, _LEN_N, _DIST_BITS, _DIST_N = _tables()
# Bytes of a token by its first byte: a literal run 1 + (ctrl + 1), a back reference 2, or 3 with a length byte.
_TOKEN_BYTES = np.array([c + 2 if c < 32 else 3 if c >= 224 else 2 for c in range(256)], np.int64)
_BLOCK = 1 << 16  # input bytes per step: the arrays stay small (large fresh arrays are slow to get from the system)
_JUMP = 16  # within a block the token chain is walked in Python this many tokens at a time (a power of two)


def _tokens(b: np.ndarray, ip: int, stop: int) -> tuple[np.ndarray, int]:
    """Positions of the tokens that start in ``[ip, stop)``, ``ip`` being a token start, and the position after the last
    of them (past ``stop``, maybe past the end of ``b``)."""
    w = stop - ip
    step = np.arange(w, dtype=np.int64)
    step += _TOKEN_BYTES[b[ip:stop]]
    np.minimum(step, w, out=step)
    step = np.append(step, w)  # leaving the block: stay there
    jump = step
    for _ in range(_JUMP.bit_length() - 1):
        jump = jump[jump]
    walk = memoryview(jump)  # type: ignore[arg-type]
    heads: list[int] = []
    p = 0
    while p < w:
        heads.append(p)
        p = walk[p]
    rows = np.empty((len(heads), _JUMP), np.int64)
    rows[:, 0] = heads
    for k in range(1, _JUMP):
        rows[:, k] = step[rows[:, k - 1]]
    t = rows.ravel()
    t = t[t < w] + ip
    return t, int(t[-1]) + int(_TOKEN_BYTES[b[t[-1]]])


class _Packer:
    """Writes fields (at most 29 bits each, first bit lowest) one after the other into 64-bit words and hands out the
    finished bytes. Starts with the header of one final deflate block with the fixed Huffman codes."""

    def __init__(self) -> None:
        self.carry = np.uint64(0b011)  # BFINAL = 1, BTYPE = 01
        self.used = 3  # bits in carry

    def add(self, bits: np.ndarray, nbits: np.ndarray) -> bytes:
        off = np.empty(bits.size, np.int64)
        off[0] = self.used
        np.cumsum(nbits[:-1], dtype=np.int64, out=off[1:])
        off[1:] += self.used
        end = int(off[-1]) + int(nbits[-1])
        word = off >> 6
        shift = (off & 63).astype(np.uint64)
        words = np.zeros(end // 64 + 2, np.uint64)
        first = np.flatnonzero(np.diff(word, prepend=-1))  # word is sorted: the first field of every word
        words[word[first]] = np.bitwise_or.reduceat(bits << shift, first)
        cross = np.flatnonzero(shift + nbits > 64)  # a field that runs into the next word: its high bits
        words[word[cross] + 1] |= bits[cross] >> (np.uint64(64) - shift[cross])
        words[0] |= self.carry
        full = end // 64
        self.carry, self.used = words[full], end % 64
        return words[:full].astype("<u8").tobytes()

    def finish(self) -> bytes:
        """The last bits and the end-of-block code (7 zero bits); zlib ignores the zero bytes after the block."""
        return np.array([self.carry, 0], "<u8").tobytes()


def _fields(b: np.ndarray, t: np.ndarray, op: int, expected_size: int,
            emit: bool = True) -> tuple[np.ndarray, np.ndarray, int] | None:
    """Deflate fields for the tokens at ``t``, whose output starts at ``op``: one per literal byte, one per back
    reference (two when it is longer than 258 bytes, deflate's longest match; the second part has the same distance
    and both have at least 3 bytes). Also the output position after them. None when a back reference reaches before
    the start or the output grows past ``expected_size``. With ``emit`` false only the checks are made (the fields
    are empty)."""
    n = b.size
    ct = b[t]
    lit = ct < 32
    li, ri = np.flatnonzero(lit), np.flatnonzero(~lit)
    lit_len = ct[li].astype(np.int64) + 1
    tr, cr = t[ri], ct[ri].astype(np.int64)
    long = cr >= 224
    second = b[np.minimum(tr + 1, n - 1)].astype(np.int64)
    ref_len = (cr >> 5) + 2 + np.where(long, second, 0)
    dist = ((cr & 0x1F) << 8) + np.where(long, b[np.minimum(tr + 2, n - 1)], second) + 1
    count = np.empty(t.size, np.int64)
    count[li] = lit_len
    count[ri] = ref_len
    out_at = np.cumsum(count) - count + op  # output position of every token
    after = op + int(count.sum())
    if after > expected_size or bool(np.any(out_at[ri] < dist)):
        return None
    if not emit:
        return np.empty(0, np.uint64), np.empty(0, np.uint8), after
    split = ref_len > 258
    first = np.where(split, np.where(ref_len < 261, ref_len - 3, 258), ref_len)
    count[ri] = 1 + split
    at = (np.cumsum(count) - count)[ri]  # field of every back reference
    total = int(count.sum())
    is_lit = np.ones(total, bool)
    is_lit[at] = False
    is_lit[at[split] + 1] = False
    lo = int(t[0])
    inside = np.zeros(int(t[-1]) + 34 - lo, np.int8)  # bytes of the literal runs: +1 where a run starts, -1 after it
    inside[t[li] + 1 - lo] = 1
    inside[t[li] + 1 + lit_len - lo] = -1
    mask = np.cumsum(inside, dtype=np.int8).view(bool)[: min(inside.size, n - lo)]
    values = b[lo : lo + mask.size][mask]
    bits = np.empty(total, np.uint64)
    nbits = np.empty(total, np.uint8)
    bits[is_lit] = _SYM_BITS[values]
    nbits[is_lit] = _SYM_N[values]
    bits[at] = _LEN_BITS[first] | (_DIST_BITS[dist] << _LEN_N[first].astype(np.uint64))
    nbits[at] = _LEN_N[first] + _DIST_N[dist]
    if split.any():
        s, ds = ref_len[split] - first[split], dist[split]
        bits[at[split] + 1] = _LEN_BITS[s] | (_DIST_BITS[ds] << _LEN_N[s].astype(np.uint64))
        nbits[at[split] + 1] = _LEN_N[s] + _DIST_N[ds]
    return bits, nbits, after


def _decompress_fast(buf: bytes, expected_size: int, keep: int) -> bytes | None:
    """The first ``keep`` bytes. The stream is written again as one deflate block, block of input after block of
    input, and expanded by zlib on the way; once ``keep`` bytes are out, the rest of the stream is only checked. None
    when the stream does not pass every check of ``decompress_reference``."""
    b = np.frombuffer(buf, np.uint8)
    n = b.size
    if n == 0:
        return None
    z = zlib.decompressobj(wbits=-15)
    packer = _Packer()
    parts: list[bytes] = []
    ip = op = made = 0  # made: bytes in the deflate block
    emit = True
    while ip < n:
        t, ip = _tokens(b, ip, min(ip + _BLOCK, n))
        if ip > n:  # the last token runs past the end
            return None
        got = _fields(b, t, op, expected_size, emit)
        if got is None:
            return None
        bits, nbits, op = got
        if emit:
            parts.append(z.decompress(packer.add(bits, nbits)))
            made = op
            if op >= keep:  # enough: close the block
                parts.append(z.decompress(packer.finish()))
                parts.append(z.flush())
                emit = False
    if op != expected_size:
        return None
    if emit:
        parts.append(z.decompress(packer.finish()))
        parts.append(z.flush())
    out = b"".join(parts)
    return out[:keep] if z.eof and len(out) == made else None


def decompress(buf: bytes, expected_size: int, keep: int | None = None) -> bytes:
    """``decompress_reference(buf, expected_size)[:keep]`` and the same errors (the whole stream is checked also
    when only the start is kept), computed with numpy and zlib (several times faster)."""
    keep = expected_size if keep is None else max(0, min(keep, expected_size))
    out = _decompress_fast(buf, expected_size, keep)
    if out is None:
        return decompress_reference(buf, expected_size)[:keep]
    return out


def compress_literal(data: bytes) -> bytes:
    """A valid LZF stream made only of literal runs (for test files)."""
    out = bytearray()
    for i in range(0, len(data), 32):
        chunk = data[i : i + 32]
        out.append(len(chunk) - 1)
        out += chunk
    return bytes(out)
