"""The fast LZF decoder (numpy + zlib) against the plain Python one: same bytes, same errors, on random streams."""

from __future__ import annotations

import random

import numpy as np
import pytest

from sensor_state_loomy import lzf, pcd


def _stream(rng: random.Random, size: int) -> tuple[bytes, bytes]:
    """A random valid LZF stream and its output: literal runs and back references of every length and distance
    (overlapping ones, longer than 258 bytes, with and without a length byte)."""
    out, enc = bytearray(), bytearray()
    while len(out) < size:
        if not out or rng.random() < 0.35:
            run = bytes(rng.randrange(256) if rng.random() < 0.7 else rng.choice(b"\x00\xff") for _ in range(rng.randint(1, 32)))
            enc.append(len(run) - 1)
            enc += run
            out += run
            continue
        ln = rng.choice([3, 4, 8, 9, rng.randint(3, 264), 258, 259, 260, 261, 264])
        d = rng.choice([1, 2, 3, rng.randint(1, min(len(out), 8192)), min(len(out), 8192)])
        d = min(d, len(out))
        code = ln - 2
        if code < 7:
            enc.append((code << 5) | ((d - 1) >> 8))
        else:
            enc += bytes([(7 << 5) | ((d - 1) >> 8), code - 7])
        enc.append((d - 1) & 0xFF)
        for _ in range(ln):
            out.append(out[-d])
    return bytes(enc), bytes(out)


def _outcome(fn, *args):
    try:
        return "ok", fn(*args)
    except lzf.LzfError as exc:
        return "error", str(exc)


@pytest.mark.parametrize("seed", range(12))
def test_random_streams_are_decoded_as_by_the_reference(seed, monkeypatch):
    rng = random.Random(seed)
    monkeypatch.setattr(lzf, "_BLOCK", rng.choice([64, 257, 4096, 1 << 16]))  # many blocks, tokens across their edges
    stream, raw = _stream(rng, rng.choice([1, 50, 3000, 40000]))
    assert lzf.decompress_reference(stream, len(raw)) == raw
    assert lzf._decompress_fast(stream, len(raw), len(raw)) == raw  # the fast path itself, not the fallback
    assert lzf.decompress(stream, len(raw)) == raw
    for keep in (0, 1, len(raw) // 2, len(raw) - 1, len(raw), len(raw) + 5):
        assert lzf.decompress(stream, len(raw), keep) == raw[: max(0, keep)]


@pytest.mark.parametrize("seed", range(40))
def test_broken_streams_give_the_reference_error(seed, monkeypatch):
    rng = random.Random(1000 + seed)
    monkeypatch.setattr(lzf, "_BLOCK", rng.choice([64, 4096]))
    stream, raw = _stream(rng, rng.choice([20, 2000]))
    kind = seed % 5
    size = len(raw)
    if kind == 0:
        stream = stream[: rng.randint(0, len(stream) - 1)]  # cut
    elif kind == 1:
        size += rng.choice([-3, -1, 1, 7])  # wrong size in the header
    elif kind == 2:
        b = bytearray(stream)
        b[rng.randrange(len(b))] = rng.randrange(256)  # one byte changed
        stream = bytes(b)
    elif kind == 3:
        stream = bytes(rng.randrange(256) for _ in range(rng.randint(1, 300)))  # noise
    else:
        stream = bytes([(2 << 5) | 0x1F, 0xFF]) + stream  # reference before the start
    size = max(size, 0)
    assert _outcome(lzf.decompress, stream, size) == _outcome(lzf.decompress_reference, stream, size)
    ref = _outcome(lzf.decompress_reference, stream, size)
    got = _outcome(lzf.decompress, stream, size, size // 2)  # a broken end is found also when only the start is kept
    assert got == (ref if ref[0] == "error" else ("ok", ref[1][: size // 2]))


def test_pcd_with_fields_reads_only_those_columns_with_the_same_values():
    rng = np.random.default_rng(3)
    n = 500
    cols = {"x": rng.normal(size=n).astype("<f4"), "y": rng.normal(size=n).astype("<f4"),
            "z": rng.normal(size=n).astype("<f4"), "t": rng.integers(0, 9, n).astype("<u8")}
    raw = b"".join(c.tobytes() for c in cols.values())
    comp = lzf.compress_literal(raw)
    head = (f"VERSION .7\nFIELDS x y z t\nSIZE 4 4 4 8\nTYPE F F F U\nCOUNT 1 1 1 1\nWIDTH {n}\nHEIGHT 1\n"
            f"POINTS {n}\nDATA binary_compressed\n").encode()
    buf = head + len(comp).to_bytes(4, "little") + len(raw).to_bytes(4, "little") + comp
    full, part = pcd.parse(buf), pcd.parse(buf, ["x", "z"])
    assert sorted(part.columns) == ["x", "z"]
    for c in ("x", "z"):
        assert part.columns[c].tobytes() == full.columns[c].tobytes() == cols[c].tobytes()
    with pytest.raises(pcd.PcdError, match="shorter"):  # the size check still looks at every column
        pcd.parse(buf.replace(b"SIZE 4 4 4 8", b"SIZE 4 4 4 4").replace(b"TYPE F F F U", b"TYPE F F F F")
                  .replace(f"POINTS {n}".encode(), f"POINTS {n * 2}".encode()), ["x"])
