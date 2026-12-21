"""The pieces of the Loomy reader on small made-up files: LZF, PCD, Delta log with checkpoint, long paths."""

from __future__ import annotations

import json
import os
import struct

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from sensor_state.readers.loomy import delta, lzf, paths, pcd


def test_lzf_literals_and_back_references():
    data = bytes(range(200)) * 3
    assert lzf.decompress(lzf.compress_literal(data), len(data)) == data
    # "ab" then a back reference of length 6 at distance 2 (overlapping copy) -> "abababab"
    stream = bytes([1]) + b"ab" + bytes([(4 << 5) | 0, 1])
    assert lzf.decompress(stream, 8) == b"abababab"
    with pytest.raises(lzf.LzfError):
        lzf.decompress(lzf.compress_literal(b"abc"), 5)
    with pytest.raises(lzf.LzfError):
        lzf.decompress(bytes([(2 << 5), 9]), 3)  # reference before the start


def _pcd(kind: str, x, y) -> bytes:
    head = (f"VERSION .7\nFIELDS x y\nSIZE 4 4\nTYPE F F\nCOUNT 1 1\nWIDTH {len(x)}\nHEIGHT 1\n"
            f"VIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(x)}\nDATA {kind}\n").encode()
    if kind == "binary":
        return head + b"".join(struct.pack("<ff", a, b) for a, b in zip(x, y, strict=True))
    raw = np.asarray(x, "<f4").tobytes() + np.asarray(y, "<f4").tobytes()
    comp = lzf.compress_literal(raw)
    return head + struct.pack("<II", len(comp), len(raw)) + comp


@pytest.mark.parametrize("kind", ["binary", "binary_compressed"])
def test_pcd_reads_columns(kind):
    cloud = pcd.parse(_pcd(kind, [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]))
    assert cloud.n == 3 and cloud.columns["y"].tolist() == [4.0, 5.0, 6.0]


def test_pcd_refuses_unknown_kind_and_counts_from_header(tmp_path):
    with pytest.raises(pcd.PcdError):
        pcd.parse(_pcd("binary", [1.0], [1.0]).replace(b"DATA binary", b"DATA ascii "))
    f = tmp_path / "a.pcd"
    f.write_bytes(_pcd("binary_compressed", [1.0, 2.0], [3.0, 4.0]))
    assert pcd.count_points(str(f)) == 2


def _write_table(root, name, ids, partition="0"):
    d = root / f"partition_id={partition}"
    d.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"v": ids}), d / name)
    return {"path": f"partition_id={partition}/{name}", "partitionValues": {"partition_id": partition}, "size": 1}


def test_delta_replays_commits_and_a_checkpoint(tmp_path):
    root = tmp_path / "t"
    log = root / "_delta_log"
    log.mkdir(parents=True)
    a = _write_table(root, "a.parquet", [1, 2])
    b = _write_table(root, "b.parquet", [3])
    c = _write_table(root, "c.parquet", [4, 5])
    meta = {"metaData": {"partitionColumns": ["partition_id"], "schemaString": json.dumps(
        {"fields": [{"name": "partition_id", "type": "long"}]})}}
    (log / f"{0:020d}.json").write_text("\n".join(json.dumps(x) for x in (
        {"protocol": {"minReaderVersion": 1}}, meta, {"add": a}, {"add": b})), encoding="utf-8")
    (log / f"{1:020d}.json").write_text(json.dumps({"remove": {"path": b["path"]}}) + "\n" + json.dumps({"add": c}),
                                        encoding="utf-8")
    rows = delta.read_rows(root)
    assert sorted(r["v"] for r in rows) == [1, 2, 4, 5] and {r["partition_id"] for r in rows} == {0}

    (log / f"{2:020d}.json").write_text(json.dumps({"remove": {"path": a["path"]}}), encoding="utf-8")
    assert sorted(r["v"] for r in delta.read_rows(root)) == [4, 5]


def test_delta_refuses_new_reader_protocol_and_gaps(tmp_path):
    root = tmp_path / "t"
    log = root / "_delta_log"
    log.mkdir(parents=True)
    (log / f"{0:020d}.json").write_text(json.dumps({"protocol": {"minReaderVersion": 3}}), encoding="utf-8")
    with pytest.raises(delta.DeltaError, match="protocol 3"):
        delta.read_rows(root)
    (log / f"{0:020d}.json").write_text("{}", encoding="utf-8")
    (log / f"{2:020d}.json").write_text("{}", encoding="utf-8")
    with pytest.raises(delta.DeltaError, match="gap"):
        delta.read_rows(root)


def test_long_path_prefix_only_on_windows_and_long_files_can_be_read(tmp_path):
    assert paths.long_path(tmp_path / "x").startswith("\\\\?\\") == (os.name == "nt")
    deep = tmp_path
    for _ in range(12):
        deep = deep / ("d" * 30)
    os.makedirs(paths.long_path(deep), exist_ok=True)
    with open(paths.long_path(deep / "f.bin"), "wb") as fh:
        fh.write(b"1")
    assert len(str(deep / "f.bin")) > 260
    assert paths.read_bytes(deep / "f.bin") == b"1" and paths.is_file(deep / "f.bin")
