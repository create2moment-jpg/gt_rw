"""B6 prototype: storage formats of a bundle at real scale (not wired into the product).

Measures, for the first N frames of a run:
  * frame JSON (frames/<seq>/<i>.json): bytes, read + ``json.loads`` per frame, and a whole-sequence load
    (what sequence-wide operations do) vs one run-level Arrow IPC / Parquet table of the detections + GT rows;
  * point blobs (tensors/<seq>/<i>.bin + .idx.json): buffered read + ``numpy.frombuffer`` vs ``mmap`` vs the same
    lidar points as Arrow IPC (uncompressed / lz4 / zstd, memory-mapped) and Parquet (snappy / zstd);
  * JSON encoding of 400k points (why points must stay binary on the wire).

pyarrow / numpy are used only when importable (nothing is installed). Files are written under ``scratch`` and
removed afterwards.

    python -I -B tools/bench/proto_formats.py <run_dir> [--frames 20] [--scratch DIR]
"""
from __future__ import annotations

import argparse
import contextlib
import json
import mmap
import os
import shutil
import statistics
import sys
import time
from typing import Any

np: Any = None
pa: Any = None
paipc: Any = None
pq: Any = None
with contextlib.suppress(ImportError):
    import numpy as _np
    np = _np
with contextlib.suppress(ImportError):
    import pyarrow as _pa
    import pyarrow.ipc as _paipc
    import pyarrow.parquet as _pq
    pa, paipc, pq = _pa, _paipc, _pq


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000


def _med(v: list[float]) -> float | None:
    return round(statistics.median(v), 2) if v else None


def _frames(run_dir: str, n: int) -> list[tuple[str, int]]:
    with open(os.path.join(run_dir, "manifest.json"), encoding="utf-8") as f:
        man = json.load(f)
    out = []
    for s in man["sequences"]:
        for f in s["frames"]:
            out.append((s["id"], int(f["index"])))
            if len(out) >= n:
                return out
    return out


def _flatten(fr: dict, kind: str) -> list[dict]:
    rows = []
    for d in fr.get(kind) or []:
        row: dict[str, Any] = {"seq_id": fr.get("seq_id"), "index": fr.get("index")}
        for k, v in d.items():
            if isinstance(v, list) and all(isinstance(x, (int, float)) for x in v) and len(v) <= 8:
                for j, x in enumerate(v):
                    row[f"{k}_{j}"] = float(x)
            elif isinstance(v, (int, float, str, bool)) or v is None:
                row[k] = v
            else:
                row[k] = json.dumps(v)
        rows.append(row)
    return rows


def measure_run(run_dir: str, max_frames: int = 20, scratch: str | None = None) -> dict:
    run_dir = os.path.abspath(run_dir)
    scratch = scratch or os.path.join(os.path.dirname(run_dir), "bench_formats")
    os.makedirs(scratch, exist_ok=True)
    frames = _frames(run_dir, max_frames)
    res: dict[str, Any] = {"run": os.path.basename(run_dir), "frames": len(frames),
                           "pyarrow": getattr(pa, "__version__", None), "numpy": getattr(np, "__version__", None)}
    # ---------------------------------------------------------------- frame JSON
    sizes, rd, ld = [], [], []
    docs = []
    for seq, i in frames:
        p = os.path.join(run_dir, "frames", seq, f"{i:06d}.json")
        t0 = time.perf_counter()
        with open(p, "rb") as f:
            raw = f.read()
        rd.append(_ms(t0))
        t0 = time.perf_counter()
        docs.append(json.loads(raw))
        ld.append(_ms(t0))
        sizes.append(len(raw))
    t0 = time.perf_counter()
    for d in docs:
        json.dumps(d)
    enc = _ms(t0) / max(1, len(docs))
    res["frame_json"] = {"bytes_median": int(statistics.median(sizes)), "read_ms": _med(rd), "loads_ms": _med(ld),
                         "dumps_ms": round(enc, 2), "sequence_load_ms": round(sum(rd) + sum(ld), 1)}
    if pa is not None:
        det = [r for d in docs for r in _flatten(d, "detections")]
        gt = [r for d in docs for r in _flatten(d, "gt")]
        tables = {"detections": pa.Table.from_pylist(det), "gt": pa.Table.from_pylist(gt)}
        fmt: dict[str, Any] = {}
        for name, tbl in tables.items():
            if tbl.num_rows == 0:
                continue
            p_ipc = os.path.join(scratch, f"{name}.arrow")
            p_pq = os.path.join(scratch, f"{name}.parquet")
            with paipc.new_file(p_ipc, tbl.schema, options=paipc.IpcWriteOptions(compression="lz4")) as w:
                w.write_table(tbl)
            pq.write_table(tbl, p_pq, compression="zstd", row_group_size=max(1, tbl.num_rows // max(1, len(docs))))
            t0 = time.perf_counter()
            with pa.memory_map(p_ipc) as src:
                paipc.open_file(src).read_all()
            t_ipc = _ms(t0)
            t0 = time.perf_counter()
            pq.read_table(p_pq)
            t_pq = _ms(t0)
            t0 = time.perf_counter()
            pq.read_table(p_pq, filters=[("index", "=", frames[len(frames) // 2][1])])
            t_pq1 = _ms(t0)
            fmt[name] = {"rows": tbl.num_rows, "arrow_lz4_bytes": os.path.getsize(p_ipc),
                         "parquet_zstd_bytes": os.path.getsize(p_pq), "arrow_read_ms": round(t_ipc, 2),
                         "parquet_read_ms": round(t_pq, 2), "parquet_one_frame_ms": round(t_pq1, 2)}
        res["run_tables"] = fmt
        res["run_tables"]["json_bytes_total"] = sum(sizes)
    # ---------------------------------------------------------------- point blobs
    if np is not None:
        b_read, b_mmap, sizes_b = [], [], []
        lidar = None
        for seq, i in frames[: min(len(frames), 10)]:
            base = os.path.join(run_dir, "tensors", seq, f"{i:06d}")
            with open(base + ".idx.json", encoding="utf-8") as f:
                idx = json.load(f)
            sizes_b.append(os.path.getsize(base + ".bin"))
            pts = idx["tensors"].get("s0.lidar.points") or idx["tensors"].get("s0.radar.points")
            if pts is None:
                continue
            n = 1
            for s in pts["shape"]:
                n *= s
            t0 = time.perf_counter()
            with open(base + ".bin", "rb") as f:
                f.seek(pts["offset"])
                buf = f.read(pts["nbytes"])
            arr = np.frombuffer(buf, dtype="<f4", count=n).reshape(pts["shape"])
            float(arr[:, 0].sum())
            b_read.append(_ms(t0))
            t0 = time.perf_counter()
            with open(base + ".bin", "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                arr2 = np.frombuffer(mm, dtype="<f4", count=n, offset=pts["offset"]).reshape(pts["shape"])
                float(arr2[:, 0].sum())
                del arr2
            b_mmap.append(_ms(t0))
            lidar = arr
        blob: dict[str, Any] = {"bin_bytes_median": int(statistics.median(sizes_b)) if sizes_b else None,
                       "points_read_ms": _med(b_read), "points_mmap_ms": _med(b_mmap),
                       "points_shape": list(lidar.shape) if lidar is not None else None}
        res["blob"] = blob
        if lidar is not None:
            sub = lidar[:, :4].tolist() if lidar.shape[0] <= 500_000 else lidar[:500_000, :4].tolist()
            t0 = time.perf_counter()
            js = json.dumps(sub)
            blob["points_json_dumps_ms"] = round(_ms(t0), 1)
            blob["points_json_bytes"] = len(js)
            t0 = time.perf_counter()
            json.loads(js)
            blob["points_json_loads_ms"] = round(_ms(t0), 1)
            del sub, js
            if pa is not None:
                cols = [f"c{j}" for j in range(lidar.shape[1])]
                tbl = pa.table({c: lidar[:, j].copy() for j, c in enumerate(cols)})
                alt: dict[str, Any] = {"raw_f32_bytes": int(lidar.nbytes)}
                for comp in (None, "lz4", "zstd"):
                    p = os.path.join(scratch, f"pts_{comp}.arrow")
                    with paipc.new_file(p, tbl.schema, options=paipc.IpcWriteOptions(compression=comp)) as w:
                        w.write_table(tbl)
                    ts = []
                    for _ in range(3):
                        t0 = time.perf_counter()
                        with pa.memory_map(p) as src:
                            t = paipc.open_file(src).read_all()
                            float(np.asarray(t.column(0).chunk(0)).sum())
                        ts.append(_ms(t0))
                    alt[f"arrow_{comp or 'none'}"] = {"bytes": os.path.getsize(p), "read_ms": _med(ts)}
                for comp in ("snappy", "zstd"):
                    p = os.path.join(scratch, f"pts_{comp}.parquet")
                    t0 = time.perf_counter()
                    pq.write_table(tbl, p, compression=comp)
                    w_ms = _ms(t0)
                    ts = []
                    for _ in range(3):
                        t0 = time.perf_counter()
                        t = pq.read_table(p)
                        float(np.asarray(t.column(0).chunk(0)).sum())
                        ts.append(_ms(t0))
                    alt[f"parquet_{comp}"] = {"bytes": os.path.getsize(p), "read_ms": _med(ts), "write_ms": round(w_ms, 1)}
                # f16 / quantised xyz: what a lossy wire format would weigh (lidar_dtype = f16 exists in the synth)
                alt["f16_bytes"] = int(lidar.astype("<f2").nbytes)
                blob["alternatives"] = alt
    with contextlib.suppress(OSError):
        shutil.rmtree(scratch)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--scratch", default=None)
    a = ap.parse_args()
    print(json.dumps(measure_run(a.run_dir, a.frames, a.scratch), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
