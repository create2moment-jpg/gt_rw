"""Prototype: the evidence store as columnar files (Parquet via pyarrow) vs the SQLite store, at growing scale.
Not wired into the product. DuckDB is not installed, so the columnar side runs on pyarrow's own engine
(``pyarrow.compute`` filters, ``Table.group_by``, ``Table.join`` = Acero); DuckDB over the same Parquet files would
add a SQL front end and a vectorised optimiser on top (expected to be at least as fast; not measured here).

For each scale factor 2^k (rows of every per-sequence table replicated with suffixed keys, as bench.py b3 does):
  * file sizes: SQLite (all tables + indexes) vs Parquet (zstd) of object_state, evaluation_record, fp_forensics,
    frame_state, match, prediction (the tables that carry ~all rows)
  * five queries of the Query & Cohorts tab, same semantics on both sides:
      q_population   cars beyond 30 m with > 5 lidar points (examples.py cars_far_lidar)
      q_recall_bins  recall by class and 10 m bin (examples.py recall_by_class_distance, gt_eval join)
      q_fp_cats      FP categories per model (examples.py fp_categories)
      q_cohort       recall of a cohort predicate (what cohort-eval does first: population + TP/FN join)
      q_matches_cost match statuses and mean distance per config (examples.py matches_cost, the slowest example)

    python -I -B tools/bench/proto_columnar_evidence.py <evidence.sqlite> [--steps 5] [--ws <workspace>]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import time
from typing import Any

import pyarrow as pa
import pyarrow.compute as _pc
import pyarrow.parquet as pq

pc: Any = _pc   # compute functions are generated at import time (not visible to the type checker)

HERE = os.path.dirname(os.path.abspath(__file__))
TABLES = ("object_state", "evaluation_record", "fp_forensics", "frame_state", "match", "prediction")

SQL = {
    "q_population": "SELECT seq_id, frame_index, gt_id, distance_m, lidar_points_in_gt_box FROM object_state "
                    "WHERE class = 'PassengerCar' AND distance_m > 30 AND lidar_points_in_gt_box > 5",
    "q_recall_bins": "SELECT o.class, CAST(o.distance_m / 10 AS INT) * 10 AS b, COUNT(*) AS n, "
                     "AVG(e.status = 'TP') AS recall FROM evaluation_record e JOIN object_state o "
                     "ON o.obj_key = e.obj_key WHERE e.status IN ('TP','FN') GROUP BY 1, 2",
    "q_fp_cats": "SELECT model_id, category, COUNT(*) AS n, AVG(score) AS s FROM fp_forensics GROUP BY 1, 2",
    "q_cohort": "SELECT COUNT(*), SUM(e.status = 'TP') FROM evaluation_record e JOIN object_state o "
                "ON o.obj_key = e.obj_key WHERE e.status IN ('TP','FN') AND o.distance_m > 30 AND o.class = 'PassengerCar'",
    "q_matches_cost": "SELECT match_config_id, model_id, status, COUNT(*), AVG(dist_m) FROM match GROUP BY 1, 2, 3",
}


def sqlite_to_table(conn: sqlite3.Connection, t: str) -> pa.Table:
    cur = conn.execute(f'SELECT * FROM "{t}"')
    names = [d[0] for d in cur.description]
    cols = list(zip(*cur.fetchall(), strict=False)) or [[] for _ in names]
    arrays = []
    for c in cols:
        try:
            arrays.append(pa.array(c))
        except (pa.ArrowInvalid, pa.ArrowTypeError):
            arrays.append(pa.array([None if v is None else str(v) for v in c]))
    return pa.table(dict(zip(names, arrays, strict=True)))


def arrow_queries(d: dict[str, pa.Table]) -> dict[str, float]:
    out = {}
    o, e, f = d["object_state"], d["evaluation_record"], d["fp_forensics"]
    t0 = time.perf_counter()
    m = pc.and_(pc.and_(pc.equal(o["class"], "PassengerCar"), pc.greater(o["distance_m"], 30)),
                pc.greater(o["lidar_points_in_gt_box"], 5))
    o.filter(m).select(["seq_id", "frame_index", "gt_id", "distance_m", "lidar_points_in_gt_box"])
    out["q_population"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    ev = e.filter(pc.is_in(e["status"], pa.array(["TP", "FN"]))).select(["obj_key", "status"])
    j = ev.join(o.select(["obj_key", "class", "distance_m"]), "obj_key")
    j = j.append_column("b", pc.multiply(pc.cast(pc.floor(pc.divide(j["distance_m"], 10.0)), pa.int64()), 10))
    j = j.append_column("tp", pc.cast(pc.equal(j["status"], "TP"), pa.int8()))
    j.group_by(["class", "b"]).aggregate([("tp", "count"), ("tp", "mean")])
    out["q_recall_bins"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    f.group_by(["model_id", "category"]).aggregate([("score", "count"), ("score", "mean")])
    out["q_fp_cats"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    oc = o.filter(pc.and_(pc.greater(o["distance_m"], 30), pc.equal(o["class"], "PassengerCar"))).select(["obj_key"])
    jj = ev.join(oc, "obj_key", join_type="inner")
    _ = (jj.num_rows, pc.sum(pc.cast(pc.equal(jj["status"], "TP"), pa.int64())))
    out["q_cohort"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    mt = d["match"]
    mt.group_by(["match_config_id", "model_id", "status"]).aggregate([("dist_m", "count"), ("dist_m", "mean")])
    out["q_matches_cost"] = time.perf_counter() - t0
    return {k: round(v * 1000, 1) for k, v in out.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--ws", default=os.path.dirname(os.path.dirname(HERE)))
    a = ap.parse_args()
    sys.path.insert(0, HERE)
    from bench import _replicate  # pyrefly: ignore[missing-import]
    tmp = tempfile.mkdtemp(prefix="bench_col_", dir=os.path.dirname(os.path.abspath(a.db)))
    db = os.path.join(tmp, "e.sqlite")
    shutil.copyfile(a.db, db)
    steps = []
    try:
        for k in range(a.steps + 1):
            if k:
                c = sqlite3.connect(db)
                _replicate(c, k)
                c.execute("VACUUM")
                c.close()
            conn = sqlite3.connect(db)
            frames = conn.execute("SELECT COUNT(*) FROM frame_state").fetchone()[0]
            sq = {}
            for name, sql in SQL.items():
                t0 = time.perf_counter()
                conn.execute(sql).fetchall()
                sq[name] = round((time.perf_counter() - t0) * 1000, 1)
            t0 = time.perf_counter()
            tables = {t: sqlite_to_table(conn, t) for t in TABLES}
            export_s = time.perf_counter() - t0
            conn.close()
            pq_bytes = 0
            for t, tbl in tables.items():
                p = os.path.join(tmp, f"{t}.parquet")
                pq.write_table(tbl, p, compression="zstd")
                pq_bytes += os.path.getsize(p)
            t0 = time.perf_counter()
            loaded = {t: pq.read_table(os.path.join(tmp, f"{t}.parquet")) for t in TABLES}
            pq_read_ms = round((time.perf_counter() - t0) * 1000, 1)
            aq = arrow_queries(loaded)
            row = {"factor": 2 ** k, "frames": frames, "object_rows": tables["object_state"].num_rows,
                   "eval_rows": tables["evaluation_record"].num_rows, "sqlite_bytes": os.path.getsize(db),
                   "parquet_bytes": pq_bytes, "parquet_read_all_ms": pq_read_ms, "export_s": round(export_s, 2),
                   "sqlite_ms": sq, "arrow_ms": aq,
                   "arrow_mem_mb": round(sum(t.nbytes for t in loaded.values()) / 2 ** 20, 1)}
            steps.append(row)
            print(json.dumps(row), file=sys.stderr, flush=True)
            del tables, loaded
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(json.dumps({"db": a.db, "pyarrow": pa.__version__, "duckdb": _have("duckdb"), "steps": steps}, indent=1))
    return 0


def _have(m: str) -> bool:
    try:
        __import__(m)
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    raise SystemExit(main())
