"""Scale script (card S1.10, DR-26): not part of the default test run (the name does not start with ``test_``).

Makes a synthetic store of N recordings (default 40 frames, 50 objects per frame) with the real build, in two shards that
are combined, then compacts it, and prints the time and the peak memory of every step: build (each shard), combine,
views over the per-recording files and one question with 5 joins, compact, views and the question again over the compact
copy. Every step runs in its own process, so its peak memory is its own.

    python tests/scale.py                       # N = 100 and 1000, workers auto
    python tests/scale.py --n 100 --workers 4 --keep scale_store
    python tests/scale.py --n 1000 --json result.json

Needs only sensor_state on the Python path (PYTHONPATH=<module>/src) and about 1 GB of free disk space for N = 1000.
M-41 (a typical question within 5 s) is checked on the compact copy and the script exits with 1 when it does not hold.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

QUESTION = """
SELECT count(*) AS objects, count(DISTINCT o.frame_key) AS frames, avg(l.lidar_points) AS lidar_points_mean,
       sum(CASE WHEN r.radar_status = 'ok' THEN 1 ELSE 0 END) AS radar_ok
FROM object o
JOIN object_motion m USING (object_key)
JOIN object_radar r USING (object_key)
JOIN object_lidar l USING (object_key)
JOIN object_camera c USING (object_key)
JOIN object_history h USING (object_key)
JOIN frame f ON f.frame_key = o.frame_key
WHERE o.kind = 'object'
"""
FIVE_JOINS = 5
LIMIT_S = 5.0


def _peak_mb() -> float | None:
    from sensor_state.runtime.resources import peak_memory_mb

    return peak_memory_mb()


def _step(name: str, store: str, args: argparse.Namespace) -> dict[str, Any]:
    """One step in this process: returns what it measured."""
    import sensor_state

    t0 = time.perf_counter()
    out: dict[str, Any] = {}
    if name == "build":
        res = sensor_state.build(out=store, reader="synthetic", data=f"scale:{args.recordings}:{args.frames}:{args.objects}",
                                 shard=args.shard, overrides=[f"build.workers={args.workers}"])
        out = {"exit_code": res.exit_code, "recordings": res.result.get("recordings"), "frames": res.result.get("frames"),
               "workers": res.result.get("workers"), "peak_worker_mb": res.result.get("peak_worker_mb"),
               "dataset_version": res.result.get("dataset_version")}
    elif name == "combine":
        versions = [e["id"] for e in sensor_state.store.manifest.catalog_entries(sensor_state.store.open_existing(store), "dataset")]
        res = sensor_state.combine(store=store, versions=versions)
        out = {"exit_code": res.exit_code, "dataset_version": res.result.get("dataset_version"), "recordings": res.result.get("recordings")}
    elif name == "compact":
        res = sensor_state.compact(store=store, target_mb=args.target_mb, force=True)
        out = {"exit_code": res.exit_code, "files": {t: v["files"] for t, v in res.result["tables"].items()}, "bytes": res.result["bytes"]}
    elif name == "query":
        import duckdb

        v = sensor_state.views(store=store, per_recording=args.per_recording)
        t_views = time.perf_counter()
        con = duckdb.connect()
        for stmt in v.result["statements"].values():
            con.execute(stmt)
        t_created = time.perf_counter()
        rows = con.execute(QUESTION).fetchall()
        t_asked = time.perf_counter()
        con.execute(QUESTION).fetchall()
        t_again = time.perf_counter()
        out = {"exit_code": v.exit_code, "compact": v.result["compact"], "write_views_s": round(t_views - t0, 3),
               "create_views_s": round(t_created - t_views, 3), "question_s": round(t_asked - t_created, 3),
               "question_again_s": round(t_again - t_asked, 3), "answer": rows[0], "joins": FIVE_JOINS}
    else:
        raise SystemExit(f"unknown step {name}")
    out["seconds"] = round(time.perf_counter() - t0, 3)
    out["peak_mb"] = _peak_mb()
    return out


def _run(name: str, store: Path, *extra: str) -> dict[str, Any]:
    p = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--step", name, "--store", str(store), *extra],
                       capture_output=True, text=True, check=False)
    lines = [x for x in p.stdout.splitlines() if x.startswith("{")]
    if p.returncode != 0 or not lines:
        raise SystemExit(f"step {name} failed:\n{p.stdout}\n{p.stderr}")
    return json.loads(lines[-1])


def _line(label: str, r: dict[str, Any], extra: str = "") -> None:
    mem = f"{r['peak_mb']:8.0f} MB" if r.get("peak_mb") else "     n/a   "
    print(f"  {label:<34}{r['seconds']:9.2f} s  peak {mem}  {extra}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, nargs="+", default=[100, 1000], help="numbers of recordings")
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--objects", type=int, default=50)
    ap.add_argument("--workers", default="auto", help="build workers: a number or auto")
    ap.add_argument("--target-mb", dest="target_mb", type=float, default=256.0)
    ap.add_argument("--keep", metavar="DIR", help="work in this folder and keep it (default: a temporary folder, removed at the end)")
    ap.add_argument("--json", metavar="FILE", help="also write all numbers to this file")
    ap.add_argument("--step", help=argparse.SUPPRESS)
    ap.add_argument("--store", help=argparse.SUPPRESS)
    ap.add_argument("--shard", help=argparse.SUPPRESS)
    ap.add_argument("--recordings", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--per-recording", dest="per_recording", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.step:
        args.workers = 0 if str(args.workers) == "auto" else int(args.workers)
        print(json.dumps(_step(args.step, args.store, args), default=str))
        return 0
    workers = "0" if args.workers == "auto" else str(int(args.workers))
    report: dict[str, Any] = {}
    failed = False
    for n in args.n:
        root = Path(args.keep) / f"n{n}" if args.keep else Path(tempfile.mkdtemp(prefix="sensor_state_scale_"))
        store = root / "store"
        root.mkdir(parents=True, exist_ok=True)
        print(f"\nN = {n} recordings x {args.frames} frames x {args.objects} objects ({n * args.frames * args.objects:,} object rows)", flush=True)
        common = ["--recordings", str(n), "--frames", str(args.frames), "--objects", str(args.objects), "--workers", workers]
        steps: dict[str, Any] = {}
        for i in range(2):
            r = _run("build", store, *common, "--shard", f"{i}/2")
            steps[f"build shard {i}/2"] = r
            _line(f"build shard {i}/2", r, f"{r['recordings']} recordings, {r['frames']} frames, {r['workers']} workers, worker peak {r['peak_worker_mb']} MB")
        steps["combine"] = r = _run("combine", store)
        _line("combine 2 shards", r, f"{r['recordings']} recordings")
        steps["views+question, per recording"] = r = _run("query", store, *common, "--per-recording")
        _line("views + question, per recording", r, f"write {r['write_views_s']} s, create {r['create_views_s']} s, question {r['question_s']} s")
        steps["compact"] = r = _run("compact", store, *common, "--target-mb", str(args.target_mb))
        _line("compact", r, f"{sum(r['files'].values())} files, {r['bytes'] / 1e6:.0f} MB")
        steps["views+question, compact"] = r = _run("query", store, *common)
        _line("views + question, compact", r, f"write {r['write_views_s']} s, create {r['create_views_s']} s, question {r['question_s']} s (again {r['question_again_s']} s)")
        if not r["compact"] or r["question_s"] > LIMIT_S:
            print(f"  M-41 NOT met: compact copy used = {r['compact']}, question {r['question_s']} s (limit {LIMIT_S} s)")
            failed = True
        else:
            print(f"  M-41 met: question with {FIVE_JOINS} joins in {r['question_s']} s (limit {LIMIT_S} s)")
        report[str(n)] = steps
        if not args.keep:
            shutil.rmtree(root, ignore_errors=True)
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
