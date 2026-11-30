"""Scale benchmark of the workbench stack (W32 input): which part breaks first at production scale.

    .venv\\Scripts\\python.exe -I -B tools\\bench\\bench.py <scenario> [options]      (Windows dev box)
    .venv/bin/python -I -B /path/to/tools/bench/bench.py <scenario> --ws ~/gt_rw ...   (Linux / WSL clone)

Scenarios (each writes one JSON to --out, default tools/bench/results/<scenario>_<tag>.json):

  b1  frame switching per run (cold / warm / after a restart from the persistent tier) over HTTP, the Sensor
      Player's requests (tests/loomy_direct/perf_frame_switch.py, player mode)
  b2  sequence-wide operations (run summary, tracks, all studies, explain internals / signatures / clusters,
      trainprobe step summary) serial vs process pool, cold (no persistent tier) and after a restart (tier)
  b3  evidence store: materialise, SQLite size, example query + cohort-eval latency; row-replicated scale-up
  b4  run listing with many runs (manifest-only run directories): startup, /api/runs cold / warm, RSS
  b5  browser probe: prints how to run tests/loomy_direct/browser_frame_switch.js against an own backend
  b6  storage formats: frame JSON parse, point blobs (.bin) vs Arrow IPC / Parquet (pyarrow when importable)

Every backend instance runs on --port (default 8808, never 8765) with its own cache root (--cache-root, outside the
workspace: the cache refuses roots inside the repo) and is stopped at the end. Measured per scenario: wall time,
p50 / p95, RSS peak of the backend process tree, disk bytes, Server-Timing stages per route, guard level, errors.
Nothing in the product is changed; prototypes live in tools/bench/proto_*.py and are not wired into the product.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import contextlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any
from urllib.parse import quote

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchlib as BL  # pyrefly: ignore[missing-import]


def default_cache_root() -> str:
    base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "gt_workbench_bench")


def load_probe(ws: str):
    """frame_requests() of the existing backend-side probe (player mode), so B1 issues exactly its requests."""
    p = os.path.join(ws, "tests", "loomy_direct", "perf_frame_switch.py")
    spec = importlib.util.spec_from_file_location("perf_frame_switch", p)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {p}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_spec(s: str, default_dir: str) -> tuple[str, str, int | None]:
    """'<run>' | '<runs_dir>::<run>' | '...::<run>::<max_frames>'"""
    bits = s.split("::")
    if len(bits) == 1:
        return default_dir, bits[0], None
    return (os.path.abspath(bits[0]) if bits[0] else default_dir), bits[1], \
        (int(bits[2]) if len(bits) > 2 and bits[2] else None)


# ------------------------------------------------------------------------------------------------ B1


def _b1_pass(probe, pool: cf.ThreadPoolExecutor, run: str, seq: str, frames: list[int], name: str,
             client: BL.Client, b: BL.Backend) -> dict:
    """One forward pass over ``frames``: frame JSON first, then the rest of the switch's requests in parallel."""
    client.reset()
    assert b.sampler is not None
    b.sampler.mark()
    sw: list[float] = []
    t0 = time.perf_counter()
    for pos, i in enumerate(frames):
        nxt = frames[pos + 1] if pos + 1 < len(frames) else None
        ts = time.perf_counter()
        fj = client.get("frame", f"/api/runs/{quote(run)}/frames/{quote(seq)}/{i}?dist_thr=2&score_thr=0.3")
        fr = json.loads(fj) if fj else None
        reqs = probe.frame_requests(run, seq, i, nxt, fr)[1:]
        list(pool.map(lambda rq: client.get(*rq), reqs))
        sw.append((time.perf_counter() - ts) * 1000)
    out = {"wall_s": round(time.perf_counter() - t0, 2), "switch_ms": BL.dist(sw), "routes": client.report(),
           "mb": round(client.bytes / BL.MB, 1), "errors": client.errors[:10], "error_count": len(client.errors),
           "status": client.status, "rss_peak_mb": b.sampler.window_mb(), "guard": b.guard()}
    print(f"  b1 {run} {name}: p50 {out['switch_ms']['p50']} ms p95 {out['switch_ms']['p95']} ms "
          f"rss {out['rss_peak_mb']} MB", flush=True)
    return out


def b1(a) -> dict:
    probe = load_probe(a.ws)
    out: dict[str, Any] = {"scenario": "b1", "runs": []}
    for spec in a.runs:
        rdir, run, max_frames = run_spec(spec, a.runs_dir)
        cache = os.path.join(a.cache_root, f"b1_{run}")
        BL.wipe(cache)
        env = {"GTWB_DERIVED_PERSIST": "1"}
        res: dict[str, Any] = {"run": run, "runs_dir": rdir, "passes": {}}
        be = BL.Backend(a.ws, a.port, rdir, cache, env, log=a.log).start()
        res["startup_s"] = be.startup_s
        c = BL.Client("127.0.0.1", a.port)
        man = c.json("manifest", f"/api/runs/{quote(run)}/manifest") or {}
        seqs = [(s["id"], [f["index"] for f in s["frames"]]) for s in man.get("sequences", [])]
        if not seqs:
            be.stop()
            res["error"] = "no sequences (manifest missing?)"
            out["runs"].append(res)
            continue
        seq, frames = seqs[0]
        if max_frames:
            frames = frames[:max_frames]
        res.update(seq=seq, frames=len(frames), run_frames=sum(len(f) for _s, f in seqs),
                   run_bytes=BL.dir_bytes(os.path.join(rdir, run)))
        pool = cf.ThreadPoolExecutor(6)   # browsers use ~6 connections per host; keep-alive per worker thread
        res["passes"]["cold"] = _b1_pass(probe, pool, run, seq, frames, "cold", c, be)
        res["passes"]["warm"] = _b1_pass(probe, pool, run, seq, frames, "warm", c, be)
        time.sleep(3 + 0.15 * len(frames))   # write-behind drain of the persistent tier
        res["rss"] = be.stop()
        res["cache_bytes_after_cold"] = BL.dir_bytes(cache)
        be2 = BL.Backend(a.ws, a.port, rdir, cache, env, log=a.log).start()
        c2 = BL.Client("127.0.0.1", a.port)
        res["passes"]["restart_tier"] = _b1_pass(probe, pool, run, seq, frames, "restart_tier", c2, be2)
        res["rss_restart"] = be2.stop()
        pool.shutdown()
        out["runs"].append(res)
        if not a.keep_cache:
            BL.wipe(cache)
    return out


# ------------------------------------------------------------------------------------------------ B2


B2_OPS = ("summary", "tracks", "studies", "explain_internals", "explain_signatures", "explain_clusters")


def _b2_ops(c: BL.Client, run: str, seqs: list[str], ops: list[str], sampler) -> dict:
    r = quote(run)
    res: dict[str, Any] = {}
    for op in ops:
        c.reset()
        sampler.mark()
        t0 = time.perf_counter()
        extra: dict[str, Any] = {}
        if op == "summary":
            c.request(op, f"/api/runs/{r}/summary")
        elif op == "tracks":
            per = []
            for s in seqs:
                ts = time.perf_counter()
                c.request(op, f"/api/runs/{r}/tracks/{quote(s)}")
                per.append((time.perf_counter() - ts) * 1000)
            extra["per_seq_ms"] = BL.dist(per)
        elif op == "studies":
            _st, body, _ = c.request(op, "/api/x/insights/run", "POST", {"run": run})
            with contextlib.suppress(Exception):
                doc = json.loads(body or b"{}")
                rows = sorted(((x.get("ms") or 0, x.get("study_id"), x.get("status")) for x in doc.get("results", [])),
                              reverse=True)
                extra["slowest_studies"] = [{"id": i, "ms": m, "status": s} for m, i, s in rows[:6]]
                extra["n_studies"] = len(rows)
                extra["status_counts"] = {k: sum(1 for x in rows if x[2] == k) for k in {x[2] for x in rows}}
                extra["persisted"] = doc.get("persisted")
        elif op == "explain_internals":
            c.request(op, f"/api/x/explain/runs/{r}/internals")
        elif op == "explain_signatures":
            _st, body, _ = c.request(op, f"/api/x/explain/runs/{r}/signatures")
            with contextlib.suppress(Exception):
                doc = json.loads(body or b"{}")
                extra.update(n=doc.get("n"), truncated=doc.get("truncated"), compute_s=doc.get("compute_s"))
        elif op == "explain_clusters":
            c.request(op, f"/api/x/explain/runs/{r}/fp-clusters")
        wall = (time.perf_counter() - t0) * 1000
        rep = c.report().get(op, {})
        res[op] = {"wall_ms": round(wall, 1), "stages_ms": rep.get("stages_mean_ms"), "n_requests": rep.get("n"),
                   "mb": round(c.bytes / BL.MB, 2), "status": c.status, "errors": c.errors[:3],
                   "rss_peak_mb": sampler.window_mb(), **extra}
        print(f"  b2 {run} {op}: {round(wall / 1000, 2)} s rss {sampler.window_mb()} MB status {c.status}", flush=True)
    return res


def b2(a) -> dict:
    out: dict[str, Any] = {"scenario": "b2", "runs": []}
    ops = a.ops or list(B2_OPS)
    for spec in a.runs:
        rdir, run, _mf = run_spec(spec, a.runs_dir)
        with open(os.path.join(rdir, run, "manifest.json"), encoding="utf-8") as f:
            man = json.load(f)
        seqs = [s["id"] for s in man["sequences"]]
        nfr = sum(len(s["frames"]) for s in man["sequences"])
        res: dict[str, Any] = {"run": run, "frames": nfr, "sequences": len(seqs), "configs": {}}
        for w in a.workers:
            env = {"GTWB_DERIVED_PERSIST": "0", "GTWB_SERVER_PROCESS_WORKERS": w, "GTWB_STUDIES_WORKERS": w,
                   "GTWB_EVIDENCE_WORKERS": w}
            cache = os.path.join(a.cache_root, f"b2_{run}_w{w}")
            BL.wipe(cache)
            be = BL.Backend(a.ws, a.port, rdir, cache, env, log=a.log).start()
            c = BL.Client("127.0.0.1", a.port, timeout=3600)
            r = _b2_ops(c, run, seqs, ops, be.sampler)
            r["_guard"] = be.guard()
            r["_rss"] = be.stop()
            res["configs"][f"cold_w{w}"] = r
            BL.wipe(cache)
        if a.tier:
            env = {"GTWB_DERIVED_PERSIST": "1", "GTWB_SERVER_PROCESS_WORKERS": a.workers[0],
                   "GTWB_STUDIES_WORKERS": a.workers[0]}
            cache = os.path.join(a.cache_root, f"b2_{run}_tier")
            BL.wipe(cache)
            tops = [o for o in ops if o in ("studies", "explain_internals", "explain_signatures")]
            be = BL.Backend(a.ws, a.port, rdir, cache, env, log=a.log).start()
            _b2_ops(BL.Client("127.0.0.1", a.port, timeout=3600), run, seqs, tops, be.sampler)
            time.sleep(5)
            be.stop()
            be = BL.Backend(a.ws, a.port, rdir, cache, env, log=a.log).start()
            r = _b2_ops(BL.Client("127.0.0.1", a.port, timeout=3600), run, seqs, tops, be.sampler)
            r["_rss"] = be.stop()
            r["_tier_bytes"] = BL.dir_bytes(cache)
            res["configs"]["restart_tier"] = r
            BL.wipe(cache)
        if a.trainprobe:
            res["trainprobe_step_summary"] = _child(a, ["_trainprobe", "--run-path", os.path.join(rdir, run)])
        out["runs"].append(res)
    return out


def _child(a, args: list[str], env: dict | None = None) -> dict:
    """Run a bench child in a fresh interpreter of the workspace venv; RSS of its tree is sampled."""
    cmd = [BL.venv_python(a.ws), "-I", "-B", os.path.abspath(__file__), *args, "--ws", a.ws]
    e = dict(os.environ)
    e.update({k: str(v) for k, v in (env or {}).items()})
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=e, cwd=a.ws)
    s = BL.RssSampler(p.pid)
    so, se = p.communicate()
    rss = s.stop()
    r: dict[str, Any]
    try:
        r = json.loads(so.decode() or "{}")
    except ValueError:
        r = {"error": "bad child output", "stdout": so.decode()[-800:]}
    if p.returncode:
        r["returncode"] = p.returncode
        r["stderr"] = se.decode(errors="replace")[-1500:]
    r["child_wall_s"] = round(time.perf_counter() - t0, 2)
    r["child_rss_peak_mb"] = rss["max_mb"]
    return r


def _import_backend(ws: str) -> None:
    sys.path.insert(0, os.path.join(ws, "backend"))
    os.environ.setdefault("GTWB_DERIVED_PERSIST", "0")


def child_trainprobe(a) -> dict:
    _import_backend(a.ws)
    from gtdebug_backend import stages as ST  # pyrefly: ignore
    from gtdebug_backend.hypotheses import Params  # pyrefly: ignore
    from gtdebug_backend.store import Run  # pyrefly: ignore
    from gtdebug_backend.trainprobe.aggregate import step_summary  # pyrefly: ignore
    run = Run(a.run_path, os.path.basename(a.run_path))
    with ST.recording() as rec:
        t0 = time.perf_counter()
        s = step_summary(run, Params())
        ms = (time.perf_counter() - t0) * 1000
    return {"wall_ms": round(ms, 1), "stages_ms": {x["name"]: round(x["dur"], 1) for x in rec.merged()},
            "keys": sorted(s)[:12] if isinstance(s, dict) else None}


# ------------------------------------------------------------------------------------------------ B3


def b3(a) -> dict:
    ev = os.path.join(a.scratch, "bench_evidence")
    os.makedirs(ev, exist_ok=True)
    out: dict[str, Any] = {"scenario": "b3", "evidence_dir": ev, "datasets": []}
    for spec in a.runs:
        rdir, run, _mf = run_spec(spec, a.runs_dir)
        for w in a.workers:
            dv = f"bench_{run}_w{w}"
            with contextlib.suppress(FileNotFoundError):
                shutil.rmtree(os.path.join(ev, dv))
            cmd = [BL.venv_python(a.ws), "-I", "-B", os.path.join(a.ws, "backend", "gtdebug_backend", "evidence",
                   "__main__.py"), "--evidence-dir", ev, "--json", "materialize", "--runs", run, "--runs-dir", rdir,
                   "--dataset-version", dv] + (["--signatures"] if a.signatures else [])
            env = dict(os.environ, GTWB_EVIDENCE_WORKERS=str(w), GTWB_SERVER_PROCESS_WORKERS=str(w),
                       GTWB_STUDIES_WORKERS=str(w), GTWB_DERIVED_PERSIST="0")
            t0 = time.perf_counter()
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, cwd=a.ws)
            s = BL.RssSampler(p.pid)
            so, se = p.communicate()
            rss = s.stop()
            wall = time.perf_counter() - t0
            rep: dict[str, Any]
            try:
                rep = json.loads(so.decode())
            except ValueError:
                rep = {"error": se.decode(errors="replace")[-1500:]}
            db = os.path.join(ev, dv, "evidence.sqlite")
            d = {"run": run, "workers": w, "dataset_version": dv, "materialize_s": round(wall, 2),
                 "rss_peak_mb": rss["max_mb"], "returncode": p.returncode,
                 "db_bytes": os.path.getsize(db) if os.path.isfile(db) else None,
                 "dir_bytes": BL.dir_bytes(os.path.join(ev, dv)), "tables": rep.get("tables"),
                 "stages": [{k: s_.get(k) for k in ("stage", "status", "rows", "seconds", "elapsed_s", "ms") if k in s_}
                            for s_ in rep.get("stages", [])][:40],
                 "error": rep.get("error")}
            print(f"  b3 materialise {run} w{w}: {d['materialize_s']} s db {d['db_bytes']} rss {d['rss_peak_mb']} MB",
                  flush=True)
            if p.returncode == 0 and w == a.workers[-1]:
                d["queries"] = _child(a, ["_evq", "--db", db, "--steps", str(a.scaleup)])
            out["datasets"].append(d)
    return out


def _replicate(conn, k: int) -> None:
    """Double every per-sequence table: copy of all rows with seq_id and TEXT *_key columns suffixed '~k'."""
    tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    info = {t: conn.execute(f'PRAGMA table_info("{t}")').fetchall() for t in tables}
    # integer surrogate keys (obj_key, pred_key, eval_key): one offset per key name, shared by every table
    offset: dict[str, int] = {}
    for t, cols in info.items():
        for c in cols:
            if c[1].endswith("_key") and "INT" in (c[2] or "").upper():
                mx = conn.execute(f'SELECT MAX("{c[1]}") FROM "{t}"').fetchone()[0] or 0
                offset[c[1]] = max(offset.get(c[1], 0), int(mx) + 1)
    for t in tables:
        cols = info[t]
        names = [c[1] for c in cols]
        if "seq_id" not in names:
            continue
        sel = []
        for c in cols:
            n, typ = c[1], (c[2] or "").upper()
            if n == "seq_id" or (n.endswith("_key") and "TEXT" in typ):
                sel.append(f"\"{n}\" || '~{k}'")
            elif n in offset:
                sel.append(f'"{n}" + {offset[n]}')
            else:
                sel.append(f'"{n}"')
        cl = ", ".join(f'"{n}"' for n in names)
        conn.execute(f'INSERT INTO "{t}" ({cl}) SELECT {", ".join(sel)} FROM "{t}"')
    conn.commit()


def child_evidence_queries(a) -> dict:
    """Example queries + cohort-eval on a copy of the DB, then after each row doubling (scale-up)."""
    import sqlite3
    _import_backend(a.ws)
    from gtdebug_backend.evidence.analysis import EvidenceAnalysis  # pyrefly: ignore
    from gtdebug_backend.evidence.examples import EXAMPLES  # pyrefly: ignore
    from gtdebug_backend.evidence.stores import ReadOnlySQLQueryEngine  # pyrefly: ignore
    tmp = tempfile.mkdtemp(prefix="bench_evq_", dir=os.path.dirname(a.db))
    db = os.path.join(tmp, "evidence.sqlite")
    shutil.copyfile(a.db, db)
    steps: list[dict] = []
    try:
        for k in range(a.steps + 1):
            if k:
                conn = sqlite3.connect(db)
                t0 = time.perf_counter()
                _replicate(conn, k)
                conn.close()
                rep_s = time.perf_counter() - t0
            else:
                rep_s = 0.0
            conn = sqlite3.connect(db)
            counts = {t: conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
                      for t in ("frame_state", "object_state", "prediction", "evaluation_record", "fp_forensics")}
            conn.close()
            q = ReadOnlySQLQueryEngine(db, max_limit=5_000_000, default_timeout_s=60.0)
            ex: dict[str, Any] = {}
            for e in EXAMPLES:
                t0 = time.perf_counter()
                try:
                    r = q.execute(e["sql"], limit=50_000, timeout_s=60.0)
                    ex[e["id"]] = {"ms": round((time.perf_counter() - t0) * 1000, 1), "rows": len(r.rows)}
                except Exception as err:
                    ex[e["id"]] = {"ms": round((time.perf_counter() - t0) * 1000, 1), "error": str(err)[:160]}
            ce: dict[str, Any] = {}
            an = EvidenceAnalysis(q, timeout_s=60.0)
            model = q.execute("SELECT model_id FROM model ORDER BY model_id LIMIT 1").rows[0][0]
            for e in [x for x in EXAMPLES if x.get("where")][:6]:
                t0 = time.perf_counter()
                try:
                    r = an.cohort_eval(e["where"], [model], None, "auto", None)
                    ce[e["id"]] = {"ms": round((time.perf_counter() - t0) * 1000, 1),
                                   "population": r["population"]["size"]}
                except Exception as err:
                    ce[e["id"]] = {"ms": round((time.perf_counter() - t0) * 1000, 1), "error": str(err)[:160]}
            qms = [v["ms"] for v in ex.values()]
            cms = [v["ms"] for v in ce.values()]
            steps.append({"factor": 2 ** k, "replicate_s": round(rep_s, 2), "db_bytes": os.path.getsize(db),
                          "rows": counts, "query_ms": BL.dist(qms), "cohort_eval_ms": BL.dist(cms),
                          "queries": ex, "cohort_eval": ce})
            print(f"  evq x{2 ** k}: frames {counts['frame_state']} db {os.path.getsize(db) // BL.MB} MB "
                  f"query p95 {BL.pct(qms, 0.95)} ms cohort p95 {BL.pct(cms, 0.95)} ms", file=sys.stderr, flush=True)
            if (BL.pct(cms, 0.95) or 0) > 60_000:
                break
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return {"steps": steps}


# ------------------------------------------------------------------------------------------------ B4


def b4(a) -> dict:
    src_dir, src_run, _ = run_spec(a.runs[0], a.runs_dir)
    man = os.path.join(src_dir, src_run, "manifest.json")
    root = os.path.join(a.scratch, "bench_many_runs")
    out: dict[str, Any] = {"scenario": "b4", "manifest_from": man, "manifest_bytes": os.path.getsize(man), "counts": []}
    for n in a.counts:
        shutil.rmtree(root, ignore_errors=True)
        os.makedirs(root)
        t0 = time.perf_counter()
        for i in range(n):
            d = os.path.join(root, f"run_{i:05d}")
            os.makedirs(d)
            shutil.copyfile(man, os.path.join(d, "manifest.json"))
        gen_s = time.perf_counter() - t0
        cache = os.path.join(a.cache_root, "b4")
        BL.wipe(cache)
        be = BL.Backend(a.ws, a.port, root, cache, {"GTWB_DERIVED_PERSIST": "0"}, log=a.log).start()
        c = BL.Client("127.0.0.1", a.port, timeout=600)
        lat = []
        for _ in range(4):
            t0 = time.perf_counter()
            rows = c.json("runs", "/api/runs")
            lat.append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        c.json("resources", "/api/x/resources/status")
        res_ms = (time.perf_counter() - t0) * 1000
        d = {"runs": n, "generate_s": round(gen_s, 2), "startup_s": be.startup_s, "api_runs_cold_ms": round(lat[0], 1),
             "api_runs_warm_ms": BL.dist(lat[1:]), "rows": len(rows or []), "resources_status_ms": round(res_ms, 1),
             "stages": c.report().get("runs", {}).get("stages_mean_ms"), "rss_mb": be.sampler.window_mb() if be.sampler else None,
             "errors": c.errors[:3], "guard": be.guard()}
        be.stop()
        BL.wipe(cache)
        out["counts"].append(d)
        print(f"  b4 {n} runs: startup {d['startup_s']} s /api/runs cold {d['api_runs_cold_ms']} ms warm p50 "
              f"{d['api_runs_warm_ms']['p50']} ms rss {d['rss_mb']} MB", flush=True)
    shutil.rmtree(root, ignore_errors=True)
    return out


# ------------------------------------------------------------------------------------------------ B5


def b5(a) -> dict:
    rdir, run, _ = run_spec(a.runs[0], a.runs_dir)
    msg = f"""B5 (browser) is driven from a browser, not from here:
  1. start an own backend:   bench.py b5 --hold --runs {a.runs[0]} --port {a.port}
  2. open http://127.0.0.1:{a.port}/#/player?run={run}&seq=<seq>&frame=0 in Chrome / the browser pane
  3. paste tests/loomy_direct/browser_frame_switch.js into the console and run
       await frameSwitchProbe({{run: '{run}', seq: '<seq>', tabs: ['player']}})
  4. save the returned JSON as tools/bench/results/b5_<tag>.json (switch p50 / p95, JS heap, aborted fetches)"""
    print(msg)
    if a.hold:
        cache = os.path.join(a.cache_root, "b5")
        be = BL.Backend(a.ws, a.port, rdir, cache, {}, log=a.log).start()
        print(f"backend on {a.port} (pid {be.proc.pid if be.proc else '?'}); Ctrl+C stops it", flush=True)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
        be.stop()
    return {"scenario": "b5", "instructions": msg}


# ------------------------------------------------------------------------------------------------ B6


def b6(a) -> dict:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import proto_formats  # pyrefly: ignore[missing-import]
    out: dict[str, Any] = {"scenario": "b6", "runs": []}
    for spec in a.runs:
        rdir, run, mf = run_spec(spec, a.runs_dir)
        out["runs"].append(proto_formats.measure_run(os.path.join(rdir, run), max_frames=mf or 20,
                                                     scratch=os.path.join(a.scratch, "bench_formats")))
    return out


# ------------------------------------------------------------------------------------------------ main


def _platform_tag() -> str:
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/version", encoding="utf-8") as f:
                return "wsl" if "microsoft" in f.read().lower() else "linux"
        except OSError:
            return "linux"
    return "win"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenario", choices=["b1", "b2", "b3", "b4", "b5", "b6", "_trainprobe", "_evq"])
    ap.add_argument("--ws", default=BL.DEFAULT_WS, help="workspace whose backend / venv is measured")
    ap.add_argument("--runs-dir", default=None, help="default runs dir (default <ws>/artifacts/runs)")
    ap.add_argument("--runs", nargs="*", default=["synth_real"],
                    help="run specs: <run> | <runs_dir>::<run>[::<max_frames>]")
    ap.add_argument("--port", type=int, default=8808)
    ap.add_argument("--cache-root", default=default_cache_root())
    ap.add_argument("--scratch", default=None, help="generated data (default <ws>/artifacts/bench_scratch)")
    ap.add_argument("--workers", nargs="*", default=None, help="process workers to compare (b2 / b3)")
    ap.add_argument("--ops", nargs="*", default=None, help=f"b2 operations (default {' '.join(B2_OPS)})")
    ap.add_argument("--tier", action="store_true", help="b2: also measure studies / explain after a restart (tier)")
    ap.add_argument("--trainprobe", action="store_true", help="b2: also the trainprobe step summary (in-process)")
    ap.add_argument("--signatures", action="store_true", help="b3: materialise fp_signature too")
    ap.add_argument("--scaleup", type=int, default=4, help="b3: row doublings of the evidence DB (2^k x)")
    ap.add_argument("--counts", nargs="*", type=int, default=[10, 100, 1000], help="b4: run counts")
    ap.add_argument("--hold", action="store_true", help="b5: keep a backend running")
    ap.add_argument("--keep-cache", action="store_true")
    ap.add_argument("--tag", default=_platform_tag())
    ap.add_argument("--out", default=None)
    ap.add_argument("--run-path", default=None)
    ap.add_argument("--db", default=None)
    ap.add_argument("--steps", type=int, default=4)
    a = ap.parse_args(argv)
    if a.port == BL.FORBIDDEN_PORT:
        raise SystemExit("never 8765: start an own backend on another port")
    a.ws = os.path.abspath(a.ws)
    a.runs_dir = a.runs_dir or os.path.join(a.ws, "artifacts", "runs")
    a.scratch = a.scratch or os.path.join(a.ws, "artifacts", "bench_scratch")
    a.workers = [int(x) for x in (a.workers or ["1"])]
    a.log = os.path.join(a.scratch, "backend.log")
    os.makedirs(a.scratch, exist_ok=True)
    if a.scenario == "_trainprobe":
        print(json.dumps(child_trainprobe(a)))
        return 0
    if a.scenario == "_evq":
        print(json.dumps(child_evidence_queries(a)))
        return 0
    t0 = time.perf_counter()
    res = {"b1": b1, "b2": b2, "b3": b3, "b4": b4, "b5": b5, "b6": b6}[a.scenario](a)
    res.update(machine=BL.machine(), tag=a.tag, ws=a.ws, wall_s=round(time.perf_counter() - t0, 1),
               argv=sys.argv[1:], when=time.strftime("%Y-%m-%d %H:%M:%S"))
    out = a.out or os.path.join(BL.HERE, "results", f"{a.scenario}_{a.tag}.json")
    BL.write_json(out, res)
    print(f"wrote {out} ({res['wall_s']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
