"""S8 workbench smoke at scale: start the backend on a free loopback port (backend/run_backend.py, startup.py port
logic with --no-port-auto), open real bundles over HTTP, run the frame-switch probe
(tests/loomy_direct/perf_frame_switch.py), sample Server-Timing stage breakdowns and the backend RSS, check the guard
level, stop the backend. No torch: also runs in --dry-run on bundles already in artifacts/runs."""
from __future__ import annotations

import itertools
import statistics
import threading
from pathlib import Path
from urllib.parse import quote

from .. import bundles as B
from .. import proc
from ..core import FAIL, INFO, PASS, SKIP, WARN, Runner, StageCtx
from ..env import WS, backend_python, free_port, header, http, is_inside, parse_server_timing, pid_on_port, wait_http
from .common import last_json, opt

PREFERRED_OWN = ("explain_fp32", "cap_detailed", "recorder", "patches", "explain_1v5r", "cap_standard")
PREFERRED_EXISTING = ("real_dyo_gt_tiny_test", "real_dyo_gt_test", "synthetic_explain", "synth_real")


def pick_runs(r: Runner, limit: int = 3) -> tuple[Path | None, list[str]]:
    """(runs dir, run names): this run's captures when there are any, else bundles already in artifacts/runs."""
    own = r.shared.get("bundles") or {}
    names = [n for n in PREFERRED_OWN if n in own and (Path(own[n]) / "manifest.json").is_file()]
    if names:
        return Path(own[names[0]]).parent, names[:limit]
    runs = WS / "artifacts" / "runs"
    names = [n for n in PREFERRED_EXISTING if (runs / n / "manifest.json").is_file()]
    return (runs, names[:limit]) if names else (None, [])


def _rss_watch(pid: int, samples: list[float], stop: threading.Event) -> None:
    while not stop.is_set():
        v = proc.rss_mb(pid)
        if v is not None:
            samples.append(v)
        stop.wait(1.0)


def _fp_per_hour(summary: dict, man: dict) -> dict:
    tot = (summary or {}).get("totals") or {}
    n = len(B.frame_refs(man))
    ts = sorted(int(f.get("timestamp_ns") or 0) for s in man.get("sequences", []) for f in s.get("frames", [])
                if f.get("timestamp_ns"))
    dts = [(b - a) / 1e9 for a, b in itertools.pairwise(ts) if 0 < b - a < 10e9]
    med = statistics.median(dts) if dts else None
    fp = tot.get("fp")
    out = {"fp": fp, "frames": n, "fp_per_frame": round(fp / n, 3) if fp is not None and n else None,
           "dt_median_s": round(med, 3) if med else None}
    if out["fp_per_frame"] is not None:
        out["fp_per_h_at_15hz"] = round(out["fp_per_frame"] * 15 * 3600)
        if med:
            out["fp_per_h_recorded_rate"] = round(out["fp_per_frame"] / med * 3600)
    return out


def s8_workbench(sc: StageCtx) -> None:
    r = sc.runner
    runs_dir, names = pick_runs(r)
    if runs_dir is None:
        sc.check("bundles", "bundles to open", SKIP, None, detail="no capture of this run and none in artifacts/runs")
        return
    sc.number("runs", names)
    port = free_port()
    out = Path(r.out_dir) / "backend"
    env = r.child_env()
    env.pop("PYTHONPATH", None)
    if not is_inside(out, WS):
        env["GTWB_CACHE_ROOT"] = str(out / "cache")       # the backend's derived / persistent tier stays under --out
    cmd = [backend_python(), "-I", "-B", str(WS / "backend" / "run_backend.py"), "--host", "127.0.0.1", "--port",
           str(port), "--no-port-auto", "--runs-dir", str(runs_dir), "--sessions-dir", str(out / "sessions")]
    log = r.log_path("S8_backend")
    sc.result.logs.append(log)
    p = proc.start(cmd, log_path=log, cwd=str(WS), env=env, registry=r.registry)
    base = f"http://127.0.0.1:{port}"
    samples: list[float] = []
    stop = threading.Event()
    try:
        ok, secs = wait_http(base + "/api/health", timeout_s=180, alive=lambda: p.poll() is None,
                             cancelled=sc.cancelled)
        sc.ok("backend_start", f"backend starts on a free port ({port}, --no-port-auto)", ok, value=f"{secs:.1f} s",
              blocks=True, detail="" if ok else proc.tail_file(log, 20))
        if not ok:
            return
        threading.Thread(target=_rss_watch, args=(pid_on_port(port) or p.pid, samples, stop), daemon=True).start()
        _st, _h, runs, _ms = http("GET", base + "/api/runs")
        listed = {x.get("run_id") for x in runs} if isinstance(runs, list) else set(
            x.get("run_id") for x in (runs or {}).get("runs", []))
        sc.ok("runs_listed", "the bundles are listed by /api/runs", all(n in listed for n in names),
              value=f"{len(listed)} runs listed", blocks=True)
        timing: dict[str, float] = {}
        for name in names:
            _open_run(sc, base, runs_dir / name, timing)
            if sc.cancelled():
                return
            _frame_switch(sc, port, name)
        sc.number("server_timing_ms", {k: round(v, 1) for k, v in sorted(timing.items(), key=lambda kv: -kv[1])[:8]})
        sc.check("server_timing", "Server-Timing stage breakdown (summed over the probed requests)",
                 PASS if timing else WARN, {k: round(v) for k, v in sorted(timing.items(), key=lambda kv: -kv[1])[:6]})
        _st, _h, health, _ms = http("GET", base + "/api/health")
        level = ((health or {}).get("guard") or {}).get("level") if isinstance(health, dict) else None
        sc.ok("guard_level", "memory / hang guard level stays ok after the probe", level == "ok", value=level,
              fail_status=WARN)
        stop.set()
        if samples:
            budget = _ram_budget(r)
            limit = budget + 2048 if budget else float(opt(r, "rss_limit_mb") or 8192)
            sc.number("rss_mb", {"start": samples[0], "max": max(samples), "end": samples[-1]})
            sc.ok("rss_bounded", "backend RSS bounded (RAM budget + 2 GB)", max(samples) <= limit,
                  value=f"max {max(samples):.0f} MB, end {samples[-1]:.0f} MB", criterion=f"<= {limit:.0f} MB",
                  fail_status=WARN)
        else:
            sc.check("rss_bounded", "backend RSS", SKIP, None, detail="RSS not readable on this platform")
    finally:
        stop.set()
        proc.terminate(p)
        r.registry.discard(p)
        sc.check("backend_stopped", "backend stopped", PASS if p.poll() is not None else FAIL, p.poll())


def _ram_budget(r: Runner) -> float | None:
    recs = (r.shared.get("hardware") or {}).get("recommendations") or {}
    v = (recs.get("resources.ram.max_mb") or {}).get("value")
    return float(v) if isinstance(v, (int, float)) else None


def _open_run(sc: StageCtx, base: str, run_dir: Path, timing: dict[str, float]) -> None:
    name = run_dir.name
    man = B.manifest(run_dir)
    q = quote(name)
    st, h, _m, _ms = http("GET", f"{base}/api/runs/{q}/manifest")
    _acc(timing, h)
    st2, h2, summ, ms2 = http("GET", f"{base}/api/runs/{q}/summary?dist_thr=2&score_thr=0.3", timeout=600)
    _acc(timing, h2)
    refs = B.frame_refs(man)
    codes = []
    for seq, i in refs[:1] + refs[len(refs) // 2: len(refs) // 2 + 1] + refs[-1:]:
        s3, h3, _f, _ms = http("GET", f"{base}/api/runs/{q}/frames/{quote(seq)}/{i}?dist_thr=2&score_thr=0.3")
        _acc(timing, h3)
        codes.append(s3)
    ok = st == 200 and st2 == 200 and all(c == 200 for c in codes)
    sc.ok(f"open_{name}", f"{name}: manifest, summary, frames over HTTP", ok,
          value=f"manifest {st}, summary {st2} ({ms2:.0f} ms), frames {codes}", blocks=True)
    if st2 == 200 and isinstance(summ, dict):
        fph = _fp_per_hour(summ, man)
        sc.check(f"fp_rate_{name}", f"{name}: FP per frame / per hour (1v5r deployment: 15 Hz)", INFO,
                 fph.get("fp_per_h_at_15hz"), "FP/h at 15 Hz = FP per frame x 15 x 3600", data=fph)


def _acc(timing: dict[str, float], headers: dict[str, str]) -> None:
    for k, v in parse_server_timing(header(headers, "Server-Timing")).items():
        timing[k] = timing.get(k, 0.0) + v


def _frame_switch(sc: StageCtx, port: int, name: str) -> None:
    r = sc.runner
    cmd = [backend_python(), "-I", "-B", str(WS / "tests" / "loomy_direct" / "perf_frame_switch.py"), "--port",
           str(port), "--run", name, "--rounds", "1"]
    res = sc.run(f"perf_{name}", cmd, cwd=str(WS), timeout_s=min(1800.0, sc.remaining() * 0.5),
                 env={k: v for k, v in r.child_env().items() if k != "PYTHONPATH"})
    rep = last_json(res.text()) or {}
    sw = rep.get("switch_ms") or {}
    fwd = sw.get("forward") or {}
    sc.number(f"{name}.switch_p50_p95_ms", [fwd.get("p50"), fwd.get("p95")])
    sc.ok(f"frame_switch_{name}", f"{name}: frame-switch probe without errors (forward / backward / random / burst)",
          bool(rep) and rep.get("error_count") == 0, value={k: (v.get("p50"), v.get("p95")) for k, v in sw.items()},
          criterion="0 errors", fail_status=FAIL, detail="; ".join(rep.get("errors") or [])[:400] or res.tail(5))


def plan(r: Runner) -> list[str]:
    runs_dir, names = pick_runs(r)
    return [f"{Path(backend_python()).name} -I -B backend/run_backend.py --port <free> --no-port-auto "
            f"--runs-dir {runs_dir or '<this run captures>'}",
            f"GET manifest / summary / 3 frames of {names or ['<S2-S4 bundles>']} + Server-Timing breakdown",
            "tests/loomy_direct/perf_frame_switch.py --rounds 1 per bundle (errors, p50 / p95)",
            "guard level ok, backend RSS bounded, backend stopped"]

