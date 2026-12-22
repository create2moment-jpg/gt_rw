"""Diagnostics checks (W26): each returns {id, group, title, status ok|warn|fail, detail, hint?, data?, ms}.

Groups: backend, extensions, settings, runs, real_data, resources, performance, integrations, frontend. Real-data
checks read one sample frame per run (calibration, projection sanity, NaN / degenerate point fields (F-58), ego
motion, GT) and are cached per run manifest mtime. Nothing here writes outside the cache root's probe file.
"""
from __future__ import annotations

import collections
import contextlib
import glob
import json
import os
import platform
import sys
import tempfile
import threading
import time
from typing import Any

from .. import procrun
from ..api.diagnostics import FAIL, OK, WARN, DiagnosticCheck, RunSample, check

REAL_BUDGET_S = 30.0
CLIENT_MAX = 8
STALE_CAPTURE_H = 6.0


def overall(checks: list[dict]) -> str:
    st = {c["status"] for c in checks}
    return FAIL if FAIL in st else WARN if WARN in st else OK


def _home_redact(s: str) -> str:
    home = os.path.expanduser("~")
    return s.replace(home, "~") if home and len(home) > 3 else s


# ================================================================================================ backend


def backend_checks(app: Any) -> list[dict]:
    from .. import SCHEMA_VERSION, __version__
    out = []
    up = time.time() - getattr(app, "started_at", time.time())
    out.append(check("backend.version", "backend", "Backend", OK,
                     f"gtdebug-backend {__version__}, bundle schema {SCHEMA_VERSION}, up {up / 60:.1f} min, "
                     f"port {getattr(app, 'port', None) or '?'}"))
    py = sys.version_info
    out.append(check("backend.python", "backend", "Python", OK if py >= (3, 12) else WARN,
                     f"{platform.python_implementation()} {platform.python_version()} ({sys.executable})",
                     None if py >= (3, 12) else "Python >= 3.12 is required (3.13 on the workstation)"))
    try:
        import numpy as np
        out.append(check("backend.numpy", "backend", "numpy", OK, f"numpy {np.__version__}: vectorised point paths on"))
    except Exception as e:
        out.append(check("backend.numpy", "backend", "numpy", WARN, f"numpy not importable ({type(e).__name__})",
                         "Run the backend with the workspace .venv (uv sync): real lidar paths are 10-50x slower "
                         "without numpy"))
    plat = platform.platform()
    linux = sys.platform.startswith("linux")
    out.append(check("backend.platform", "backend", "Platform", OK,
                     f"{plat}" + ("" if linux else " (target platform is Linux; this is a development machine)"),
                     data={"system": platform.system(), "machine": platform.machine(), "cpus": os.cpu_count()}))
    return out


def extension_checks() -> list[dict]:
    from ..plugins import registry
    out = []
    for e in registry().routes():
        if e["loaded"]:
            out.append(check(f"ext.{e['name']}", "extensions", f"Extension {e['name']}", OK, "loaded"))
        else:
            out.append(check(f"ext.{e['name']}", "extensions", f"Extension {e['name']}", FAIL,
                             f"import error: {e.get('error')}", "Fix the module; the rest of the server keeps working"))
    for p in registry().available():
        if p["state"] == "active":
            continue
        off = p["state"] == "disabled"
        out.append(check(f"plugin.{p['id']}", "extensions", f"Plugin {p['id']}", OK if off else FAIL,
                         f"{p['state']}: {p['reason']}",
                         "Remove its id from 'Switched-off plugins' (plugins.disabled) in Settings to use it again" if off else
                         "Fix the plugin; the rest of the workbench keeps working" if p.get("required") else
                         f"Fix the plugin, or switch it off: add {p['id']} to 'Switched-off plugins' in Settings"))
    ignored = registry().ignored_ids()
    if ignored:
        out.append(check("plugins.disabled", "extensions", "Switched-off plugins", WARN, "no effect: " + ", ".join(ignored),
                         "Remove these ids from 'Switched-off plugins' in Settings: they are unknown or always on"))
    return out


def settings_checks(app: Any) -> list[dict]:
    from ..settings.api import registry_for, runtime_values
    reg = registry_for(app)
    t0 = time.perf_counter()
    d = reg.describe(None, runtime_values(app))
    ms = (time.perf_counter() - t0) * 1000
    out = []
    errs = d["declaration_errors"]
    out.append(check("settings.registry", "settings", "Settings registry", FAIL if errs else OK,
                     f"{len(d['settings'])} settings ({len(d['client_keys'])} frontend), resolved in {ms:.0f} ms"
                     + (f"; declaration errors: {'; '.join(e['module'] + ': ' + e['error'] for e in errs)}" if errs else ""),
                     "Fix the SETTINGS declaration of the named module" if errs else None))
    ferr = d["user_file_error"]
    out.append(check("settings.user_file", "settings", "User settings file", FAIL if ferr else OK,
                     ferr or (f"{_home_redact(d['user_file'])}" + ("" if d["user_file_exists"] else " (not created yet)")),
                     "The file is not valid TOML: fix it or delete it (values fall back to config/*.toml)" if ferr else None))
    bad = [f"{r['key']}: {'; '.join(r['problems'].values())}" for r in d["settings"] if r.get("problems")
           and not (ferr and set(r["problems"]) == {"user"})]
    out.append(check("settings.values", "settings", "Setting values", WARN if bad else OK,
                     "; ".join(bad[:6]) if bad else "every stored value is valid",
                     "Invalid stored values are ignored (the next layer applies); fix them in the Settings tab" if bad else None))
    pend = [r["key"] for r in d["settings"] if r.get("pending_restart")]
    out.append(check("settings.restart", "settings", "Pending restart", WARN if pend else OK,
                     ("changed, applies after a backend restart: " + ", ".join(pend)) if pend else "nothing pending",
                     "Restart backend/run_backend.py" if pend else None))
    hw = d["hardware"]
    out.append(check("settings.hardware", "settings", "Hardware (auto) layer", OK,
                     f"{len(hw['keys'])} recommendations applied below config/*.toml" if hw["available"]
                     else (hw["note"] or "no recommendations")))
    return out


# ================================================================================================ runs


def _sample_frames(run: Any, per_seq: int = 3) -> list[tuple[str, int]]:
    out = []
    for seq, idxs in run.seq_frames.items():
        if not idxs:
            continue
        pick = sorted({idxs[0], idxs[len(idxs) // 2], idxs[-1]})[:per_seq]
        out += [(seq, i) for i in pick]
    return out[:12]


def run_checks(app: Any) -> tuple[list[dict], list[Any]]:
    from .. import SUPPORTED_SCHEMA_MAJOR
    from ..store import StoreError
    out = []
    t0 = time.perf_counter()
    try:
        rows = app.store.list_runs()
    except Exception as e:
        return [check("runs.list", "runs", "Run store", FAIL, f"listing runs failed: {type(e).__name__}: {e}")], []
    ok_runs = []
    out.append(check("runs.list", "runs", "Run store", OK if rows else WARN,
                     f"{len(rows)} runs in {_home_redact(app.store.runs_dir)}"
                     + (f" (+ {len(getattr(app.store, 'extra_dirs', []) or [])} cache dirs)" if getattr(app.store, "extra_dirs", None) else ""),
                     None if rows else "Write a bundle: tools/synth/make_synthetic_run.py, the capture adapter or the "
                     "dataset export", ms=(time.perf_counter() - t0) * 1000))
    for r in rows:
        rid = r["run_id"]
        if r.get("error"):
            out.append(check(f"runs.{rid}", "runs", f"Run {rid}", FAIL, f"invalid manifest: {r['error']}",
                             "Fix or re-export the bundle (schemas/README.md)"))
            continue
        try:
            run = app.store.get(rid)
        except StoreError as e:
            out.append(check(f"runs.{rid}", "runs", f"Run {rid}", FAIL, e.message))
            continue
        if run.virtual:      # no files of its own to check; its source is checked when it is opened
            out.append(check(f"runs.{rid}", "runs", f"Run {rid}", OK, f"original data, read on demand: {r.get('num_frames')} frames in "
                             f"{r.get('num_sequences')} recordings"))
            continue
        ok_runs.append(run)
        ver = str(r.get("schema_version") or "")
        problems = []
        status = OK
        if not ver or int(ver.split(".")[0]) != SUPPORTED_SCHEMA_MAJOR:
            status, problems = FAIL, [f"schema {ver} not supported"]
        missing_frames, missing_imgs, frames_checked = [], 0, 0
        for seq, ix in _sample_frames(run):
            frames_checked += 1
            if not os.path.isfile(run.frame_path(seq, ix)):
                missing_frames.append(f"{seq}/{ix}")
                continue
            if frames_checked == 1:
                with contextlib.suppress(Exception):
                    for cam in run.frame(seq, ix).get("cameras") or []:
                        rel = cam.get("image") if isinstance(cam, dict) else None
                        if isinstance(rel, str) and not os.path.isfile(os.path.join(run.path, *rel.split("/"))):
                            missing_imgs += 1
        if missing_frames:
            status = FAIL
            problems.append(f"missing frame files {', '.join(missing_frames[:4])}")
        if missing_imgs:
            status = WARN if status == OK else status
            problems.append(f"{missing_imgs} camera images referenced but missing")
        caps = [k for k, v in (run.caps or {}).items() if v is True]
        detail = (f"schema {ver}, {r.get('source_kind') or '?'} / {r.get('capture_level') or '?'}, "
                  f"{r.get('num_frames')} frames in {r.get('num_sequences')} seq, {len(caps)} capabilities")
        if problems:
            detail += "; " + "; ".join(problems)
        out.append(check(f"runs.{rid}", "runs", f"Run {rid}", status, detail,
                         "Re-export the run; a capture still being written fills in later" if problems else None,
                         data={"capabilities": caps, "storage": r.get("storage")}))
    return out, ok_runs


# ================================================================================================ real data


def _gt_check(smp: RunSample) -> list[dict]:
    run, rid = smp.run, smp.rid
    has_gt = any(run.frame(s, i).get("gt") for s, i in _sample_frames(run)[:6])
    from ..explain.common import declares_no_gt

    nogt = ("nogt" in rid.lower() or (run.manifest.get("source") or {}).get("has_gt") is False
            or declares_no_gt(run.manifest))
    return [check(f"real.{rid}.gt", "real_data", f"{rid}: ground truth", OK if has_gt or nogt else WARN,
                  "GT boxes present" if has_gt else "no GT in the sampled frames" + (" (a GT-less run)" if nogt else ""),
                  None if has_gt or nogt else "TP / FP / FN need GT: export with labels")]


def run_check_providers() -> list[DiagnosticCheck]:
    """Real-data checks in run order: the diagnostics' own plus the contributions of other packages (static list for
    now; sensors' ``DIAGNOSTIC_CHECKS``). Stable sort on ``order``."""
    from ..sensors.checks import DIAGNOSTIC_CHECKS as SENSOR_CHECKS
    own = [DiagnosticCheck("diagnostics.gt", 40, _gt_check)]
    return sorted([*SENSOR_CHECKS, *own], key=lambda c: c.order)


def real_data_run(run: Any) -> list[dict]:
    """Sanity of one sample frame of a run (first frame of the first sequence)."""
    rid = run.key
    seq, idxs = next(((s, i) for s, i in run.seq_frames.items() if i), (None, []))
    if seq is None:
        return [check(f"real.{rid}", "real_data", f"Real data {rid}", WARN, "no frames")]
    out: list[dict] = []
    t0 = time.perf_counter()
    ix = idxs[0]
    fr = run.frame(seq, ix)
    sample = RunSample(run, rid, seq, ix, fr, fr.get("cameras") or [], run.camera_ids)
    for provider in run_check_providers():
        out += provider.run(sample)
    ms = (time.perf_counter() - t0) * 1000
    for c in out:
        c.setdefault("ms", round(ms / max(1, len(out)), 1))
    return out


# ================================================================================================ resources


def resource_checks(app: Any, state: dict) -> list[dict]:
    from ..resources.api import manager
    out = []
    try:
        mgr = manager(app)
        st = mgr.status(app)
    except Exception as e:
        return [check("resources.status", "resources", "Resources", FAIL, f"status failed: {type(e).__name__}: {e}")]
    root = st["cache"]["root"]
    if st["cache"]["state"] != "ok":
        out.append(check("resources.cache_root", "resources", "Cache root", FAIL,
                         "refused: " + "; ".join(st["cache"]["problems"]),
                         "Set resources.cache_root (Settings tab) to a folder outside the reference and this repository"))
    else:
        try:
            os.makedirs(root, exist_ok=True)
            fd, p = tempfile.mkstemp(prefix=".diag_", dir=root)
            os.close(fd)
            os.remove(p)
            out.append(check("resources.cache_root", "resources", "Cache root", OK, f"{_home_redact(root)} is writable"))
        except OSError as e:
            out.append(check("resources.cache_root", "resources", "Cache root", FAIL, f"{_home_redact(root)} not writable: {e}",
                             "Fix the folder permissions or choose another cache root"))
    l2 = st.get("l2") or {}
    if l2.get("available") and l2.get("budget_bytes"):
        frac = l2.get("used_bytes", 0) / l2["budget_bytes"]
        out.append(check("resources.ram_budget", "resources", "RAM cache budget", WARN if frac >= 0.9 else OK,
                         f"{l2.get('used_bytes', 0) / 2**20:.0f} MB of {l2['budget_bytes'] / 2**20:.0f} MB ({100 * frac:.0f} %)",
                         "Raise resources.ram.max_mb or clear RAM caches (Resources tab)" if frac >= 0.9 else None))
    ram = (st.get("system") or {}).get("ram") or {}
    tot, av = ram.get("total_bytes"), ram.get("available_bytes")
    if tot and av is not None:
        frac = av / tot
        out.append(check("resources.system_ram", "resources", "System RAM", FAIL if frac < 0.05 else WARN if frac < 0.1 else OK,
                         f"{av / 2**30:.1f} GB available of {tot / 2**30:.1f} GB",
                         "Close other programs or lower resources.ram.max_mb" if frac < 0.1 else None))
    l1 = st.get("l1")
    if l1:
        free, floor = l1["disk"]["free"], l1["min_free_bytes"]
        sts = FAIL if free < floor else WARN if free < 1.2 * floor else OK
        out.append(check("resources.disk_free", "resources", "Disk headroom", sts,
                         f"drive free {free / 2**30:.1f} GB, floor {floor / 2**30:.1f} GB, cache "
                         f"{l1['total_bytes'] / 2**30:.2f} of {l1['max_bytes'] / 2**30:.1f} GB",
                         "Free disk space, lower resources.disk.min_free_gb or clear the cache" if sts != OK else None))
    ev = ((l2.get("events") or {}).get("budget_evictions") or 0) + ((l2.get("events") or {}).get("pressure_sheds") or 0)
    now = time.time()
    prev = state.get("evict")
    state["evict"] = (now, ev)
    if prev and now - prev[0] > 1:
        rate = (ev - prev[1]) / ((now - prev[0]) / 60)
    else:
        rate = ev / max(1 / 60, (now - getattr(app, "started_at", now - 60)) / 60)
    out.append(check("resources.evictions", "resources", "RAM evictions", WARN if rate > 30 else OK,
                     f"{rate:.1f} per minute ({ev} since start)",
                     "Caches thrash: raise resources.ram.max_mb (or reduce prefetch)" if rate > 30 else None))
    return out


# ================================================================================================ performance


def performance_checks(app: Any, clients: list[dict]) -> list[dict]:
    t = getattr(app, "timings", None)
    out = []
    if t is not None:
        s = t.snapshot()
        p95 = s["p95_ms"]
        st = OK if p95 is None or p95 < 2000 else WARN if p95 < 10000 else FAIL
        slow = ", ".join(f"{r['route']} p95 {r['p95_ms']:.0f} ms" for r in s["slowest_routes"][:3])
        out.append(check("perf.latency", "performance", "Route latency", st,
                         "no API requests yet" if p95 is None else
                         f"p50 {s['p50_ms']:.0f} ms, p95 {p95:.0f} ms over the last {s['api_requests']} API requests"
                         + (f"; slowest: {slow}" if slow else ""),
                         "Slow routes on real data: check RAM budget, numpy, prefetch" if st != OK else None, data=s))
        out.append(check("perf.errors", "performance", "Server errors", WARN if s["errors_5xx"] else OK,
                         f"{s['errors_5xx']} 5xx and {s['errors_4xx']} 4xx responses in the window",
                         "See the backend console (advanced.debug_logging) for the failing route" if s["errors_5xx"] else None))
    sw = sorted(x for c in clients for x in c.get("frame_switch_ms") or [] if isinstance(x, (int, float)))
    if sw:
        from .timing import percentile
        p50, p95 = percentile(sw, 0.5) or 0, percentile(sw, 0.95) or 0
        out.append(check("perf.frame_switch", "performance", "Frame switch (browser)", WARN if p95 > 1500 else OK,
                         f"p50 {p50:.0f} ms, p95 {p95:.0f} ms over {len(sw)} frame switches",
                         "Lower player.lidar.max_points or use decimation; raise prefetch" if p95 > 1500 else None))
    return out


# ================================================================================================ integrations


def _ai_check(app: Any) -> dict:
    from ..plugins import registry
    if registry().states().get("task.insights", ("", None))[0] == "disabled":
        return check("integ.ai", "integrations", "Local AI", OK, "not used: the plugin task.insights is switched off")
    res: dict = {}

    def run() -> None:
        try:
            insights: Any = registry().route_module("insights")
            if insights is None:
                raise RuntimeError("the insights extension is not usable")
            res["h"] = insights.ai_health(app)
        except Exception as e:
            res["e"] = f"{type(e).__name__}: {e}"

    th = threading.Thread(target=run, daemon=True)
    th.start()
    th.join(4.0)
    h = res.get("h")
    if h is None:
        return check("integ.ai", "integrations", "Local AI", WARN, res.get("e") or "health probe timed out",
                     "Start the local OpenAI-compatible server or fix ai.base_url")
    if h.get("ok"):
        return check("integ.ai", "integrations", "Local AI", OK, f"{h.get('base_url')} reachable ({h.get('ms')} ms, "
                     f"{len(h.get('models') or [])} models)")
    if h.get("kind") == "refused":
        return check("integ.ai", "integrations", "Local AI", FAIL, h.get("error") or "refused",
                     "ai.base_url must be loopback unless ai.allow_remote is set deliberately")
    return check("integ.ai", "integrations", "Local AI", WARN, f"{h.get('base_url')}: {h.get('error')}",
                 "Optional: start the local model server (Insights & AI tab works without it)")


def integrity_check(ws: str) -> dict:
    reports = sorted(glob.glob(os.path.join(ws, "integrity", "reports", "verify_*.json")))
    if not reports:
        return check("integ.integrity", "integrations", "Integrity guard", WARN, "no verify report found",
                     "py -I -B tools/integrity/integrity.py verify --quick")
    path = reports[-1]
    try:
        with open(path, encoding="utf-8") as fh:
            rep = json.load(fh)
    except (OSError, ValueError) as e:
        return check("integ.integrity", "integrations", "Integrity guard", WARN, f"unreadable report {os.path.basename(path)}: {e}")
    age_h = (time.time() - os.path.getmtime(path)) / 3600
    status = str(rep.get("status") or "?")
    n = {k: len(rep.get(k) or []) for k in ("added", "removed", "modified")}
    st = OK if status == "UNCHANGED" else FAIL
    if st == OK and age_h > 24:
        st = WARN
    return check("integ.integrity", "integrations", "Integrity guard", st,
                 f"reference {status} ({'quick' if rep.get('quick') else 'full'} verify, {age_h:.1f} h ago"
                 + (f"; added {n['added']}, removed {n['removed']}, modified {n['modified']}" if status != "UNCHANGED" else "") + ")",
                 None if st == OK else ("The read-only reference changed: see integrity/reports" if status != "UNCHANGED"
                                        else "Re-run: py -I -B tools/integrity/integrity.py verify --quick"),
                 data={"report": os.path.basename(path)})


def git_check(ws: str) -> dict:
    try:
        r = procrun.run(["git", "-C", ws, "status", "--porcelain=v1", "-b"], timeout=4)
    except (OSError, procrun.TimeoutExpired) as e:
        return check("integ.git", "integrations", "Git", OK, f"git not available ({type(e).__name__})")
    if r.returncode != 0:
        return check("integ.git", "integrations", "Git", OK, "not a git checkout")
    lines = r.stdout.splitlines()
    branch = lines[0][3:] if lines and lines[0].startswith("## ") else "?"
    body = [x for x in lines[1:] if x.strip()]
    staged = sum(1 for x in body if x[0] not in (" ", "?"))
    unstaged = sum(1 for x in body if len(x) > 1 and x[1] not in (" ", "?"))
    untracked = sum(1 for x in body if x.startswith("??"))
    return check("integ.git", "integrations", "Git", OK,
                 f"branch {branch}: {staged} staged, {unstaged} modified, {untracked} untracked",
                 data={"branch": branch, "staged": staged, "modified": unstaged, "untracked": untracked})


def capture_check(app: Any) -> dict:
    dirs = [app.store.runs_dir, *(getattr(app.store, "extra_dirs", None) or [])]
    running, stale = [], []
    for d in dirs:
        for p in glob.glob(os.path.join(d, "*", "progress.json")):
            try:
                with open(p, encoding="utf-8") as fh:
                    pr = json.load(fh)
            except (OSError, ValueError):
                continue
            if str(pr.get("state")) != "running":
                continue
            rid = os.path.basename(os.path.dirname(p))
            age_h = (time.time() - os.path.getmtime(p)) / 3600
            done, total = pr.get("frames_done") or pr.get("done"), pr.get("frames_total") or pr.get("total")
            txt = f"{rid}" + (f" {done}/{total}" if done is not None else "") + f" (updated {age_h * 60:.0f} min ago)"
            (stale if age_h > STALE_CAPTURE_H else running).append(txt)
    if not running and not stale:
        return check("integ.captures", "integrations", "Running captures", OK, "no capture running")
    return check("integ.captures", "integrations", "Running captures", WARN if stale else OK,
                 "; ".join(running + [s + " STALE" for s in stale]),
                 "A capture marked running but not updated for hours probably crashed" if stale else None)


# ================================================================================================ guard


def guard_checks(app: Any) -> list[dict]:
    """Backend guard (gtdebug_backend.guard, built separately): level ok | soft | high | shed, rejections, deadline
    timeouts, OOM retries, hang reports with thread stacks. Imported lazily; absent = one OK row saying so."""
    import importlib
    try:
        mod = importlib.import_module("gtdebug_backend.guard")
    except ModuleNotFoundError:
        return [check("guard.level", "guard", "Guard", OK, "guard module not installed (no pressure control)")]
    except Exception as e:
        return [check("guard.level", "guard", "Guard", FAIL, f"guard import failed: {type(e).__name__}: {e}")]
    fn = next((getattr(mod, n) for n in ("status", "guard_status", "snapshot") if callable(getattr(mod, n, None))), None)
    if fn is None and callable(getattr(mod, "get", None)):     # guard.get().status() (backend/gtdebug_backend/guard)
        g = mod.get()
        fn = getattr(g, "status", None)
    if fn is None:
        return [check("guard.level", "guard", "Guard", OK, "guard loaded (no status() yet)")]
    try:
        try:
            st = fn(app)
        except TypeError:
            st = fn()
    except Exception as e:
        return [check("guard.level", "guard", "Guard", FAIL, f"guard status failed: {type(e).__name__}: {e}")]
    st = st if isinstance(st, dict) else {}
    level = str(st.get("level") or "ok")
    src = {**st, **(st.get("counts") if isinstance(st.get("counts"), dict) else {})}
    counts = {k: v for k, v in src.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and v
              and any(w in k for w in ("reject", "timeout", "deadline", "oom", "shed", "busy", "pressure", "hang", "cancel"))}
    hangs = st.get("hangs") or st.get("hang_reports") or []
    out = [check("guard.level", "guard", "Guard level", OK if level == "ok" else WARN if level in ("soft", "high") else FAIL,
                 f"level {level}" + (", " + ", ".join(f"{k} {v}" for k, v in counts.items()) if counts else ""),
                 None if level == "ok" else "Memory or deadline pressure: see the advisories in the header tray",
                 data={"level": level, **counts, "mode": st.get("mode"), "rss_mb": st.get("rss_mb"),
                       "available_mb": st.get("available_mb"), "active_jobs": len(st.get("active_jobs") or [])})]
    out.append(check("guard.hangs", "guard", "Hang reports", WARN if hangs else OK,
                     f"{len(hangs)} hang reports" if hangs else "no hang reported by the watchdog",
                     "Each report has the thread stacks at the time of the hang" if hangs else None,
                     data={"hangs": hangs[-10:]} if hangs else None))
    return out


# ================================================================================================ frontend


def frontend_checks(clients: list[dict]) -> list[dict]:
    if not clients:
        return [check("frontend.report", "frontend", "Browser report", OK,
                      "no browser has reported yet (opening the Diagnostics tab sends one)")]
    c = clients[-1]
    out = []
    errs = (c.get("errors") or []) + (c.get("rejections") or [])
    out.append(check("frontend.errors", "frontend", "JS errors", WARN if errs else OK,
                     f"{len(c.get('errors') or [])} errors, {len(c.get('rejections') or [])} unhandled rejections since load"
                     + (": " + " | ".join(str(e.get("message"))[:120] for e in errs[-3:]) if errs else ""),
                     "Open the browser console for the stack" if errs else None))
    fails = c.get("failed_requests") or []
    out.append(check("frontend.requests", "frontend", "Failed requests", WARN if fails else OK,
                     f"{len(fails)} failed requests" + (": " + ", ".join(f"{f.get('status')} {f.get('path')}" for f in fails[-3:]) if fails else ""),
                     "An SSH tunnel dropping shows as status 0" if fails else None))
    lt = c.get("longtasks") or {}
    n_lt = int(lt.get("count") or 0)
    out.append(check("frontend.longtasks", "frontend", "Main-thread long tasks", WARN if lt.get("last_min", 0) >= 10 else OK,
                     f"{n_lt} long tasks (> 50 ms) since load, max {lt.get('max_ms', 0):.0f} ms, "
                     f"{lt.get('last_min', 0):.0f} in the last minute",
                     "Lower player.lidar.max_points / use decimation; heavy work blocks the page" if lt.get("last_min", 0) >= 10 else None))
    rt = int(c.get("request_timeouts") or 0)
    out.append(check("frontend.timeouts", "frontend", "Request timeouts", WARN if rt else OK,
                     f"{rt} requests hit their client timeout", "The backend is slow or under pressure (guard level)" if rt else None))
    adj = c.get("adjustments") or []
    if adj:
        out.append(check("frontend.adjustments", "frontend", "Browser auto-adjustments", OK,
                         "; ".join(f"{a.get('what')} {a.get('from')} -> {a.get('to')} ({a.get('why')}, {a.get('state')})" for a in adj[-4:])))
    gl = c.get("webgl2")
    out.append(check("frontend.webgl", "frontend", "WebGL2", OK if gl else WARN,
                     f"available ({c.get('webgl_renderer') or 'renderer hidden'})" if gl else "not available: CPU point splatting",
                     None if gl else "Enable hardware acceleration in the browser; real lidar is slow without WebGL2"))
    return out


# ================================================================================================ the service


class Diagnostics:
    def __init__(self, app: Any):
        self.app = app
        self.lock = threading.Lock()
        self.clients: collections.OrderedDict[str, dict] = collections.OrderedDict()
        self.real_cache: dict[str, tuple[float, list[dict]]] = {}
        self.state: dict = {}
        self.last: dict | None = None
        from ..resources.registry import MappingCache
        # registered with the RAM ResourceRegistry (W24): browser reports, real-data check results per run
        self._reg = [MappingCache("diagnostics.clients", self.clients, max_items=CLIENT_MAX, lock=self.lock),
                     MappingCache("diagnostics.real_data", self.real_cache, max_items=512)]

    def report_client(self, body: dict) -> dict:
        def lst(name: str, n: int = 50) -> list:
            v = body.get(name)
            return [x for x in v[-n:] if isinstance(x, (dict, int, float))] if isinstance(v, list) else []
        rec = {"client_id": str(body.get("client_id") or "browser")[:64], "t": time.time(),
               "errors": [{"message": str(e.get("message"))[:500], "source": str(e.get("source") or "")[:200]}
                          for e in lst("errors") if isinstance(e, dict)],
               "rejections": [{"message": str(e.get("message"))[:500]} for e in lst("rejections") if isinstance(e, dict)],
               "failed_requests": [{"path": str(e.get("path"))[:200], "status": e.get("status")}
                                   for e in lst("failed_requests") if isinstance(e, dict)],
               "webgl2": bool(body.get("webgl2")), "webgl_renderer": str(body.get("webgl_renderer") or "")[:120],
               "frame_switch_ms": [float(x) for x in lst("frame_switch_ms", 200) if isinstance(x, (int, float))],
               "longtasks": {k: float(v) for k, v in (body.get("longtasks") or {}).items()
                             if k in ("count", "total_ms", "max_ms", "last_min") and isinstance(v, (int, float))}
               if isinstance(body.get("longtasks"), dict) else {},
               "request_timeouts": int(body.get("request_timeouts") or 0) if isinstance(body.get("request_timeouts"), int) else 0,
               "adjustments": [{k: str(e.get(k))[:200] for k in ("what", "from", "to", "why", "when", "state")}
                               for e in lst("adjustments", 20) if isinstance(e, dict)],
               "user_agent": str(body.get("user_agent") or "")[:200], "selftest": body.get("selftest")
               if isinstance(body.get("selftest"), dict) else None}
        with self.lock:
            self.clients[rec["client_id"]] = rec
            self.clients.move_to_end(rec["client_id"])
            while len(self.clients) > CLIENT_MAX:
                self.clients.popitem(last=False)
        return {"ok": True}

    def client_list(self) -> list[dict]:
        with self.lock:
            return list(self.clients.values())

    def real_data(self, runs: list[Any], budget_s: float = REAL_BUDGET_S) -> list[dict]:
        out = []
        t0 = time.monotonic()
        for run in runs:
            key = run.key
            hit = self.real_cache.get(key)
            if hit and hit[0] == run.mtime:
                out += hit[1]
                continue
            if time.monotonic() - t0 > budget_s:
                out.append(check(f"real.{key}", "real_data", f"Real data {key}", OK,
                                 "skipped (time budget; run the diagnostics again to continue)"))
                continue
            try:
                res = real_data_run(run)
            except Exception as e:
                res = [check(f"real.{key}", "real_data", f"Real data {key}", FAIL,
                             f"sample frame check failed: {type(e).__name__}: {e}")]
            if not any(isinstance(c.get("data"), dict) and c["data"].get("partial") for c in res):
                self.real_cache[key] = (run.mtime, res)
            out += res
        return out

    def run(self, deep: bool = True) -> dict:
        t0 = time.perf_counter()
        checks: list[dict] = []
        timings: dict[str, float] = {}

        def section(name: str, fn) -> Any:
            s = time.perf_counter()
            try:
                return fn()
            except Exception as e:
                checks.append(check(f"{name}.error", name, name, FAIL, f"check crashed: {type(e).__name__}: {e}"))
                return None
            finally:
                timings[name] = round((time.perf_counter() - s) * 1000, 1)

        clients = self.client_list()
        for name, fn in (("backend", lambda: backend_checks(self.app)), ("extensions", extension_checks),
                         ("settings", lambda: settings_checks(self.app))):
            checks += section(name, fn) or []
        runs_res = section("runs", lambda: run_checks(self.app))
        if runs_res:
            checks += runs_res[0]
            if deep:
                checks += section("real_data", lambda: self.real_data(runs_res[1])) or []
        checks += section("resources", lambda: resource_checks(self.app, self.state)) or []
        checks += section("performance", lambda: performance_checks(self.app, clients)) or []
        ws = self.app.workspace_root
        checks += section("integrations", lambda: [_ai_check(self.app), integrity_check(ws), git_check(ws),
                                                   capture_check(self.app)]) or []
        checks += section("guard", lambda: guard_checks(self.app)) or []
        checks += section("frontend", lambda: frontend_checks(clients)) or []
        counts = collections.Counter(c["status"] for c in checks)
        res = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "overall": overall(checks),
               "counts": {s: counts.get(s, 0) for s in (OK, WARN, FAIL)}, "checks": checks,
               "section_ms": timings, "ms": round((time.perf_counter() - t0) * 1000, 1), "deep": deep}
        self.last = {"t": time.time(), "overall": res["overall"], "counts": res["counts"]}
        return res
