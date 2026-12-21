"""Sensor checks contributed to the diagnostics' real-data section (P1.3): calibration + projection, point-field
health (F-58), lidar projection, ego motion and the sensor-health summary. ``DIAGNOSTIC_CHECKS`` is what the
diagnostics service runs for every run; this package imports nothing from ``diagnostics`` (the contract lives in
``api.diagnostics``)."""
from __future__ import annotations

import contextlib
import math
from typing import Any

from ..api.diagnostics import FAIL, OK, WARN, DiagnosticCheck, RunSample, check
from .calibration import calibration_problems, principal_ray


def _nan_stats(col: Any, k: int) -> tuple[int, float | None, float | None]:
    """(nan count, min, max) of a column (numpy or a python sequence)."""
    try:
        import numpy as np
        a = np.asarray(col, dtype=np.float64)[:k]
        fin = np.isfinite(a)
        n_nan = int(a.size - int(fin.sum()))
        if fin.any():
            return n_nan, float(a[fin].min()), float(a[fin].max())
        return n_nan, None, None
    except Exception:
        n_nan, lo, hi = 0, None, None
        for i in range(k):
            v = float(col[i])
            if not math.isfinite(v):
                n_nan += 1
                continue
            lo = v if lo is None or v < lo else lo
            hi = v if hi is None or v > hi else hi
        return n_nan, lo, hi


HEALTH_FRAMES = 12     # frames per sequence sampled for the sensor-health summary (sensors/health.py)


def sensor_health_check(run: Any) -> dict:
    """Compact sensor-health summary of a run (features/sensor_health.md): worst items over sampled frames."""
    from ..guard import GuardError
    rid = run.key
    try:
        from .health import run_summary
        s = run_summary(run, max_frames=HEALTH_FRAMES, max_seqs=2)
    except GuardError:
        # the diagnostics request ran out of time: report, do not cache (Diagnostics.real_data skips partial results)
        return check(f"real.{rid}.health", "real_data", f"{rid}: sensor health", OK,
                     "skipped (time budget; run the diagnostics again: measured frames are kept)", data={"partial": True})
    except Exception as e:  # a summary failure is a finding, not a crash
        return check(f"real.{rid}.health", "real_data", f"{rid}: sensor health", FAIL,
                     f"sensor health failed: {type(e).__name__}: {e}")
    c = s["counts"]
    if s["worst"]:
        detail = "; ".join(f"{w['row']} {w.get('text') or w['title']} ({w['frames']} frames)"
                           for w in s["worst"][:4])
    else:
        detail = f"every sensor present and plausible in {s['frames']} sampled frames"
    if s.get("known"):      # documented findings (e.g. F-58): listed, not counted in the status
        detail += "; known, not counted: " + ", ".join(f"{w['row']} {w.get('text') or w['title']} [{w['known']}]" for w in s["known"][:3])
    return check(f"real.{rid}.health", "real_data", f"{rid}: sensor health", s["status"],
                 f"{detail} [items: {c['fail']} fail, {c['warn']} warn, {c['ok']} ok]",
                 "Open the Sensor Player: Sensor health card (per-sensor rows, sequence strip)" if s["status"] != OK else None,
                 data={"counts": c, "frames": s["frames"], "sequences": s["sequences"],
                       "worst": [{k: w[k] for k in ("row", "item", "status", "frames")} for w in s["worst"]]})


def calibration_check(smp: RunSample) -> list[dict]:
    rid, seq, ix, cams, model_cams = smp.rid, smp.seq, smp.ix, smp.cams, smp.model_cams
    out: list[dict] = []
    if not cams:
        st = WARN if model_cams else OK
        out.append(check(f"real.{rid}.calibration", "real_data", f"{rid}: calibration", st,
                         f"frame {seq}/{ix} has no cameras" + (f" (model lists {len(model_cams)})" if model_cams else ""),
                         "The capture did not write camera calibration for this frame" if model_cams else None))
    else:
        probs, proj = [], []
        for cam in cams:
            cp = calibration_problems(cam)
            if cp:
                probs.append(f"{cam.get('id')}: {', '.join(cp)}")
                continue
            u, v, valid = principal_ray(cam)
            i = cam["intrinsics"]
            if not valid or abs(u - i["u0"]) > 2 or abs(v - i["v0"]) > 2:
                probs.append(f"{cam.get('id')}: optical axis projects to ({u:.0f}, {v:.0f}), expected (u0, v0)")
            proj.append(cam.get("id"))
        out.append(check(f"real.{rid}.calibration", "real_data", f"{rid}: calibration", FAIL if probs else OK,
                         "; ".join(probs[:4]) if probs else f"{len(cams)} cameras: R orthonormal, intrinsics valid, "
                         "optical axis projects to the principal point",
                         "Check the R convention (row-major camera-to-vehicle, columns = camera axes)" if probs else None))
    return out


def points_check(smp: RunSample) -> list[dict]:
    run, rid, seq, ix, cams = smp.run, smp.rid, smp.seq, smp.ix, smp.cams
    out: list[dict] = []
    clouds: dict = {}
    try:
        from .points import frame_clouds, sensor_specs
        if any(sp.get("kind") != "camera" for sp in sensor_specs(run)):
            clouds = frame_clouds(run, seq, ix)
    except Exception as e:
        out.append(check(f"real.{rid}.points", "real_data", f"{rid}: point fields", FAIL,
                         f"reading the sample frame's points failed: {type(e).__name__}: {e}"))
    if clouds:
        notes, worst = [], OK
        for sid, c in clouds.items():
            allnan, const = [], []
            for name in c.names:
                col = c.cols.get(name)
                if col is None or not c.k:
                    continue
                n_nan, lo, hi = _nan_stats(col, c.k)
                if n_nan == c.k:
                    allnan.append(name)
                elif name in ("x", "y", "z") and n_nan > 0.01 * c.k:
                    worst = FAIL
                    notes.append(f"{sid}.{name}: {100 * n_nan / c.k:.1f} % NaN")
                elif lo is not None and lo == hi and c.k > 10:
                    const.append(name)
            if allnan:
                worst = WARN if worst == OK else worst
                f58 = " (F-58: the reference loader sets delta_t = NaN)" if "delta_t" in allnan else ""
                notes.append(f"{sid}: all-NaN {', '.join(allnan)}{f58}")
            if const:
                notes.append(f"{sid}: constant {', '.join(const[:5])}")
                if any(n in ("x", "y", "z") for n in const):
                    worst = FAIL
        out.append(check(f"real.{rid}.points", "real_data", f"{rid}: point fields", worst,
                         "; ".join(notes) if notes else f"{len(clouds)} sensors, no NaN or degenerate fields",
                         "All-NaN fields are dropped by NaN-sensitive consumers (PointPillars voxelizer); see "
                         "adapters/capture/gtdebug_capture/check_lidar_nan.py" if worst != OK else None,
                         data={sid: {"kind": c.kind, "points": c.k} for sid, c in clouds.items()}))
        lidar = next((c for c in clouds.values() if c.kind == "lidar" and c.k), None)
        good = [c for c in cams if not calibration_problems(c)]
        if lidar is not None and good:
            from ..geometry import make_projector
            step = max(1, lidar.k // 4000)
            xs: Any = lidar.cols.get("x")
            ys: Any = lidar.cols.get("y")
            zs: Any = lidar.cols.get("z")
            hits = {}
            for cam in good:
                f = make_projector(cam)
                n = 0
                for i in range(0, lidar.k, step):
                    x, y, z = float(xs[i]), float(ys[i]), float(zs[i])
                    if math.isfinite(x) and math.isfinite(y) and math.isfinite(z) and f(x, y, z)[2]:
                        n += 1
                hits[cam.get("id")] = n
            none_in = [k for k, v in hits.items() if v == 0]
            st = FAIL if len(none_in) == len(hits) else WARN if none_in else OK
            out.append(check(f"real.{rid}.projection", "real_data", f"{rid}: lidar projection", st,
                             ("lidar projects into no camera" if st == FAIL else
                              f"no lidar points in {', '.join(map(str, none_in))}" if none_in else
                              "lidar points land in every camera ("
                              + ", ".join(f"{k} {v}" for k, v in hits.items()) + f" of {math.ceil(lidar.k / step)} sampled)"),
                             "Extrinsics or the lidar frame are wrong (vehicle frame x forward, y left, z up)" if st != OK else None))
    smp.shared["clouds"] = clouds
    return out


def ego_check(smp: RunSample) -> list[dict]:
    run, rid, seq, ix, fr = smp.run, smp.rid, smp.seq, smp.ix, smp.frame
    clouds = smp.shared.get("clouds") or {}
    out: list[dict] = []
    ego = fr.get("ego_motion") or fr.get("ego")
    if ego is None and clouds:
        with contextlib.suppress(Exception):
            from .derived import frame_context
            ego = frame_context(run, seq, ix).ego
    radar = any(c.kind == "radar" for c in clouds.values())
    out.append(check(f"real.{rid}.ego", "real_data", f"{rid}: ego motion", OK if ego or not radar else WARN,
                     "ego motion present" if ego else f"no ego motion in {seq}/{ix}" + ("" if radar else " (not needed: no radar points)"),
                     None if ego or not radar else "Doppler compensation and static-world curves need ego motion (dataset ego / odometry)"))
    return out


def health_check(smp: RunSample) -> list[dict]:
    return [sensor_health_check(smp.run)] if smp.shared.get("clouds") else []


# Ordered with the diagnostics' own checks (the GT check sits at 40).
DIAGNOSTIC_CHECKS: list[DiagnosticCheck] = [
    DiagnosticCheck("sensors.calibration", 10, calibration_check),
    DiagnosticCheck("sensors.points", 20, points_check),
    DiagnosticCheck("sensors.ego", 30, ego_check),
    DiagnosticCheck("sensors.health", 50, health_check),
]
