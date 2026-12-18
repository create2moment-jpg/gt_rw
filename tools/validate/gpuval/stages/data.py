"""S1 data: Loomy config + loader, frame spacing, EgoMotionData, F-58 (lidar delta_t), the 250-box cap, F-94
(camera init env). No checkpoint and no GPU needed (roadmap/README.md "Runtime checks that can reorder every ranking")."""
from __future__ import annotations

import statistics

from ..core import FAIL, INFO, PASS, SKIP, WARN, Runner, StageCtx
from .common import data_argv, frames, lidar_model, model_1v5r, opt, probe_cmd, probe_out, py, read_json, work

DT_BINS = [(0.0, 0.08, "<0.08 s (>12 Hz)"), (0.08, 0.2, "0.08-0.2 s (5-12 Hz)"), (0.2, 0.4, "0.2-0.4 s"),
           (0.4, 0.6, "0.4-0.6 s (~2 Hz)"), (0.6, 1.5, "0.6-1.5 s"), (1.5, 3.0, "1.5-3 s"),
           (3.0, 1e9, ">=3 s (0.25 Hz legacy)")]
F58_EXIT = {0: (PASS, "NOT_REPRODUCED"), 2: (WARN, "CONFIRMED"), 3: (WARN, "LIKELY / PARTIAL"),
            4: (WARN, "INCONCLUSIVE")}


def dt_histogram(dts: list[float]) -> dict[str, int]:
    out = {label: 0 for _lo, _hi, label in DT_BINS}
    for d in dts:
        for lo, hi, label in DT_BINS:
            if lo <= d < hi:
                out[label] += 1
                break
    return out


def summarise_data(doc: dict) -> dict:
    rows = doc.get("rows") or []
    dts = [d for d in doc.get("dts") or [] if d > 0]
    gt = [r for r in rows if isinstance(r.get("gt"), int)]
    cap = max((int(r.get("gt_capacity") or 0) for r in gt), default=0)
    at_cap = [r for r in gt if cap and r["gt"] >= cap]
    med = statistics.median(dts) if dts else None
    return {"frames": len(rows), "sequences": doc.get("sequences"),
            "frames_per_s": round(len(rows) / doc["iterate_seconds"], 2) if doc.get("iterate_seconds") else None,
            "ego_present": sum(1 for r in rows if r.get("ego")), "dt_median_s": round(med, 4) if med else None,
            "rate_hz": round(1 / med, 3) if med else None, "dt_hist": dt_histogram(dts), "dt_n": len(dts),
            "gt_frames": len(gt), "gt_capacity": cap or None, "gt_max": max((r["gt"] for r in gt), default=None),
            "gt_p95": sorted(r["gt"] for r in gt)[int(0.95 * (len(gt) - 1))] if gt else None,
            "frames_at_cap": len(at_cap), "frac_at_cap": round(len(at_cap) / len(gt), 4) if gt else None}


# config names (fnmatch) of camera + radar setups without the reference lidar
NO_LIDAR_CONFIG_PATTERNS = ("*1v5r*", "*_1v_*", "*1v_loomy*", "*camera_only*", "*radar_only*")


def config_has_lidar(r: Runner) -> bool:
    """False for camera + radar configs (e.g. sparse_detection_temporal_1v5r_loomy_trifocal); --has-lidar /
    --no-lidar override the name-based guess."""
    import fnmatch

    forced = opt(r, "has_lidar")
    if forced is not None:
        return bool(forced)
    name = str(opt(r, "config_name") or "")
    return not any(fnmatch.fnmatchcase(name, p) for p in NO_LIDAR_CONFIG_PATTERNS)


def _f58(sc: StageCtx, r: Runner, n: int, config: str | None = None) -> None:
    f58_out = work(r) / "_f58"
    cmd = [py(r), "-B", "-m", "gtdebug_capture.check_lidar_nan", *data_argv(r, config=config, checkpoint=False),
           "--frames", str(min(5, n)), "--out", str(f58_out)]
    res = sc.run("f58", cmd, timeout_s=900, cwd=str(work(r)))
    st, label = F58_EXIT.get(res.returncode if res.returncode is not None else -1, (FAIL, "error"))
    rep = read_json(f58_out / "report.json") or {}
    sc.check("f58_lidar_delta_t", "F-58: lidar delta_t NaN vs the PointPillars voxelizer", st,
             rep.get("verdict") or label, "NOT_REPRODUCED (CONFIRMED is a model finding, not a tool failure)",
             rep.get("explanation") or res.tail(5), data={k: rep.get(k) for k in ("totals", "verdict") if k in rep})
    sc.number("f58", rep.get("verdict") or label)


def _data_probe(sc: StageCtx, name: str, config: str, n: int) -> dict | None:
    r = sc.runner
    js = probe_out(r, name)
    argv = data_argv(r, config=config, checkpoint=False)
    cmd = probe_cmd(r, "data_probe.py", js, "--run_dir", str(work(r) / f"_{name}"), "--frames", str(n), *argv)
    sc.run(name, cmd, timeout_s=max(600.0, sc.remaining() * 0.6), cwd=str(work(r)))
    return read_json(js)


def s1_data(sc: StageCtx) -> None:
    r = sc.runner
    n = frames(r, cap=None, quick=30) if r.quick else max(frames(r), 200)
    doc = _data_probe(sc, "s1_data", r.s.config_name, n)
    ok = bool(doc and doc.get("ok") and doc.get("frames"))
    sc.check("config_loads", "Loomy config builds and the predict loader yields frames", PASS if ok else FAIL,
             (doc or {}).get("frames") if ok else (doc or {}).get("error"), "> 0 frames", blocks=True,
             detail=((doc or {}).get("traceback") or "")[-1500:])
    if ok and doc is not None:
        s = summarise_data(doc)
        for k in ("frames", "sequences", "frames_per_s", "rate_hz", "dt_median_s", "gt_capacity", "frac_at_cap"):
            sc.number(k, s[k])
        sc.check("frames_iterated", f"frames iterated (asked {n})", PASS if s["frames"] >= min(n, 10) else WARN,
                 f"{s['frames']} frames, {s['frames_per_s']} frames/s, config {doc.get('config_seconds')} s")
        sc.check("ego_motion", "EgoMotionData present in every batch",
                 PASS if s["ego_present"] == s["frames"] else WARN if s["ego_present"] else FAIL,
                 f"{s['ego_present']}/{s['frames']}", "all frames (R1, What-if ego presets)")
        med = s["dt_median_s"]
        sc.check("frame_spacing", "frame spacing (dt between consecutive frames; GT ~2.14 Hz expected)",
                 INFO if med and med < 3.0 else WARN if med else SKIP, f"median {med} s = {s['rate_hz']} Hz",
                 "rule out the legacy 0.25 Hz data (dt >= 3 s)", data=s["dt_hist"])
        sc.check("box_cap", "frames at the GT label capacity (250-box cap)",
                 INFO if not s["frames_at_cap"] else WARN, f"{s['frames_at_cap']}/{s['gt_frames']} at cap "
                 f"{s['gt_capacity']} (max {s['gt_max']}, p95 {s['gt_p95']})",
                 "how often frames exceed it (a frame at the cap may have lost labels)")
        f94 = doc.get("f94") or {}
        defaults = f94.get("training_config_defaults") or {}
        unset = [k for k, v in defaults.items() if v in ("None", "''")]
        sc.check("f94_camera_init", "F-94: AZUREML_DATAREFERENCE_ingest_init / camera weight-init defaults",
                 INFO if not unset else WARN,
                 f"env set: {f94.get('env_AZUREML_DATAREFERENCE_ingest_init_set')}; defaults: {defaults or 'n/a'}",
                 "GT jobs: are the camera backbones initialised? (None = trained from scratch)",
                 f94.get("training_config_error") or "", data=f94)
    # F-58: the voxelizer drops points with NaN delta_t? Only meaningful for configs with the reference lidar
    # (camera + radar configs such as sparse_detection_temporal_1v5r_loomy_trifocal have none).
    lidar = lidar_model(r)
    if lidar:
        _f58(sc, r, n, config=lidar[0])
    else:
        sc.check("f58_lidar_delta_t", "F-58: lidar delta_t NaN vs the PointPillars voxelizer", SKIP, None,
                 detail=f"config {opt(r, 'config_name')!r} has no lidar input (camera + radar); "
                        "pass --config-gt (lidar GT config) to run it, or --has-lidar if the main config has lidar")
    # the 1v5r config's data rate (deployment runs at 15 Hz)
    one = model_1v5r(r)
    if one:
        d1 = doc if one[0] == r.s.config_name else _data_probe(sc, "s1_data_1v5r", one[0], min(n, 100))   # main = 1v5r: reuse
        if d1 and d1.get("ok"):
            s1 = summarise_data(d1)
            sc.number("rate_hz_1v5r", s1["rate_hz"])
            sc.check("frame_spacing_1v5r", f"1v5r data rate ({one[0]})", INFO, f"{s1['rate_hz']} Hz",
                     "deployment 15 Hz: FP/h is computed at 15 Hz in S8", data=s1["dt_hist"])
        else:
            sc.check("frame_spacing_1v5r", f"1v5r data ({one[0]})", FAIL, (d1 or {}).get("error"))
    else:
        sc.check("frame_spacing_1v5r", "1v5r data rate", SKIP, None, detail="main config is not 1v5r and no --config-1v5r/--checkpoint-1v5r")


def plan(r: Runner) -> list[str]:
    n = 30 if r.quick else max(int(getattr(r.s, "frames", 20) or 20), 200)
    return [f"probes/data_probe.py --frames {n} (config build, loader, EgoMotionData, dt histogram, 250-box cap, F-94)",
            ("python -B -m gtdebug_capture.check_lidar_nan --frames 5 (F-58)" if lidar_model(r)
             else "F-58 lidar check: SKIP (camera + radar config)"),
            "(with --config-1v5r) data_probe on the 1v5r config (data rate)"]

