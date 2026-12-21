"""Export the Loomy DYO GT test data (read directly, no Loomy runtime) to a workbench bundle (no model).

Usage (workspace root, never inside the reference):
    py -3.13 -I -B adapters\\loomy_direct\\run_export.py --split tiny_test [--no-gt] [--max-lidar-points N]

Output: artifacts/runs/real_dyo_gt_<split>[_nogt] (git-ignored; real data never enters git). Writes schema 1.2 sensor
points + the schema 1.4 frame fields (ego_pose / ego_motion / rel_ego) exactly like ``run_capture --no-model``
(adapters/capture/gtdebug_capture/sensor_export.py), plus camera images (JPEG pass-through) and calibration.
``manifest.source.kind = "loomy_direct"``: this bypasses the Loomy runtime (decision 0001 prefers Loomy; this is a
read-only test-data path, not the production path).
"""
from __future__ import annotations

import argparse
import array
import contextlib
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from . import LOOMY_DIRECT_VERSION, cache_io, dataset
from .paths import long_path, read_bytes, use_io

HERE = Path(__file__).resolve().parent
WS = HERE.parents[2]
TEST_DATA_RELPATH = ("xtorch_usecases", "tests", "xtorch_usecases_tests", "test_data", "multimodal",
                     "dyo_ground_truth_loomy")


def _reference_root() -> str:
    """Reference checkout per machine: config/reference_project.toml, overridden by the git-ignored
    config/reference_project.local.toml; $GTDEBUG_REFERENCE_PATH when the configured path does not exist here."""
    import os
    import tomllib
    path = ""
    for name in ("reference_project.toml", "reference_project.local.toml"):
        try:
            with open(WS / "config" / name, "rb") as fh:
                path = (tomllib.load(fh).get("reference") or {}).get("path") or path
        except (OSError, tomllib.TOMLDecodeError):
            continue
    override = os.environ.get("GTDEBUG_REFERENCE_PATH", "")
    if override and (not path or not os.path.exists(path)) and os.path.exists(override):
        path = override
    return path


DEFAULT_DATA_ROOT = str(Path(_reference_root(), *TEST_DATA_RELPATH)) if _reference_root() else ""
CONFIG_NAME = "sparse_detection_temporal_ground_truth_loomy (5v5r1l stream selection)"
GT_CONFIG_NAME = "sparse_detection_temporal_ground_truth_loomy"


def check_config_name(name: str | None) -> None:
    """loomy_direct implements the GT (DYO ground truth, 5v5r1l) stream selection only: 5 cameras (TV x4 + FC1), the
    reference lidar, radar and the ``label_dyo_ground_truth`` boxes (``dataset.py``). A 1v5r config selects 1 camera +
    5 radars and no lidar (``MM/configs/model/sparse_detection_temporal_1v5r/model.py``), so exporting it with this
    reader would silently produce GT data under another name: refuse, and point at the readers that do follow the
    config (capture ``--no-model`` through Loomy or the mirror / scene source). Raises ``SystemExit``."""
    if name in (None, "", GT_CONFIG_NAME):
        return
    raise SystemExit(
        f"loomy_direct reads only the GT config's streams (5 cameras + lidar + radar + label_dyo_ground_truth), not "
        f"{name!r}. Use the config-driven readers for 1v5r: commands/51_sensors_local_config.sh, "
        f"52_sensors_remote_config.sh, 16_mirror_split.sh or the raw-recording (scene) source "
        f"(commands/17_data_source.sh); loomy_direct stays the offline lidar smoke test (decision 0001).")

LIDAR_FIELD_INFO = {
    "intensity": ("0..255", "PCD uint32 intensity, as loaded (alliance/loader/lidar.py:229-235)"),
    "delta_t": ("s", "as the GT loader delivers it: NaN (np.full_like(nan) on the uint32 intensity, lidar.py:234-235, "
                     "F-58; with numpy's NaN->uint cast the runtime value is probably 0)"),
    "point_time_offset": ("s", "per-point PCD 'timestamp' minus the frame timestamp (not loaded by the GT loader)"),
}
RADAR_FIELD_INFO = {
    "radial_velocity_over_ground": ("m/s", "ego-motion compensated Doppler"),
    "rcs": ("dBsm", "radar cross section"),
    "delta_t": ("s", "scan time relative to the frame (<= 0, accumulated scans)"),
    "device_role": ("id", "radar sensor id (see devices; mapping inferred from the point distribution)"),
    "device_model": ("id", "radar generation (5 / 7)"),
    "radial_velocity": ("m/s", "raw Doppler (not compensated)"),
    "signal_to_noise_ratio": ("dB", "detection SNR"),
    "azimuth_angle_quality": ("0..255", "quality flag"),
    "elevation_angle_quality": ("0..255", "quality flag"),
    "radial_distance_and_velocity_quality": ("0..255", "quality flag"),
    "radial_velocity_range_min": ("m/s", "gen7 unambiguous Doppler interval"),
    "radial_velocity_range_max": ("m/s", "gen7 unambiguous Doppler interval"),
}
XYZ_INFO = ("m", "vehicle frame (ISO, rear axle on the ground; identity syscal, points already in the vehicle frame)")
# nominal mount slots (vehicle frame); the device_role -> slot mapping is inferred from the boresight azimuth
RADAR_SLOTS = [("front", 0.0), ("front_left", 45.0), ("front_right", -45.0), ("rear_left", 135.0),
               ("rear_right", -135.0), ("rear", 180.0), ("side_left", 90.0), ("side_right", -90.0)]


def _import_capture():
    cap = str(WS / "adapters" / "capture")
    if cap not in sys.path:
        sys.path.insert(0, cap)
    from gtdebug_capture import egomotion, safety, sensor_export
    return egomotion, safety, sensor_export


def rows_bytes(columns: list[list[float]], index: list[int] | None) -> tuple[bytes, int]:
    """Row-major float32 [K, F] bytes from column lists (optionally a subset of point indices)."""
    F = len(columns)
    if index is not None:
        columns = [[c[i] for i in index] for c in columns]
    K = len(columns[0]) if columns else 0
    out = array.array("f", bytes(4 * K * F))
    for j, c in enumerate(columns):
        out[j::F] = array.array("f", c)
    if sys.byteorder == "big":  # pragma: no cover
        out.byteswap()
    return out.tobytes(), K


def infer_radar_devices(role_col: list[float], xs: list[float], ys: list[float],
                        vehicle: dict | None) -> list[dict]:
    """device_role -> nominal mount by the circular-mean azimuth of its points around the vehicle centre."""
    front = float((vehicle or {}).get("rear_axle_to_front") or 3.9)
    rear = -float((vehicle or {}).get("rear_axle_to_rear") or 1.0)
    half_w = 0.5 * float((vehicle or {}).get("width_without_mirrors") or 1.9)
    xc = 0.5 * (front + rear)
    acc: dict[int, list[float]] = {}
    for r, x, y in zip(role_col, xs, ys, strict=True):
        if math.isnan(r):
            continue
        a = math.atan2(y, x - xc)
        s = acc.setdefault(int(r), [0.0, 0.0, 0])
        s[0] += math.cos(a)
        s[1] += math.sin(a)
        s[2] += 1
    mounts = {"front": [front, 0.0, 0.5], "rear": [rear, 0.0, 0.5], "front_left": [front - 0.3, half_w, 0.5],
              "front_right": [front - 0.3, -half_w, 0.5], "rear_left": [rear + 0.3, half_w, 0.5],
              "rear_right": [rear + 0.3, -half_w, 0.5], "side_left": [xc, half_w, 0.5], "side_right": [xc, -half_w, 0.5]}
    out = []
    for role, (c, s, n) in sorted(acc.items()):
        az = math.degrees(math.atan2(s, c))
        slot = min(RADAR_SLOTS, key=lambda sl: abs((az - sl[1] + 180.0) % 360.0 - 180.0))
        out.append({"role": role, "id": f"{slot[0]}_{role}", "mount": mounts[slot[0]], "yaw_deg": slot[1],
                    "fov_deg": 120.0 if slot[0] in ("front", "rear") else 150.0,
                    "max_range_m": 200.0 if slot[0] in ("front", "rear") else 100.0,
                    "mean_point_azimuth_deg": round(az, 1), "points_first_frame": n,
                    "source": "inferred (nominal slot from point azimuth; not a calibration)"})
    return out


def _field_spec(name: str, info: dict) -> dict:
    if name in ("x", "y", "z"):
        return {"name": name, "unit": XYZ_INFO[0], "description": XYZ_INFO[1]}
    unit, desc = info.get(name, ("", "PCD field as stored"))
    return {"name": name, "unit": unit, "description": desc}


def export(args: argparse.Namespace) -> Path:
    check_config_name(getattr(args, "config_name", None))
    egomotion, safety, sensor_export = _import_capture()
    layout = safety.resolve_layout(WS)
    out_name = args.run_id or f"real_dyo_gt_{args.split}{'_nogt' if args.no_gt else ''}"
    cache_cfg = None
    if args.cache or args.to_cache:
        config, _disk, _src = cache_io.import_resources()
        env = dict(os.environ)
        if args.cache_root:
            env["GTWB_CACHE_ROOT"] = args.cache_root
        cache_cfg = config.load_config(env=env)
        if cache_cfg["cache"]["problems"]:
            raise SystemExit("cache root refused: " + "; ".join(cache_cfg["cache"]["problems"]))
    if args.to_cache:
        assert cache_cfg is not None
        bundles = Path(cache_cfg["cache"]["root"]) / "bundles"
        run_dir = Path(args.out) if args.out else bundles / out_name
        safety.assert_output_allowed(run_dir, reference=layout.reference, require_inside_workspace=False)
        if not safety.is_inside(run_dir, bundles) or safety.is_inside(run_dir, WS):
            raise SystemExit(f"--to-cache output must be below {bundles} (outside the workspace): {run_dir}")
    else:
        run_dir = Path(args.out) if args.out else WS / "artifacts" / "runs" / out_name
        safety.assert_output_allowed(run_dir, reference=layout.reference, workspace_root=WS)
        if not safety.is_inside(run_dir, WS / "artifacts" / "runs"):
            raise SystemExit(f"output must be below artifacts/runs (git-ignored): {run_dir}")
    if run_dir.exists() and args.overwrite:
        shutil.rmtree(run_dir)
    safety.assert_cwd_outside_reference(layout.reference)
    cio = cache_io.open_cached(args.data_root, cache_root=args.cache_root, offline=args.offline) if args.cache else None
    with use_io(cio) if cio is not None else contextlib.nullcontext():
        out = _export(args, run_dir, out_name, layout, egomotion, sensor_export, cio)
    if cio is not None:
        st = cio.stats()
        print(f"cache: {st.get('hits', 0)} hits, {st.get('misses', 0)} misses, "
              f"{st.get('fetched_bytes', 0) / 1e6:.1f} MB from the source; source ops {st.get('source_ops')}")
    if args.to_cache:
        _config, disk, _src = cache_io.import_resources()
        assert cache_cfg is not None
        d = cache_cfg["disk"]
        dc = disk.DiskCache(cache_cfg["cache"]["root"], max_bytes=int(d["max_gb"] * 1024 ** 3),
                            min_free_bytes=int(d["min_free_gb"] * 1024 ** 3),
                            regenerable_kinds=("loomy_direct",))
        refs = [f"dataset:{cio.source.name}"] if cio is not None else []
        e = dc.register_bundle(out_name, refs)
        print(f"registered in the cache bundles namespace: {e.size / 1e6 if e else 0:.1f} MB")
    return out


def _datums(cat: Any, fr: Any, data_root: str, with_lidar: bool = True) -> list[dict]:
    """Source-relative paths of the frame's data_lake files (prefetch L0 -> L1 by the workbench)."""
    out = []
    picks = [(f"image:{cid}", fr.images[cid]["image"]) for cid, _ in dataset.CAMERAS]
    picks += ([("lidar", fr.lidar["point_cloud"])] if with_lidar else [])
    picks += [("radar", fr.radar["point_cloud"]), ("label", fr.label["annotation"])]
    for kind, datum in picks:
        p = cat.datum_path(datum)
        try:
            rel = os.path.relpath(p, data_root).replace(os.sep, "/")
        except ValueError:  # other drive (Windows)
            continue
        if not rel.startswith(".."):
            out.append({"kind": kind, "rel": rel, "digest": datum["digest"]})
    return out


def _export(args: argparse.Namespace, run_dir: Path, out_name: str, layout: Any, egomotion: Any, sensor_export: Any,
            cio: Any) -> Path:
    lay = dataset.SplitLayout.resolve(args.data_root, args.split)
    cat = dataset.Catalog(lay)
    accepted = dataset.label_types_for_split(args.split) if not args.all_recordings else ("manual", "auto")
    recs = [r for r in cat.recordings() if dataset.recording_label_type(r) in accepted]
    writer = sensor_export.sensor_writer(
        run_dir, run_id=out_name, forbidden_roots=[layout.reference], overwrite=False,
        source={"kind": "loomy_direct", "config_name": CONFIG_NAME, "task_id": "sensor_export", "profile": None,
                "unsupported_tasks": [], "checkpoint": None, "checkpoint_sha256": None, "capture_level": "sensors",
                "capture_code_version": f"gtdebug_loomy_direct {LOOMY_DIRECT_VERSION}", "notes": "",
                "data_root": "reference test data (dyo_ground_truth_loomy, read-only)", "split": args.split,
                "bypasses_loomy_runtime": True,
                "cache": ({"source": cio.source.name, "read_through": True} if cio is not None else None)})
    writer.add_note("loomy_direct: the Loomy test data read with a stdlib Delta/parquet/PCD reader, bypassing the "
                    "Loomy runtime (decision 0001 prefers Loomy; read-only test-data path, not the production path). "
                    "Interpretations: features/real_test_data.md.")
    for n in lay.notes + [f"skipped {s}" for s in cat.skipped]:
        writer.add_note(n)
    writer.add_note(f"recordings kept for split '{args.split}' (label types {list(accepted)}): {len(recs)} of "
                    f"{len(cat.recordings())}")
    if args.no_gt:
        writer.add_note("--no-gt: labels not exported (no-GT run)")
    if not args.bev_filter:
        writer.add_note("--all-boxes: boxes outside the GT BEV are kept (the GT loader drops them)")

    sensors: dict[str, dict] = {}
    radar_fields: list[str] = []
    cams_manifest: dict[str, dict] = {}
    seq_names: dict[str, str] = {}
    stats = {"frames": 0, "gt": 0, "ignore": 0, "dropped_outside_bev": 0, "dropped_unknown": 0, "lidar_points": 0,
             "radar_points": 0, "lidar_cut": 0, "images": 0}
    t0 = time.time()
    with_lidar = bool(getattr(args, "with_lidar", False))
    if args.max_lidar_points and not with_lidar:
        print("WARNING: --max-lidar-points has no effect without --with-lidar (no lidar points are read)", flush=True)
    writer.add_note("reference lidar " + ("stored (--with-lidar)" if with_lidar else
                    "not loaded (opt-in: --with-lidar / STDLIB_LIDAR=1); frames are still those with a lidar sample"))
    # first pass: radar field union (gen5 13 fields, gen7 15)
    plans = []
    for rec in recs:
        rf = dataset.build_frames(cat, rec)
        if args.max_frames:
            rf.frames = rf.frames[:args.max_frames]
        plans.append(rf)
        if rf.rejected:
            writer.add_note(f"{rec['name']}: {rf.rejected} target samples rejected (incomplete frame)")
    for rf in plans:
        if rf.frames:
            pc = dataset.load_points(cat, rf.frames[0].radar)
            for f in pc.fields:
                if f not in radar_fields:
                    radar_fields.append(f)
    for rf in plans:
        rec = rf.recording
        stem = os.path.splitext(rec.get("split_file_name") or rec["name"])[0]
        seq_id = f"r{rec.get('partition_id', 0)}_{rec.get('vehicle_name') or 'veh'}_{stem[-15:]}".replace(" ", "_")
        seq_id = "".join(ch if ch.isalnum() or ch in "_-." else "_" for ch in seq_id)
        seq_names[seq_id] = rec["name"]
        writer.begin_sequence(seq_id, name=rec["name"])
        manual = dataset.recording_label_type(rec) == "manual"
        tracker = egomotion.AbsoluteEgoTracker()
        track_ids: dict[str, int] = {}
        cam_calib = {cid: dataset.camera_calibration(rf.streams[s]) for cid, s in dataset.CAMERAS}
        for cid, c in cam_calib.items():
            cams_manifest.setdefault(cid, {"id": cid, "model": c["model"], "image_size": c["image_size"],
                                           "stream": c["stream"], "sensor_name": c["sensor_name"]})
        devices = None
        for fr in rf.frames:
            ts = fr.timestamp_ns
            # --- points (the lidar sample still selects the frame, as in the GT loader; its points are only read with
            # --with-lidar: decoding up to 460k points per frame is the slowest step of this export)
            lidar_names = ["x", "y", "z", "intensity", "delta_t", "point_time_offset"]
            lid_bytes, lk = b"", 0
            if with_lidar:
                lid = dataset.load_points(cat, fr.lidar)
                xs, ys = lid.columns["x"], lid.columns["y"]
                keep = [i for i in range(lid.num_points)
                        if abs(xs[i]) < dataset.LIDAR_XY_LIMIT and abs(ys[i]) < dataset.LIDAR_XY_LIMIT
                        and math.isfinite(xs[i]) and math.isfinite(ys[i])][:dataset.LIDAR_MAX_POINTS]
                stats["lidar_cut"] += lid.num_points - len(keep)
                keep_idx = None if len(keep) == lid.num_points else keep
                nan_col = [math.nan] * lid.num_points
                ptime = ([(int(t) - ts) / 1e9 for t in lid.columns["timestamp"]] if "timestamp" in lid.columns
                         else nan_col)
                cols = [lid.columns["x"], lid.columns["y"], lid.columns["z"],
                        [float(v) for v in lid.columns.get("intensity", nan_col)], nan_col, ptime]
                base = keep_idx if keep_idx is not None else range(lid.num_points)
                if args.max_lidar_points and len(base) > args.max_lidar_points:
                    stride = math.ceil(len(base) / args.max_lidar_points)
                    keep_idx = list(base[::stride])
                    ls = sensors.setdefault("lidar", {})
                    ls["subsampled_stride_max"] = max(stride, ls.get("subsampled_stride_max", 1))
                lid_bytes, lk = rows_bytes(cols, keep_idx)
            rad = dataset.load_points(cat, fr.radar)
            rcols = [rad.columns.get(f, [math.nan] * rad.num_points) for f in radar_fields]
            ridx = list(range(min(rad.num_points, dataset.RADAR_MAX_POINTS))) if rad.num_points > dataset.RADAR_MAX_POINTS else None
            rad_bytes, rk = rows_bytes([[float(v) for v in c] for c in rcols], ridx)
            if devices is None:
                devices = infer_radar_devices(rad.columns["device_role"], rad.columns["x"], rad.columns["y"],
                                              rec.get("vehicle_details"))
                for d in devices:
                    d["recording"] = seq_id
                    d["radar_stream"] = rf.radar_stream
                sensors.setdefault("radar", {}).setdefault("devices", []).extend(devices)
            stats["lidar_points"] += lk
            stats["radar_points"] += rk
            tensors = {"s0.radar.points": ("f32", rad_bytes, [rk, len(radar_fields)])}
            if with_lidar:
                tensors = {"s0.lidar.points": ("f32", lid_bytes, [lk, len(lidar_names)]), **tensors}
                sensors.setdefault("lidar", {})["names"] = lidar_names
            # --- ego (schema 1.4 fields, same conventions as adapters/capture egomotion: world = first frame)
            vals = dataset.odometry_values(fr.odometry)
            world, rel = tracker.update(vals["pose"], vals["timestamp_ns"])
            ego_motion = egomotion.ego_motion_record(vals)
            ego_motion["source"] = "loomy_direct_odometry"
            # --- labels
            gt: list[dict] = []
            label_info: dict[str, Any] = {}
            if not args.no_gt:
                lr = dataset.parse_label(dataset.load_label(cat, fr.label), manual=manual, track_ids=track_ids,
                                         bev_filter=args.bev_filter)
                gt = lr.gt
                stats["gt"] += sum(1 for g in gt if not g["ignore"])
                stats["ignore"] += lr.ignore
                stats["dropped_outside_bev"] += lr.dropped_outside_bev
                stats["dropped_unknown"] += lr.dropped_unknown
                label_info = {"dropped_outside_bev": lr.dropped_outside_bev, "dropped_unknown_label": lr.dropped_unknown,
                              "dropped_cap": lr.dropped_cap, "ignore": lr.ignore, "label_timestamp_ms": lr.label_timestamp_ms,
                              "label_variant": lr.variant}
            # --- cameras
            cameras = []
            for cid, _ in dataset.CAMERAS:
                s = fr.images[cid]
                src = cat.datum_path(s["image"])
                rel_img = f"images/{seq_id}/{fr.index:06d}/{cid}.jpeg"
                dst = run_dir / rel_img
                dst.parent.mkdir(parents=True, exist_ok=True)
                data = read_bytes(src)
                if data[:3] != b"\xff\xd8\xff":
                    raise dataset.DatasetError(f"{src}: not a JPEG")
                with open(long_path(dst), "wb") as fh:
                    fh.write(data)
                stats["images"] += 1
                c = dict(cam_calib[cid])
                cameras.append({"id": cid, "image": rel_img, "image_size": c["image_size"], "model": c["model"],
                                "intrinsics": c["intrinsics"], "R": c["R"], "t": c["t"],
                                "extrinsics_source": c["extrinsics_source"], "image_timestamp_ns": int(s["timestamp"])})
            frame = {"gt": gt, "detections": [], "memory_selected_slots": None, "cameras": cameras,
                     "ego_pose": world, "ego_motion": ego_motion, "rel_ego": rel,
                     "sensor_stats": {"points": ({"lidar": lk, "radar": rk} if with_lidar else {"radar": rk})},
                     "source_frame_idx": fr.index,
                     "loomy": {"recording": rec["name"], "label_type": dataset.recording_label_type(rec),
                               "target_stream": rf.target_stream, "radar_stream": rf.radar_stream,
                               "stream_dt_ms": {k: round(v / 1e6, 3) for k, v in fr.dt_ns.items()},
                               **({"lidar_sample": fr.lidar["point_cloud"]["digest"][:16]} if with_lidar else {}),
                               "radar_sample": fr.radar["point_cloud"]["digest"][:16],
                               "label_sample": fr.label["annotation"]["digest"][:16],
                               "datums": _datums(cat, fr, args.data_root, with_lidar), **label_info}}
            writer.write_frame(seq_id, fr.index, timestamp_ns=ts, frame=frame, tensors=tensors)
            stats["frames"] += 1
            print(f"  {seq_id}/{fr.index:06d}: lidar {lk if with_lidar else 'not loaded'}, radar {rk}, gt {len(gt)}  "
                  f"({time.time() - t0:.1f}s)",
                  flush=True)

    specs = []
    lidar_names = (sensors.get("lidar") or {}).get("names") or ["x", "y", "z", "intensity", "delta_t", "point_time_offset"]
    if with_lidar:
        lspec = sensor_export.sensor_spec("lidar", "lidar", lidar_names, "lidar_motion_compensated_ref_center (PCD)",
                                          {"mount": [1.3, 0.0, 1.9], "notes": "Velodyne reference lidar, ego-motion "
                                           "compensated, undistorted; points in the vehicle frame; loader cut |x|,|y| < 304 m"})
        lspec["fields"] = [_field_spec(n, LIDAR_FIELD_INFO) for n in lidar_names]
        if (sensors.get("lidar") or {}).get("subsampled_stride_max"):
            lspec["subsampled_stride_max"] = sensors["lidar"]["subsampled_stride_max"]
        specs.append(lspec)
    rspec = sensor_export.sensor_spec("radar", "radar", radar_fields, "radar_combined_gen5 / _gen7 (PCD)",
                                      {"devices": (sensors.get("radar") or {}).get("devices", []),
                                       "notes": "all radars of the recording accumulated in one cloud (as loaded); "
                                                "gen5 files have 13 fields, gen7 15 (missing -> NaN)"})
    rspec["fields"] = [_field_spec(n, RADAR_FIELD_INFO) for n in radar_fields]
    specs.append(rspec)
    for cid in cams_manifest:
        specs.append({"id": cid, "kind": "camera", "frame": "vehicle", "camera_id": cid, "fields": []})
    model = sensor_export.placeholder_model(list(dataset.CLASSES), dataset.BEV_RANGE, CONFIG_NAME, specs)
    model["cameras"] = list(cams_manifest.values())
    model["notes"] = [{"id": "LD-1", "level": "info", "text": "No model: GT / sensors only (loomy_direct test data)."},
                      {"id": "LD-2", "level": "warn", "text": "Class 'Animal' id order not verifiable (external "
                       "label_set package); the 4 parent classes follow dyo_label_utils.py:16-32."}]
    writer.update_model(**model)
    writer.add_note("stats: " + ", ".join(f"{k} {v}" for k, v in stats.items()))
    writer.finalize()
    print(f"bundle written: {run_dir} ({stats['frames']} frames, {time.time() - t0:.1f}s)")
    return run_dir


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=DEFAULT_DATA_ROOT, help="dyo_ground_truth_loomy folder (read-only)")
    ap.add_argument("--split", default="tiny_test")
    ap.add_argument("--config-name", dest="config_name", default=GT_CONFIG_NAME,
                    help="only the GT config is supported (this reader implements its 5v5r1l streams); any other "
                         "name, e.g. a 1v5r config, is refused")
    ap.add_argument("--out", default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--no-gt", action="store_true", help="do not export labels (no-GT run)")
    ap.add_argument("--all-boxes", dest="bev_filter", action="store_false",
                    help="keep boxes outside the GT BEV (the loader drops them)")
    ap.add_argument("--all-recordings", action="store_true", help="ignore the per-split label-type filter")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--max-lidar-points", type=int, default=0, help="stride-subsample lidar (0 = all)")
    ap.add_argument("--with-lidar", dest="with_lidar", action="store_true",
                    help="also read and store the reference lidar points (slow; default: not read, the frames are still "
                         "those that have a lidar sample, as the GT loader selects them)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--cache", action="store_true",
                    help="read the dataset through the workbench disk cache (config/cache.toml; W24)")
    ap.add_argument("--to-cache", action="store_true",
                    help="write the bundle to <cache_root>/bundles/<run> instead of artifacts/runs")
    ap.add_argument("--cache-root", default=None, help="override the cache root (default: config / GTWB_CACHE_ROOT)")
    ap.add_argument("--offline", action="store_true", help="with --cache: never touch the source (cache only)")
    return ap


def main(argv: list[str] | None = None) -> int:
    export(build_parser().parse_args(argv))
    return 0
