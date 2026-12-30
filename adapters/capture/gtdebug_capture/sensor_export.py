"""``run_capture --no-model``: export sensor points (schema 1.2) through the config's Loomy data module, no checkpoint.

What is written per frame (schemas/README.md, "Schema 1.2: sensor data"):
  - ``s0.<sensor>.points`` [K, F]: every point field **as loaded**, padding rows (NaN xyz) removed, field names in
    ``manifest.model.sensors[].fields`` (x, y, z, then the loader's feature names in order)
  - GT boxes (``extract_gt``, the same code as model captures), empty when the split has no labels
  - camera images + calibration of every camera input of the batch (``cameras.py``; ``--no-images`` turns it off),
    ``manifest.model.cameras`` / camera ``sensors`` entries / ``camera_export`` as adapters/loomy_direct writes them
  - no detections, no query tensors; ``manifest.model`` is a minimal placeholder (1 slot, 1 layer) so readers that
    expect a model block still load the bundle, and ``manifest.source.kind = "sensor_export"``

The pure parts (field names, padding removal, subsampling, the model placeholder, sensor specs and the frame writer)
are stdlib and unit-tested (tests/capture/test_sensor_export.py). ``export_main`` needs torch and the model
environment and has **not been run** (this workstation has no torch); usage in features/sensor_player.md.
"""
from __future__ import annotations

import contextlib
import math
from collections.abc import Iterable, Sequence
from typing import Any

# Fields the Alliance loaders deliver (xtorch_common/datasets/alliance/definitions.py:60-68); used only when the
# loader object does not expose its own list.
DEFAULT_LIDAR_FEATURES = ("intensity", "delta_t")
DEFAULT_RADAR_FEATURES = ("radial_velocity_over_ground", "rcs", "delta_t", "device_role", "device_model")

FIELD_INFO: dict[str, tuple[str, str]] = {
    "x": ("m", "vehicle frame"), "y": ("m", "vehicle frame"), "z": ("m", "vehicle frame"),
    "intensity": ("0..255", "lidar reflectivity as loaded"),
    "delta_t": ("s", "point time relative to the frame (lidar: NaN from the Loomy loader, F-58)"),
    "radial_velocity_over_ground": ("m/s", "ego-motion compensated Doppler"),
    "radial_velocity": ("m/s", "raw Doppler"),
    "rcs": ("dBsm", "radar cross section"),
    "signal_to_noise_ratio": ("dB", "detection SNR"),
    "device_role": ("id", "radar sensor id"),
    "device_model": ("id", "radar generation"),
}

SENSOR_SCHEMA_VERSION = "1.2.0"

# InputDataId member name -> (sensor id, kind)
SENSOR_STREAMS = {"REF_LIDAR": ("lidar", "lidar"), "FRONT_LIDAR": ("front_lidar", "lidar"), "RADAR": ("radar", "radar")}


class SensorExportError(ValueError):
    pass


def field_names(kind: str, features: Sequence[str] | None, num_features: int) -> tuple[list[str], str | None]:
    """(names for x, y, z + features, note). Falls back to f<k> names when the count does not match."""
    feats = list(features) if features is not None else list(DEFAULT_RADAR_FEATURES if kind == "radar"
                                                            else DEFAULT_LIDAR_FEATURES)
    if len(feats) == num_features:
        return ["x", "y", "z", *feats], None
    names = ["x", "y", "z", *[f"f{k}" for k in range(num_features)]]
    return names, (f"{kind}: loader reports {num_features} feature channels but the feature list {feats} has "
                   f"{len(feats)}; exported as f0..f{num_features - 1}")


def sensor_spec(sensor_id: str, kind: str, names: Sequence[str], source: str, extra: dict | None = None) -> dict:
    fields = []
    for n in names:
        unit, desc = FIELD_INFO.get(n, ("", ""))
        fields.append({"name": n, "unit": unit, "description": desc})
    spec = {"id": sensor_id, "kind": kind, "frame": "vehicle", "fields": fields, "tensor": f"s0.{sensor_id}.points",
            "source": source}
    spec.update(extra or {})
    return spec


def real_rows(xyz: Iterable[Sequence[float]], feats: Iterable[Sequence[float]]) -> list[list[float]]:
    """Concatenate xyz and features per point, dropping padding rows (any non-finite xyz, loader fixed length)."""
    out = []
    for p, f in zip(xyz, feats, strict=False):
        if len(p) < 3 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in p[:3]):
            continue
        out.append([float(p[0]), float(p[1]), float(p[2]), *[float(v) for v in f]])
    return out


def subsample(rows: list, max_points: int | None) -> tuple[list, int]:
    """Deterministic stride subsample to at most max_points rows; returns (rows, stride)."""
    if not max_points or len(rows) <= max_points:
        return rows, 1
    stride = math.ceil(len(rows) / max_points)
    return rows[::stride], stride


def sensor_writer(run_dir: Any, **kw: Any):
    """A BundleWriter whose manifest declares schema 1.2.0 (sensor points); everything else unchanged."""
    from .bundle_writer import BundleWriter

    class SensorBundleWriter(BundleWriter):
        def manifest(self) -> dict:
            m = super().manifest()
            m["schema_version"] = SENSOR_SCHEMA_VERSION
            return m

    return SensorBundleWriter(run_dir, **kw)


def placeholder_model(classes: Sequence[str], bev_range: dict | None, config_name: str, sensors: list[dict]) -> dict:
    """manifest.model for a bundle without a model (schema 1.2 sensor export)."""
    return {"num_learned_queries": 1, "num_memory_tokens": 0, "num_layers": 1, "embed_dim": 0,
            "classes": list(classes) or ["object"],
            "bev_range": bev_range or {"x": [-96.0, 192.0], "y": [-48.0, 48.0], "z": [-5.0, 5.0]},
            "cameras": [], "feature_maps": [], "config_name": config_name, "task_id": "sensor_export",
            "head_type": "none", "sensors": sensors}


def write_sensor_frame(writer: Any, seq_id: str, index: int, timestamp_ns: int, gt: list, ego_pose: Any,
                       clouds: dict[str, tuple], extra: dict | None = None, sink: Any = None) -> dict:
    """One frame: GT + ``s0.<sensor>.points`` tensors (+ camera views via ``extra``: ``cameras`` and the pending
    images of ``cameras.PENDING_KEY``, written by ``sink`` = ``cameras.image_sink(writer, exporter)``).

    ``clouds`` = {sensor_id: (dtype f32|f16, rows[, width])}; width (number of fields) keeps an empty cloud [0, F].
    """
    tensors = {}
    counts = {}
    for sid, spec in clouds.items():
        dtype, rows = spec[0], spec[1]
        if dtype not in ("f32", "f16"):
            raise SensorExportError(f"{sid}: dtype must be f32 or f16")
        width = len(rows[0]) if rows else (int(spec[2]) if len(spec) > 2 else 0)
        if len(spec) > 2 and rows and width != int(spec[2]):
            raise SensorExportError(f"{sid}: rows have {width} fields, expected {spec[2]}")
        if any(len(r) != width for r in rows):
            raise SensorExportError(f"{sid}: ragged point rows")
        tensors[f"s0.{sid}.points"] = (dtype, rows if rows else [], [len(rows), width])
        counts[sid] = len(rows)
    frame = {"gt": gt, "detections": [], "memory_selected_slots": None, "cameras": [],
             "sensor_stats": {"points": counts}}
    if ego_pose is not None:
        frame["ego_pose"] = ego_pose
    frame.update(extra or {})
    write = sink if sink is not None else writer.write_frame
    return write(seq_id, index, timestamp_ns=timestamp_ns, frame=frame, tensors=tensors or None)


# ---------------------------------------------------------------------------------------------------------------
# model-environment part (torch); unverified on this workstation
# ---------------------------------------------------------------------------------------------------------------


def _loader_features(config: Any, kind: str) -> list[str] | None:
    """Feature names the config's loaders use, if exposed; else the Alliance definitions."""
    try:
        from xtorch_common.datasets.alliance import definitions as d
        return list(d.RADAR_FEATURES_TO_LOAD if kind == "radar" else d.LIDAR_FEATURES_TO_LOAD)
    except Exception:
        return None


def _to_lists(t: Any) -> list:
    if hasattr(t, "detach"):   # a torch tensor (duck-typed: the stdlib tests pass nested lists)
        return t.detach().float().cpu().tolist()
    return [list(r) for r in t]


def debug_rows(xyz: Iterable[Sequence[float]], debug: Iterable[Sequence[float]]) -> list[list[float]]:
    """The debug columns of the rows ``real_rows`` keeps (same padding mask, same order)."""
    return [r[3:] for r in real_rows(xyz, debug)]


def debug_tensors(debug_out: dict[str, tuple[list[str], list]]) -> dict[str, tuple]:
    """``s0.<sensor>.debug`` tensors [K, F] (f32) of one frame from ``batch_clouds(..., debug_out=)``."""
    return {f"s0.{sid}.debug": ("f32", rows, [len(rows), len(names)]) for sid, (names, rows) in debug_out.items()}


def batch_clouds(batch: Any, config: Any, specs: dict, add_note: Any, max_lidar_points: int | None,
                 lidar_dtype: str = "f32", b: int = 0, radar_debug: dict | None = None,
                 debug_out: dict | None = None) -> dict[str, tuple]:
    """{sensor id: (dtype, rows, num_fields)} for every point stream of a batch (padding removed, lidar stride-
    subsampled to ``max_lidar_points``); fills ``specs`` (manifest sensor specs) on first sight. Used by the
    ``--no-model`` export and by model captures that need points (recorder triggers, feature patches).

    ``radar_debug`` (a scene-source sidecar, ``scene_source.split_sidecar``) + ``debug_out``: the radar's raw debug
    fields, one row per kept radar point (``debug_out[sid] = (field names, rows)``; the spec gets ``debug_fields`` /
    ``debug_tensor``). The points themselves are not changed."""
    from xcontract.data.definitions.inputs import InputDataId
    from xcontract.data.definitions.usage import ValueKey

    clouds: dict[str, tuple] = {}
    for member, (sid, kind) in SENSOR_STREAMS.items():
        key = getattr(InputDataId, member, None)
        if key is None or key not in batch:
            continue
        data = batch[key][ValueKey.DATA]
        if type(data).__name__ == "VoxelizedPointCloud":
            if sid not in specs:
                add_note(f"{sid}: pre-voxelized input, not exported")
                specs[sid] = None
            continue
        pc, pf = data[0], data[1]   # (point_cloud [B,N,3], point_features [B,N,F]) as in check_lidar_nan
        xyz, feats = _to_lists(pc[b]), _to_lists(pf[b])   # batch element b
        num_f = len(feats[0]) if feats else 0
        if specs.get(sid) is None:
            names, note = field_names(kind, _loader_features(config, kind), num_f)
            if note:
                add_note(note)
            specs[sid] = sensor_spec(sid, kind, names, f"InputDataId.{member}")
        rows = real_rows(xyz, feats)
        if radar_debug is not None and debug_out is not None and kind == "radar":
            from .scene_source import sidecar_names

            vals = _to_lists(radar_debug["values"][b])
            names_d = sidecar_names(radar_debug)
            if len(vals) != len(xyz) or (vals and len(vals[0]) != len(names_d)):
                add_note(f"{sid}: radar debug fields do not match the points ({len(vals)} rows vs {len(xyz)}, "
                         f"{len(names_d)} names); not stored")
            elif specs[sid].get("debug_fields") not in (None, names_d):
                # the manifest names the columns once (first frame): a frame with another field set is not stored
                dropped = specs[sid].get("debug_frames_dropped", 0)
                if not dropped:
                    add_note(f"{sid}: the radar debug fields of a frame differ from the first frame's ({len(names_d)} "
                             f"vs {len(specs[sid]['debug_fields'])} names): such frames are stored without them "
                             "(count: debug_frames_dropped of the sensor spec)")
                specs[sid]["debug_frames_dropped"] = dropped + 1
            else:
                debug_out[sid] = (names_d, debug_rows(xyz, vals))
                specs[sid]["debug_fields"] = names_d
                specs[sid]["debug_tensor"] = f"s0.{sid}.debug"
        mx = max_lidar_points if kind == "lidar" else None
        rows, stride = subsample(rows, mx)
        if stride > 1:
            specs[sid]["subsampled_stride_max"] = max(stride, specs[sid].get("subsampled_stride_max", 1))
        clouds[sid] = (lidar_dtype if kind == "lidar" else "f32", rows, len(specs[sid]["fields"]))
    return clouds


def export_main(args: Any) -> int:
    """Called by run_capture.main for --no-model (after the same isolation as a model capture)."""
    import json
    import time
    from pathlib import Path

    from . import CAPTURE_CODE_VERSION, config_snapshot, safety
    layout = safety.resolve_layout()
    ws, reference = layout.output_root, layout.reference
    run_id = args.run_id or f"{time.strftime('%Y_%m_%d_%H%M%S')}_sensor_export"
    run_dir = Path(args.out) if args.out else ws / "artifacts" / "runs" / run_id
    safety.assert_output_allowed(run_dir, reference=reference, workspace_root=ws)
    import os
    pythonpath_roots = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    safety.assert_not_inside_any(run_dir, pythonpath_roots)
    safety.apply_isolation(run_dir, reference=reference, workspace_root=ws, extra_env={})
    (run_dir / "_env" / "cwd").mkdir(parents=True, exist_ok=True)
    os.chdir(run_dir / "_env" / "cwd")

    import torch  # noqa: F401  (after isolation)
    from xcontract.data.definitions.inputs import InputDataId

    from . import surround
    from .run_capture import build_config, extract_gt, has_label_key, iterate_batches, sanitize_seq_id
    from .scene_source import is_scene as is_scene_args

    surround_on = surround.enabled(args)
    if surround_on:   # --surround-cameras: the TV cameras are views like any other here (no model input to protect)
        try:
            surround.check_args(args, scene=is_scene_args(args))
        except surround.SurroundError as e:
            raise SystemExit(f"--surround-cameras: {e}") from e
        args.surround_stats = surround.SurroundStats()
    safety.assert_bytecode_disabled()
    config, notes = build_config(args, run_dir, reference)
    from .scene_source import ensure_plan, is_scene, scene_provenance

    source: dict[str, Any] = {"kind": "sensor_export", "config_name": args.config_name, "task_id": "sensor_export",
                              "profile": None, "unsupported_tasks": [], "checkpoint": None,
                              "checkpoint_sha256": None, "capture_level": "sensors",
                              "capture_code_version": CAPTURE_CODE_VERSION, "notes": "",
                              **config_snapshot.source_field(args)}
    if getattr(args, "loomy_sampling", None):   # --loomy-shuffle / --loomy-seed: say how the frames were sampled
        source["sampling"] = args.loomy_sampling
    data_block = None
    if is_scene(args):   # a recording export: say so (source.data.gt false: no precision / recall in the workbench)
        data_block = scene_provenance(ensure_plan(config, args, reference), args)
        source["data"] = data_block
        source["split"] = None
    writer = sensor_writer(run_dir, run_id=run_id, forbidden_roots=[reference, *pythonpath_roots], overwrite=False,
                           live=bool(getattr(args, "live_progress", False)), source=source)
    for n in notes:
        writer.add_note(n)
    writer.add_note("run_capture --no-model: sensor points as loaded by " +
                    ("the scene reader (--source scene, no ground truth)" if data_block else "the config's Loomy data module") +
                    "; no model, "
                    "no detections; ego_pose / ego_motion / rel_ego from the batch EgoMotionData (schema 1.4); "
                    "camera images + calibration from the batch MultiViewFrameData (cameras.py) unless --no-images")
    from . import cameras as cam_mod

    cam_exp = cam_mod.CameraExporter(cam_mod.options_from_args(args, default_on=True), writer.add_note)
    sink = cam_mod.image_sink(writer, cam_exp)

    def model_block(classes_now: list[str]) -> dict:
        views = list(cam_exp.views.values())
        m = placeholder_model(classes_now, None, args.config_name,
                              [v for v in specs.values() if v] + cam_mod.sensor_specs(views))
        m["cameras"] = cam_mod.manifest_cameras(views)
        m["camera_export"] = cam_exp.manifest()
        return m

    from .egomotion import FrameEgo

    ego = FrameEgo(fallback=None, preferred_keys=[getattr(InputDataId, "ODOM", None)])
    last_seq = None
    specs: dict[str, dict] = {}
    taken: set[str] = set()
    seq_ids: dict[str, str] = {}
    counters: dict[str, int] = {}
    from .convert import cover_classes, normalise_gt_classes

    classes: list[str] = []
    max_cls = -1
    n = 0
    from .run_capture import progress
    from .timing import FrameTimer

    timer = FrameTimer()   # no model: data wait vs export (stage "capture"); no GPU stages
    every_t = max(1, int(getattr(args, "progress_every", 1) or 1)) * 5
    try:
        for seq_name, src_idx, batch in iterate_batches(config, args):
            timer.start_frame()
            if seq_name not in seq_ids:
                seq_ids[seq_name] = sanitize_seq_id(seq_name, taken)
                writer.begin_sequence(seq_ids[seq_name], name=seq_name)
            sid_seq = seq_ids[seq_name]
            if seq_name != last_seq:
                ego.reset()
                last_seq = seq_name
            clouds = batch_clouds(batch, config, specs, writer.add_note, args.max_lidar_points, args.lidar_dtype)
            gt, ts = extract_gt(batch)
            max_cls = max(max_cls, normalise_gt_classes(gt))  # ignore class -1 -> ignore box; subclass ids covered
            ego_fields, _ = ego.frame_fields(batch, ts)  # schema 1.4: ego pose / motion from EgoMotionData
            if ego.key is None and not ego.missing_noted:
                writer.add_note("ego motion: no EgoMotionData in the batch; ego_pose stays identity")
                ego.missing_noted = True
            if not ts and ego_fields.get("ego_motion"):
                ts = int(ego_fields["ego_motion"]["timestamp_ns"])
            idx = counters.get(sid_seq, 0)
            counters[sid_seq] = idx + 1
            views = cam_exp.extract(batch)
            if surround_on:
                for warn in (args.surround_stats.observe([v.id for v in views]),
                             args.surround_stats.observe_label(has_label_key(batch))):
                    if warn:
                        progress(warn)
                        writer.add_note(warn)
            radar_pts = {k: v[1] for k, v in clouds.items() if (specs.get(k) or {}).get("kind") == "radar"}
            cams, pending, cam_checks = cam_exp.frame(views, gt, radar_pts)
            extra = {"source_frame_idx": src_idx, **{k: v for k, v in ego_fields.items() if k != "ego_pose"}}
            if cams:
                extra.update({"cameras": cams, cam_mod.PENDING_KEY: pending,
                              "capture_checks": {"cameras": cam_checks}})
            write_sensor_frame(writer, sid_seq, idx, ts, gt, ego_fields.get("ego_pose"), clouds, extra, sink=sink)
            n += 1
            if n % 10 == 0:
                writer.update_model(**model_block(cover_classes(classes, max_cls)))
                writer.flush_manifest()
            timer.end_frame()
            if n in (1, 3) or n % every_t == 0:
                progress(timer.line())
            timer.t = timer.clock()
    finally:
        try:
            from .run_capture import task_config  # noqa: F401
            tasks = config.multi_task_collection().trainable_tasks_and_dependencies()[0]
            for t in tasks:
                if hasattr(t, "_build_class_names_to_ids"):
                    from .convert import classes_from_mapping
                    classes = classes_from_mapping(t._build_class_names_to_ids())
                    break
        except Exception as e:
            writer.add_note(f"classes not resolved: {type(e).__name__}: {e}")
        writer.update_model(**model_block(cover_classes(classes, max_cls)))
        cam_exp.finish_notes()
        if surround_on:
            writer.add_note(args.surround_stats.text())
            progress(args.surround_stats.text())
        writer.add_note(f"frames exported: {n}")
        if timer.frames:
            writer.add_note(timer.summary_text())
            progress(timer.summary_text())
            with contextlib.suppress(OSError):
                timer.write(run_dir / "_env" / "timing.json")
        from .run_capture import wall_cap_note
        cap_note = wall_cap_note(args)
        if cap_note:
            writer.add_note(cap_note)
        writer.finalize()
    with open(run_dir / "_env" / "sensor_specs.json", "w", encoding="utf-8") as fh:
        json.dump([v for v in specs.values() if v], fh, indent=1)
    print(f"sensor bundle written: {run_dir} ({n} frames, sensors {sorted(specs)})")
    print("NEXT: run `py -I -B tools/integrity/integrity.py verify` against the reference checkout.")
    return 0
