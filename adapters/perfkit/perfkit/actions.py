"""Where to optimise: a catalogue from stage / phase to file:function, and the ranked bottleneck list (design 3.5)."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

CAP = "adapters/capture/gtdebug_capture/"
# name -> (file:function, hint)
STAGE_ACTIONS: dict[str, tuple[str, str]] = {
    "data": (CAP + "run_capture.py:iterate_batches / ordering.py:ordered_by_sequence",
             "loader wait: more --num_workers, the local mirror instead of remote data, check the ordering buffer"),
    "skip": (CAP + "run_capture.py:iterate_slots / iterate_batches",
             "reading frames that are not kept: lower --max_frames tails / select sequences / idle stop"),
    "transfer": (CAP + "run_capture.py:transfer", "host-to-GPU copy and the datamodule's batch hook"),
    "forward": ("reference model predict_step (not ours)",
                "undetermined at L0: try --batch, a larger eval batch, or the L1 level once it exists"),
    "decode": (CAP + "run_capture.py:main (head.decoder, reference metrics)",
               "the head decoder call and the reference evaluator update; turn off --reference-metrics to compare"),
    "extract": (CAP + "run_capture.py:extract_gt / sensor_export.py:batch_clouds",
                "GT extraction and sensor clouds (only with --sensor-points): GPU to CPU copies"),
    "frame_record": (CAP + "convert.py:project_sample_points / hooks.py:CaptureHooks.pop_frame",
                     "Python projection loops and the hook copies to the CPU; a lower --level captures less"),
    "explain": (CAP + "explain/runtime.py:ExplainCapture.finish_frame / run_capture.py:patch_tensors",
                "explain flags and feature patches; switch them off to compare"),
    "cameras": (CAP + "cameras.py:CameraExporter.frame", "JPEG encoding of the camera images; fewer cameras / lower quality"),
    "sink": (CAP + "bundle_writer.py:_atomic_write_bytes / BundleWriter.write_frame",
             "per-frame files (tensor blob, index, frame JSON, images): a faster disk, fewer tensors (lower --level), "
             "no live progress files"),
    "manifest_flush": (CAP + "bundle_writer.py:BundleWriter.flush_manifest / run_capture.py:main (flush every 10 frames)",
                       "the manifest is rewritten in full every 10 frames: its size grows with the run (O(n^2) bytes)"),
    "other": (CAP + "run_capture.py:main", "time inside a forward that no stage covers (loop bookkeeping)"),
}
PHASE_ACTIONS: dict[str, tuple[str, str]] = {
    "import_torch": (CAP + "run_capture.py:main", "importing torch and the capture modules"),
    "config": (CAP + "run_capture.py:build_config", "building the model config (reference imports, overrides)"),
    "scene_plan": (CAP + "scene_source.py:ensure_plan", "validating the scene recordings"),
    "model_build": (CAP + "run_capture.py:build_inference_module", "building the model (reference code)"),
    "checkpoint_load": (CAP + "run_capture.py:load_weights", "reading the checkpoint (read twice: also hashed)"),
    "checkpoint_hash": (CAP + "run_capture.py:sha256_file", "SHA-256 of the checkpoint: reuse a known hash"),
    "to_device": (CAP + "run_capture.py:main (module.to)", "moving the model to the device"),
    "hooks_setup": (CAP + "hooks.py:CaptureHooks.register", "registering hooks, creating writers"),
    "extras_setup": (CAP + "run_capture.py:main", "head-input saver / reference metrics setup"),
    "teardown": (CAP + "run_capture.py:main (finally)", "final drains, reference metrics, manifest fields, finalize"),
    "data_module_create": (CAP + "run_capture.py:iterate_batches", "building the datamodule"),
    "dm_setup": (CAP + "run_capture.py:iterate_batches (dm.setup)", "opening the dataset index (remote data: minutes)"),
    "scene_setup": (CAP + "scene_source.py:iterate_scene_batches", "opening one recording"),
    "data_tail": (CAP + "run_capture.py:iterate_batches", "waiting for the loader to report the end"),
}
MIN_SHARE = 0.01   # items below 1 % of the wall time are not listed


def actions(summary: Mapping[str, Any], verdict: Mapping[str, Any] | None = None, top: int = 5) -> list[dict[str, Any]]:
    """The ``top`` biggest items (stages and setup phases) by share of the run's wall time, each with the code to look
    at. ``verdict`` (classify output) adds its detail to the item of its class's leading stage."""
    items: list[dict[str, Any]] = []
    for name, st in (summary.get("stages") or {}).items():
        items.append({"kind": "stage", "name": name, "ms": st["total_ms"], "share": st.get("wall_share", 0.0)})
    for ph in summary.get("phases") or []:
        items.append({"kind": "phase", "name": ph["name"], "ms": ph["ms"], "share": ph.get("wall_share", 0.0)})
    items = [i for i in items if i["share"] >= MIN_SHARE]
    items.sort(key=lambda i: -i["ms"])
    out = []
    for i in items[:top]:
        cat = STAGE_ACTIONS if i["kind"] == "stage" else PHASE_ACTIONS
        where, hint = cat.get(i["name"], ("", "no catalogue entry"))
        out.append({**i, "headroom_x": round(1.0 / (1.0 - i["share"]), 3) if i["share"] < 1.0 else None,
                    "where": where, "hint": hint})
    if out and verdict and verdict.get("detail"):
        out[0]["verdict_detail"] = verdict["detail"]
    return out
