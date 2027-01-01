"""Reading and writing the run unit (DR-02, DR-08): per recording the tables ``prediction`` and ``prediction_frame`` are
objects named by their fingerprint, the run is a manifest that lists them, written last. A run grows by writing a NEW
manifest that is the union (like a dataset version, DR-25); the old one stays, the objects are shared."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

import numpy as np

from sensor_state import __version__
from sensor_state.core import keys
from sensor_state.core.errors import Problem, UsageError
from sensor_state.core.eval_range import EvalRange
from sensor_state.core.versions import LAYOUT_VERSION
from sensor_state.ports import FactStore
from sensor_state.runs import tables
from sensor_state.runs.arrow_tables import to_table
from sensor_state.runs.model import PredictionBoxes, PredictionFrames, RunLimits, SourceInfo
from sensor_state.runs.port import PredictionReader
from sensor_state.store import catalog_entries


def family_id(info: SourceInfo, limits: RunLimits, model: Mapping[str, Any]) -> str:
    """Identity of the model side of a run: reader, its settings, limits and the model. Not the recordings."""
    doc = {"reader": info.reader, "version": info.reader_version, "kind": info.source_kind, "settings": info.settings,
           "limits": limits.as_dict(), "model": dict(sorted(model.items())), "tables": tables.PREDICTION_VERSION}
    return keys.fingerprint("run_family", json.dumps(doc, sort_keys=True, default=str))


def run_id_of(family: str, recordings: Mapping[str, str]) -> str:
    return keys.fingerprint("run", family, json.dumps(sorted(recordings.items())))


def _sha_keys(prefix: str, times: np.ndarray, index: np.ndarray) -> list[str]:
    return [hashlib.sha256(f"{prefix}|{t}|{i}".encode()).hexdigest()[:keys.KEY_LENGTH] for t, i in zip(times.tolist(), index.tolist(), strict=True)]


def order_in_frames(b: PredictionBoxes) -> np.ndarray:
    """Positions of the boxes ordered by frame, then score (highest first), then x, then y (the numbering rule)."""
    return np.lexsort((b.y_m, b.x_m, -b.score, b.frame_index))


def prediction_columns(family: str, recording_key: str, frames: PredictionFrames, b: PredictionBoxes) -> tuple[dict[str, Any], dict[str, Any]]:
    """The ``prediction`` and ``prediction_frame`` columns of one recording (primary data of the run)."""
    order = order_in_frames(b)
    fi = b.frame_index[order]
    time = frames.time_ns[fi] if len(fi) else np.zeros(0, dtype=np.int64)
    starts = np.flatnonzero(np.concatenate([[True], fi[1:] != fi[:-1]])) if len(fi) else np.zeros(0, dtype=np.int64)
    counts = np.diff(np.concatenate([starts, [len(fi)]])) if len(fi) else np.zeros(0, dtype=np.int64)
    index = np.arange(len(fi)) - np.repeat(starts, counts) if len(fi) else np.zeros(0, dtype=np.int64)
    def sel(a: np.ndarray) -> np.ndarray:
        return a[order]

    pred: dict[str, Any] = {
        "prediction_key": _sha_keys(f"prediction|{family}|{recording_key}", time, index),
        "recording_key": [recording_key] * len(fi),
        "prediction_time_ns": time,
        "pred_index": index,
        "score": sel(b.score),
        "pred_class": sel(b.pred_class),
        "pred_source_class": sel(b.source_class),
        "pred_x_m": sel(b.x_m), "pred_y_m": sel(b.y_m), "pred_z_m": sel(b.z_m),
        "pred_length_m": sel(b.length_m), "pred_width_m": sel(b.width_m), "pred_height_m": sel(b.height_m),
        "pred_yaw_deg": sel(b.yaw_deg), "pred_vx_m_s": sel(b.vx_m_s), "pred_vy_m_s": sel(b.vy_m_s),
        "pred_track_id": [t if h else None for t, h in zip(b.track_id[order].tolist(), b.has_track[order].tolist(), strict=True)],
        "pred_distance_m": np.hypot(b.x_m, b.y_m)[order],
    }
    n_per_frame = np.bincount(b.frame_index, minlength=frames.n) if b.n else np.zeros(frames.n, dtype=np.int64)
    pframe: dict[str, Any] = {
        "recording_key": [recording_key] * frames.n,
        "prediction_time_ns": frames.time_ns,
        "frame_number": frames.number,
        "n_predictions": n_per_frame,
    }
    return pred, pframe


def import_recording(store: FactStore, family: str, reader: PredictionReader, recording_key: str) -> dict[str, Mapping[str, Any]]:
    """Write (or find) the two objects of one recording; returns their finished-object records."""
    content = reader.fingerprint(recording_key)
    out: dict[str, Mapping[str, Any]] = {}
    built: tuple[dict[str, Any], dict[str, Any]] | None = None
    for name, spec in (("prediction", tables.PREDICTION), ("prediction_frame", tables.PREDICTION_FRAME)):
        fp = keys.fingerprint("run_object", name, tables.PREDICTION_VERSION, family, recording_key, content)
        info = store.object_info(fp)
        if info is None:
            if built is None:
                built = prediction_columns(family, recording_key, reader.frames(recording_key), reader.boxes(recording_key))
            cols = built[0] if name == "prediction" else built[1]
            info = store.write(spec, fp, recording_key, to_table(spec, cols))
        out[name] = info
    return out


def group_entry(spec_name: str, per_recording: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    spec = tables.SPECS[spec_name]
    recs = {r: {k: i[k] for k in ("file", "fp", "rows", "bytes", "sha256", "unknown_share")} for r, i in sorted(per_recording.items())}
    rows = sum(e["rows"] for e in recs.values())
    unknown = {c.name: (sum((e["unknown_share"].get(c.name) or 0.0) * e["rows"] for e in recs.values()) / rows if rows else None)
               for c in spec.columns}
    return {"version": spec.version, "level": spec.level, "key": spec.key_column, "spine": False, "needs": [], "sensors": [], "params": {},
            "columns": {c.name: c.type for c in spec.columns}, "not_computed_columns": [], "complete": True,
            "failed_recordings": [], "rows": rows, "unknown_share": unknown, "recordings": recs}


def earlier_runs(store: FactStore, family: str) -> list[dict[str, Any]]:
    loc = getattr(store, "loc", None)
    if loc is None:
        return []
    return [e for e in catalog_entries(loc, "run") if e.get("run_family_id") == family]


def write_run(store: FactStore, *, family: str, info: SourceInfo, limits: RunLimits, limits_source: Mapping[str, str],
              model: Mapping[str, Any], run_name: str, change_note: str, objects: Mapping[str, Mapping[str, Mapping[str, Any]]],
              appended_from: Sequence[str], problems: Sequence[Problem], notes: Sequence[str],
              evaluation_range: EvalRange | None = None, more: Mapping[str, Any] | None = None) -> tuple[str, dict[str, Any]]:
    """The run manifest, written last. ``more``: further fields of it. ``objects``: recording -> {table -> finished object}. ``evaluation_range`` is no part of the run id (DR-45)."""
    run_id = run_id_of(family, {r: o["prediction"]["fp"] for r, o in objects.items()})
    files = {t: group_entry(t, {r: o[t] for r, o in objects.items()}) for t in ("prediction", "prediction_frame")}
    manifest = {
        "layout_version": LAYOUT_VERSION, "kind": "run", "tool_version": __version__,
        "run_id": run_id, "run_family_id": family, "run_name": run_name, "parent_run_id": None, "change_fp": None,
        "change_note": change_note, "model_family": model.get("model_family"), "config_name": model.get("config_name"),
        "checkpoint_sha256": model.get("checkpoint_sha256"), "source_kind": info.source_kind,
        "reader": {"name": info.reader, "version": info.reader_version, "settings": info.settings},
        "limits": limits.as_dict(), "limits_source": dict(limits_source), "unknown_limits": limits.unknown(),
        "evaluation_range": None if evaluation_range is None else evaluation_range.doc(),
        "recordings": {"n": len(objects)}, "appended_from": list(appended_from), "notes": list(notes),
        "problems": [p.as_dict() for p in problems], "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "files": files, "store": store.describe(), **(more or {}),
    }
    store.commit("run", run_id, manifest, {"run_family_id": family, "run_name": run_name, "recordings": len(objects),
                                          "source_kind": info.source_kind})
    return run_id, manifest


def read_run_manifest(loc: Any, run_id: str | None) -> tuple[str, dict[str, Any]]:
    from sensor_state.store import read_unit

    unit = read_unit(loc, "run", run_id)
    if unit is None:
        raise UsageError("there is no run in this store: use add-run first")
    return unit


__all__ = ["earlier_runs", "family_id", "import_recording", "prediction_columns", "read_run_manifest", "run_id_of", "write_run"]
