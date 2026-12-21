"""The experimental radar point filter of a capture (``--radar-point-filter``, decision 0012).

Wraps ``_create_valid_points_mask`` of every radar voxelizer instance of the built model (an instance attribute, mode 3:
no reference file changed, no class patched). The wrapper calls the model's own mask first (its NaN / latency / k newest
scans / |v_r_og| / window checks and asserts) and then ANDs ``~drop`` into it, where ``drop`` comes from the rules of
``gtdebug_backend.radar_scans.point_filter`` evaluated on the voxelizer's point tensor. The points the model would have
dropped anyway are not counted as dropped by the filter.

Point columns: the members of the model's ``RadarPointFeatureIndex`` (lower-case enum names, ``sensor_id`` ->
``device_role``, ``sensor_generation`` -> ``device_model``), so a radar feature added to the model is filterable without
a change here. A rule that needs a column the tensor does not have stops the capture at the first radar frame.

Cost: one device -> host copy of the (N, C) point tensor per voxelizer call (N ~ 50k points: well under a millisecond
of copy, plus the sync); only when the filter is set.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

FEATURE_INDEX_MODULE = "xtorch.nn.encoders.voxelizers.definitions"
FEATURE_INDEX_CLASS = "RadarPointFeatureIndex"
METHOD = "_create_valid_points_mask"


def _pf() -> Any:
    """The shared rule module (backend/gtdebug_backend/radar_scans/point_filter.py; stdlib only)."""
    try:
        return importlib.import_module("gtdebug_backend.radar_scans.point_filter")
    except ImportError:
        backend = Path(__file__).resolve().parents[3] / "backend"
        if str(backend) not in sys.path:
            sys.path.append(str(backend))
        return importlib.import_module("gtdebug_backend.radar_scans.point_filter")


class RadarPointFilterError(RuntimeError):   # run_capture._radar_guard turns it into a clean stop
    """The filter cannot be applied; the capture must stop (a silent no-op would mislabel the run)."""


def parse(spec: str | None) -> list:
    """Rules of ``spec`` (non-strict: any column name; checked against the tensor at the first frame)."""
    PF = _pf()
    try:
        return PF.parse(spec, strict=False)
    except PF.FilterError as e:
        raise RadarPointFilterError(str(e)) from e


def argparse_spec(text: str) -> str:
    """argparse ``type=``: the canonical text of a valid spec."""
    import argparse

    try:
        return _pf().to_text(parse(text))
    except RadarPointFilterError as e:
        raise argparse.ArgumentTypeError(str(e)) from e


def column_map(index_enum: Any = None) -> dict[str, int]:
    """name -> column of the voxelizer's point tensor, from the model's ``RadarPointFeatureIndex``."""
    if index_enum is None:
        index_enum = getattr(importlib.import_module(FEATURE_INDEX_MODULE), FEATURE_INDEX_CLASS)
    PF = _pf()
    out: dict[str, int] = {}
    for m in index_enum:
        if m.name.startswith("NUMBER_OF"):
            continue
        name = PF.ALIASES.get(m.name.lower(), m.name.lower())
        out.setdefault(name, int(m.value))
    return out


class PointFilter:
    """The installed filter: wrappers on the voxelizer instances and the counts for the manifest."""

    def __init__(self, rules: list, columns: dict[str, int]) -> None:
        self.PF = _pf()
        self.rules = rules
        self.columns = columns
        self.calls = 0
        self.points = 0
        self.model_kept = 0          # points the model's own mask kept
        self.dropped = 0             # of those, dropped by the filter
        self.per_rule = [0] * len(rules)
        self.instances: list[str] = []
        self._restore: list[tuple[Any, bool, Any]] = []

    def install(self, instances: list[tuple[str, Any]]) -> PointFilter:
        if not instances:
            raise RadarPointFilterError("--radar-point-filter: no radar voxelizer in this model; the filter would change nothing")
        for name, inst in instances:
            orig = getattr(inst, METHOD, None)
            if not callable(orig):
                raise RadarPointFilterError(f"radar voxelizer {name!r} has no {METHOD} (the reference changed; re-check "
                                            "decision 0012)")
            had_own = METHOD in vars(inst)
            self._restore.append((inst, had_own, orig))
            setattr(inst, METHOD, self._wrap(orig))
            self.instances.append(name)
        return self

    def close(self) -> None:
        for inst, had_own, orig in self._restore:
            if had_own:
                setattr(inst, METHOD, orig)
            elif METHOD in vars(inst):
                delattr(inst, METHOD)
        self._restore.clear()

    def _wrap(self, orig: Any) -> Any:
        def mask_with_filter(points: Any) -> Any:
            return self.apply(points, orig(points))
        return mask_with_filter

    def apply(self, points: Any, mask: Any) -> Any:
        """``mask & ~drop`` (same type / device as ``mask``); counts what the filter removed."""
        import numpy as np

        arr = points.detach().float().cpu().numpy()
        if arr.shape[0] == 1 and not np.any(arr):   # the voxelizer's dummy point for an empty last batch item: not radar data
            return mask
        width = arr.shape[1] if arr.ndim == 2 else 0
        cols = {n: arr[:, i] for n, i in self.columns.items() if i < width}
        try:
            drop, per = self.PF.drop_np(np, cols, self.rules)
        except self.PF.FilterError as e:
            raise RadarPointFilterError(f"--radar-point-filter: {e}") from e
        kept = mask.detach().cpu().numpy().astype(bool)
        self.calls += 1
        self.points += int(arr.shape[0])
        self.model_kept += int(kept.sum())
        self.dropped += int((kept & drop).sum())
        for i, m in enumerate(per):
            self.per_rule[i] += int((kept & m).sum())
        return mask & mask.new_tensor(~drop)   # same dtype (bool) and device as the model's mask

    def assert_ran(self, radar_data_seen: bool) -> None:
        if radar_data_seen and self.calls == 0:
            raise RadarPointFilterError("--radar-point-filter: radar data arrived but the voxelizer's mask was never "
                                        "called; the filter had no effect (the reference changed; re-check decision 0012)")

    def record(self) -> dict:
        return record(self.rules, self.PF, instances=self.instances, calls=self.calls, points=self.points,
                      model_kept=self.model_kept, dropped=self.dropped, per_rule=self.per_rule)


def record(rules: list, PF: Any = None, **counts: Any) -> dict:
    """``manifest.source.radar_point_filter``: the rules (canonical text + JSON) and what they removed. ``dropped_per_rule``
    counts a point once per rule it matches, so the entries can add up to more than ``points_dropped``."""
    PF = PF or _pf()
    kept = int(counts.get("model_kept") or 0)
    dropped = int(counts.get("dropped") or 0)
    return {"version": PF.VERSION, "spec": PF.to_text(rules), "rules": PF.to_json(rules),
            "instances": list(counts.get("instances") or []), "voxelizer_calls": int(counts.get("calls") or 0),
            "points_seen": int(counts.get("points") or 0), "points_model_kept": kept, "points_dropped": dropped,
            "dropped_share": round(dropped / kept, 4) if kept else None,
            "dropped_per_rule": [int(x) for x in counts.get("per_rule") or [0] * len(rules)]}


def merge(records: list[dict | None]) -> dict | None:
    """One record for the parts of a parallel run (counts summed); ValueError when the parts ran different rules."""
    recs = [r for r in records if r]
    if not recs:
        return None
    if len(recs) != len(records) or len({str(r.get("rules")) for r in recs}) != 1:
        raise ValueError("the parts ran different radar point filters")
    out = dict(recs[0])
    for k in ("voxelizer_calls", "points_seen", "points_model_kept", "points_dropped"):
        out[k] = sum(int(r.get(k) or 0) for r in recs)
    out["dropped_per_rule"] = [sum(x) for x in zip(*(r.get("dropped_per_rule") or [] for r in recs), strict=False)]
    out["dropped_share"] = round(out["points_dropped"] / out["points_model_kept"], 4) if out["points_model_kept"] else None
    return out
