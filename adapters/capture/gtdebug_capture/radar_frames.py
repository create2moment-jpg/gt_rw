"""The radar scans-per-sensor knob of a capture (``--radar-frames-per-sensor``, decision 0008).

The model's radar voxelizer keeps the ``k`` newest scans of every sensor (its instance attribute
``_accumulation_num_frames``, default 6 = the training value). This module sets that attribute on the instances of the
built model, in process, before the first frame (mode 3 of the capture: an instance attribute set, no patched code, no
reference file touched), and records what actually ran in ``manifest.source.radar_accumulation``.

Every failure is loud: no instance found, the attribute missing or not an integer, instances that disagree on the value
they start with, and (``install_run_check``) a knob run in which no voxelizer was called although radar data arrived.
Nothing here imports torch or the reference at module load; the class is imported on first use.
"""
from __future__ import annotations

import importlib
from typing import Any

K_MIN = 1
K_MAX = 12
ATTR = "_accumulation_num_frames"
VOXELIZER_MODULE = "xtorch_usecases.multimodal.components.radar.nn.voxelizers.radar_pypillars_voxelizer"
VOXELIZER_CLASS = "RadarPypillarsVoxelizer"
LATENCY_ATTR = "_latency_seconds_lut"
WINDOW_ATTR = "_accumulation_window"

STATUS_DEFAULT = "model default (knob not set)"
STATUS_OVERRIDDEN = "overridden"
STATUS_SET_TO_DEFAULT = "set to the model default"
STATUS_NOT_FOUND = "no radar voxelizer in this model"


class RadarFramesError(RuntimeError):
    """The knob cannot be applied or did not take effect; the capture must stop (a silent no-op would mislabel the run)."""


def check_k(k: object) -> int:
    """``k`` as an int inside K_MIN..K_MAX (a bool or a non-integral value is refused)."""
    if isinstance(k, bool) or not isinstance(k, int) or not K_MIN <= k <= K_MAX:
        raise RadarFramesError(f"--radar-frames-per-sensor must be an integer in {K_MIN}..{K_MAX}, got {k!r}")
    return k


def argparse_k(text: str) -> int:
    """argparse ``type=`` for the flag."""
    import argparse

    try:
        return check_k(int(text))
    except (ValueError, RadarFramesError) as e:
        raise argparse.ArgumentTypeError(f"must be an integer in {K_MIN}..{K_MAX} (got {text!r})") from e


def voxelizer_class() -> type:
    """The reference voxelizer class (lazy import; ImportError propagates to the caller)."""
    return getattr(importlib.import_module(VOXELIZER_MODULE), VOXELIZER_CLASS)


def find(module: Any) -> list[tuple[str, Any]]:
    """[(module name, instance)] of the radar voxelizers inside ``module`` (``module.named_modules()``)."""
    cls = voxelizer_class()
    return [(str(name), m) for name, m in module.named_modules() if isinstance(m, cls)]


def _lut(inst: Any) -> dict[str, float]:
    lut = getattr(inst, LATENCY_ATTR, None)
    return {str(g): float(v) for g, v in lut.items()} if isinstance(lut, dict) else {}


def _window(inst: Any) -> list[float] | None:
    w = getattr(inst, WINDOW_ATTR, None)
    lo, hi = getattr(w, "min", None), getattr(w, "max", None)
    return [float(lo), float(hi)] if isinstance(lo, (int, float)) and isinstance(hi, (int, float)) else None


def record(k_now: int | None, model_default: int | None, requested: int | None, instances: list[str],
           latency: dict[str, float] | None = None, window: list[float] | None = None, status: str | None = None) -> dict:
    """The ``source.radar_accumulation`` record (also for a run without radar voxelizer: k None)."""
    return {"voxelizer_frames_per_sensor": k_now, "requested": requested, "model_default": model_default,
            "overridden": requested is not None and requested != model_default, "instances": list(instances),
            "latency_s": latency or {}, "window_s": window, "status": status or (
                STATUS_OVERRIDDEN if requested is not None and requested != model_default else
                STATUS_SET_TO_DEFAULT if requested is not None else STATUS_DEFAULT)}


def apply(module: Any, k: int | None, *, found: list[tuple[str, Any]] | None = None) -> dict:
    """Set ``k`` on every radar voxelizer of ``module`` (None: only read) and return the manifest record.

    Raises RadarFramesError only when ``k`` is set and no instance exists, or an instance lacks an integer ATTR, or the
    instances start with different values. With ``k`` None it never raises: a model without voxelizer (or a missing class)
    gives a record with k None, an unreadable attribute or disagreeing instances a record with status "unreadable: <reason>"."""
    if k is not None:
        check_k(k)
    try:
        inst = found if found is not None else find(module)
        return _apply(inst, k)
    except RadarFramesError as e:
        if k is not None:
            raise
        return record(None, None, None, [], status=f"unreadable: {e}")
    except ImportError as e:
        if k is not None:
            raise RadarFramesError(f"--radar-frames-per-sensor: the radar voxelizer class cannot be imported ({e})") from e
        return record(None, None, None, [], status=STATUS_NOT_FOUND)


def _apply(inst: list[tuple[str, Any]], k: int | None) -> dict:
    if not inst:
        if k is not None:
            raise RadarFramesError("--radar-frames-per-sensor: no radar voxelizer in this model; the knob would change nothing")
        return record(None, None, None, [], status=STATUS_NOT_FOUND)
    olds = []
    for name, m in inst:
        v = getattr(m, ATTR, None)
        if isinstance(v, bool) or not isinstance(v, int):
            raise RadarFramesError(f"radar voxelizer {name!r}: attribute {ATTR} is {v!r}, expected an int "
                                   f"(the reference changed; re-check decision 0008)")
        olds.append(v)
    if len(set(olds)) != 1:
        raise RadarFramesError(f"radar voxelizers disagree on {ATTR}: {dict(zip([n for n, _ in inst], olds, strict=True))}")
    default = olds[0]
    if k is not None:
        for _, m in inst:
            setattr(m, ATTR, k)
    now = k if k is not None else default
    first = inst[0][1]
    return record(now, default, k, [n for n, _ in inst], _lut(first), _window(first))


class RunCheck:
    """Counts the voxelizer calls of a run; ``assert_ran`` fails a knob run in which none happened."""

    def __init__(self, instances: list[tuple[str, Any]]) -> None:
        self.calls = 0
        self.handles: list[Any] = []
        for _, m in instances:
            self.handles.append(m.register_forward_pre_hook(self._count))

    def _count(self, *_a: Any, **_k: Any) -> None:
        self.calls += 1

    def assert_ran(self, radar_data_seen: bool) -> None:
        """After the first frame: radar data arrived but no voxelizer ran = the knob has no effect on this run."""
        if radar_data_seen and self.calls == 0:
            raise RadarFramesError("--radar-frames-per-sensor: radar data reached the model but the radar voxelizer was never "
                                   "called; the setting has no effect on this run (the radar goes another way?)")

    def close(self) -> None:
        """Remove the hooks (idempotent)."""
        for h in self.handles:
            h.remove()
        self.handles.clear()


def install_run_check(instances: list[tuple[str, Any]]) -> RunCheck:
    return RunCheck(instances)


def refuse_prevoxelized(knob_set: bool, prevoxelized_sensors: list[str]) -> None:
    """Pre-voxelized radar input never reaches the voxelizer's filter: the knob cannot act on it."""
    if knob_set and prevoxelized_sensors:
        raise RadarFramesError("--radar-frames-per-sensor: the radar input is already voxelized "
                               f"({', '.join(prevoxelized_sensors)}); the scan filter does not run, the knob would change nothing")


def radar_batch_state(batch: Any) -> tuple[bool, bool]:
    """(radar data in the batch, it is pre-voxelized). Uses the reference ids lazily; (False, False) when unreadable."""
    try:
        from xcontract.data.definitions.usage import ValueKey
    except ImportError:
        return False, False
    present = prevox = False
    for key in list(batch):   # RADAR, RADAR_DRO, ...: any input id naming a radar (the encoder outputs are not batch inputs)
        if "radar" not in str(getattr(key, "value", key)).lower():
            continue
        present = True
        try:
            prevox = prevox or type(batch[key][ValueKey.DATA]).__name__ == "VoxelizedPointCloud"
        except (KeyError, TypeError):
            continue
    return present, prevox


def what_if_note(manifest: dict | None) -> str | None:
    """Warning for the What-if model server: it re-runs the encoders with the model default, so a run captured with another
    k is replayed under a different radar input (None: same k, or k unknown)."""
    src = (manifest or {}).get("source") or {}
    rec = src.get("radar_accumulation") or {}
    k, default = rec.get("voxelizer_frames_per_sensor"), rec.get("model_default")
    notes = []
    if isinstance(k, int) and isinstance(default, int) and k != default:
        notes.append(f"this run was captured with radar scans per sensor k={k} (model default {default}); the What-if server "
                     f"re-runs the encoders with k={default}, so its baseline can differ from the stored detections")
    pf = src.get("radar_point_filter")
    if isinstance(pf, dict) and pf.get("rules"):   # decision 0012: the server builds the model without the filter
        notes.append(f"this run was captured with the radar point filter '{pf.get('spec')}'; the What-if server re-runs the "
                     "encoders without it, so its baseline can differ from the stored detections")
    return "; ".join(notes) or None


def meta_problem(records: list[dict | None]) -> str | None:
    """Why records of several parts / runs cannot be merged: None when they agree on k (and the override flag)."""
    seen = {(r or {}).get("voxelizer_frames_per_sensor") for r in records}
    if len(seen) > 1:
        return f"radar scans per sensor differ between the parts: {sorted(seen, key=lambda v: (v is None, v))}"
    return None
