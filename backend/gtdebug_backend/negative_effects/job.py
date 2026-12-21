"""The background job of the negative-effect report: one unit per common sequence (both runs scanned together, serial in the job
thread; the frames come through the runs' own frame caches), one merge (report.py). Results are content-keyed in the persistent
tier like every sequence-wide job (jobs/core.py), keyed on both runs, the scan parameters and the control set. A sequence that
cannot be scanned becomes an ``errors`` entry; the other sequences are unaffected.

:func:`comparability` is the cheap check made before a job starts: incomparable runs are refused with a message.
"""
from __future__ import annotations

from typing import Any

from ..analysis import run_labelled
from ..jobs.core import P_CHUNKS, Spec, Unit
from ..resources import persist as PS
from ..store import BadRequest
from . import report as RP
from . import scan as SC
from .settings import SETTINGS

RESULT_VERSION = 2
GT_SAMPLE_SEQUENCES = 8
P_NEG = PS.producer("negative_effects.report", "1", ("gtdebug_backend.negative_effects.*", "gtdebug_backend.matching",
                                                    "gtdebug_backend.analysis", "gtdebug_backend.fov"),
                    ram_caches=("jobs.results",), description="negative-effect report of two runs (background job result; one unit per common sequence)")


def settings_values() -> dict:
    """Every ``negative_effects.*`` setting by its short name (the declared default when the registry is not available)."""
    try:
        from ..settings.registry import get
    except ImportError:
        get = None
    out = {}
    for d in SETTINGS:
        short = d["key"].split(".", 1)[1]
        v = get(d["key"], d["default"]) if get is not None else d["default"]
        out[short] = d["default"] if v is None else v
    return out


def enabled() -> bool:
    return bool(settings_values()["enabled"])


def comparability(ra: Any, rb: Any) -> dict:
    """What the two runs share, or a ``BadRequest`` saying why they cannot be compared (not labelled, other classes, no common
    sequence or frame, different GT in the first common frame of the first sequences; the job checks every frame)."""
    if ra.key == rb.key:
        raise BadRequest("run A and run B are the same run: choose a variant run as B")
    for r in (ra, rb):
        if not run_labelled(r):
            raise BadRequest(f"run {r.key!r} has no ground truth: recall needs labelled runs")
    if list(ra.classes) != list(rb.classes):
        raise BadRequest(f"the class lists differ (A: {list(ra.classes)}, B: {list(rb.classes)}): classes are matched by index")
    common = [s for s in ra.seq_frames if s in rb.seq_frames and set(ra.seq_frames[s]) & set(rb.seq_frames[s])]
    if not common:
        raise BadRequest(f"the runs share no sequence with common frames (A: {len(ra.seq_frames)} sequences, B: {len(rb.seq_frames)}): "
                         "they are not runs of the same data")
    frames = {s: sorted(set(ra.seq_frames[s]) & set(rb.seq_frames[s])) for s in common}
    for s in common[:GT_SAMPLE_SEQUENCES]:
        i = frames[s][0]
        why = SC.gt_mismatch(ra.frame(s, i)["gt"], rb.frame(s, i)["gt"])
        if why:
            raise BadRequest(f"the two runs have different ground truth ({s} frame {i}: {why}): recall of the same objects cannot be compared")
    only_a = [s for s in ra.seq_frames if s not in common]
    only_b = [s for s in rb.seq_frames if s not in common]
    return {"sequences": common, "frames_common": sum(len(v) for v in frames.values()),
            "dropped_sequences": {"a_only": only_a, "b_only": only_b},
            "dropped_seq_frames": {"a_only": sum(len(ra.seq_frames[s]) for s in only_a), "b_only": sum(len(rb.seq_frames[s]) for s in only_b)},
            "frames_a": ra.num_frames(), "frames_b": rb.num_frames()}


def vehicle_classes(value: Any) -> list[str]:
    """The vehicle class names of the priority group, lower-cased and sorted; an empty or invalid value gives the default."""
    if not isinstance(value, (list, tuple)) or not value or any(not isinstance(x, str) or not x.strip() for x in value):
        value = SC.DEFAULT_VEHICLES
    return sorted({x.strip().lower() for x in value})


def unit_config(ra: Any, opts: dict, s: dict) -> dict:
    """Everything a unit's result depends on besides the two runs."""
    edges = sorted({0.0, *(max(0.0, float(e)) for e in s["range_bins"])})      # the first bin always starts at 0
    mode = s["sector_mode"]
    cfg = {"dist_thr": opts["dist_thr"], "score_thr": opts["score_thr"], "range_bins": edges, "moving_speed_mps": float(s["moving_speed_mps"]),
            "sector_mode": mode, "sectors": {k: list(v) for k, v in ra.fov_sectors.items()} if mode == "manifest" else {},
            "corridor_half_width_m": float(s["corridor_half_width_m"]), "max_list": int(s["max_list"]),
            "control_max_range_m": float(s["control_max_range_m"]), "classes": list(ra.classes)}
    veh = vehicle_classes(s.get("vehicle_classes"))
    if veh != sorted(SC.DEFAULT_VEHICLES):       # only a changed list enters the config (and so the cache key): defaults keep the old keys
        cfg["vehicle_classes"] = veh
    return cfg


def scan_one(ra: Any, rb: Any, seq: str, cfg: dict) -> dict:
    try:
        return SC.scan_sequence(ra, rb, seq, cfg)
    except Exception as e:      # one bad sequence must not fail the report (reported per sequence)
        from ..guard import DeadlineExceeded
        if isinstance(e, DeadlineExceeded):
            raise
        return {"seq": seq, "error": f"{type(e).__name__}: {e}"[:400]}


class NegativeEffectsSpec(Spec):
    kind = "negative_effects"

    def __init__(self, ra: Any, rb: Any, opts: dict, control: list[str], sigs: tuple[dict, dict], info: dict, s: dict | None = None) -> None:
        self.s = s or settings_values()
        self.ra, self.rb, self.control = ra, rb, sorted(set(control))
        self.cfg = unit_config(ra, opts, self.s)
        self.info = {"run_a": ra.key, "run_b": rb.key, "classes": list(ra.classes), "dropped_sequences": info["dropped_sequences"],
                     "dropped_seq_frames": info["dropped_seq_frames"],
                     "params": {"dist_thr": opts["dist_thr"], "score_thr": opts["score_thr"], "range_bins": self.cfg["range_bins"],
                                "moving_speed_mps": self.cfg["moving_speed_mps"], "sector_mode": self.cfg["sector_mode"],
                                "sectors": self.cfg["sectors"], "control": self.control}}
        self.unit_key = PS.content_key(P_NEG, [sigs[0], sigs[1], self.cfg], ["units", RESULT_VERSION])
        merge_params = {"control": self.control, "merge": {k: self.s[k] for k in sorted(self.s) if k != "vehicle_classes"}}
        key = PS.content_key(P_NEG, [sigs[0], sigs[1], self.cfg], [merge_params, RESULT_VERSION])
        super().__init__(ra, P_NEG, key, [Unit(q, q, None) for q in info["sequences"]],
                         {"a": ra.key, "b": rb.key, "control": len(self.control)}, runs=[ra.key, rb.key])

    def chunk_key(self, unit: Unit) -> tuple[str, str]:
        return P_CHUNKS.name, PS.content_key(P_CHUNKS, [self.kind, self.unit_key, unit.id])

    def persist_chunk(self, value: Any) -> bool:
        return not (isinstance(value, dict) and "error" in value)

    def persist_result(self, value: Any) -> bool:
        """A report with a sequence that failed to scan is not kept on disk: the next request recomputes that sequence."""
        return not (isinstance(value, dict) and (value.get("comparability") or {}).get("errors"))

    def compute(self, units: list[Unit]) -> list[Any]:
        from ..stages import stage
        with stage("compute", f"negative effects {units[0].id}.."):
            return [scan_one(self.ra, self.rb, u.id, self.cfg) for u in units]

    def merge(self, values: dict[str, Any], sources: dict[str, str]) -> Any:
        from ..stages import stage
        with stage("compute", "negative effects merge"):
            return RP.merge_units(self.info, self.s, [values[u.id] for u in self.units], self.control)
