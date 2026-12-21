"""The background job of the radar attribute analysis: one unit per sequence (scan, process pool), one merge (tables,
separability, distributions, hypotheses, scatter samples). Results are content-keyed in the persistent tier like every
sequence-wide job (jobs/core.py); the per-sequence chunks do not depend on the question asked (groups to compare, ``where``,
bootstrap), so a new question re-merges without re-scanning.

A sequence that cannot be scanned (no radar tensors, unreadable frames) becomes an ``errors`` entry of the result; the job and
the other sequences are unaffected.
"""
from __future__ import annotations

import math
from typing import Any

from .. import parallel
from ..jobs.core import P_CHUNKS, Spec, Unit
from ..resources import persist as PS
from ..sensors.fields import field_info
from . import features as FT
from . import groups as G
from . import presets as PR
from . import separability as SEP
from .settings import SETTINGS

RESULT_VERSION = 2          # 2: ``dataset_candidates`` replaces the old candidate field name
# The fields the model already loads from the radar (reference field list, S5 in integrations/gtwb_integ_ref/SOURCES.md); any
# other field is a candidate for the next dataset.
MODEL_RADAR_FEATURES = ("radial_velocity_over_ground", "rcs", "delta_t", "device_role", "device_model")
RECOMMEND_SEP = 0.7
P_RADAR_ATTRS = PS.producer("radar_attrs.summary", "1", ("gtdebug_backend.radar_attrs.*", "gtdebug_backend.radar_scans.*", "gtdebug_backend.sensors.points",
                                                         "gtdebug_backend.sensors.derived", "gtdebug_backend.sensors.npkernels",
                                                         "gtdebug_backend.matching", "gtdebug_backend.studies.stats"),
                            ram_caches=("jobs.results",), description="radar attribute analysis of one run (background job "
                            "result; one unit per sequence)")


def settings_values() -> dict:
    """Every ``radar_attrs.*`` setting by its short name (the declared default when the registry is not available)."""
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


def unit_config(run: Any, opts: dict, s: dict) -> dict:
    """The scan parameters (everything a unit's result depends on besides the run and the selection)."""
    fov = (run.manifest.get("model") or {}).get("fov_metric_ranges_deg") or {}
    half = s["fov_half_deg"]
    primary = next(iter(fov.values()), None) if isinstance(fov, dict) else None
    if isinstance(primary, list) and len(primary) == 2 and all(isinstance(x, (int, float)) for x in primary):
        half = float(max(abs(primary[0]), abs(primary[1])))
    return {"sensor": opts["sensor"], "dist_thr": opts["dist_thr"], "score_thr": opts["score_thr"], "exclude": list(s["exclude_fields"]),
            "pts_per_box": 8, "points_cap": int(s["points_per_group"]), "bg_points_per_frame": int(s["bg_points_per_frame"]),
            "frame_stride_bg": int(s["frame_stride_bg"]), "road_band_m": float(s["road_band_m"]),
            "max_box_rows": int(s["max_box_rows"]), "corridor_half_width_m": float(s["corridor_half_width_m"]),
            "fov_half_deg": half, "lead_range_m": 40.0, "seed": 0, **FT.scan_cfg(run)}


def unit_fn(run_path: str, run_key: str, seq: str, cfg: dict, selection: list[dict]) -> dict:
    """Process-pool unit: the scan of one sequence; an error becomes an ``error`` entry (never an exception)."""
    return scan_one(parallel.worker_run(run_path, run_key), seq, cfg, selection)


def scan_one(run: Any, seq: str, cfg: dict, selection: list[dict]) -> dict:
    try:
        return FT.scan_sequence(run, seq, cfg, selection)
    except Exception as e:      # one bad sequence must not fail the run's analysis (any error is reported per sequence)
        from ..guard import DeadlineExceeded
        if isinstance(e, DeadlineExceeded):
            raise
        return {"seq": seq, "error": f"{type(e).__name__}: {e}"[:400]}


class RadarAttrsSpec(Spec):
    kind = "radar_attrs"

    def __init__(self, run: Any, opts: dict, selection: list[dict], run_signature: dict, s: dict | None = None) -> None:
        self.s = s or settings_values()
        self.opts, self.selection = opts, selection
        self.cfg = unit_config(run, opts, self.s)
        self.unit_key = PS.content_key(P_RADAR_ATTRS, [run_signature, self.cfg, selection], ["units"])
        merge_params = {"a": opts.get("a"), "b": opts.get("b"), "where": opts.get("where") or "",
                        "merge": {k: self.s[k] for k in sorted(self.s) if k not in ("workers",)}}
        key = PS.content_key(P_RADAR_ATTRS, [run_signature, self.cfg, selection], [merge_params, RESULT_VERSION])
        super().__init__(run, P_RADAR_ATTRS, key, [Unit(q, q, None) for q in run.seq_frames],
                         {"sensor": opts["sensor"], "a": opts.get("a"), "b": opts.get("b"), "where": opts.get("where") or ""})

    def chunk_key(self, unit: Unit) -> tuple[str, str]:
        return P_CHUNKS.name, PS.content_key(P_CHUNKS, [self.kind, self.unit_key, unit.id])

    def persist_chunk(self, value: Any) -> bool:
        return not (isinstance(value, dict) and "error" in value)

    def workers(self) -> int:
        return parallel.workers_for("radar_attrs.workers")

    def compute(self, units: list[Unit]) -> list[Any]:
        from ..stages import stage
        run = self.run
        with stage("compute", f"radar attributes {units[0].id}.."):
            if self.workers() <= 1 or len(units) <= 1:
                return [scan_one(run, u.id, self.cfg, self.selection) for u in units]
            return parallel.map_units(unit_fn, [(run.path, run.key, u.id, self.cfg, self.selection) for u in units],
                                      workers=self.workers(), label="radar attribute sequences", est_mb=600)

    def merge(self, values: dict[str, Any], sources: dict[str, str]) -> Any:
        from ..stages import stage
        with stage("compute", "radar attributes merge"):
            return merge_units(self.run, self.opts, self.s, [values[u.id] for u in self.units])


# ------------------------------------------------------------------------------------------------ merge


def _tables(np: Any, units: list[dict], gid: str, key: str, cols_key: str, names: list[str], cap: int, rng: Any) -> dict | None:
    """One group's rows of every sequence as a table {cols: {name: float array}, seq: int array} (None = no rows), at most
    ``cap`` rows over the whole run (a uniform random subset above it)."""
    mats, seqs = [], []
    for si, u in enumerate(units):
        g = u["groups"].get(gid)
        if not g or not g[key]:
            continue
        src = {n: i for i, n in enumerate(u[cols_key])}
        arr = np.array([[np.nan if v is None else v for v in r] for r in g[key]], dtype=np.float64)
        m = np.full((arr.shape[0], len(names)), np.nan)
        for j, n in enumerate(names):
            if n in src:
                m[:, j] = arr[:, src[n]]
        mats.append(m)
        seqs.append(np.full(arr.shape[0], si, dtype=np.int64))
    if not mats:
        return None
    m, sq = np.concatenate(mats), np.concatenate(seqs)
    if m.shape[0] > cap:
        keep = np.sort(rng.choice(m.shape[0], cap, replace=False))
        m, sq = m[keep], sq[keep]
    return {"cols": {n: m[:, j] for j, n in enumerate(names)}, "seq": sq}


def _select(np: Any, tables: dict[str, dict], selector: str) -> dict | None:
    parts = [t for g, t in tables.items() if G.group_matches(selector, g)]
    if not parts:
        return None
    names = set.intersection(*(set(t["cols"]) for t in parts))
    return {"cols": {n: np.concatenate([t["cols"][n] for t in parts]) for n in names},
            "seq": np.concatenate([t["seq"] for t in parts])}


def default_pair(group_ids: list[str], has_gt: bool) -> tuple[str, str]:
    have = set(group_ids)

    def pick(*cands: str) -> str | None:
        return next((c for c in cands if any(G.group_matches(c, g) for g in have)), None)
    if has_gt:
        a = pick("FP:pedestrian", "FP") or "FP"
        b = pick("TP:pedestrian", "TP") or "TP"
    else:
        a = pick("selection", "other") or "other"
        b = "other" if a == "selection" else G.BG
    return a, b


def _mask(np: Any, table: dict, where: str) -> Any | None:
    return PR.hit_mask(np, table, where) if where else np.ones(table["seq"].size, dtype=bool)


def _sub(np: Any, table: dict, mask: Any) -> dict:
    return {"cols": {n: v[mask] for n, v in table["cols"].items()}, "seq": table["seq"][mask]}


def _rows_out(np: Any, table: dict, names: list[str], cap: int, rng: Any) -> list[list]:
    n = table["seq"].size
    pick = np.sort(rng.choice(n, cap, replace=False)) if n > cap else np.arange(n)
    mat = np.column_stack([table["seq"][pick].astype(np.float64)] + [table["cols"][c][pick] for c in names])
    return [[None if not math.isfinite(v) else round(float(v), 4) for v in r] for r in mat.tolist()]


def merge_units(run: Any, opts: dict, s: dict, units_all: list[dict]) -> dict:
    np = FT.require_numpy()
    units = [u for u in units_all if "error" not in u]
    errors = [{"seq": u["seq"], "error": u["error"]} for u in units_all if "error" in u]
    notes: list[str] = []
    fields = list(dict.fromkeys(f for u in units for f in u["fields"]))
    debug_fields = set(f for u in units for f in u["debug_fields"])
    gids = sorted({g for u in units for g in u["groups"]}, key=G.group_sort_key)
    has_gt = any(g.split(":")[0] in ("TP", "FP", "FN") for g in gids)
    box_names = [*FT.META, *FT.BOX_FEATURES, *fields]
    pt_names = ["frame", "idx", *fields, "range_m"]
    rng = np.random.default_rng(0)
    boxes = {g: t for g in gids if (t := _tables(np, units, g, "rows", "box_cols", box_names, int(s["max_box_rows"]), rng)) is not None}
    points = {g: t for g in gids if (t := _tables(np, units, g, "points", "point_cols", pt_names, int(s["points_per_group"]), rng)) is not None}
    a_sel, b_sel = opts.get("a") or "", opts.get("b") or ""
    if not a_sel or not b_sel:
        da, db = default_pair(gids, has_gt)
        a_sel, b_sel = a_sel or da, b_sel or db
    where = opts.get("where") or ""
    fboxes: dict[str, dict] = {}
    for g, t in boxes.items():
        m = _mask(np, t, where)
        if m is None:
            notes.append(f"where {where!r} names a column the box table does not have: not applied")
            m = np.ones(t["seq"].size, dtype=bool)
        fboxes[g] = _sub(np, t, m)
    snr = PR.snr_field(fields)
    if not fields or not debug_fields:
        notes.append("no capture-only radar debug fields in this run: only the fields in s0.radar.points are analysed "
                     "(capture with EVAL_RADAR_DEBUG=auto on a scene run, features/radar_attributes.md)")
    for u in units:
        if u["stats"].get("scan_note"):
            notes.append(f"radar scan features (used_share, fresh_share) unavailable in {u['seq']}: {u['stats']['scan_note']}")
            break
    for u in units:
        if u.get("debug_note"):
            notes.append(f"{u['seq']}: {u['debug_note']}")
            break
    notes.extend(n for n in str((run.manifest.get("source") or {}).get("notes") or "").splitlines() if "radar debug" in n.lower())
    ta, tb = _select(np, fboxes, a_sel), _select(np, fboxes, b_sel)
    unit_kind = "boxes"
    if ta is None or tb is None:
        ta, tb = _select(np, points, a_sel), _select(np, points, b_sel)
        unit_kind = "points"
    battrs = [*fields, *FT.SEPARABLE_FEATURES]
    sep: dict = {"rows": [], "ranking": [], "ci": None}
    if ta is None or tb is None:
        notes.append(f"nothing to compare: group {a_sel!r} or {b_sel!r} has no boxes or points (groups: {gids})")
    else:
        sep = SEP.separate(np, ta, tb, battrs if unit_kind == "boxes" else fields, s["range_bins"], int(s["min_boxes"]),
                           int(s["bootstrap_n"]))
        if unit_kind == "points":
            notes.append("point-level comparison: a group has no boxes (the background), so each point is one value")
            if where:
                notes.append(f"where {where!r} applies to the box tables only: not applied to this point-level comparison")
    for r in sep["ranking"]:
        r["kind"] = "debug" if r["attr"] in debug_fields else ("raw" if r["attr"] in fields else "box")
        r["model_input"] = r["attr"] in MODEL_RADAR_FEATURES
    candidates = [r["attr"] for r in sep["ranking"] if r["kind"] in ("raw", "debug") and not r["model_input"]
             and r["sep"] >= RECOMMEND_SEP and r["stable"] is True]      # None = fewer than 5 sequences or the CI budget ran out
    dist = {"boxes": {a: d for a in battrs if (d := SEP.distribution(np, {g: t["cols"][a] for g, t in fboxes.items() if a in t["cols"]})) is not None},
            "points": {a: d for a in fields if (d := SEP.distribution(np, {g: t["cols"][a] for g, t in points.items() if a in t["cols"]})) is not None}}
    pre = PR.evaluate(np, boxes, PR.build(np, boxes, fields, s, has_gt))
    cap = int(s["output_points"])
    seq_names = [u["seq"] for u in units]
    groups_out = [{"id": g, "label": g.replace(":", " "), "n_boxes": sum(u["groups"].get(g, {}).get("n_boxes", 0) for u in units),
                   "n_points": sum(u["groups"].get(g, {}).get("n_points", 0) for u in units),
                   "n_rows": int(boxes[g]["seq"].size) if g in boxes else 0,
                   "n_sequences": sum(1 for u in units if g in u["groups"])} for g in gids]
    return {
        "version": RESULT_VERSION, "run": run.key, "sensor": opts["sensor"], "mode": "gt" if has_gt else "nogt",
        "params": {"a": a_sel, "b": b_sel, "where": where, "dist_thr": opts["dist_thr"], "score_thr": opts["score_thr"],
                   "unit": unit_kind, "selection": opts.get("selection") or []},
        "label": PR.LABEL, "sequences": seq_names, "errors": errors, "notes": notes,
        "fields": [{**field_info(f), "kind": "debug" if f in debug_fields else "raw", "model_input": f in MODEL_RADAR_FEATURES}
                   for f in fields] + [{"name": f, "kind": "box", "unit": "", "description": "per-box feature (features.py)"}
                                       for f in FT.SEPARABLE_FEATURES],
        "snr_field": snr, "groups": groups_out, "separability": sep, "dataset_candidates": candidates,
        "dist": dist, "presets": pre,
        "scatter": {"seqs": seq_names, "box_cols": ["seq", *box_names], "boxes": {g: _rows_out(np, t, box_names, cap, rng) for g, t in fboxes.items()},
                    "point_cols": ["seq", *pt_names], "points": {g: _rows_out(np, t, pt_names, cap, rng) for g, t in points.items()}},
        "stats": {u["seq"]: u["stats"] for u in units},
    }
