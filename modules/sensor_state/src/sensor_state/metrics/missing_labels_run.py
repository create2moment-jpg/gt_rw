"""``missing-labels``: objects without a label that several models see, read from a store. Read only.

The rules are in :mod:`.missing_labels`. Here: one model after the other is opened, reduced to its false boxes and to which labels it found, and closed again; then the boxes no
label explains are joined, followed over time and counted per kind of label. The caller chooses the match sets and names the models: two of them must be two different opinions (two checkpoints of one config are one).

The search covers only what ALL chosen models are judged on (``core.eval_range.common``, their supported range and classes, at most ``RANGE_M``), and frames that at least two of
them evaluated. Each model keeps its own score limit; ignore areas count nowhere, as in every other number.

The answer is small: every suspicion of the first ``DRAW`` recordings in the order of a hash of their key (who draws takes one per recording), the ``CASES`` largest, and counts.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

from sensor_state.core.errors import UsageError
from sensor_state.core.eval_range import EvalRange, common
from sensor_state.core.ignore_areas import FIELD as AREAS_FIELD
from sensor_state.core.ignore_areas import OUT
from sensor_state.metrics import missing_labels as M
from sensor_state.metrics.gt_quality import CASES, DRAW, PER_RECORDING, origin
from sensor_state.metrics.rows import open_facts, open_run
from sensor_state.metrics.weakspots import _pairs
from sensor_state.store import open_existing, read_unit
from sensor_state.store.location import Location

SCHEMA_VERSION = "1"
RULE = "several_models"
BOX_COLUMNS = ("model", "frame_index", "x_m", "y_m", "z_m", "length_m", "width_m", "height_m", "yaw_deg", "score")
_NUMBERED = ("CREATE OR REPLACE TEMP TABLE ml_frame AS SELECT frame_key, row_number() OVER (ORDER BY recording_key, frame_time_ns, frame_key) - 1 AS nr "
             "FROM frame WHERE labelled")
_NUMBERED_LABELS = ("CREATE OR REPLACE TEMP TABLE ml_label AS SELECT object_key, f.nr AS frame_nr, row_number() OVER (ORDER BY f.nr, object_key) - 1 AS nr "
                    "FROM objects JOIN ml_frame f USING (frame_key) WHERE kind = 'object'")
# both give the same numbers on every connection, because all read the same dataset version
_LIMITS = (("range_x_min_m", "x", np.greater_equal), ("range_x_max_m", "x", np.less_equal), ("range_y_min_m", "y", np.greater_equal), ("range_y_max_m", "y", np.less_equal))


def _f(a: Any) -> np.ndarray:
    return np.ma.filled(np.ma.asarray(a, dtype=np.float64), np.nan)


def _o(a: Any) -> np.ndarray:
    return np.ma.filled(np.ma.asarray(a, dtype=object), None)


@dataclass(frozen=True)
class Chosen:
    """One model of the question, from the manifests alone."""

    match_set_id: str
    name: str
    match: Mapping[str, Any]
    run: Mapping[str, Any]


@dataclass(frozen=True)
class Area:
    """Where all chosen models are judged. ``range`` None: no model has one noted."""

    range: EvalRange | None
    limits: tuple[Mapping[str, Any], ...]
    parents: Mapping[str, str]

    @classmethod
    def of(cls, models: Sequence[Chosen]) -> Area:
        ranges = [EvalRange.from_doc(m.match.get("evaluation_range")) for m in models]
        maps = [(m.run.get("reader", {}).get("settings") or {}).get("class_map") for m in models]
        return cls(common(ranges), tuple(m.run.get("limits") or {} for m in models), {k: v for x in maps if isinstance(x, Mapping) for k, v in x.items()})

    def inside(self, b: M.Boxes) -> np.ndarray:
        ok = np.hypot(b.x, b.y) <= M.RANGE_M
        for lim in self.limits:
            for name, col, op in _LIMITS:
                if lim.get(name) is not None:
                    ok &= op(getattr(b, col), float(lim[name]))
            if lim.get("classes") is not None:
                ok &= np.isin(b.cls.astype(str), np.asarray(lim["classes"], dtype=str))
        return ok if self.range is None else ok & self.range.inside(b.x, b.y, b.cls, self.parents)


def choose(loc: Location, models: Sequence[tuple[str, str]]) -> list[Chosen]:
    """The chosen match sets, or what is wrong with them and how to put it right."""
    if len(models) < M.MIN_MODELS:
        raise UsageError("name at least two models (--model MATCH_SET=NAME): one alone may repeat its own mistake")
    out = []
    for ident, name in models:
        match = (read_unit(loc, "match", ident) or ("", {}))[1]  # an unknown id is refused
        run = (read_unit(loc, "run", str(match["run_id"])) or ("", {}))[1]
        if match.get(AREAS_FIELD) != OUT:
            raise UsageError(f"{name} was matched before ignore areas were left out, so its boxes there would look like missing labels: match it again (no GPU: `match --run {match['run_id'][:12]}`)")
        out.append(Chosen(ident, name, match, run))
    if len({m.match["run_id"] for m in out}) < len(out):
        raise UsageError("one run is named twice: that is one model, not two")
    if len({m.match["dataset_version"] for m in out}) > 1:
        raise UsageError("these models were matched on different versions of the scene facts: match them all again on the newest one (no GPU)")
    return out


@dataclass(frozen=True)
class _Scene:
    """The labelled frames of the store."""

    key: np.ndarray  # recording key per frame
    kind: np.ndarray
    index: np.ndarray  # stored index
    time_ns: np.ndarray
    frames: M.Frames


def _scene(con: duckdb.DuckDBPyConnection) -> _Scene:
    t = con.execute("SELECT f.recording_key AS rec, r.label_kind AS kind, f.frame_index AS stored, f.frame_time_ns AS t, f.ego_x_m AS ex, f.ego_y_m AS ey, f.ego_yaw_deg AS eyaw "
                    "FROM frame f LEFT JOIN recording r USING (recording_key) WHERE f.labelled ORDER BY f.recording_key, f.frame_time_ns, f.frame_key").fetchnumpy()
    ns = np.asarray(t["t"]).astype(np.int64)
    return _Scene(_o(t["rec"]), _o(t["kind"]), np.asarray(t["stored"]).astype(int), ns, M.Frames(_o(t["rec"]), ns / 1e9, _f(t["ex"]), _f(t["ey"]), _f(t["eyaw"])))


@dataclass(frozen=True)
class _Model:
    """What is kept of one model. ``counts``, ``found``: per label of the store, in the order of ``ml_label``."""

    false: M.Boxes
    evaluated: np.ndarray  # per frame
    counts: np.ndarray
    found: np.ndarray
    limits: dict[str, Any]


def _one_model(store: str | Location, m: Chosen, area: Area, n_frames: int) -> _Model:
    """Its false boxes inside the searched area, and which labels it was asked for and found. Everything else of it is gone when this returns."""
    run = open_run(store, m.match_set_id)
    try:
        rule = run.rule_for(M.MATCH_M)
        if rule is None:
            raise UsageError(f"{m.name} was not matched with {M.MATCH_M:g} m: match it again (no GPU: `match --run {run.run_id[:12]}`)")
        con = run.con
        con.execute(_NUMBERED)
        evaluated = np.zeros(n_frames, dtype=bool)
        evaluated[np.asarray(con.execute("SELECT nr FROM run_frame JOIN ml_frame USING (frame_key) WHERE link_status = 'ok'").fetchnumpy()["nr"]).astype(int)] = True
        _pairs(run, rule, None, run.lowest_stored)
        con.execute("CREATE OR REPLACE TEMP TABLE ml_false AS SELECT f.nr, p.prediction_key FROM ws_pairs p JOIN ml_frame f USING (frame_key) WHERE p.object_key IS NULL AND p.score >= p.lim")
        b = con.execute("SELECT w.nr, p.pred_class AS cls, p.pred_x_m AS x, p.pred_y_m AS y, p.pred_z_m AS z, p.pred_length_m AS length, p.pred_width_m AS width, p.pred_height_m AS height, "
                        "p.pred_yaw_deg AS yaw, p.pred_vx_m_s AS vx, p.pred_vy_m_s AS vy, p.score FROM ml_false w JOIN prediction p USING (prediction_key) ORDER BY w.nr, p.score DESC, p.prediction_key").fetchnumpy()
        boxes = M.Boxes(np.asarray(b["nr"]).astype(int), _o(b["cls"]), *(_f(b[k]) for k in ("x", "y", "z", "length", "width", "height", "yaw", "vx", "vy", "score")))
        boxes = boxes.take(np.flatnonzero(area.inside(boxes)))
        con.execute(_NUMBERED_LABELS)
        t = con.execute("SELECT l.nr, bool_or(p.prediction_key IS NOT NULL AND p.score >= p.lim) AS found FROM ws_pairs p JOIN ml_label l USING (object_key) GROUP BY l.nr").fetchnumpy()
        counts, found = np.zeros((2, _count(con)), dtype=bool)
        counts[np.asarray(t["nr"]).astype(int)] = True
        found[np.asarray(t["nr"]).astype(int)] = np.asarray(t["found"]).astype(bool)
        default, by_class = run.limit_spec()
        return _Model(boxes, evaluated, counts, found, {"score_limit": default, "score_limit_by_class": by_class})
    finally:
        run.con.close()


def _count(con: duckdb.DuckDBPyConnection) -> int:
    return int((con.execute("SELECT count(*) FROM ml_label").fetchone() or (0,))[0])


def _unexplained(con: duckdb.DuckDBPyConnection, models: Sequence[_Model]) -> list[M.Boxes]:
    """The false boxes of each model that no label explains. ``con``: of the scene facts."""
    con.execute(_NUMBERED)
    con.execute(_NUMBERED_LABELS)
    con.execute("CREATE OR REPLACE TEMP TABLE ml_asked AS SELECT unnest(?::BIGINT[]) AS frame_nr", [np.unique(np.concatenate([m.false.frame for m in models])).tolist()])
    t = con.execute("SELECT l.nr, l.frame_nr, o.x_m AS x, o.y_m AS y, o.length_m AS length, o.width_m AS width, o.yaw_deg AS yaw FROM ml_label l JOIN ml_asked USING (frame_nr) "
                    "JOIN objects o USING (object_key)").fetchnumpy()
    missed = M.missed_by_all([m.counts for m in models], [m.found for m in models])[np.asarray(t["nr"]).astype(int)]
    labels = M.Labels(np.asarray(t["frame_nr"]).astype(int), *(_f(t[k]) for k in ("x", "y", "length", "width", "yaw")), missed=missed)
    return [m.false.take(np.flatnonzero(M.free_of_labels(m.false, labels))) for m in models]


def _tracks(con: duckdb.DuckDBPyConnection, recordings: Sequence[str]) -> M.Tracks:
    """The labels with a track number of these recordings. After :func:`_unexplained`, on the same connection."""
    con.execute("CREATE OR REPLACE TEMP TABLE ml_rec AS SELECT unnest(?::VARCHAR[]) AS recording_key", [list(recordings)])
    t = con.execute("SELECT f.nr, dense_rank() OVER (ORDER BY o.recording_key, o.track_key) AS track, o.x_m AS x, o.y_m AS y FROM objects o JOIN ml_frame f USING (frame_key) "
                    "JOIN ml_rec USING (recording_key) WHERE o.kind = 'object' AND o.track_key <> ''").fetchnumpy()
    return M.Tracks(np.asarray(t["nr"]).astype(int), np.asarray(t["track"]).astype(int), _f(t["x"]), _f(t["y"]))


def _r(v: float, digits: int = 2) -> float | None:
    return round(float(v), digits) if math.isfinite(v) else None


def _case(s: M.Suspicion, seen: M.Seen, models: Sequence[M.Boxes], scene: _Scene) -> dict[str, Any]:
    at = lambda i: int(seen.frame[i])  # noqa: E731
    m, lead = seen.lead[s.shown]
    b, f = models[m], at(s.shown)
    return {"recording_key": str(scene.key[f]), "class": seen.cls[s.shown], "frame_index": int(scene.index[f]), "frame_time_ns": int(scene.time_ns[f]), "x_m": _r(seen.x[s.shown]),
            "y_m": _r(seen.y[s.shown]), "z_m": _r(b.z[lead]), "length_m": _r(b.length[lead]), "width_m": _r(b.width[lead]), "height_m": _r(b.height[lead]), "yaw_deg": _r(b.yaw[lead]),
            "distance_m": _r(s.distance_m, 1), "frames": len(s.rows), "first_frame_index": int(scene.index[at(s.rows[0])]), "last_frame_index": int(scene.index[at(s.rows[-1])]),
            "seen_by": [f"m{k}" for k in s.seen_by], "points": [[int(scene.time_ns[at(i)]), _r(seen.x[i]), _r(seen.y[i])] for i in s.rows],
            "boxes": [[f"m{k}", int(scene.index[at(i)]), *(_r(getattr(models[k], c)[j]) for c in ("x", "y", "z", "length", "width", "height", "yaw")), _r(models[k].score[j], 3)]
                      for i in s.rows for k, j in seen.boxes[i]]}


def _hash(recording: str) -> str:
    return hashlib.sha256(f"draw/1|{RULE}|{recording}".encode()).hexdigest()


def _largest(found: Sequence[M.Suspicion], recording: Mapping[int, str]) -> list[M.Suspicion]:
    used: dict[str, int] = {}
    out: list[M.Suspicion] = []
    for s in sorted(found, key=lambda s: (*M.largest_first(s), recording[id(s)], s.rows)):
        rec = recording[id(s)]
        if used.get(rec, 0) < PER_RECORDING and len(out) < CASES:
            used[rec] = used.get(rec, 0) + 1
            out.append(s)
    return out


def rules_sha256() -> str:
    """The rules as they are now, the same on Windows and Linux."""
    return hashlib.sha256(Path(M.__file__).read_text(encoding="utf-8").encode()).hexdigest()


def compute(store: str | Location, models: Sequence[tuple[str, str]]) -> dict[str, Any]:
    """``models``: (match set id, name) of each model; the answer calls them ``m0``, ``m1`` ... in this order (schema ``missing-labels``)."""
    chosen = choose(open_existing(store), models)
    area, version = Area.of(chosen), str(chosen[0].match["dataset_version"])
    facts = open_facts(store, version)
    try:
        have = {r[0] for r in facts.con.execute("DESCRIBE objects").fetchall()} | {r[0] for r in facts.con.execute("DESCRIBE frame").fetchall()}
        if missing := [c for c in ("track_key", "length_m", "width_m", "yaw_deg", "ego_x_m", "ego_y_m", "ego_yaw_deg") if c not in have]:
            raise UsageError(f"the scene facts have no {', '.join(missing)}: build them again")
        scene = _scene(facts.con)
    finally:
        facts.con.close()
    parts = [_one_model(store, m, area, scene.index.size) for m in chosen]
    checked = np.sum([p.evaluated for p in parts], axis=0) >= M.MIN_MODELS
    facts = open_facts(store, version)
    try:
        boxes = _unexplained(facts.con, parts)
        seen = M.join(boxes)
        chains = [c for c in M.over_holes(seen, M.chains(seen, scene.frames), scene.frames) if len(c) >= M.MIN_FRAMES]
        tracks = _tracks(facts.con, sorted({str(scene.key[seen.frame[c[0]]]) for c in chains}))
    finally:
        facts.con.close()
    found, goes_on = M.suspicions(seen, chains, tracks, scene.frames)
    first = lambda s: int(seen.frame[s.rows[0]])  # noqa: E731
    kinds = []
    for kind in sorted(set(scene.kind.tolist()), key=lambda k: (k != "manual", k is None, k or "")):
        here = np.array([k == kind for k in scene.kind.tolist()], dtype=bool)
        mine = [s for s in found if here[first(s)]]
        recording = {id(s): str(scene.key[first(s)]) for s in mine}
        by_rec: dict[str, list[M.Suspicion]] = {}
        for s in mine:
            by_rec.setdefault(recording[id(s)], []).append(s)
        drawn = sorted(by_rec, key=_hash)[:DRAW]
        kinds.append({
            "label_kind": kind, "recordings": int(np.unique(scene.key[here].astype(str)).size), "recordings_checked": int(np.unique(scene.key[here & checked].astype(str)).size),
            "frames_checked": int((here & checked).sum()), "frames_without_pose": int((here & checked & ~np.isfinite(scene.frames.ego_x + scene.frames.ego_y + scene.frames.ego_yaw)).sum()),
            "fired": len(mine), "fired_recordings": len(by_rec), "continues_label": sum(bool(here[first(s)]) for s in goes_on),
            "largest_sequence_share": round(max(map(len, by_rec.values())) / len(mine), 4) if mine else None,
            "suspicions": [_case(s, seen, boxes, scene) for rec in drawn for s in by_rec[rec]], "largest": [_case(s, seen, boxes, scene) for s in _largest(mine, recording)]})
    data = read_unit(open_existing(store), "dataset", version)
    return {"schema_version": SCHEMA_VERSION, "kind": "missing_labels", "dataset_version": version, **origin(data[1] if data else {}), "rules_sha256": rules_sha256(), "rule": RULE,
            "models": [{"id": f"m{i}", "name": m.name, "match_set_id": m.match_set_id, **p.limits, "evaluation_range_known": m.match.get("evaluation_range") is not None, "frames": int(p.evaluated.sum())}
                       for i, (m, p) in enumerate(zip(chosen, parts, strict=True))],
            "searched": {"evaluation_range": None if area.range is None else area.range.doc(), "text": f"{M.RANGE_M:g} m" if area.range is None else area.range.words(), "at_most_m": M.RANGE_M},
            "box_columns": list(BOX_COLUMNS), "kinds": kinds,
            "settings": {"match_m": M.MATCH_M, "near_label_m": M.NEAR_LABEL_M, "missed_label_m": M.MISSED_LABEL_M, "min_frames": M.MIN_FRAMES, "min_models": M.MIN_MODELS, "hole_frames": M.HOLE_FRAMES, "step_max_s": M.STEP_MAX_S, "jump_m_s2": M.JUMP_M_S2}}


def render(a: Mapping[str, Any]) -> str:
    out = [f"missing-labels: places that several models see and no label explains. Suspicions, not proven errors; models can share a mistake ({', '.join(m['name'] for m in a['models'])})",
           f"searched within {a['searched']['text']}, at most {a['searched']['at_most_m']:g} m"]
    for k in a["kinds"]:
        out.append(f"\n{k['label_kind'] or 'unknown'} labels: {k['recordings_checked']} of {k['recordings']} recordings are covered by two models, {k['frames_checked']} frames")
        if not k["recordings_checked"]:
            out.append("  nothing was searched: no recording is covered by two of these models")
            continue
        out.append(f"  {k['fired']} suspicions in {k['fired_recordings']} recordings; {k['continues_label']} more continue a labelled object and are left out"
                   + ("" if k["fired"] else ". That does not prove the labels are complete"))
        if k["frames_without_pose"]:
            out.append(f"  {k['frames_without_pose']} frames have no position of our car: nothing can be followed there")
        out += [f"  {c['class']} at {c['distance_m']:g} m, {c['frames']} frames from {c['first_frame_index']}, seen by {len(c['seen_by'])} models, recording {c['recording_key'][:12]}" for c in k["largest"]]
    return "\n".join(out)
