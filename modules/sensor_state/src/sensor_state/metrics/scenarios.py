"""``scenarios``: how well do one to four models follow the objects of one driving situation? Read only.

What a tracker behind the model gets in every frame: is the object found, without holes, at the right place, with the right speed and heading, and which false boxes stay.
The arithmetic is in :mod:`.trajectory`. Here: choose the labels (the conditions and their safety rules are those of ``metrics``), find the common ground, read one model after
the other, count per band and for the whole situation, and pick cases to look at.

How it stays small: labels and frames get numbers inside the database (:data:`_FRAMES`, :data:`_LABELS`; the same on the connection of every model, because all read one dataset version).
Only numbers reach Python; of a model there stay five errors and a few flags per label.

What it cannot say: everything is measured against the label. If all models show the same delay, the labels are the first thing to look at. Bands are not to be compared with
each other: much turning also means junctions and low speed. Compare models within a band.

``compute`` returns a plain dictionary (schema ``scenarios``).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa

from sensor_state.core.errors import UsageError
from sensor_state.core.run_names import MAX_RUNS, run_letter
from sensor_state.metrics import missing_labels as M
from sensor_state.metrics import numbers as nb
from sensor_state.metrics import selection as sel
from sensor_state.metrics import trajectory as tr
from sensor_state.metrics import turning
from sensor_state.metrics.engine import (
    _msg,
    _plain,
    _run_messages,
    match_command,
    range_messages,
    resolve_match_set,
    same_version,
)
from sensor_state.metrics.label_kind import kind_in_use
from sensor_state.metrics.rows import _COUNTED, Run, open_runs, pick_set
from sensor_state.metrics.shared import find_ground
from sensor_state.metrics.weakspots_config import BANDS, INF
from sensor_state.questions import stats
from sensor_state.questions.eval_range import NOT_COUNTED
from sensor_state.store.location import Location

SCHEMA_VERSION = "1"
FOUND_M, SEEN_M = 2.0, 4.0  # the main rule; and how far off a box of the right class still counts as seen
MIN_LABELS = 50  # of a band; fewer: a value without interval
CASES, PER_RECORDING = 20, 2
NEEDED = ("track_key", "x_m", "y_m", "yaw_deg", "distance_m", "vx_m_s", "vy_m_s", "turn_rate_deg_s", "ego_yaw_rate_deg_s", "ego_speed_m_s", "ego_x_m", "ego_y_m", "ego_yaw_deg",
          "frame_index", "frame_time_ns")
LIMITS = ("own", "equal")
# how finely the draws of a median are kept, and where they end: cm, a tenth of a degree, 0.05 m/s
_FAR, _SIDE, _DELAY = tr.Bins(0.01, 0.0, SEEN_M), tr.Bins(0.01, -SEEN_M, SEEN_M), tr.Bins(0.05, 0.0, 30.0)
_SPEED, _SPEED_SIGNED = tr.Bins(0.05, 0.0, 20.0), tr.Bins(0.05, -20.0, 20.0)
_TURNED, _TURNED_SIGNED = tr.Bins(0.1, 0.0, 90.0), tr.Bins(0.1, -90.0, 90.0)
_FRAMES = (
    "CREATE OR REPLACE TEMP TABLE sc_frame AS SELECT frame_key, row_number() OVER (ORDER BY f.recording_key, frame_time_ns, frame_key) - 1 AS nr, "
    "dense_rank() OVER (ORDER BY f.recording_key) - 1 AS rec, r.label_kind AS kind, frame_time_ns / 1e9 AS t, ego_x_m, ego_y_m, ego_yaw_deg "
    "FROM frame f LEFT JOIN recording r ON r.recording_key = f.recording_key WHERE labelled")
_LABELS = "CREATE OR REPLACE TEMP TABLE sc_label AS SELECT object_key, frame_key, class, row_number() OVER (ORDER BY object_key) - 1 AS nr FROM objects WHERE kind = 'object'"


# ------------------------------------------------------------------------------------------------------------------ the labels
@dataclass(frozen=True)
class _Labels:
    """The labels that fulfil the condition, by track and time. ``judged``: they count for every model."""

    nr: np.ndarray
    judged: np.ndarray
    frame: np.ndarray
    recording: np.ndarray
    track: np.ndarray  # -1 = none
    time_s: np.ndarray
    x: np.ndarray
    y: np.ndarray
    distance: np.ndarray
    vx: np.ndarray  # over the ground, in the axes of our car
    vy: np.ndarray
    turn: np.ndarray
    our_turn: np.ndarray
    our_speed: np.ndarray

    def take(self, i: np.ndarray) -> _Labels:
        return _Labels(**{k: v[i] for k, v in self.__dict__.items()})


def _closing(a: _Labels) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(a.distance > 0, -((a.vx - a.our_speed) * a.x + a.vy * a.y) / a.distance, np.nan)


@dataclass(frozen=True)
class Split:
    """What the bands are made of, in which unit, and the edges nobody asked for."""

    unit: str
    edges: tuple[float, ...]
    value: Callable[[_Labels], np.ndarray]


def _edges_of(key: str) -> tuple[float, ...]:
    return tuple(float(e) for e in BANDS[key]["edges"])


SPLITS: dict[str, Split] = {
    "none": Split("", (), lambda a: np.zeros(a.nr.size)),
    "distance": Split("m", _edges_of("distance_m"), lambda a: a.distance),
    "target_speed": Split("m/s", _edges_of("object_speed"), lambda a: np.hypot(a.vx, a.vy)),
    "closing_speed": Split("m/s", (-INF, -2.0, 2.0, 10.0, 20.0, INF), _closing),
    "target_turn": Split("deg/s", (0.0, 3.0, 10.0, 20.0, INF), lambda a: np.abs(a.turn)),  # below 3 it is mostly the noise of the labels
    "our_turn": Split("deg/s", _edges_of("ego_turning"), lambda a: np.abs(a.our_turn)),
    "our_speed": Split("m/s", _edges_of("ego_speed"), lambda a: a.our_speed)}


def parse_edges(text: str) -> tuple[float, ...]:
    """``0,5,10`` as numbers; ``inf`` and ``-inf`` are open ends."""
    try:
        return tuple(float(x) for x in text.split(","))
    except ValueError:
        raise UsageError(f"--edges: '{text}' is not a list of numbers such as 0,5,10") from None


def _check_edges(split: str, edges: Sequence[float] | None) -> tuple[float, ...]:
    if not edges:
        return SPLITS[split].edges
    if split == "none":
        raise UsageError("--edges: there are no bands without a split; name one with --split")
    e = tuple(float(x) for x in edges)
    if len(e) < 2 or any(math.isnan(x) for x in e) or any(a >= b for a, b in pairwise(e)):
        raise UsageError("--edges: give at least two numbers, each larger than the one before")
    return e


def _f(a: Any) -> np.ndarray:
    return np.ma.filled(np.ma.asarray(a, dtype=np.float64), np.nan)


def _i(a: Any) -> np.ndarray:
    return np.ma.filled(np.ma.asarray(a), -1).astype(np.int64)


def _columns(con: duckdb.DuckDBPyConnection, sql: str, params: Sequence[Any] = ()) -> dict[str, Any]:
    return con.execute(sql, list(params)).fetchnumpy()


def _read_labels(run: Run) -> _Labels:
    t = _columns(run.con,
        "SELECT l.nr, j.object_key IS NOT NULL AS judged, f.nr AS frame, f.rec, CASE WHEN v.track_key <> '' THEN dense_rank() OVER (ORDER BY f.rec, v.track_key) END AS track, f.t, "
        "v.x_m, v.y_m, v.distance_m, v.vx_m_s, v.vy_m_s, v.turn_rate_deg_s, v.ego_yaw_rate_deg_s, v.ego_speed_m_s "
        "FROM sel_l s JOIN sc_label l ON l.object_key = s.object_key JOIN sc_frame f ON f.frame_key = s.frame_key LEFT JOIN sc_judged j ON j.object_key = s.object_key "
        "JOIN label_v v ON v.object_key = s.object_key WHERE s.who IS TRUE AND v.kind = 'object' AND f.nr IN (SELECT nr FROM sc_kind)")
    a = _Labels(_i(t["nr"]), np.asarray(t["judged"]).astype(bool), _i(t["frame"]), _i(t["rec"]), _i(t["track"]), _f(t["t"]),
                *(_f(t[k]) for k in ("x_m", "y_m", "distance_m", "vx_m_s", "vy_m_s", "turn_rate_deg_s", "ego_yaw_rate_deg_s", "ego_speed_m_s")))
    return a.take(np.lexsort((a.nr, a.time_s, a.track)))


@dataclass(frozen=True)
class _Scene:
    """The judged labels of the situation, their bands and their episodes. ``episode``: -1 where there is none or it is too short."""

    labels: _Labels
    split: np.ndarray
    band: np.ndarray  # of the label, -1 = unknown or outside the edges
    episode: np.ndarray
    episode_band: np.ndarray
    episode_recording: np.ndarray
    short: int


def _band_of(value: np.ndarray, edges: Sequence[float]) -> np.ndarray:
    if not edges:
        return np.full(value.size, -1)
    band = np.searchsorted(np.asarray(edges), value, side="right") - 1
    return np.where(np.isfinite(value) & (band >= 0) & (band < len(edges) - 1), band, -1)


def _scene(everything: _Labels, split: str, edges: Sequence[float]) -> _Scene:
    numbers = tr.episodes(everything.track, everything.time_s)[everything.judged]
    a = everything.take(everything.judged)
    value = SPLITS[split].value(a)
    names, compact, size = np.unique(numbers, return_inverse=True, return_counts=True)
    long = (names >= 0) & (size >= tr.MIN_JUDGED)
    new = np.where(long, np.cumsum(long) - 1, -1)
    episode = new[compact] if names.size else numbers
    n = int(long.sum())
    recording = np.zeros(n, dtype=np.int64)
    inside = episode >= 0
    recording[episode[inside]] = a.recording[inside]
    return _Scene(a, value, _band_of(value, edges), episode, _band_of(tr.per_episode_median(episode[inside], value[inside], n), edges), recording, int(((names >= 0) & ~long).sum()))


# ------------------------------------------------------------------------------------------------------------------ one model
@dataclass(frozen=True)
class _Model:
    """What is kept of one model: per label of the situation the errors of its box (NaN = not seen), and its false boxes."""

    run: Run
    limit: tuple[float, dict[str, float]]
    found: np.ndarray
    wrong_class: np.ndarray
    seen: np.ndarray
    below_limit: np.ndarray  # not seen, but there is a box under the score limit
    dx: np.ndarray
    dy: np.ndarray
    dvx: np.ndarray
    dvy: np.ndarray
    dyaw: np.ndarray
    offset_s: np.ndarray  # per label: frame time minus prediction time
    offset_ms: float | None
    false_frame: np.ndarray
    staying: tr.Staying
    follow: tr.Followed


def _text(v: str) -> str:
    return "'" + v.replace("'", "''") + "'"


def _limit_sql(column: str, limit: tuple[float, Mapping[str, float]]) -> str:
    """The score limit of a box by class, as a number the database does not round."""
    default, by_class = limit
    cases = " ".join(f"WHEN {_text(c)} THEN '{v!r}'::DOUBLE" for c, v in by_class.items())
    return f"(CASE {column} {cases} ELSE '{default!r}'::DOUBLE END)" if cases else f"'{default!r}'::DOUBLE"


@dataclass(frozen=True)
class _False:
    """Where the false boxes of a run come from: those of the main rule in the frames of the ground that lie inside what every model supports."""

    rule: str
    outside: str | None

    def sql(self, what: str, limit: str) -> str:
        outside = "" if self.outside is None else f"AND ({self.outside}) IS NOT TRUE "
        return (f"SELECT {what} FROM match m JOIN (SELECT prediction_key, pred_class AS class, pred_x_m AS x_m, pred_y_m AS y_m, pred_vx_m_s AS vx, pred_vy_m_s AS vy FROM prediction) b "
                f"ON b.prediction_key = m.prediction_key JOIN sc_ground f ON f.frame_key = m.frame_key WHERE m.rule_id = {_text(self.rule)} AND m.object_key IS NULL "
                f"AND m.result NOT IN {NOT_COUNTED} AND m.score >= {limit} {outside}")

    def count(self, run: Run, limit: tuple[float, Mapping[str, float]]) -> int:
        return int(run.con.execute(self.sql("count(*)", _limit_sql("b.class", limit))).fetchall()[0][0])

    def equal_limit(self, run: Run, target: int, cut: float) -> tuple[float, bool]:
        """The limit at which the run has at most ``target`` false boxes (``numbers.equal_false_boxes_limit``); only the scores that decide it are read."""
        scores = _columns(run.con, self.sql("m.score", f"'{cut!r}'::DOUBLE") + f"ORDER BY m.score DESC LIMIT {target + 1}")["score"]
        return nb.equal_false_boxes_limit(_f(scores), target, cut)


def _rules(run: Run, store: str | Location) -> tuple[str, str, str]:
    """(found, seen farther off, seen as another class)."""
    got = run.rule_for(FOUND_M), run.rule_for(SEEN_M), run.rule_for(FOUND_M, True)
    if got[0] is None or got[1] is None or got[2] is None:
        raise UsageError(f"run {run.run_name or run.run_id[:12]} was matched without {FOUND_M:g} m, {SEEN_M:g} m or any class, so nobody can say how far off a box is. "
                         f"To get it (no GPU): {match_command(store, run)}")
    return got[0], got[1], got[2]


def _ground_table(run: Run, frames: set[str], kind: str | None) -> None:
    """``sc_kind``: the frames of this kind of label; ``sc_ground``: those of them that every model evaluated."""
    run.con.execute(_FRAMES)
    run._keep_frames(frames)
    run.con.execute("CREATE OR REPLACE TEMP TABLE sc_kind AS SELECT * FROM sc_frame WHERE ?::VARCHAR IS NULL OR kind = ?", [kind, kind])
    run.con.execute("CREATE OR REPLACE TEMP TABLE sc_ground AS SELECT * FROM sc_kind WHERE frame_key IN (SELECT frame_key FROM keep_frames)")


def _read_model(run: Run, rules: tuple[str, str, str], limit: tuple[float, dict[str, float]], cut: float, false: _False, scene: _Scene, frames: M.Frames) -> _Model:
    """Everything of one model. Its tables in the database are gone when this returns."""
    con, n = run.con, scene.labels.nr.size
    con.execute(_LABELS)
    con.register("_sc_want", pa.table({"nr": pa.array(scene.labels.nr), "i": pa.array(np.arange(n))}))
    con.execute("CREATE OR REPLACE TEMP TABLE sc_want AS SELECT l.object_key, l.class, w.i FROM _sc_want w JOIN sc_label l USING (nr)")
    con.unregister("_sc_want")
    found, other, below = np.zeros((3, n), dtype=bool)
    near = np.full(n, np.inf)
    err = np.full((5, n), np.nan, dtype=np.float32)
    for k, rule in enumerate(rules):
        box, join = ("p.pred_class", "JOIN prediction p ON p.prediction_key = m.prediction_key ") if k == 2 else ("w.class", "")
        t = _columns(con, f"SELECT w.i, m.score >= {_limit_sql(box, limit)} AS over, {box} IS DISTINCT FROM w.class AS other, m.x_error_m AS dx, m.y_error_m AS dy, m.vx_error_m_s AS dvx, "
                          f"m.vy_error_m_s AS dvy, m.yaw_error_deg AS dyaw FROM match m JOIN sc_want w ON w.object_key = m.object_key {join}"
                          f"WHERE m.rule_id = ? AND m.prediction_key IS NOT NULL AND m.score >= ?", [rule, cut])
        i, over = _i(t["i"]), np.asarray(t["over"]).astype(bool)
        below[i[~over]] = True
        off = np.hypot(_f(t["dx"]), _f(t["dy"]))
        if k == 0:
            found[i[over]] = True
            off = np.full(i.size, -1.0)  # the box of the main rule is the box of the label, whatever stands nearer
        if k == 2:
            other[i[over & np.asarray(t["other"]).astype(bool)]] = True
        better = over & (off < near[i])
        near[i[better]] = off[better]
        for row, name in zip(err, ("dx", "dy", "dvx", "dvy", "dyaw"), strict=True):
            row[i[better]] = _f(t[name])[better]
        del t
    seen = np.isfinite(near)
    b = _columns(con, false.sql("f.nr, hash(b.class) // 2 AS cls, b.x_m, b.y_m, b.vx, b.vy", _limit_sql("b.class", limit)) + "ORDER BY f.nr, m.prediction_key")
    frame = _i(b["nr"])
    offsets = np.full(frames.time_s.size, np.nan)
    o = _columns(con, "SELECT f.nr, r.link_offset_ms AS ms FROM run_frame r JOIN sc_ground f USING (frame_key) WHERE r.link_status = 'ok'")
    offsets[_i(o["nr"])] = _f(o["ms"])
    known = offsets[np.isfinite(offsets)]
    con.execute("DROP TABLE sc_want")
    con.execute("DROP TABLE sc_label")
    inside = scene.episode >= 0
    return _Model(run, limit, found, other & ~found, seen, below & ~seen, *err, offset_s=offsets[scene.labels.frame] / 1000.0, offset_ms=float(np.median(known)) if known.size else None,
                  false_frame=frame, staying=tr.staying(frame, np.asarray(b["cls"]).astype(np.int64), _f(b["x_m"]), _f(b["y_m"]), _f(b["vx"]), _f(b["vy"]), frames),
                  follow=tr.follow(scene.episode[inside], scene.labels.time_s[inside], seen[inside], scene.episode_band.size))


# ------------------------------------------------------------------------------------------------------------------ the numbers
class _Draws:
    """The recordings of one part of the answer and the draws of them, the same for every model."""

    def __init__(self, recordings: np.ndarray, few: bool = False) -> None:
        self.recordings = np.unique(recordings)
        self.matrix = None if few or self.recordings.size < stats.MIN_RECORDINGS else stats.draw_matrix(self.recordings.size)

    def column(self, recording: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.recordings, recording)


def _measures(m: _Model, scene: _Scene, rows: np.ndarray, episodes: np.ndarray, draws: _Draws) -> dict[str, tr.Number]:
    """The measures of one model. ``rows``, ``episodes``: which labels and episodes belong to the band."""
    a, rec = scene.labels, draws.column(scene.labels.recording[rows])
    one, seen = np.ones(rec.size), m.seen[rows]
    share = lambda part: tr.ratio(part.astype(np.float64), one, rec, draws.matrix)  # noqa: E731
    middle = lambda v, bins: tr.median(v, rec, draws.matrix, bins)  # noqa: E731
    out = {"found": share(m.found[rows]), "wrong_class": share(m.wrong_class[rows]), "not_seen": share(~seen)}

    f, erec = m.follow, draws.column(scene.episode_recording[episodes])
    of = lambda part: part[episodes].astype(np.float64)  # noqa: E731
    each = np.ones(erec.size)
    of_episodes = lambda part: tr.ratio(of(part), each, erec, draws.matrix)  # noqa: E731
    out |= {"every_frame": of_episodes(f.seen == f.judged), "with_holes": of_episodes((f.seen > 0) & (f.seen < f.judged)), "never": of_episodes(f.seen == 0),
            "long_hole": of_episodes(f.hole_after >= tr.LONG_HOLE), "misses_after_first": tr.ratio(of(f.missed_after), of(f.after), erec, draws.matrix, 100.0),
            "not_again": of_episodes(f.lost_at_end >= tr.LONG_HOLE), "box_below_limit": tr.ratio(of(_below(m, scene)), of(f.missed_after), erec, draws.matrix),
            "delay_s": tr.median(f.delay_s[episodes], erec, draws.matrix, _DELAY)}

    dx, dy, dvx, dvy, dyaw = (v[rows].astype(np.float64) for v in (m.dx, m.dy, m.dvx, m.dvy, m.dyaw))
    vx, vy = a.vx[rows], a.vy[rows]
    along, across = tr.along_across(dx, dy, vx, vy)
    out |= {"position_m": middle(np.where(seen, np.hypot(dx, dy), np.inf), _FAR), "along_m": middle(along, _SIDE), "across_m": middle(across, _SIDE)}
    at = (out["along_m"].value, out["across_m"].value)
    out["spread_m"] = middle(np.full(rec.size, np.nan) if at[0] is None or at[1] is None else np.hypot(along - at[0], across - at[1]), _FAR)
    faster, beside = tr.along_across(dvx, dvy, vx, vy)
    out |= {"speed_m_s": middle(np.hypot(dvx, dvy), _SPEED), "speed_bias_m_s": middle(faster, _SPEED_SIGNED), "speed_across_m_s": middle(beside, _SPEED_SIGNED)}
    known = np.isfinite(dyaw)
    out |= {"heading_deg": middle(np.abs(tr.half_turn(dyaw)), _TURNED), "turned_around": tr.ratio((np.abs(dyaw) > 90.0).astype(np.float64), known.astype(np.float64), rec, draws.matrix),
            "behind_turn_deg": middle(tr.behind_turn(dyaw, a.turn[rows] - a.our_turn[rows]), _TURNED_SIGNED)}
    return out


def _below(m: _Model, scene: _Scene) -> np.ndarray:
    """Per episode: missed frames behind the first find where a box under the score limit lies."""
    inside = scene.episode >= 0
    episode, n = scene.episode[inside], scene.episode_band.size
    return np.bincount(episode[tr.after_find(episode, m.seen[inside], n) & m.below_limit[inside]], minlength=n)


def _part(models: Sequence[_Model], scene: _Scene, low: float | None, high: float | None, rows: np.ndarray, episodes: np.ndarray) -> dict[str, Any]:
    labels = int(rows.sum())
    recordings = int(np.unique(scene.labels.recording[rows]).size)
    few = labels < MIN_LABELS or recordings < stats.MIN_RECORDINGS
    draws = _Draws(np.concatenate([scene.labels.recording[rows], scene.episode_recording[episodes]]), few)
    out, first = [], None
    for i, m in enumerate(models):
        got = _measures(m, scene, rows, episodes, draws)
        out.append({"run": i, "measures": {k: tr.told(v, None if first is None else first[k]) for k, v in got.items()}})
        first = first or got
    return {"from": low, "to": high, "labels": labels, "recordings": recordings, "episodes": int(episodes.sum()), "few": few, "models": out}


def _false_boxes(models: Sequence[_Model], frames: M.Frames, ground: np.ndarray, scene_frames: np.ndarray | None) -> list[dict[str, Any]]:
    """``ground``: the numbers of its frames; ``scene_frames``: those that fulfil a condition on our car or the scene alone (None: another condition, or none)."""
    first: dict[str, tr.Number] = {}
    out = []
    parts = {"per_100_frames": ground, "staying_per_100_frames": ground, **({} if scene_frames is None else {"scenario_per_100_frames": scene_frames})}
    drawn = {k: _Draws(frames.recording[v]) for k, v in (("all", ground), *((("scene", scene_frames),) if scene_frames is not None else ()))}
    for i, m in enumerate(models):
        got: dict[str, tr.Number] = {}
        for name, of in parts.items():
            draws = drawn["scene" if name.startswith("scenario") else "all"]
            at = m.staying.first if name.startswith("staying") else m.false_frame[np.isin(m.false_frame, of)]
            rec = draws.column(frames.recording[np.concatenate([at, of])])
            is_box = np.arange(rec.size) < at.size
            got[name] = tr.ratio(is_box.astype(np.float64), (~is_box).astype(np.float64), rec, draws.matrix, 100.0)
        others = [o.staying for o in models if o is not m]
        n = m.staying.first.size
        out.append({"run": i, **{k: tr.told(v, first.get(k)) for k, v in got.items()}, "staying_length_s": round(float(np.median(m.staying.length_s)), 3) if n else None,
                    "staying_shared": round(float(tr.shared(m.staying, others).mean()), 4) if n and others else None, **({"scenario_per_100_frames": None} if scene_frames is None else {})})
        first = first or got
    return out


def _late(m: _Model, a: _Labels) -> dict[str, Any]:
    """How late the box follows the turn and the motion, in ms. Both are slopes over the whole situation: in one band there is no spread to see a slope in."""
    turn = a.turn - a.our_turn
    with np.errstate(invalid="ignore"):
        heading = tr.half_turn(m.dyaw + np.where(m.offset_s != 0.0, turn * m.offset_s, 0.0))
        mx, my = tr.at_label_time(a.x, a.y, a.vx, a.vy, a.our_speed, a.our_turn, m.offset_s)
        along, _ = tr.along_across(m.dx + mx, m.dy + my, a.vx, a.vy)
        speed = np.hypot(a.vx, a.vy)
        ours = np.where(speed >= tr.MOVING_M_S, a.our_speed * a.vx / speed, np.nan)  # the part of our speed along the way the object drives
    known = ours[np.isfinite(ours) & np.isfinite(along)]
    more = (ours,) if known.size and float(np.std(known)) > 0.1 else ()  # always the same: it cannot be told from a fixed offset, and need not be
    turned, _ = turning.fit(turn, -heading, a.recording)
    moved, _ = turning.fit(speed, -along, a.recording, more, turning=np.where(speed >= tr.MOVING_M_S, turning.TURNING, 0.0))
    return {k: {n: v[n] for n in ("ms", "interval", "recordings", "turning_recordings")} for k, v in (("turn", turned), ("motion", moved))}


# ------------------------------------------------------------------------------------------------------------------ the cases
def _cases(con: duckdb.DuckDBPyConnection, models: Sequence[_Model], scene: _Scene, run: int, band: int | None) -> dict[str, Any]:
    """The episodes of one model that went worst: the longest hole first (also one before the first find), then the largest median distance."""
    m, f = models[run], models[run].follow
    rows = np.flatnonzero(scene.episode >= 0)
    episode, n = scene.episode[rows], scene.episode_band.size
    far = np.where(m.seen, np.hypot(m.dx, m.dy), np.inf)[rows]
    middle = tr.per_episode_median(episode, far, n)
    chosen: list[int] = []
    used: dict[int, int] = {}
    for e in np.lexsort((-middle, -f.hole)).tolist():
        rec = int(scene.episode_recording[e])
        if (band is not None and scene.episode_band[e] != band) or used.get(rec, 0) >= PER_RECORDING:
            continue
        used[rec] = used.get(rec, 0) + 1
        chosen.append(e)
        if len(chosen) == CASES:
            break
    of = {e: rows[episode == e] for e in chosen}
    con.register("_sc_shown", pa.table({"nr": pa.array(np.concatenate([np.zeros(0, dtype=np.int64), *(scene.labels.nr[i] for i in of.values())]), pa.int64())}))
    try:
        names = ("nr", "recording_key", "track_key", "object_key", "class", "frame_index", "t", "x", "y", "yaw", "ex", "ey", "eyaw")
        got = con.execute("SELECT l.nr, v.recording_key, v.track_key, v.object_key, v.class, v.frame_index, v.frame_time_ns / 1e9, v.x_m, v.y_m, v.yaw_deg, v.ego_x_m, v.ego_y_m, v.ego_yaw_deg "
                          "FROM _sc_shown JOIN sc_shown_label l USING (nr) JOIN label_v v ON v.object_key = l.object_key").fetchall()
    finally:
        con.unregister("_sc_shown")
    facts = {r[0]: dict(zip(names, r, strict=True)) for r in got}
    out = []
    for e, i in of.items():
        own = [facts[k] for k in scene.labels.nr[i].tolist()]
        start = int(f.hole_row[e])
        at = own[int(np.searchsorted(i, rows[start]))] if start >= 0 else own[int(np.argmax(far[episode == e]))]
        out.append({"recording_key": at["recording_key"], "track_key": at["track_key"], "object_key": at["object_key"], "class": at["class"], "frame_index": at["frame_index"],
                    "missed": int(f.judged[e] - f.seen[e]), "judged": int(f.judged[e]), "longest_hole": int(f.hole[e]), "position_m": None if np.isinf(middle[e]) else round(float(middle[e]), 3),
                    "path": _path(own, [(m.dx[i], m.dy[i], m.dyaw[i], m.seen[i]) for m in models])})
    return {"run": run, "band": band, "episodes": out}


def _path(own: Sequence[Mapping[str, Any]], boxes: Sequence[tuple[np.ndarray, ...]]) -> dict[str, Any]:
    """The way of the label and of the boxes over the ground, seen from the first label: metres, its heading points up (+y, 90 deg). Empty when our own place is not known at the start;
    a later frame without it is left out of the label and of every model, so that point n is the same frame in all of them. None: no box; a heading alone may be unknown."""
    t, x, y, yaw, ex, ey, eyaw = (np.array([math.nan if r[k] is None else r[k] for r in own], dtype=np.float64) for k in ("t", "x", "y", "yaw", "ex", "ey", "eyaw"))
    models = [{"run": k, "points": []} for k in range(len(boxes))]
    if not np.isfinite([ex[0], ey[0], eyaw[0], yaw[0]]).all():
        return {"label": [], "models": models}
    turn = 90.0 - eyaw[0] - yaw[0]

    def place(px: np.ndarray, py: np.ndarray, heading: np.ndarray) -> list[list[float | None] | None]:
        a, b = np.radians(eyaw), math.radians(turn)
        wx, wy = ex + px * np.cos(a) - py * np.sin(a), ey + px * np.sin(a) + py * np.cos(a)
        gx, gy = wx - wx0, wy - wy0
        u, v, w = gx * math.cos(b) - gy * math.sin(b), gx * math.sin(b) + gy * math.cos(b), (heading + eyaw + turn + 180.0) % 360.0 - 180.0
        return [[round(float(q), 3) + 0.0 if np.isfinite(q) else None for q in p] if np.isfinite(p[:3]).all() else None for p in zip(t - t[0], u, v, w, strict=True)]

    a0 = math.radians(eyaw[0])
    wx0, wy0 = ex[0] + x[0] * math.cos(a0) - y[0] * math.sin(a0), ey[0] + x[0] * math.sin(a0) + y[0] * math.cos(a0)
    label = place(x, y, yaw)
    for k, (dx, dy, dyaw, seen) in enumerate(boxes):
        points = place(x + dx, y + dy, yaw + dyaw)
        models[k]["points"] = [p if s else None for p, s, own_point in zip(points, seen.tolist(), label, strict=True) if own_point is not None]
    return {"label": [p for p in label if p is not None], "models": models}


# ------------------------------------------------------------------------------------------------------------------ the answer
def _check(runs: int, split: str, at: str, case_run: int | None, case_band: int | None, bands: int) -> None:
    if runs > MAX_RUNS:
        raise UsageError(f"--run: one to {MAX_RUNS} runs")
    if at not in LIMITS:
        raise UsageError(f"--at: choose one of {', '.join(LIMITS)}")
    if case_band is not None and case_run is None:
        raise UsageError("--case-band: say with --case-run whose cases to show")
    if case_run is not None and not 0 <= case_run < runs:
        raise UsageError(f"--case-run: a number from 0 to {runs - 1}, the place of the run")
    if case_band is not None and not 0 <= case_band < bands:
        raise UsageError(f"--case-band: a number from 0 to {bands - 1}, the place of the band" if bands else f"--case-band: there are no bands with --split {split}")


def _judged(runs: Sequence[Run], rules: Sequence[str], cut: float, messages: list[dict[str, str]]) -> tuple[set[str], str | None]:
    """The ground: its frames, and the condition for a box outside what all support. The labels that count are left in the table ``sc_judged`` of the first run."""
    first = runs[0]
    if len(runs) == 1:
        first._keep_frames(first.evaluated_frames())
        first.con.execute(f"CREATE OR REPLACE TEMP TABLE sc_judged AS SELECT m.object_key {_COUNTED} AND m.object_key IS NOT NULL AND m.frame_key IN (SELECT frame_key FROM keep_frames)", [rules[0]])
        return first.evaluated_frames(), None
    ground = find_ground(runs, rules, cut, lambda level, text: _msg(messages, level, text))
    if not ground.labels:  # two runs: `metrics` still shows each on its own, here only the common ground counts
        raise UsageError("the runs have no label in common that counts for both, so there is nothing to compare: were they evaluated on the same recordings?")
    first.con.register("_sc_judged", pa.table({"object_key": pa.array(iter(ground.labels), pa.string())}))
    first.con.execute("CREATE OR REPLACE TEMP TABLE sc_judged AS SELECT object_key FROM _sc_judged")
    first.con.unregister("_sc_judged")
    return ground.frames, ground.outside


def _choose(run: Run, bound: Sequence[sel.Bound] | None) -> None:
    """``Run.prepare`` with only what is needed here: ``sel_l`` with the condition (None: this run does not choose, only its keys count), and no box, because no box is selected.
    With the full tables four runs hold 2 GB at 1 million labels."""
    who = "TRUE" if bound is None else sel.combine(bound)
    if run.sensor is not None and bound:
        run.sensor.ensure(who)
    source = "objects" if bound is None else "label_v"
    run.con.execute(f"CREATE OR REPLACE TEMP TABLE sel_l AS SELECT object_key, frame_key, ({who}) AS who FROM {source} WHERE kind = 'object'")
    run.con.execute("CREATE OR REPLACE TEMP TABLE sel_b AS SELECT prediction_key FROM box_v_columns")  # a view of the columns alone, without a row


def compute(store: str | Location, *, runs: Sequence[str] = (), where: Sequence[str] = (), split: str = "none", edges: Sequence[float] | None = None, label_kind: str | None = None,
            at: str = "own", case_run: int | None = None, case_band: int | None = None, opened: Sequence[Run] | None = None) -> dict[str, Any]:
    """The answer of the command (schema ``scenarios``). ``runs``: one to four run names or ids (default: the newest match set); ``where``: conditions, joined with AND;
    ``split`` and ``edges`` (m, m/s or deg/s): the bands; ``at``: ``own`` score limits, or ``equal`` false boxes as the first run; ``case_run``, ``case_band``: also list the
    worst episodes of this run (and band), counted from 0. ``opened``: runs that are already open. Raises :class:`UsageError` with a message for people."""
    if split not in SPLITS:
        raise UsageError(f"--split: choose one of {', '.join(SPLITS)}")
    used = _check_edges(split, edges)
    n_runs = len(opened) if opened is not None else max(len(runs), 1)
    _check(n_runs, split, at, case_run, case_band, max(len(used) - 1, 0))
    parts = [sel.from_where(w) for w in where]
    opened = list(opened) if opened is not None else open_runs(store, [resolve_match_set(store, r) for r in runs or [None]])
    same_version(opened)
    rules = [_rules(r, store) for r in opened]
    first = opened[0]
    if missing := [c for c in NEEDED if c not in first.views.columns["label_v"]]:
        raise UsageError(f"the scene facts have no {', '.join(missing)}: build them again")
    picked = pick_set(opened, None)
    messages = range_messages(opened)
    for r in opened:
        _run_messages(r, len(opened) > 1, messages)

    # ---- what is counted
    bound = [sel.bind(first.con, p, first.views) for p in parts]
    _choose(first, bound)
    for text in first.second_notes(bound):
        _msg(messages, "note", text)
    for r in opened[1:]:
        _choose(r, None)
    cut = max(r.lowest_stored for r in opened)
    frames_kept, outside = _judged(opened, [r[0] for r in rules], cut, messages)
    for r in opened[1:]:
        r.con.execute("DROP TABLE sel_l")
    kinds = first.con.execute("SELECT r.label_kind, count(*) AS n FROM sc_judged JOIN sel_l USING (object_key) JOIN frame f USING (frame_key) LEFT JOIN recording r ON r.recording_key = f.recording_key "
                              "GROUP BY r.label_kind ORDER BY n DESC, r.label_kind").fetchall()
    kind, only = kind_in_use([k[0] for k in kinds], label_kind)
    for r in opened:
        _ground_table(r, frames_kept, only)
    del frames_kept
    con = first.con
    con.execute(_LABELS)
    scene = _scene(_read_labels(first), split, used)
    con.execute("DROP TABLE sel_l")
    f = _columns(con, "SELECT rec, t, ego_x_m, ego_y_m, ego_yaw_deg FROM sc_frame ORDER BY nr")
    frames = M.Frames(_i(f["rec"]), *(_f(f[k]) for k in ("t", "ego_x_m", "ego_y_m", "ego_yaw_deg")))
    ground = _i(_columns(con, "SELECT nr FROM sc_ground ORDER BY nr")["nr"])
    ground_labels = int(con.execute("SELECT count(*) FROM sc_judged JOIN sc_label USING (object_key) JOIN sc_ground USING (frame_key)").fetchall()[0][0])
    scene_frames = None
    if bound and all(b.fact_kind == sel.SCENE for b in bound):
        scene_frames = _i(_columns(con, f"SELECT g.nr FROM sc_ground g JOIN frame_v ON frame_v.frame_key = g.frame_key WHERE ({sel.combine(bound)}) IS TRUE ORDER BY g.nr")["nr"])
    if case_run is not None:
        con.register("_sc_nr", pa.table({"nr": pa.array(scene.labels.nr)}))
        con.execute("CREATE OR REPLACE TEMP TABLE sc_shown_label AS SELECT nr, object_key FROM sc_label SEMI JOIN _sc_nr USING (nr)")
        con.unregister("_sc_nr")

    # ---- the models, one after the other
    models: list[_Model] = []
    target = 0
    for i, (r, names) in enumerate(zip(opened, rules, strict=True)):
        false = _False(names[0], outside)
        default, by_class = r.limit_spec()
        limit = (max(default, cut), {k: max(v, cut) for k, v in by_class.items()})
        if at == "equal" and i == 0 and n_runs > 1:
            target = false.count(r, limit)
        elif at == "equal" and i > 0:
            value, reached = false.equal_limit(r, target, cut)
            limit = (value, {})
            if not reached:
                _msg(messages, "warning", f"run {run_letter(i)} has no more false boxes than A at its lowest stored score ({cut:g}), so that limit is used: the two are not at equal false boxes")
        models.append(_read_model(r, names, limit, cut, false, scene, frames))

    # ---- the numbers
    a = scene.labels
    everything, all_episodes = np.ones(a.nr.size, dtype=bool), np.ones(scene.episode_band.size, dtype=bool)
    whole = _part(models, scene, None, None, everything, all_episodes)
    bands = [_part(models, scene, None if np.isinf(lo) else lo, None if np.isinf(hi) else hi, scene.band == k, scene.episode_band == k) for k, (lo, hi) in enumerate(pairwise(used))]
    unknown = int((~np.isfinite(scene.split)).sum())
    _notes(messages, scene, ground, frames, unknown, beyond=int(((scene.band < 0) & np.isfinite(scene.split)).sum()) if used else 0, kinds=[k[0] for k in kinds], kind=kind, only=only)
    if where and (said := picked.describe()) and said["selection"] and not said["selection"]["same"]:
        _msg(messages, "note", f"the runs have different sensor sets: '{said['name']}', that of run A, decides which objects fulfil a condition on sensors")
    return _plain({
        "schema_version": SCHEMA_VERSION, "kind": "scenarios",
        "runs": [{"index": i, "run_name": m.run.run_name, "run_id": m.run.run_id, "match_set_id": m.run.match_set_id, "dataset_version": m.run.dataset_version,
                  "score_limit": {"default": m.limit[0], "by_class": m.limit[1]}, "link_offset_ms": None if m.offset_ms is None else round(m.offset_ms, 3)} for i, m in enumerate(models)],
        "label_kind": kind, "label_kinds": [k[0] for k in kinds], "where": list(where), "split": {"name": split, "unit": SPLITS[split].unit, "edges": list(used)}, "at": at,
        "ground": {"recordings": int(np.unique(frames.recording[ground]).size), "frames": int(ground.size), "labels": ground_labels},
        "scenario": {"recordings": whole["recordings"], "labels": int(a.nr.size), "tracks": int(np.unique(a.track[a.track >= 0]).size), "episodes": int(scene.episode_band.size) + scene.short,
                     "short_episodes": scene.short, "split_unknown": unknown},
        "false_boxes": _false_boxes(models, frames, ground, scene_frames), "whole": whole, "bands": bands, "late": [{"run": i, **_late(m, a)} for i, m in enumerate(models)],
        "messages": messages, "cases": None if case_run is None else _cases(con, models, scene, case_run, case_band)})


def _notes(messages: list[dict[str, str]], scene: _Scene, ground: np.ndarray, frames: M.Frames, unknown: int, beyond: int, kinds: Sequence[str | None], kind: str | None, only: str | None) -> None:
    a, say = scene.labels, lambda text: _msg(messages, "note", text)
    if not a.nr.size:
        _msg(messages, "warning", "no label that counts for every model fulfils the condition: there is nothing to compare. Make the condition wider")
        return
    if only is not None and len(kinds) > 1:
        say(f"only the {kind} labels count; the two kinds are never mixed (--label-kind)")
    if scene.short:
        say(f"{scene.short} episodes have fewer than {tr.MIN_JUDGED} judged frames: their labels count for found, place, motion and heading, not for steady")
    if n := int((a.track < 0).sum()):
        say(f"{n} labels have no track number: they are in no episode")
    if unknown:
        say(f"{unknown} labels have no known value for the split: they are in the whole, in no band")
    if beyond:
        say(f"{beyond} labels lie outside the edges: they are in the whole, in no band")
    if n := int((~np.isfinite(frames.ego_x[ground] + frames.ego_y[ground] + frames.ego_yaw[ground])).sum()):
        say(f"{n} frames have no position of our car: false boxes cannot be followed there")
    say("intervals: 95 %, not corrected for the number of models or cells. Compare models within a band, not bands with each other")


# ------------------------------------------------------------------------------------------------------------------ the text
_GROUPS = (("Found", (("found", "found", 100, "%"), ("wrong_class", "only as another class", 100, "%"), ("not_seen", "not seen at all", 100, "%"))),
           ("Steady", (("every_frame", "seen in every frame", 100, "%"), ("with_holes", "seen with misses", 100, "%"), ("never", "never seen", 100, "%"), ("long_hole", "2+ misses in a row", 100, "%"),
                       ("not_again", "lost and not again", 100, "%"), ("misses_after_first", "misses per 100 frames", 1, ""), ("box_below_limit", "of them under the limit", 100, "%"), ("delay_s", "until first found", 1, "s"))),
           ("Place", (("position_m", "distance to the label", 1, "m"), ("along_m", "ahead (+) or behind", 1, "m"), ("across_m", "left (+) or right", 1, "m"), ("spread_m", "noise around that", 1, "m"))),
           ("Motion", (("speed_m_s", "speed error", 1, "m/s"), ("speed_bias_m_s", "too fast (+) or slow", 1, "m/s"), ("speed_across_m_s", "sideways, left (+)", 1, "m/s"))),
           ("Heading", (("heading_deg", "heading error", 1, "deg"), ("turned_around", "wrong way round", 100, "%"), ("behind_turn_deg", "ahead (+) or behind turn", 1, "deg"))))


def _cell(m: Mapping[str, Any] | None, factor: float = 1.0, unit: str = "") -> str:
    if m is None or (m["value"] is None and not m["over"]):
        return "-"
    if m["over"]:
        return f"over {SEEN_M:g} m"
    digits = 1 if factor == 100 or unit == "deg" else 2
    apart = "" if not (d := m.get("diff_interval")) or d[0] <= 0 <= d[1] else "*"
    return f"{round(factor * m['value'], digits) + 0.0:.{digits}f}{unit and ('' if unit == '%' else ' ') + unit}{apart}"


def _name(part: Mapping[str, Any], unit: str) -> str:
    lo, hi = part["from"], part["to"]
    return f"below {hi:g} {unit}" if lo is None else f"{lo:g}+ {unit}" if hi is None else f"{lo:g}-{hi:g} {unit}"


def render(a: Mapping[str, Any]) -> str:
    """The answer for people: the whole situation, then the most important measures per band."""
    s, g = a["scenario"], a["ground"]
    line = lambda name, cells: f"  {name:<28}" + "".join(f"{c:>16}" for c in cells)  # noqa: E731
    out = [f"scenarios: {' AND '.join(f'({w.strip()})' for w in a['where']) or 'all labels'}, {a['label_kind'] or 'all'} labels",
           f"  {s['labels']} labels and {s['episodes'] - s['short_episodes']} episodes in {s['recordings']} recordings, of {g['labels']} labels in {g['frames']} frames that count for every model", "",
           line("", [f"{run_letter(r['index'])} {r['run_name'] or r['run_id'][:12]}"[:15] for r in a["runs"]])]
    false = a["false_boxes"]
    out += [line("false boxes per 100 frames", [_cell(f["per_100_frames"]) for f in false]), line("  that stay, per 100 frames", [_cell(f["staying_per_100_frames"]) for f in false])]
    if false[0]["scenario_per_100_frames"] is not None:
        out.append(line("  in the frames asked for", [_cell(f["scenario_per_100_frames"]) for f in false]))
    for group, measures in _GROUPS:
        out.append(f"  {group}")
        out += [line("  " + words, [_cell(m["measures"][key], factor, unit) for m in a["whole"]["models"]]) for key, words, factor, unit in measures]
    late = lambda key: [("cannot be said" if (v := x[key])["ms"] is None else f"{v['ms']:+.0f} ms") for x in a["late"]]  # noqa: E731
    out += [line("  late in the turn", late("turn")), line("  late in the motion", late("motion"))]
    for key, words, factor, unit in (("found", "found", 100, "%"), ("every_frame", "seen in every frame", 100, "%"), ("position_m", "distance to the label", 1, "m"), ("heading_deg", "heading error", 1, "deg")):
        if a["bands"]:
            out += ["", f"  {words}, by {a['split']['name'].replace('_', ' ')}"]
            out += [line(f"  {_name(b, a['split']['unit'])} ({b['labels']}{', few' if b['few'] else ''})", [_cell(m["measures"][key], factor, unit) for m in b["models"]]) for b in a["bands"]]
    if a["cases"]:
        out += ["", f"  worst episodes of run {run_letter(a['cases']['run'])}"]
        out += [f"    {c['class']} in recording {c['recording_key'][:12]}, frame {c['frame_index']}: missed {c['missed']} of {c['judged']}, {c['longest_hole']} in a row" for c in a["cases"]["episodes"]]
    return "\n".join([*out, "", "  *: the interval of the difference to A does not contain 0", *(f"  {m['level']}: {m['text']}" for m in a["messages"])])
