"""The weak spot finder: "these ten situations cost the most", without writing a query first (BACKLOG W47 D3, ERROR_BUDGET.md).

How it works, in plain words:

* A **situation** is a class plus one or two facts from a fixed list (``weakspots_config``): ``cars, hidden by traffic, 20 to 40 m away``.
  Unknown is its own value, never dropped. For false boxes only the facts a box has are used.
* The **cost** of a situation is its misses minus the misses that objects of the same class and the same distance band have outside
  the situation (so "far" is not found again and again). For false boxes the same with false boxes among the boxes.
* **Honest numbers.** The recordings are split by a hash in a find half and a confirm half. The ranking uses only the find half. The
  value that is shown, its interval (bootstrap over recordings, ``questions.stats``) and "confirmed" come from the confirm half only. With
  fewer recordings than the minimum the list is only a hint.
* **Counting** is per recording first (one pass of SQL gives a small integer code per fact; counts per recording, class, distance band
  and situation follow by ``bincount``); halves, ranking and bootstrap work on those counts, so 1000 recordings stay fast.
* **No near duplicates**: a pair is listed only if it says clearly more than its singles; situations that share most of their misses
  are grouped under the strongest (the most exact member that still holds most of the cost leads).

``compute`` returns a plain dictionary (schema ``weakspots``). Two runs: the weak spots of both on the labels both support, the change
per situation with a paired interval, and the lists FIXED (missed by A, found by B) and BROKEN (found by A, missed by B).
"""

from __future__ import annotations

import hashlib
import itertools
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sensor_state.core.errors import UsageError
from sensor_state.metrics import weakspots_config as cfg
from sensor_state.metrics import why_causes as wc
from sensor_state.metrics import why_config as wcfg
from sensor_state.metrics.engine import range_messages, resolve_match_set
from sensor_state.metrics.label_kind import kind_in_use
from sensor_state.metrics.rows import Run, open_runs, pick_set
from sensor_state.questions import stats
from sensor_state.questions.eval_range import NOT_COUNTED, boxes_outside
from sensor_state.store.duckdb_compat import arrow_table
from sensor_state.store.location import Location

SCHEMA_VERSION = "1"
KINDS = ("misses", "false", "both")
OTHER = -1  # a value that is not in the list (never a candidate)


# --------------------------------------------------------------------------------------------------------------------- dimensions
@dataclass(frozen=True)
class Value:
    name: str
    cond: str  # SQL condition (true for exactly these objects)
    words: str  # how it reads after the class


@dataclass(frozen=True)
class Dim:
    key: str
    title: str
    values: tuple[Value, ...]
    unknown: str  # SQL condition of "unknown"
    boxes: bool  # false boxes have this fact too

    @property
    def n_codes(self) -> int:
        return len(self.values) + 1  # the last code is "unknown"

    def code_sql(self) -> str:
        whens = [f"WHEN ({v.cond}) IS TRUE THEN {i}" for i, v in enumerate(self.values)]
        whens.append(f"WHEN ({self.unknown}) IS TRUE THEN {len(self.values)}")
        return f"CAST(CASE {' '.join(whens)} ELSE {OTHER} END AS TINYINT)"

    def value(self, code: int) -> Value:
        if code == len(self.values):
            return Value("unknown", self.unknown, f"with {self.title} unknown")
        return self.values[code]


def _q(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def _g(x: float, pct: bool = False) -> str:
    return f"{x * 100:g} %" if pct else f"{x:g}"


def _band_dim(key: str, spec: Mapping[str, Any]) -> Dim:
    col = f"abs({spec['column']})" if spec.get("abs") else spec["column"]
    edges = [float(x) for x in spec["edges"]]
    vals = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        conds = ([f"{col} >= {lo!r}"] if lo != -cfg.INF else []) + ([f"{col} < {hi!r}"] if hi != cfg.INF else [])
        last = hi == cfg.INF
        if "names" in spec:
            words = spec["names"][i]
        else:
            hi_show = hi - 1 if spec.get("integer") else hi
            if spec.get("integer") and not last and lo == hi_show and "one" in spec:
                words = spec["one"].format(lo=_g(lo))
            else:
                tpl = spec["last"] if last and i else spec["first"] if i == 0 else spec["mid"]
                words = tpl.format(lo=_g(lo, spec.get("pct", False)), hi=_g(hi_show, spec.get("pct", False)))
        name = (f"{lo:g} to {hi:g}" if not last else f"{lo:g} or more") if "names" not in spec else spec["names"][i]
        vals.append(Value(name, " AND ".join(conds) or "TRUE", words))
    return Dim(key, spec["dim"], tuple(vals), f"{col} IS NULL", bool(spec["boxes"]))


def build_dims(run: Run, bands: Mapping[str, Mapping[str, Any]], messages: list[dict[str, str]]) -> list[Dim]:
    """The dimensions this store can answer: a fact the store does not have is left out, and the answer says so."""
    have = run.views.columns["label_v"]
    box_have = run.views.columns["box_v"]
    dims: list[Dim] = []

    def ok(needs: Sequence[str], title: str) -> bool:
        miss = [c for c in needs if c not in have]
        if miss:
            messages.append({"level": "note", "text": f"'{title}' is not tried: this store has no {', '.join(miss)}"})
        return not miss

    for key, spec in bands.items():
        if ok([spec["column"]], spec["dim"]):
            d = _band_dim(key, spec)
            dims.append(d if spec["column"] in box_have else Dim(d.key, d.title, d.values, d.unknown, False))
    for key, spec in cfg.NAMED.items():
        if ok(spec["needs"], spec["dim"]):
            dims.append(Dim(key, spec["dim"], tuple(Value(n, c, w) for n, c, w in spec["values"]), spec["unknown"],
                            bool(spec["boxes"]) and all(c in box_have for c in spec["needs"])))
    for key, spec in cfg.CATEGORIES.items():
        col = spec["column"]
        if not ok([col], spec["dim"]):
            continue
        got = run.con.execute(f"SELECT CAST({col} AS VARCHAR), count(*) c FROM label_v WHERE kind = 'object' AND {col} IS NOT NULL "
                              f"GROUP BY 1 ORDER BY c DESC, 1 LIMIT {cfg.MAX_CATEGORY_VALUES}").fetchall()
        if len(got) < 2:
            continue  # one value cannot be a weak spot
        values = []
        for (v, _c) in got:
            words = spec.get("named", {}).get(str(v).lower()) or spec["words"].format(v=v)
            values.append(Value(str(v), f"{col} = {_q(str(v))}", words))
        dims.append(Dim(key, spec["dim"], tuple(values), f"{col} IS NULL", col in box_have))
    return dims


# ------------------------------------------------------------------------------------------------------------------------ the data
@dataclass
class Pop:
    """Labels (event = missed) or boxes counted at the score limit (event = false box), as small arrays."""

    kind: str  # labels | boxes
    dims: list[Dim]
    classes: list[str]
    recs: list[str]
    rec: np.ndarray  # int32 index into recs
    cls: np.ndarray  # int16 index into classes
    band: np.ndarray  # int8 distance band (the last one: unknown)
    codes: np.ndarray  # int8 (dims, n)
    event: np.ndarray  # bool
    key: np.ndarray  # object_key or prediction_key
    frame: np.ndarray
    dist: np.ndarray
    why: np.ndarray  # object ('' for hits)
    track: np.ndarray  # float, NaN = none (boxes)
    time_ns: np.ndarray  # int64 (boxes)
    n_bands: int = 0
    dist_dim: int = 0
    cause: np.ndarray | None = None  # object: the cause of each event (why_config.CAUSES), '' for hits; set after gathering

    @property
    def n(self) -> int:
        return int(self.rec.size)

    def take(self, mask: np.ndarray) -> Pop:
        return Pop(self.kind, self.dims, self.classes, self.recs, self.rec[mask], self.cls[mask], self.band[mask], self.codes[:, mask], self.event[mask],
                   self.key[mask], self.frame[mask], self.dist[mask], self.why[mask], self.track[mask], self.time_ns[mask], self.n_bands, self.dist_dim,
                   None if self.cause is None else self.cause[mask])

    def with_event(self, event: np.ndarray, why: np.ndarray) -> Pop:
        return Pop(self.kind, self.dims, self.classes, self.recs, self.rec, self.cls, self.band, self.codes, event, self.key, self.frame, self.dist, why,
                   self.track, self.time_ns, self.n_bands, self.dist_dim, self.cause)


def _limit_sql(run: Run, score: float | None, cut: float, spec: tuple[float, Mapping[str, float]] | None = None) -> str:
    if score is not None:
        return repr(float(score))
    default, by_class = spec or run.limit_spec()
    cases = " ".join(f"WHEN {_q(c)} THEN {max(v, cut)!r}" for c, v in by_class.items())
    base = repr(max(default, cut))
    return f"CASE coalesce(l.class, b.class) {cases} ELSE {base} END" if cases else base


def _col(t: Any, name: str, dtype: Any) -> np.ndarray:
    return np.asarray(t.column(name).to_numpy(zero_copy_only=False), dtype=dtype)


def _strs(t: Any, name: str) -> np.ndarray:
    return np.asarray(t.column(name).to_pylist(), dtype=object)


def _pairs(run: Run, rule: str, score: float | None, cut: float, spec: tuple[float, Mapping[str, float]] | None = None, frames: set[str] | None = None) -> None:
    """The pairs of one rule with the score limit of every row (``lim``). Boxes under ``cut`` do not exist (as ``numbers.apply_cut``): a label paired with one
    has no box, a box without a label is gone. ``spec``: the limits of another run (the first one of two). ``frames``: only these frames count."""
    run.con.execute(
        "CREATE OR REPLACE TEMP TABLE ws_pairs AS SELECT m.recording_key, m.frame_key, m.object_key, m.prediction_key, m.score, "
        f"{_limit_sql(run, score, cut, spec)} AS lim FROM match m LEFT JOIN label_v l ON l.object_key = m.object_key AND l.kind = 'object' "
        f"LEFT JOIN box_v b ON b.prediction_key = m.prediction_key WHERE m.rule_id = {_q(rule)} AND m.result NOT IN {NOT_COUNTED}")
    con = run.con
    con.execute(f"CREATE OR REPLACE TEMP TABLE ws_outside AS SELECT o.prediction_key FROM {boxes_outside(rule)} o")
    c = repr(float(cut))
    con.execute(f"DELETE FROM ws_pairs WHERE object_key IS NULL AND score < {c}")
    con.execute(f"UPDATE ws_pairs SET prediction_key = NULL, score = NULL WHERE object_key IS NOT NULL AND prediction_key IS NOT NULL AND score < {c}")
    if frames is not None:
        con.execute("CREATE OR REPLACE TEMP TABLE ws_frames(frame_key VARCHAR)")
        con.executemany("INSERT INTO ws_frames VALUES (?)", [[k] for k in sorted(frames)])
        con.execute("DELETE FROM ws_pairs WHERE frame_key NOT IN (SELECT frame_key FROM ws_frames)")


def _band_index(dims: list[Dim]) -> int:
    for i, d in enumerate(dims):
        if d.key == "distance_m":
            return i
    raise UsageError("the weak spot finder needs distance_m")


def gather_labels(run: Run, dims: list[Dim], cut: float, only: str | None) -> Pop:
    """The labels of the run with their fact codes, hit or miss at the score limit, and why a miss was missed. ``only``: see ``label_kind.kind_in_use``."""
    con = run.con
    codes = ", ".join(f"{d.code_sql()} AS c{i}" for i, d in enumerate(dims))
    con.execute(f"CREATE OR REPLACE TEMP TABLE ws_lab AS WITH d AS (SELECT object_key AS _k, \"class\" AS _cls, label_kind AS _kind, distance_m AS _dist, {codes} "
                "FROM label_v WHERE kind = 'object') SELECT p.recording_key AS _rec, p.frame_key AS _frame, p.object_key AS _obj, "
                "(p.prediction_key IS NOT NULL) AS _has_box, (p.prediction_key IS NOT NULL AND p.score >= p.lim) AS _hit, d.* EXCLUDE (_k) "
                "FROM ws_pairs p JOIN d ON d._k = p.object_key WHERE p.object_key IS NOT NULL ORDER BY p.object_key")
    where = f"WHERE _kind = {_q(only)}" if only is not None else ""
    cut_sql = repr(float(cut))
    con.execute("CREATE OR REPLACE TEMP TABLE ws_why AS SELECT m._obj AS k, "
                "bool_or(b.class <> l.class AND sqrt((b.x_m - l.x_m)^2 + (b.y_m - l.y_m)^2) <= 2.0) AS near_class, "
                "bool_or(b.class = l.class AND sqrt((b.x_m - l.x_m)^2 + (b.y_m - l.y_m)^2) <= 4.0) AS near_pos "
                "FROM ws_lab m JOIN label_v l ON l.object_key = m._obj JOIN box_v b ON b.frame_key = m._frame AND b.score >= " + cut_sql +
                " AND b.prediction_key NOT IN (SELECT prediction_key FROM ws_outside) WHERE NOT m._hit AND NOT m._has_box GROUP BY m._obj")
    t = arrow_table(con.sql(
        "SELECT w.*, CASE WHEN _hit THEN '' WHEN _has_box THEN 'score' WHEN y.near_class THEN 'class' WHEN y.near_pos THEN 'position' ELSE 'nothing' END AS _why "
        f"FROM (SELECT * FROM ws_lab {where}) w LEFT JOIN ws_why y ON y.k = w._obj ORDER BY w._obj"))
    return _pop("labels", dims, t, "_obj", ~_col(t, "_hit", bool), None)


def attach_causes(pop: Pop, run: Run, messages: list[dict[str, str]] | None = None) -> Pop:
    """Put the cause of every miss (labels) or false box (boxes) on the population: the finer split of ``why`` (``why_causes``). A failure leaves the
    causes empty (and says so): the weak spots are never lost because of them."""
    try:
        limits, classes = wcfg.load(None)
        seen, unseen, note = wc.camera_state(run)
        got = wc.causes_for(run, "ws_pairs", wc.limits_of(run, limits), classes, kind="misses" if pop.kind == "labels" else "false", camera_known=seen, unseen_known=unseen)
        pop.cause = np.array([got.get(str(k), "") for k in pop.key.tolist()], dtype=object)
        if note and messages is not None and not any(m["text"] == note for m in messages):
            messages.append({"level": "note", "text": note})
    except Exception as exc:
        pop.cause = None
        if messages is not None:
            messages.append({"level": "warning", "text": f"the finer causes (why) could not be worked out and are left out: {type(exc).__name__}: {exc}"})
    return pop


def gather_boxes(run: Run, dims: list[Dim], only: str | None) -> Pop:
    """The boxes counted at the score limit (found or false) with the facts a box has; event = false box. ``only``: the boxes of the
    recordings with this kind of labels, as in ``gather_labels``."""
    bdims = [d for d in dims if d.boxes]
    con = run.con
    of_kind = f"AND p.recording_key IN (SELECT recording_key FROM recording WHERE label_kind = {_q(only)}) " if only is not None else ""
    codes = ", ".join(f"{d.code_sql()} AS c{i}" for i, d in enumerate(bdims))
    t = arrow_table(con.sql(
        f"WITH d AS (SELECT prediction_key AS _k, \"class\" AS _cls, distance_m AS _dist, pred_track_id AS _track, prediction_time_ns AS _t, {codes} FROM box_v) "
        "SELECT p.recording_key AS _rec, p.frame_key AS _frame, p.prediction_key AS _pk, (p.object_key IS NULL) AS _fp, d.* EXCLUDE (_k) "
        "FROM ws_pairs p JOIN d ON d._k = p.prediction_key WHERE p.prediction_key IS NOT NULL AND p.score >= p.lim "
        f"{of_kind}ORDER BY p.prediction_key"))
    return _pop("boxes", bdims, t, "_pk", _col(t, "_fp", bool), None)


def _pop(kind: str, dims: list[Dim], t: Any, keycol: str, event: np.ndarray, recs: list[str] | None) -> Pop:
    rec_names = _strs(t, "_rec")
    if recs is None:
        recs = sorted({str(x) for x in rec_names.tolist()})
    index = {r: i for i, r in enumerate(recs)}
    rec = np.fromiter((index[str(x)] for x in rec_names.tolist()), dtype=np.int32, count=len(rec_names))
    cls_names = _strs(t, "_cls")
    classes = sorted({str(x) for x in cls_names.tolist() if x is not None})
    cidx = {c: i for i, c in enumerate(classes)}
    cls = np.fromiter((cidx.get(str(x), -1) if x is not None else -1 for x in cls_names.tolist()), dtype=np.int16, count=len(cls_names))
    n = len(rec)
    codes = np.stack([_col(t, f"c{i}", np.int8) for i in range(len(dims))]) if dims else np.zeros((0, n), dtype=np.int8)
    di = _band_index(dims)
    nb = dims[di].n_codes
    band = codes[di].copy()
    band[band < 0] = nb - 1  # a distance outside the bands counts with the unknown ones, only as a reference
    track = _col(t, "_track", np.float64) if "_track" in t.column_names else np.full(n, np.nan)
    time_ns = _col(t, "_t", np.int64) if "_t" in t.column_names else np.zeros(n, dtype=np.int64)
    why = _strs(t, "_why") if "_why" in t.column_names else np.full(n, "", dtype=object)
    return Pop(kind, dims, classes, recs, rec, cls, band, codes, event, _strs(t, keycol), _strs(t, "_frame"), _col(t, "_dist", np.float64), why,
               track, time_ns, nb, di)


# --------------------------------------------------------------------------------------------------------------------- statistics
@dataclass
class Params:
    min_labels: int = 30
    min_recordings: int = 10
    top: int = 10
    draws: int = stats.DRAWS
    seed: int = stats.SEED
    salt: str = "weakspots"
    limits: dict[str, float] = field(default_factory=lambda: dict(cfg.LIMITS))

    @property
    def alpha(self) -> float:
        return 0.05 / max(1, self.top)  # one-sided, over the rows that are listed (the false-discovery guard)


def split_halves(recs: Sequence[str], split: bool, salt: str) -> np.ndarray:
    """0 = find half, 1 = confirm half. By a hash of the recording key, alternating along the hash order (so the halves are equal in size).
    Without a split (too few recordings) everything is the find half."""
    if not split:
        return np.zeros(len(recs), dtype=np.int8)
    order = sorted(range(len(recs)), key=lambda i: hashlib.sha256(f"{salt}:{recs[i]}".encode()).hexdigest())
    half = np.zeros(len(recs), dtype=np.int8)
    for pos, i in enumerate(order):
        half[i] = pos % 2
    return half


def _expected(n: np.ndarray, m: np.ndarray, N: np.ndarray, M: np.ndarray, min_ref: float, by_distance: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Events a situation would have if it behaved like the same class and distance band outside it. Arrays end in the band axis.
    A band with fewer than ``min_ref`` objects outside cannot be judged. If the situation itself names a distance, it is judged against the
    class outside it (distance itself is judged against the class). Otherwise that band counts as neutral (the rate of the whole class in the
    band), so a situation that is nearly the whole class cannot look bad only because the few objects outside it are nearer."""
    with np.errstate(all="ignore"):
        out_n, out_m = N - n, M - m
        cell = np.where(out_n >= min_ref, out_m / np.where(out_n > 0, out_n, 1.0), np.nan)
        cn = N.sum(-1, keepdims=True) - n.sum(-1, keepdims=True)
        cm = M.sum(-1, keepdims=True) - m.sum(-1, keepdims=True)
        cls_rate = np.where(cn > 0, cm / np.where(cn > 0, cn, 1.0), np.nan)
        whole = np.where(N > 0, M / np.where(N > 0, N, 1.0), np.nan)
        rate = np.where(np.isnan(cell), cls_rate if by_distance else whole, cell)
        exp = np.where(n > 0, n * rate, 0.0)
    return exp.sum(-1), rate


@dataclass
class Cand:
    cls: int
    parts: tuple[tuple[int, int], ...]  # (dim, code)
    cost_find: float
    n: int
    m: int
    n_find: int
    recordings: int
    rate: float  # events / n over all data


def _mask(pop: Pop, cls: int, parts: Sequence[tuple[int, int]]) -> np.ndarray:
    m = pop.cls == cls
    for d, v in parts:
        m &= pop.codes[d] == v
    return m


def _per_rec(pop: Pop, mask: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    return np.bincount(pop.rec[mask], weights=None if weights is None else weights[mask], minlength=len(pop.recs)).astype(np.float64)


def find_candidates(pop: Pop, half: np.ndarray, split: bool, p: Params) -> tuple[list[Cand], int]:
    """All situations (class + one or two facts) that pass the minimum counts and cost something on the find half, best first.
    One bincount per pair of facts over (recording, class, fact values, distance band)."""
    R, C, NB = len(pop.recs), len(pop.classes), pop.n_bands
    D = len(pop.dims)
    ev = pop.event.astype(np.float64)
    valid_cls = pop.cls >= 0
    H = np.stack([(half == 0), (half == 1)]).astype(np.float64)  # (2, R)
    min_rec = 1 if not split else int(p.min_recordings)
    min_ref = float(p.limits["min_reference"])
    # class totals per half: (2, C, NB)
    base = np.ravel_multi_index((pop.rec[valid_cls], pop.cls[valid_cls], pop.band[valid_cls]), (R, C, NB))
    Nr = np.bincount(base, minlength=R * C * NB).reshape(R, C, NB).astype(np.float64)
    Mr = np.bincount(base, weights=ev[valid_cls], minlength=R * C * NB).reshape(R, C, NB)
    N, M = np.tensordot(H, Nr, axes=(1, 0)), np.tensordot(H, Mr, axes=(1, 0))
    out: list[Cand] = []
    tested = 0
    singles: dict[tuple[int, int, int], float] = {}
    combos = [(i,) for i in range(D)] + list(itertools.combinations(range(D), 2))
    for combo in combos:
        cd = [pop.dims[i] for i in combo]
        ok = valid_cls.copy()
        for i in combo:
            ok &= pop.codes[i] >= 0
        shape = (R, C, *[d.n_codes for d in cd], NB)
        key = np.ravel_multi_index((pop.rec[ok], pop.cls[ok], *[pop.codes[i][ok].astype(np.intp) for i in combo], pop.band[ok]), shape)
        size = int(np.prod(shape))
        n = np.bincount(key, minlength=size).reshape(shape).astype(np.float64)
        m = np.bincount(key, weights=ev[ok], minlength=size).reshape(shape)
        nh, mh = np.tensordot(H, n, axes=(1, 0)), np.tensordot(H, m, axes=(1, 0))  # (2, C, V.., NB)
        rec_count = (n.sum(-1) > 0).sum(0)  # (C, V..)
        pad = (slice(None),) + (None,) * len(cd) + (slice(None),)
        exp_f, _ = _expected(nh[0], mh[0], N[0][pad], M[0][pad], min_ref, pop.dist_dim in combo)
        n_tot, m_tot = nh.sum((0, -1)), mh.sum((0, -1))
        n_f, m_f = nh[0].sum(-1), mh[0].sum(-1)
        cost_f = m_f - exp_f
        with np.errstate(all="ignore"):
            rate = np.where(n_tot > 0, m_tot / n_tot, np.nan)
        if len(combo) == 1:
            for idx in zip(*np.nonzero(n_tot > 0), strict=True):
                singles[(combo[0], idx[0], idx[1])] = float(rate[idx])
        tested += int((n_tot >= p.min_labels).sum())
        good = (n_tot >= p.min_labels) & (n_f >= int(np.ceil(p.min_labels / 2)) if split else n_tot >= p.min_labels) & np.isfinite(cost_f) & (cost_f > 0) & (rec_count >= min_rec)
        for idx in zip(*np.nonzero(good), strict=True):
            if len(combo) == 2:
                gain = float(p.limits["pair_gain"])
                a = singles.get((combo[0], idx[0], idx[1]), 0.0)
                b = singles.get((combo[1], idx[0], idx[2]), 0.0)
                if not rate[idx] >= max(a, b) + gain:
                    continue
            parts = tuple((combo[k], int(idx[1 + k])) for k in range(len(combo)))
            out.append(Cand(int(idx[0]), parts, float(cost_f[idx]), int(n_tot[idx]), int(m_tot[idx]), int(n_f[idx]), int(rec_count[idx]), float(rate[idx])))
    out.sort(key=lambda c: (-c.cost_find, len(c.parts), c.cls, c.parts))
    return out, tested


def group_candidates(pop: Pop, cands: list[Cand], p: Params) -> list[tuple[Cand, list[Cand]]]:
    """Leaders and their members. A situation that shares more than ``overlap`` of its misses with a stronger one joins its group; in the group the
    most exact member (highest event rate) that still holds ``pair_cost_keep`` of the strongest cost leads."""
    ev_idx = np.flatnonzero(pop.event)
    sub = pop.take(pop.event) if ev_idx.size else pop
    overlap, keep = float(p.limits["overlap"]), float(p.limits["pair_cost_keep"])
    leaders: list[tuple[Cand, np.ndarray, list[Cand]]] = []
    scanned_after_full = 0
    for c in cands:
        mk = _mask(sub, c.cls, c.parts)
        size = int(mk.sum())
        if size == 0:
            continue
        home = None
        for _lead, lm, members in leaders:
            if int((mk & lm).sum()) / min(size, int(lm.sum())) > overlap:
                home = members
                break
        if home is not None:
            home.append(c)
        elif len(leaders) < p.top:
            leaders.append((c, mk, [c]))
        else:
            scanned_after_full += 1
        if len(leaders) >= p.top and scanned_after_full > 200:
            break
    out = []
    for lead, _mk, members in leaders:
        floor = keep * lead.cost_find
        best = max((m for m in members if m.cost_find >= floor), key=lambda m: (m.rate, -len(m.parts), m.cost_find), default=lead)
        out.append((best, [m for m in members if m is not best]))
    return out


# ------------------------------------------------------------------------------------------------------------------------- rows
def condition_of(pop: Pop, cls: int, parts: Sequence[tuple[int, int]]) -> str:
    text = f"class = {_q(pop.classes[cls])}"
    for d, v in parts:
        text += f" AND ({pop.dims[d].value(v).cond})"
    return text


def title_of(pop: Pop, cls: int, parts: Sequence[tuple[int, int]]) -> str:
    name = pop.classes[cls]
    plural = cfg.CLASS_WORDS.get(name, f"{name} objects")
    words = [pop.dims[d].value(v).words for d, v in parts]
    body = plural + (" " + ", ".join(words) if words else "")
    return f"False boxes for {plural.lower()}" + (" " + ", ".join(words) if words else "") if pop.kind == "boxes" else body


def _round(x: float | None, k: int = 4) -> float | None:
    return None if x is None or not np.isfinite(x) else round(float(x), k)


def _slice_counts(pop: Pop, mask: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """n and events per (recording, distance band) of the situation, limited to the recordings of ``rows`` (bool per recording)."""
    R, NB = len(pop.recs), pop.n_bands
    k = mask & rows[pop.rec]
    idx = pop.rec[k].astype(np.intp) * NB + pop.band[k]
    n = np.bincount(idx, minlength=R * NB).reshape(R, NB).astype(np.float64)
    m = np.bincount(idx, weights=pop.event[k].astype(np.float64), minlength=R * NB).reshape(R, NB)
    return n, m


def evaluate(pop: Pop, cand: Cand, half: np.ndarray, split: bool, p: Params, class_totals_r: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """The numbers of one situation on the half that is shown (the confirm half; all recordings when there is no split)."""
    show = 1 if split else 0
    rows = half == show
    mask = _mask(pop, cand.cls, cand.parts)
    n_r, m_r = _slice_counts(pop, mask, rows)
    N, M = class_totals_r["n"][show][cand.cls], class_totals_r["m"][show][cand.cls]  # (NB,)
    n_b, m_b = n_r.sum(0), m_r.sum(0)
    exp_b, _rate = _expected(n_b, m_b, N, M, float(p.limits["min_reference"]), any(d == pop.dist_dim for d, _ in cand.parts))
    n_s, m_s, e_s = float(n_b.sum()), float(m_b.sum()), float(exp_b)
    cost = m_s - e_s
    sel = np.flatnonzero(rows)
    draws = stats.draw_matrix(len(sel), p.draws, p.seed)
    by_dist = any(d == pop.dist_dim for d, _ in cand.parts)
    if len(sel) >= 1:  # the bootstrap redraws the recordings, and with them the reference (the objects outside) too
        nr, mr = class_totals_r["nr"][sel, cand.cls, :], class_totals_r["mr"][sel, cand.cls, :]
        dn, dm = draws @ n_r[sel], draws @ m_r[sel]
        dexp, _ = _expected(dn, dm, draws @ nr, draws @ mr, float(p.limits["min_reference"]), by_dist)
        dd = dm.sum(-1) - dexp
    else:
        dd = np.zeros(1)
    iv = stats.interval(dd) if len(sel) >= 5 else None  # fewer recordings: no interval is trusted
    lower = float(np.quantile(dd[np.isfinite(dd)], p.alpha)) if np.isfinite(dd).any() else float("nan")
    pooled = float(np.nansum(np.where(N > 0, n_b * M / np.where(N > 0, N, 1.0), 0.0)))  # what the same objects would have if the class were all alike
    p_value = _poisson_sf(m_s, pooled)
    recs_with = int(((m_r.sum(1) > 0) & rows).sum())
    enough = split and n_s >= np.ceil(p.min_labels / 2) and recs_with >= 3 and m_s >= float(p.limits['min_events'])
    confirmed = bool(enough and cost > 0 and lower > 0 and p_value <= p.alpha) if split else None
    allm = _mask(pop, cand.cls, cand.parts)
    total_class_events = float(class_totals_r["m"][show][cand.cls].sum())
    return {"n": n_s, "events": m_s, "expected": e_s, "cost": cost, "interval": iv, "lower": lower, "p_value": p_value, "confirmed": confirmed, "recordings_with_events": recs_with,
            "class_events": total_class_events, "mask": allm}


def _poisson_sf(k: float, mu: float) -> float:
    """P(X >= k) for a Poisson count with mean ``mu``: how surprising ``k`` events are if the situation were like the rest of its class.
    It guards the bootstrap where events are rare (a few recordings hold all of them)."""
    k = int(k)
    if k <= 0:
        return 1.0
    if mu <= 0:
        return 0.0
    term, cdf = math.exp(-mu), 0.0
    for i in range(k):
        cdf += term
        term *= mu / (i + 1)
    return max(0.0, 1.0 - cdf)


def _why_counts(pop: Pop, mask: np.ndarray) -> dict[str, int]:
    w = pop.why[mask & pop.event]
    return {k: int((w == k).sum()) for k in ("score", "class", "position", "nothing")}


def _cause_counts(pop: Pop, mask: np.ndarray) -> list[dict[str, Any]]:
    """The two largest causes of the events of a situation (``why``), each with its count and share."""
    if pop.cause is None:
        return []
    c = pop.cause[mask & pop.event]
    ids, n = np.unique(c[c != ""], return_counts=True) if c.size else (np.array([]), np.array([]))
    order = np.argsort(-n, kind="stable")[:2]
    return [{"id": str(ids[i]), "title": wcfg.BY_ID[str(ids[i])].title, "area": wcfg.BY_ID[str(ids[i])].area, "n": int(n[i]), "share": _round(float(n[i]) / c.size)} for i in order]


def _examples(pop: Pop, mask: np.ndarray, how_many: int, run: Run) -> list[dict[str, Any]]:
    idx = np.flatnonzero(mask & pop.event)
    if not idx.size:
        return []
    first = idx[np.unique(pop.rec[idx], return_index=True)[1]]  # one per recording, so the examples differ
    pick = first[np.linspace(0, first.size - 1, min(how_many, first.size)).astype(int)] if first.size > how_many else first
    info = run.frame_info([str(pop.frame[i]) for i in pick])
    out = []
    for i in pick.tolist():
        fi, ft = info.get(str(pop.frame[i]), (None, None))
        item = {"recording_key": pop.recs[int(pop.rec[i])], "frame_key": str(pop.frame[i]), "frame_index": fi, "frame_time_ns": ft,
                "object_key" if pop.kind == "labels" else "prediction_key": str(pop.key[i]), "class": pop.classes[int(pop.cls[i])],
                "distance_m": _round(float(pop.dist[i]), 1)}
        if pop.kind == "labels":
            item["why"] = str(pop.why[i])
        if pop.cause is not None:
            item["cause"] = str(pop.cause[i])
        out.append(item)
    return out


def class_totals(pop: Pop, half: np.ndarray) -> dict[str, np.ndarray]:
    R, C, NB = len(pop.recs), len(pop.classes), pop.n_bands
    ok = pop.cls >= 0
    idx = np.ravel_multi_index((pop.rec[ok], pop.cls[ok], pop.band[ok]), (R, C, NB))
    n = np.bincount(idx, minlength=R * C * NB).reshape(R, C, NB).astype(np.float64)
    m = np.bincount(idx, weights=pop.event[ok].astype(np.float64), minlength=R * C * NB).reshape(R, C, NB)
    H = np.stack([(half == 0), (half == 1)]).astype(np.float64)
    return {"n": np.tensordot(H, n, axes=(1, 0)), "m": np.tensordot(H, m, axes=(1, 0)), "nr": n, "mr": m}


def weak_rows(pop: Pop, run: Run, half: np.ndarray, split: bool, frames_by_rec: np.ndarray, p: Params) -> tuple[dict[str, Any], list[tuple[Cand, np.ndarray]]]:
    cands, tested = find_candidates(pop, half, split, p)
    grouped = group_candidates(pop, cands, p)
    totals = class_totals(pop, half)
    show = 1 if split else 0
    show_rows = half == show
    frames = float(frames_by_rec[show_rows].sum())
    rows, keep = [], []
    all_events = float(pop.event.sum())
    for rank, (c, others) in enumerate(grouped, 1):
        ev = evaluate(pop, c, half, split, p, totals)
        mask = ev.pop("mask")
        keep.append((c, mask))
        n_s, e_s, cost = ev["n"], ev["events"], ev["cost"]
        rate = e_s / n_s if n_s else None
        similar = ev["expected"] / n_s if n_s else None
        row: dict[str, Any] = {
            "rank": rank, "title": title_of(pop, c.cls, c.parts), "condition": condition_of(pop, c.cls, c.parts), "class": pop.classes[c.cls],
            "facts": [{"fact": pop.dims[d].title, "value": pop.dims[d].value(v).name} for d, v in c.parts],
            "cost": _round(cost, 2), "cost_interval": [_round(x, 2) for x in ev["interval"]] if ev["interval"] else None, "confirmed": ev["confirmed"],
            "n": c.n, "events_all": c.m, "recordings": c.recordings, "shown_n": int(n_s), "shown_events": int(e_s), "p_value": _round(ev["p_value"], 6), "cost_on_find_half": _round(c.cost_find, 2),
            "share_of_class": _round(e_s / ev["class_events"], 4) if ev["class_events"] else None,
            "share_of_all": _round(e_s / all_events, 4) if all_events else None,
            "also": [title_of(pop, o.cls, o.parts) for o in others[:5]], "also_count": len(others),
            "examples": _examples(pop, mask, int(p.limits["examples"]), run)}
        if pop.kind == "labels":
            row.update(recall=_round(1 - rate) if rate is not None else None, recall_similar=_round(1 - similar) if similar is not None else None,
                       misses=int(e_s), why=_why_counts(pop, mask), causes=_cause_counts(pop, mask),
                       gain_recall_points=_round(100 * cost / max(1.0, float(totals["n"][show].sum())), 2))
        else:
            ep = _episodes(pop, mask & pop.event & show_rows[pop.rec])
            row.update(false_share=_round(rate), false_share_similar=_round(similar), false_boxes=int(e_s), boxes=int(n_s), causes=_cause_counts(pop, mask),
                       per_100_frames=_round(100 * e_s / frames, 2) if frames else None, episodes=ep["episodes"], episodes_note=ep["note"],
                       share_of_all_false=_round(e_s / float(totals["m"][show].sum()), 4) if totals["m"][show].sum() else None)
        if row["confirmed"] or (row["cost"] or 0) > 0:  # a guess that costs nothing on the confirm half is only noise
            row["rank"] = len(rows) + 1
            rows.append(row)
    return {"rows": rows, "situations_tested": tested, "situations_listed": len(cands), "frames": int(frames)}, keep


def _episodes(pop: Pop, mask: np.ndarray) -> dict[str, Any]:
    k = np.flatnonzero(mask)
    if not k.size:
        return {"episodes": 0, "note": ""}
    e = stats.count_episodes(pop.rec[k], pop.track[k], pop.time_ns[k], len(pop.recs))
    n = int(e.per_recording.sum())
    note = f"{e.without_track} boxes have no track id and are not episodes" if e.without_track else ""
    return {"episodes": n if n or not e.without_track < k.size else None, "note": note}


# ------------------------------------------------------------------------------------------------------------------------ compare
def _paired(popa: Pop, popb: Pop, cond: tuple[int, tuple[tuple[int, int], ...]], p: Params, n_rec: int) -> dict[str, Any]:
    cls, parts = cond
    ma, mb = _mask(popa, cls, parts), _mask(popb, cls, parts)
    ea, eb = _per_rec(popa, ma, popa.event.astype(np.float64)), _per_rec(popb, mb, popb.event.astype(np.float64))
    na, nb_ = _per_rec(popa, ma), _per_rec(popb, mb)
    draws = stats.draw_matrix(n_rec, p.draws, p.seed)
    iv = stats.interval(draws @ (eb - ea))
    change = float(eb.sum() - ea.sum())
    verdict = "no clear change"
    if iv is not None and iv[1] < 0:
        verdict = "better"
    elif iv is not None and iv[0] > 0:
        verdict = "worse"
    return {"n_a": int(na.sum()), "n_b": int(nb_.sum()), "events_a": int(ea.sum()), "events_b": int(eb.sum()), "change": int(change), "interval": [_round(x, 1) for x in iv] if iv else None,
            "verdict": verdict}


def compare_runs(pops_a: Pop, pops_b: Pop, leads_a: list[tuple[Cand, np.ndarray]], leads_b: list[tuple[Cand, np.ndarray]], p: Params, run_pops: Sequence[Pop]) -> dict[str, Any]:
    seen: dict[str, tuple[int, tuple[tuple[int, int], ...]]] = {}
    for pop_x, leads in ((pops_a, leads_a), (pops_b, leads_b)):
        for c, _ in leads:
            seen.setdefault(condition_of(pop_x, c.cls, c.parts), (c.cls, c.parts))
    rows = []
    for cond_text, cond in seen.items():
        r = _paired(pops_a, pops_b, cond, p, len(pops_a.recs))
        r.update(title=title_of(pops_a, cond[0], cond[1]), condition=cond_text)
        rows.append(r)
    rows.sort(key=lambda r: (-abs(r["change"]), r["title"]))
    return {"rows": rows}


def fixed_broken(pop_a: Pop, pop_b: Pop, limit: int = 50) -> dict[str, Any]:
    """FIXED: missed by A, found by B. BROKEN: found by A, missed by B (same labels, same order)."""
    out: dict[str, Any] = {}
    for name, mask in (("fixed", pop_a.event & ~pop_b.event), ("broken", ~pop_a.event & pop_b.event)):
        idx = np.flatnonzero(mask)
        by_class = {c: int((pop_a.cls[idx] == i).sum()) for i, c in enumerate(pop_a.classes) if (pop_a.cls[idx] == i).any()}
        shown = idx[: limit]
        out[name] = {"total": int(idx.size), "by_class": by_class, "truncated": bool(idx.size > shown.size),
                     "condition": ("object_key IN (" + ", ".join(_q(str(k)) for k in pop_a.key[idx]) + ")") if 0 < idx.size <= 100 else None,
                     "rows": [{"recording_key": pop_a.recs[int(pop_a.rec[i])], "frame_key": str(pop_a.frame[i]), "object_key": str(pop_a.key[i]),
                               "class": pop_a.classes[int(pop_a.cls[i])], "distance_m": _round(float(pop_a.dist[i]), 1)} for i in shown.tolist()]}
    return out


# -------------------------------------------------------------------------------------------------------------------------- main
def _frames_per_rec(run: Run, recs: Sequence[str]) -> np.ndarray:
    got = dict(run.con.execute("SELECT recording_key, count(*) FROM run_frame WHERE link_status = 'ok' GROUP BY 1").fetchall())
    return np.array([float(got.get(r, 0)) for r in recs])


def _run_info(r: Run) -> dict[str, Any]:
    return {"index": r.index, "run_name": r.run_name, "run_id": r.run_id, "match_set_id": r.match_set_id, "dataset_version": r.dataset_version,
            "lowest_stored_score": r.lowest_stored, "recordings": len(r.recordings()), "evaluation_range": r.ranges.info(r.main_rule()), "ignore_areas": r.ranges.in_areas(r.main_rule())}


def compute(store: str | Location, *, runs: Sequence[str] = (), kind: str = "both", top: int = 10, min_labels: int | None = None, min_recordings: int | None = None,
            score: float | None = None, distance: float = 2.0, label_kind: str | None = None, bands_file: str | None = None, draws: int = stats.DRAWS,
            seed: int = stats.SEED, opened: Sequence[Run] | None = None, sensor_set: str | None = None) -> dict[str, Any]:
    """The weak spots of one run (two: also what changed). ``opened``: runs already open (tests). ``sensor_set``: a set name, ``own`` or ``as-built``;
    of two runs one set gives the facts of the situations of both (default the first one's), the causes follow each run's own set."""
    began = time.monotonic()
    if kind not in KINDS:
        raise UsageError(f"--kind: one of {', '.join(KINDS)}")
    if not 1 <= top <= 100:
        raise UsageError("--top: a number from 1 to 100")
    if len(runs) > 2:
        raise UsageError("--run: give one run, or two to compare")
    if score is not None and not 0.0 <= score <= 1.0:
        raise UsageError("--score is a number from 0 to 1")
    bands, limits = cfg.load(bands_file)
    if min_labels is not None:
        limits["min_labels"] = min_labels
    if min_recordings is not None:
        limits["min_recordings"] = min_recordings
    p = Params(int(limits["min_labels"]), int(limits["min_recordings"]), top, draws, seed, limits=limits)
    opened = list(opened) if opened is not None else open_runs(store, [resolve_match_set(store, r) for r in runs or [None]], sensor_set)
    if len(opened) == 2 and opened[0].dataset_version != opened[1].dataset_version:
        raise UsageError("the two runs were matched to different dataset versions; only runs of the same dataset version can be compared"
                         "; the one matched to older scene facts must be matched again (no GPU: `match --run RUN`)")
    messages: list[dict[str, str]] = [{"level": "note", "text": opened[0].version_note}] if opened[0].version_note else []
    messages += range_messages(opened)
    cut = max(r.lowest_stored for r in opened)
    for r in opened:
        if score is not None and score < r.lowest_stored - 1e-12:
            raise UsageError(f"--score {score:g} is below the lowest score the run stored ({r.lowest_stored:g})")
    picked = pick_set(opened, sensor_set)
    for r in opened:
        if r.sensor is not None:
            r.sensor.ensure()
    dims = build_dims(opened[0], bands, messages)
    if not any(d.key == "distance_m" for d in dims):
        raise UsageError("the store has no distance_m: nothing to rank")
    lab_pops: list[Pop] = []
    box_pops: list[Pop] = []
    chosen: str | None = None
    only: str | None = None
    for r in opened:
        rule = r.rule_for(distance, False)
        if rule is None:
            raise UsageError(f"this match set has no rule with {distance:g} m (it has: {', '.join(f'{d:g}' for d in r.distances())})")
        _pairs(r, rule, score, cut)
        if r is opened[0]:  # once, for both runs: the false boxes of two runs come from the same recordings
            kinds = wc.label_kinds(r)
            chosen, only = kind_in_use(kinds, label_kind or None)
            if len([k for k in kinds if k is not None]) > 1:
                messages.append({"level": "note", "text": f"the labels are of two kinds ({', '.join(str(k) for k in kinds)}); manual and automatic labels are never mixed, "
                                                          f"so this list uses {chosen} labels" + ("" if label_kind else ". Choose with --label-kind")})
        lab_pops.append(gather_labels(r, dims, cut, only))
        if kind in ("false", "both"):
            box_pops.append(gather_boxes(r, dims, only))
    picked.show_own()  # the situations are told; the causes follow what each run's own sensors could see
    for i, r in enumerate(opened):
        attach_causes(lab_pops[i], r, messages)
        if box_pops:
            attach_causes(box_pops[i], r, messages)
    out: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "kind": "weakspots", "store": str(store), "runs": [_run_info(r) for r in opened]}
    if len(opened) == 2:
        common = np.intersect1d(lab_pops[0].key.astype(str), lab_pops[1].key.astype(str))
        if common.size == 0:
            raise UsageError("the two runs have no labels in common")
        for i in (0, 1):
            lab_pops[i] = lab_pops[i].take(np.isin(lab_pops[i].key.astype(str), common))
        if len(lab_pops[0].key) != len(lab_pops[1].key) or not (lab_pops[0].key == lab_pops[1].key).all():
            raise UsageError("the runs do not give the same labels in the same order")
        messages.append({"level": "note", "text": f"two runs: only the {common.size} labels both support are used; B minus A"})
    allr = sorted({r for pp in (*lab_pops, *box_pops) for r in pp.recs})
    lab_pops = [_on_recs(x, allr) for x in lab_pops]
    box_pops = [_on_recs(x, allr) for x in box_pops]
    pa = lab_pops[0]
    n_rec = len(pa.recs)
    split = n_rec >= p.min_recordings
    half = split_halves(pa.recs, split, p.salt)
    if not split:
        messages.append({"level": "warning", "text": f"only {n_rec} recordings (the minimum is {p.min_recordings}): too little data, this list is only a hint. "
                                                     "Nothing is confirmed, and the numbers come from all recordings"})
    elif int((half == 1).sum()) < 5:
        messages.append({"level": "warning", "text": "the confirm half has fewer than 5 recordings: confirmed marks are weak"})
    frames_a = _frames_per_rec(opened[0], pa.recs)
    out["settings"] = {"min_labels": p.min_labels, "min_recordings": p.min_recordings, "top": top, "distance_m": distance, "score": score, "label_kind": chosen,
                       "kind": kind, "split_salt": p.salt, "draws": draws, "seed": seed, "false_discovery_alpha": p.alpha, "limits": limits,
                       "facts_tried": [d.title for d in dims], "facts_of_boxes": [d.title for d in dims if d.boxes]}
    n_lab = pa.n
    out["data"] = {"recordings": n_rec, "find_recordings": int((half == 0).sum()), "confirm_recordings": int((half == 1).sum()), "hint_only": not split, "labels": n_lab,
                   "misses": int(pa.event.sum()), "frames": int(frames_a.sum()),
                   "boxes": int(box_pops[0].n) if box_pops else None, "false_boxes": int(box_pops[0].event.sum()) if box_pops else None}
    tot = class_totals(pa, half)
    out["classes"] = [{"class": c, "title": cfg.CLASS_WORDS.get(c, c), "labels": int(tot["n"][:, i].sum()), "misses": int(tot["m"][:, i].sum()),
                       "recall": _round(1 - tot["m"][:, i].sum() / tot["n"][:, i].sum()) if tot["n"][:, i].sum() else None} for i, c in enumerate(pa.classes)]
    leads_m: list[list[tuple[Cand, np.ndarray]]] = []
    leads_f: list[list[tuple[Cand, np.ndarray]]] = []
    for i, lp in enumerate(lab_pops):
        if i == 0 or len(opened) == 2:
            res, keep = weak_rows(lp, opened[i], half, split, _frames_per_rec(opened[i], lp.recs), p)
            leads_m.append(keep)
            if i == 0:
                out["misses"] = res
    if kind == "false" or kind == "both":
        for i, bp in enumerate(box_pops):
            if i == 0 or len(opened) == 2:
                res, keep = weak_rows(bp, opened[i], half, split, _frames_per_rec(opened[i], bp.recs), p)
                leads_f.append(keep)
                if i == 0:
                    out["false"] = res
    if kind == "misses":
        out["false"] = None
    if kind == "false":
        out["misses"] = None
    if len(opened) == 2:
        cmp: dict[str, Any] = {"misses": None, "false": None}
        if kind != "false":
            cm = compare_runs(lab_pops[0], lab_pops[1], leads_m[0], leads_m[1], p, lab_pops)
            cm.update(fixed_broken(lab_pops[0], lab_pops[1]))
            cm["fixed_broken"] = {k: cm.pop(k) for k in ("fixed", "broken")}
            cmp["misses"] = cm
        if kind != "misses":
            cmp["false"] = compare_runs(box_pops[0], box_pops[1], leads_f[0], leads_f[1], p, box_pops)
        out["compare"] = cmp
    else:
        out["compare"] = None
    out["sensor_set"] = picked.describe()
    out["messages"] = messages
    out["seconds"] = round(time.monotonic() - began, 2)
    return _plain(out)


def _on_recs(pop: Pop, allr: list[str]) -> Pop:
    """The same arrays on one shared list of recordings (labels and boxes, and both runs, can be in different recordings)."""
    pos = {r: i for i, r in enumerate(allr)}
    remap = np.array([pos[r] for r in pop.recs], dtype=np.int32)
    q = pop.take(np.ones(pop.n, dtype=bool))
    q.rec = remap[pop.rec] if pop.n else pop.rec
    q.recs = allr
    return q


def _plain(v: Any) -> Any:
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [_plain(x) for x in v]
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v
