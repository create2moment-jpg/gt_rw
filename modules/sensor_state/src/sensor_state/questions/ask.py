"""``ask``: the first questions (IMPROVEMENTS.md C), answered from a match set by reviewed SQL files that ship with the module.

The SQL files name who is in the cohort (TRUE), who is not (FALSE, not returned) and who cannot be told (NULL, unknown). The
python side only counts, bounds and resamples; no number is made in SQL strings built here (the only parameter, the rule,
is bound). Every answer carries what is unknown, never a silent zero.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from typing import Any

import duckdb
import numpy as np

from sensor_state import __version__
from sensor_state.core import keys
from sensor_state.core.errors import UsageError
from sensor_state.questions import stats
from sensor_state.questions.eval_range import RangeUse, said
from sensor_state.sets import RunName, SensorFacts, align, describe
from sensor_state.store import Location, newest_match, open_existing, read_unit, version_note
from sensor_state.store.compact import complete_files, copy_note
from sensor_state.store.duckdb_compat import arrow_table
from sensor_state.store.duckdb_compat import connect as new_connection
from sensor_state.store.eval_range import comparable, noted
from sensor_state.store.views import view_sql

DEFAULT_BANDS = (0.0, 20.0, 40.0, 60.0, 80.0, float("inf"))
RELEASE = "release"
EQUAL_FALSE_ALARMS = "equal_false_alarms"
OPERATING_POINTS = (RELEASE, EQUAL_FALSE_ALARMS)
_ELIGIBLE = ("hit", "miss", "below_score")  # results of a label that count in the denominator


@dataclass(frozen=True)
class Question:
    id: str
    name: str
    title: str
    sql: str
    kind: str  # recall | false_rate
    version: int = 1


QUESTIONS: dict[str, Question] = {q.id: q for q in (
    Question("q3", "lead_cars_in_lane", "Are the cars ahead in our own lane found?", "lead_cars_in_lane.sql", "recall"),
    Question("q2", "next_lane_cars_yaw", "Are cars in the next lane found, and is their heading right?", "next_lane_cars_yaw.sql", "recall"),
    Question("q7", "false_in_path", "How often does a box without a car stand in our way (episodes per hour)?", "false_in_path.sql", "false_rate"),
    Question("q1", "oncoming_next_lane", "Are cars that come towards us in the next lane found?", "oncoming_next_lane.sql", "recall"),
)}


def sql_text(name: str) -> str:
    return resources.files("sensor_state.questions").joinpath("sql", name).read_text(encoding="utf-8")


# ----------------------------------------------------------------------------------------------------------- connection
def _files_view(loc: Any, manifest: Mapping[str, Any], extra: Mapping[str, str]) -> list[str]:
    """Views of a run or match set: one per table, plus constant columns (``run_id`` ...) that are not in the files."""
    out = []
    for group, sql in view_sql(loc, manifest, "duckdb").items():
        if extra:
            out.append(sql.replace(f"VIEW {group} AS", f"VIEW {group}_files AS", 1))
            consts = ", ".join(f"'{v}' AS {k}" for k, v in extra.items())
            out.append(f"CREATE OR REPLACE VIEW {group} AS SELECT *, {consts} FROM {group}_files;")
        else:
            out.append(sql)
    return out


def connect(location: str | Location, match_set_id: str | None, sensor_set: str | None = None) -> tuple[duckdb.DuckDBPyConnection, dict[str, Any], list[str]]:
    """A DuckDB connection with the dataset views, the run views, the match views and ``objects_q``. ``objects`` shows the run's own sensor
    set (or ``sensor_set``); call ``info["sensor"].ensure()`` before reading a column that depends on sensors."""
    loc = open_existing(location)
    msid = match_set_id or newest_match(loc)
    if msid is None:
        raise UsageError("there is no match set in this store: use match first")
    mm = read_unit(loc, "match", msid)[1]  # type: ignore[index]
    dataset = read_unit(loc, "dataset", mm["dataset_version"])[1]  # type: ignore[index]
    run = read_unit(loc, "run", mm["run_id"])[1]  # type: ignore[index]
    con = new_connection()
    other_version = version_note(loc, mm["dataset_version"])
    notes = [n for n in (other_version, copy_note(loc, mm["dataset_version"], dataset)) if n]
    failed = mm.get("failed_recordings") or []
    if failed:
        notes.append(f"match set {msid[:12]}: {len(failed)} of {len(failed) + int(mm['recordings']['n'])} recordings failed in match and are "
                     "missing from this answer (see the problems of the match set; match again to retry them)")
    if run.get("appended_from") and not any(run.get(k) for k in ("model_family", "config_name", "checkpoint_sha256")):
        notes.append(f"run {mm['run_id'][:12]} was appended to an earlier run without any fact that names the model (model family, config name, "
                     "checkpoint hash): it may mix the predictions of different models")
    for sql in (*view_sql(loc, dataset, "duckdb", complete_files(loc, mm["dataset_version"], dataset)).values(), *_files_view(loc, run, {"run_id": mm["run_id"]}),
                *_files_view(loc, mm, {"run_id": mm["run_id"], "match_set_id": msid})):
        con.execute(sql)
    sensor = SensorFacts(con, loc, dataset, mm["run_id"], sensor_set)
    have = {r[0] for r in con.execute("DESCRIBE objects").fetchall()} if _has(con, "objects") else set()
    if "path_distance_m" in have:
        con.execute("CREATE OR REPLACE VIEW objects_q AS SELECT *, 'path' AS path_distance_source FROM objects")
        if "path_beyond_m" not in have:
            con.execute("CREATE OR REPLACE VIEW objects_q AS SELECT *, CAST(NULL AS DOUBLE) AS path_beyond_m, 'path' AS path_distance_source FROM objects")
    else:
        con.execute("CREATE OR REPLACE VIEW objects_q AS SELECT *, CAST(x_m AS DOUBLE) AS path_distance_m, CAST(NULL AS DOUBLE) AS path_beyond_m, "
                    "'x_m' AS path_distance_source FROM objects")
        notes.append("the dataset version has no path_distance_m / path_beyond_m (object_motion before the path extension): distance "
                     "ahead is the forward distance x_m, and extended_share is unknown")
    return con, {"match_set_id": msid, "match": mm, "dataset": dataset, "run": run, "dataset_version": mm["dataset_version"], "sensor": sensor,
                 "version_note": other_version, "range": RangeUse.of(con, mm, noted(loc, mm["run_id"]))}, notes


def _has(con: duckdb.DuckDBPyConnection, name: str) -> bool:
    return bool(con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [name]).fetchone()[0])  # type: ignore[index]


def _rows(con: duckdb.DuckDBPyConnection, q: Question, rule: str) -> dict[str, np.ndarray]:
    try:
        table = arrow_table(con.sql(sql_text(q.sql), params={"rule": rule}))
    except duckdb.Error as exc:
        raise UsageError(f"question {q.id} ({q.name}) cannot run on this store: {str(exc).splitlines()[0]}") from exc
    return {n: np.asarray(table.column(n).to_pylist(), dtype=object) for n in table.column_names}


def _f(a: np.ndarray) -> np.ndarray:
    return np.array([np.nan if v is None else v for v in a.tolist()], dtype=np.float64)


# -------------------------------------------------------------------------------------------------------------- one side
def _band_of(d: np.ndarray, bands: Sequence[float]) -> np.ndarray:
    """Band index per distance; -1 for no distance and for a distance outside the edges (never put into the first or last band)."""
    edges = np.asarray(bands, dtype=np.float64)
    dd = np.nan_to_num(d, nan=0.0)
    inside = np.isfinite(d) & (dd >= edges[0]) & (dd < edges[-1])
    return np.where(inside, np.searchsorted(edges, dd, side="right") - 1, -1)


def _band_names(bands: Sequence[float]) -> list[str]:
    return [f"{bands[i]:g}-{'inf' if np.isinf(bands[i + 1]) else format(bands[i + 1], 'g')}" for i in range(len(bands) - 1)]


class Side:
    """Counts of one match set for one question, per recording."""

    def __init__(self, con: duckdb.DuckDBPyConnection, info: Mapping[str, Any], q: Question, rule: str, bands: Sequence[float], notes: list[str]):
        self.q, self.rule, self.bands, self.info, self.notes, self.con = q, rule, tuple(bands), info, list(notes), con
        self.rows = _rows(con, q, rule)
        self.score_min = float(info["run"]["limits"]["score_min"])
        self.rec_all = sorted(r[0] for r in con.execute("SELECT DISTINCT recording_key FROM run_frame WHERE link_status = 'ok'").fetchall())
        self.n_failed = len(info["match"].get("failed_recordings") or [])
        if q.kind == "false_rate":
            hours = con.execute(sql_text("evaluated_hours.sql")).fetchall()
            self.hours = {r[0]: float(r[1]) * float(r[2] or 0.0) / 3600.0 for r in hours if r[2] is not None}  # a recording without a known gap has no hours
            self.n_frames = {r[0]: int(r[1]) for r in hours}
        self.release_rule = info["match"]["rules"][rule]

    # ---- recall-like
    def recall_parts(self, recs: Mapping[str, int], threshold: float | None = None, only: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Per recording: hits and misses of cohort labels, and the same for unknown-membership labels. ``only``: object keys that
        count (a comparison counts the labels both runs were evaluated on)."""
        n = len(recs)
        r = self.rows
        res = r["result"].astype(str)
        ok = np.isin(res, _ELIGIBLE)
        who = r["who"]
        score = _f(r["pair_score"])
        hit = (res == "hit") if threshold is None else (ok & np.isfinite(score) & (score >= threshold))
        idx = np.asarray([recs.get(k, -1) for k in r["recording_key"].tolist()], dtype=np.int64)
        known = idx >= 0 if only is None else (idx >= 0) & np.isin(r["object_key"].astype(str), only)
        isin = np.asarray([w is True for w in who.tolist()], dtype=bool) & ok & known
        unk = np.asarray([w is None for w in who.tolist()], dtype=bool) & ok & known

        def per(mask: np.ndarray) -> np.ndarray:
            return np.bincount(idx[mask], minlength=n).astype(np.float64)

        return {"hit": per(isin & hit), "miss": per(isin & ~hit), "hit_unk": per(unk & hit), "miss_unk": per(unk & ~hit)}

    # ---- false-rate-like
    def false_parts(self, recs: Mapping[str, int], threshold: float | None = None) -> dict[str, Any]:
        r = self.rows
        res = r["result"].astype(str)
        score = _f(r["score"])
        keep = (res == "false") if threshold is None else (np.isfinite(score) & (score >= threshold))
        idx = np.asarray([recs.get(k, -1) for k in r["recording_key"].tolist()], dtype=np.int64)
        usable = np.asarray([k in self.hours for k in recs] + [False], dtype=bool)  # boxes of a recording without known hours are left out too
        idx = np.where(usable[idx], idx, -1)
        keep = keep & (idx >= 0)
        track = _f(r["pred_track_id"])
        t = np.asarray([0 if v is None else v for v in r["frame_time_ns"].tolist()], dtype=np.int64)
        who = r["who"]
        out: dict[str, Any] = {}
        for name, sel in (("in", np.asarray([w is True for w in who.tolist()], dtype=bool)), ("all", np.asarray([w is not False for w in who.tolist()], dtype=bool))):
            m = keep & sel & (idx >= 0)
            out[name] = stats.count_episodes(idx[m], track[m], t[m], len(recs))
        out["mask_in"] = keep & np.asarray([w is True for w in who.tolist()], dtype=bool) & (idx >= 0)
        out["idx"], out["keep"] = idx, keep
        return out


def _recordings(sides: Sequence[Side]) -> dict[str, int]:
    """Recordings that take part in the answer: the ones with an evaluated frame in any of the sides."""
    keys_ = sorted({k for s in sides for k in s.rec_all})
    return {k: i for i, k in enumerate(keys_)}


def _cohort_recordings(side: Side, recs: Mapping[str, int], only: np.ndarray | None = None) -> np.ndarray:
    idx = np.asarray([recs.get(k, -1) for k in side.rows["recording_key"].tolist()], dtype=np.int64)
    who = np.asarray([w is True for w in side.rows["who"].tolist()], dtype=bool)
    if only is not None:
        who &= np.isin(side.rows["object_key"].astype(str), only)
    present = np.zeros(len(recs), dtype=bool)
    present[idx[who & (idx >= 0)]] = True
    return present


# -------------------------------------------------------------------------------------------------------------- answers
def answer_recall(side: Side, recs: Mapping[str, int], threshold: float | None = None) -> dict[str, Any]:
    p = side.recall_parts(recs, threshold)
    hit, miss, hu, mu = (float(p[k].sum()) for k in ("hit", "miss", "hit_unk", "miss_unk"))
    value, low, high = stats.bounds_ratio(hit, miss, hu, mu)
    r = side.rows
    res = r["result"].astype(str)
    ok = np.isin(res, _ELIGIBLE)
    inn = np.asarray([w is True for w in r["who"].tolist()], dtype=bool) & ok
    unk = np.asarray([w is None for w in r["who"].tolist()], dtype=bool) & ok
    track = r["track_key"]
    beyond = _f(r["path_beyond_m"])
    known_beyond = inn & np.isfinite(beyond)
    ext = float((beyond[known_beyond] > 0).mean()) if known_beyond.any() else None
    dist = _f(r["distance_m"])
    band = _band_of(dist, side.bands)
    score = _f(r["pair_score"])
    hitmask = (res == "hit") if threshold is None else (ok & np.isfinite(score) & (score >= threshold))
    by_band = []
    for b, name in enumerate(_band_names(side.bands)):
        m = inn & (band == b)
        mu_ = unk & (band == b)
        v, lo, hi = stats.bounds_ratio(float((m & hitmask).sum()), float((m & ~hitmask).sum()), float((mu_ & hitmask).sum()), float((mu_ & ~hitmask).sum()))
        by_band.append({"band_m": name, "value": v, "low": lo, "high": hi, "n_objects": int(m.sum()), "n_unknown": int(mu_.sum())})
    out: dict[str, Any] = {
        "value": value, "low": low, "high": high, "unit": "share of labels found",
        "n_objects": int(inn.sum()), "n_tracks": len({t for t in track[inn].tolist() if t is not None}),
        "n_recordings": int(_cohort_recordings(side, recs).sum()),
        "unknown_share": (float(unk.sum()) / float(unk.sum() + inn.sum())) if (unk.sum() + inn.sum()) else None,
        "n_unknown": int(unk.sum()), "extended_share": ext, "by_distance_band": by_band,
        "n_outside_bands": int((inn & (band < 0)).sum()),  # cohort objects with no distance or outside the edges of --bands: in no band
        "not_supported": int((res == "not_supported").sum()), "outside_range": int((res == "outside_range").sum()),
    }
    if side.q.id == "q2":
        yaw = np.abs(_f(r["yaw_error_deg"]))
        m = inn & hitmask & np.isfinite(yaw)
        out["yaw"] = {"n_hits_with_yaw": int(m.sum()),
                      "sideways_share": float(((yaw[m] > 45) & (yaw[m] <= 135)).mean()) if m.any() else None,
                      "flipped_share": float((yaw[m] > 135).mean()) if m.any() else None}
    return out


def answer_false(side: Side, recs: Mapping[str, int], threshold: float | None = None) -> dict[str, Any]:
    p = side.false_parts(recs, threshold)
    hours_by_rec = np.asarray([side.hours.get(k, 0.0) for k in recs], dtype=np.float64)
    hours = float(hours_by_rec.sum())
    ep_in, ep_all = p["in"], p["all"]
    value = float(ep_in.per_recording.sum()) / hours if hours > 0 else None
    high = float(ep_all.per_recording.sum()) / hours if hours > 0 else None
    r = side.rows
    dist = _f(r["pred_distance_m"])
    band = _band_of(dist, side.bands)
    by_band = []
    mi = p["mask_in"]
    for b, name in enumerate(_band_names(side.bands)):
        m = mi & (band == b)
        idx = p["idx"][m]
        track = _f(r["pred_track_id"])[m]
        t = np.asarray([0 if v is None else v for v in r["frame_time_ns"][m].tolist()], dtype=np.int64)
        e = stats.count_episodes(idx, track, t, len(recs))
        by_band.append({"band_m": name, "value": float(e.per_recording.sum()) / hours if hours > 0 else None, "n_objects": int(m.sum()),
                        "episodes": int(e.per_recording.sum())})
    n_no_hours = len(set(side.rec_all) - set(side.hours))
    unk = np.asarray([w is None for w in r["who"].tolist()], dtype=bool) & p["keep"]
    inn = mi
    beyond = _f(r["pred_path_beyond_m"])
    kb = inn & np.isfinite(beyond)
    track_ids = {(k, t) for k, t in zip(r["recording_key"][inn].tolist(), r["pred_track_id"][inn].tolist(), strict=True) if t is not None}
    return {
        "value": value, "low": value, "high": high, "unit": "false episodes per hour", "hours": hours,
        "n_objects": int(inn.sum()), "n_tracks": len(track_ids),
        "n_recordings": int(sum(1 for k in set(r["recording_key"][inn].tolist()))),
        "unknown_share": (float(unk.sum()) / float(unk.sum() + inn.sum())) if (unk.sum() + inn.sum()) else None,
        "n_unknown": int(unk.sum()), "extended_share": float((beyond[kb] > 0).mean()) if kb.any() else None,
        "by_distance_band": by_band, "n_outside_bands": int((mi & (band < 0)).sum()), "n_recordings_unknown_hours": n_no_hours,
        "episodes": int(ep_in.per_recording.sum()), "false_frames": int(ep_in.false_frames.sum()),
        "longest_episode_s": ep_in.longest_s, "boxes_without_track_id": ep_in.without_track,
    }


# ------------------------------------------------------------------------------------------------------------ bootstrap
def _grid(score_min: float) -> np.ndarray:
    lo = np.ceil(score_min * 100.0) / 100.0
    return np.unique(np.round(np.concatenate([[score_min], np.arange(lo, 1.0, 0.01)]), 4))


def _lowest_release_score(side: Side) -> float:
    """The lowest score the release rule of this side counts: the path facts of boxes from here up are needed for its false boxes."""
    rule = side.release_rule
    base = rule.get("score_min")
    lows = [float(base) if base is not None else side.score_min, *(float(v) for v in (rule.get("by_class") or {}).values())]
    return max(min(lows), side.score_min)


def _check_path_facts(a: Side, b: Side) -> None:
    """Equal false alarms counts false boxes in our way: a box under the score limit of the match set's path facts has none, and
    would silently not exist. Refuse instead of answering from a part of the boxes."""
    for side, need, name in ((a, _lowest_release_score(a), "A"), (b, b.score_min, "B")):
        have = side.info["match"].get("path", {}).get("score_min")
        if have is not None and float(have) > need + 1e-9:
            raise UsageError(f"equal_false_alarms: match set {name} computed path facts only for boxes from score {float(have):g}, but the "
                             f"comparison needs them from {need:g}: match run {side.info['match']['run_id'][:12]} again with "
                             f"--path-score-min {need:g}")


def _both_sides(a: Side, b: Side) -> tuple[np.ndarray | None, int]:
    """Object keys that count in a comparison (eligible labels in both runs) and how many labels are left out."""
    if a.q.kind != "recall":
        return None, 0
    def eligible(side: Side) -> np.ndarray:
        r = side.rows
        ok = np.isin(r["result"].astype(str), _ELIGIBLE) & np.asarray([w is not False for w in r["who"].tolist()], dtype=bool)
        return np.unique(r["object_key"][ok].astype(str))
    ka, kb = eligible(a), eligible(b)
    both = np.intersect1d(ka, kb)
    return both, int(len(np.union1d(ka, kb)) - len(both))


def bootstrap_single(side: Side, recs: Mapping[str, int], draws: int, seed: int, threshold: float | None = None) -> dict[str, Any]:
    """Interval of the answer at the same threshold as its value (``None``: the release rule)."""
    present = _cohort_recordings(side, recs) if side.q.kind == "recall" else np.asarray([k in side.hours for k in recs], dtype=bool)
    n = int(present.sum())
    base: dict[str, Any] = {"n_recordings_in_bootstrap": n, "enough_data": n >= stats.MIN_RECORDINGS, "draws": draws, "seed": seed}
    if n == 0:
        return {**base, "ci": None}
    keep = np.flatnonzero(present)
    m = stats.draw_matrix(n, draws, seed)
    if side.q.kind == "recall":
        p = side.recall_parts(recs, threshold)
        v = stats.ratio(m @ p["hit"][keep], m @ (p["hit"][keep] + p["miss"][keep]))
    else:
        pf = side.false_parts(recs, threshold)
        h = np.asarray([side.hours.get(k, 0.0) for k in recs])[keep]
        v = stats.ratio(m @ pf["in"].per_recording[keep], m @ h)
    return {**base, "ci": stats.interval(v)}


def compare(a: Side, b: Side, recs: Mapping[str, int], operating_point: str, draws: int, seed: int) -> dict[str, Any]:
    """Paired bootstrap over recordings, the same draws for both runs, over the recordings and the labels BOTH runs were evaluated
    on (what only one run saw is counted and left out). ``release``: each at the threshold of its rule. ``equal_false_alarms``: B at
    the threshold where its false-episode rate equals the rate of A at A's release threshold; the rates (question 7) are over every
    recording that both runs evaluated and have hours for, not only the ones with cars in the question's cohort.
    ``p_a_better``: the share of draws in which A is better (a tie counts half), so that swapping A and B gives 1 - p."""
    seen_a, seen_b = set(a.rec_all), set(b.rec_all)
    common = np.asarray([k in seen_a and k in seen_b for k in recs], dtype=bool)
    only, left_out = _both_sides(a, b)
    cohort = (_cohort_recordings(a, recs, only) | _cohort_recordings(b, recs, only)) & common
    out: dict[str, Any] = {"operating_point": operating_point, "n_recordings_paired": 0, "enough_data": False, "draws": draws, "seed": seed,
                           "n_recordings_only_a": len(seen_a - seen_b), "n_recordings_only_b": len(seen_b - seen_a),
                           "n_objects_not_in_both": left_out, "difference": None, "ci": None, "p_a_better": None}
    fa: tuple[Side, Side] | None = None
    if a.q.kind == "false_rate":
        present = common & np.asarray([k in a.hours and k in b.hours for k in recs], dtype=bool)
        counted = present
    elif operating_point == RELEASE:
        present = counted = cohort
    else:
        q7 = QUESTIONS["q7"]
        fa = Side(a.con, a.info, q7, a.rule, a.bands, []), Side(b.con, b.info, q7, b.rule, b.bands, [])
        present = common & np.asarray([k in fa[0].hours and k in fa[1].hours for k in recs], dtype=bool)
        counted = cohort & present
    n = int(counted.sum())
    out["n_recordings_paired"], out["enough_data"] = n, n >= stats.MIN_RECORDINGS
    if n == 0 or not present.any():
        return out
    keep = np.flatnonzero(present)
    out["n_recordings_drawn"] = len(keep)
    m = stats.draw_matrix(len(keep), draws, seed)
    if a.q.kind == "false_rate":
        pa, pb = a.false_parts(recs), b.false_parts(recs)
        ha = np.asarray([a.hours.get(k, 0.0) for k in recs])[keep]
        hb = np.asarray([b.hours.get(k, 0.0) for k in recs])[keep]
        va = stats.ratio(m @ pa["in"].per_recording[keep], m @ ha)
        vb = stats.ratio(m @ pb["in"].per_recording[keep], m @ hb)
    elif operating_point == RELEASE:
        pa, pb = a.recall_parts(recs, None, only), b.recall_parts(recs, None, only)
        va = stats.ratio(m @ pa["hit"][keep], m @ (pa["hit"][keep] + pa["miss"][keep]))
        vb = stats.ratio(m @ pb["hit"][keep], m @ (pb["hit"][keep] + pb["miss"][keep]))
    else:
        assert fa is not None
        va, vb, thr = _equal_false_alarm(a, b, fa, recs, keep, m, only)
        out["threshold_b_median"] = None if thr is None else float(np.nanmedian(thr))
    diff = va - vb
    out["a"], out["b"] = float(np.nanmean(va)) if np.isfinite(va).any() else None, float(np.nanmean(vb)) if np.isfinite(vb).any() else None
    out["difference"] = float(np.nanmean(diff)) if np.isfinite(diff).any() else None
    out["ci"] = stats.interval(diff)
    ok = np.isfinite(diff)
    if ok.any():
        better = (diff[ok] < 0) if a.q.kind == "false_rate" else (diff[ok] > 0)  # fewer false episodes is better
        out["p_a_better"] = float(better.mean() + 0.5 * (diff[ok] == 0).mean())
    return out


def _equal_false_alarm(a: Side, b: Side, fa: tuple[Side, Side], recs: Mapping[str, int], keep: np.ndarray, m: np.ndarray,
                       only: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recall of A at its release threshold, and of B at the threshold (per draw) that gives B the false-episode rate of A. The rate
    is that of question 7 (false boxes in our way) for both runs, whatever question is asked, over all recordings in ``keep``;
    recordings without cars of the cohort add 0 to the recall sums."""
    grid = _grid(b.score_min)
    fa_a = fa[0].false_parts(recs)["in"].per_recording[keep]
    fa_b = np.stack([fa[1].false_parts(recs, float(t))["in"].per_recording[keep] for t in grid], axis=1)  # recordings x grid
    hours_a = np.asarray([fa[0].hours.get(k, 0.0) for k in recs])[keep]
    hours_b = np.asarray([fa[1].hours.get(k, 0.0) for k in recs])[keep]
    rate_a = (m @ fa_a) / np.maximum(m @ hours_a, 1e-12)
    rate_b = (m @ fa_b) / np.maximum((m @ hours_b)[:, None], 1e-12)  # draws x grid, never rising with the threshold
    ok = rate_b <= rate_a[:, None]
    first = np.where(ok.any(axis=1), ok.argmax(axis=1), len(grid) - 1)
    pa = a.recall_parts(recs, None, only)
    va = stats.ratio(m @ pa["hit"][keep], m @ (pa["hit"][keep] + pa["miss"][keep]))
    parts = [b.recall_parts(recs, float(t), only) for t in grid]
    num = np.stack([p["hit"][keep] for p in parts], axis=1)
    den = np.stack([p["hit"][keep] + p["miss"][keep] for p in parts], axis=1)
    mn, md = m @ num, m @ den
    rows = np.arange(len(first))
    return va, stats.ratio(mn[rows, first], md[rows, first]), grid[first]


# ---------------------------------------------------------------------------------------------------------------- command
def parse_bands(text: str | None) -> tuple[float, ...]:
    if not text:
        return DEFAULT_BANDS
    try:
        edges = [float("inf") if t.strip() in ("inf", "+inf") else float(t) for t in text.split(",")]
    except ValueError as exc:
        raise UsageError(f"--bands '{text}': numbers separated by commas, 'inf' for no end") from exc
    if len(edges) < 2 or any(b <= a for a, b in itertools.pairwise(edges)):
        raise UsageError("--bands: at least two edges, rising")
    return tuple(edges)


def side_answer(side: Side, recs: Mapping[str, int], draws: int, seed: int, threshold: float | None = None) -> dict[str, Any]:
    out = answer_recall(side, recs, threshold) if side.q.kind == "recall" else answer_false(side, recs, threshold)
    out["threshold"] = threshold  # the score the value AND the interval are at; None: the release rule of the match set
    out["bootstrap"] = bootstrap_single(side, recs, draws, seed, threshold)
    out["n_recordings_failed"] = side.n_failed
    out["match_set_id"], out["run_id"], out["rule"] = side.info["match_set_id"], side.info["match"]["run_id"], side.rule
    out["run_name"] = side.info["run"].get("run_name", "")
    return out


def ask(location: str | Location, question: str, *, match_sets: Sequence[str | None] = (None,), rule: str = "strict",
        operating_point: str = RELEASE, bands: Sequence[float] = DEFAULT_BANDS, draws: int = stats.DRAWS,
        seed: int = stats.SEED, save: bool = False, sensor_set: str | None = None) -> dict[str, Any]:
    """Answer one question from one match set, or compare two (paired). ``rule``: id of a rule of the match set. ``sensor_set``: a set name,
    ``own`` (default; of two runs: the first one's) or ``as-built``."""
    q = QUESTIONS.get(question) or next((x for x in QUESTIONS.values() if x.name == question), None)
    if q is None:
        raise UsageError(f"unknown question '{question}'; choose one of {', '.join(f'{x.id} ({x.name})' for x in QUESTIONS.values())}")
    if operating_point not in OPERATING_POINTS:
        raise UsageError(f"unknown operating point '{operating_point}'; choose one of {', '.join(OPERATING_POINTS)}")
    if not 1 <= len(match_sets) <= 2:
        raise UsageError("give one match set, or two to compare")
    if operating_point == EQUAL_FALSE_ALARMS and (q.kind != "recall" or len(match_sets) != 2):
        raise UsageError("equal_false_alarms compares the recall of two match sets at the false-alarm rate of the first: use it with two "
                         "match sets and a recall question (q1, q2, q3); the false-alarm rate itself (q7) has no such operating point")
    if draws < 100:
        raise UsageError("--draws: at least 100")
    sides: list[Side] = []
    notes: list[str] = []
    named = [ms or "" for ms in match_sets]
    used = comparable(open_existing(location), named) if len(named) == 2 else list(match_sets)
    opened = [connect(location, ms, sensor_set) for ms in used]
    for name, ms, (_, info, _) in zip(named, used, opened, strict=True):
        info["range"].to_compare = len(named) == 2 and ms != name
    sensors = [info["sensor"] for _, info, _ in opened]
    pick = align(sensors, sensor_set)  # two runs: one set chooses the objects of both
    for f in sensors:
        f.ensure(sql_text(q.sql))
    for _, info, _ in opened:
        if rule not in info["match"]["rules"]:
            raise UsageError(f"match set {info['match_set_id'][:12]} has no rule '{rule}'; it has {', '.join(sorted(info['match']['rules']))}")
    ranges = [info["range"] for _, info, _ in opened]
    notes += [text for _, text in said(ranges, [rule] * len(ranges))]
    for con, info, n in opened:
        notes += [x for x in n if x not in notes]
        sides.append(Side(con, info, q, rule, bands, n))
    if len(sides) == 2:
        if sides[0].info["dataset_version"] != sides[1].info["dataset_version"]:
            raise UsageError("the two match sets are against different dataset versions (other labels): only match sets of the same "
                             "dataset version can be compared; the one matched to older scene facts must be matched again (no GPU: `match --run RUN`)")
        if operating_point == EQUAL_FALSE_ALARMS:
            _check_path_facts(sides[0], sides[1])
    recs = _recordings(sides)
    result: dict[str, Any] = {
        "question": q.id, "name": q.name, "title": q.title, "question_version": q.version, "kind": q.kind, "rule": rule,
        "operating_point": operating_point if len(sides) == 2 else RELEASE, "notes": notes,
        "answers": [side_answer(s, recs, draws, seed) for s in sides],
    }
    names = [RunName(i, s.info["match"]["run_id"], str(s.info["run"].get("run_name", ""))) for i, s in enumerate(sides)]
    result["sensor_set"] = describe(sensors, pick, names, sensor_set)
    if len(sides) == 2:
        comp = result["comparison"] = compare(sides[0], sides[1], recs, operating_point, draws, seed)
        if operating_point == EQUAL_FALSE_ALARMS and comp.get("threshold_b_median") is not None:  # B: value and interval at that threshold
            result["answers"][1] = side_answer(sides[1], recs, draws, seed, comp["threshold_b_median"])
        if comp["n_recordings_only_a"] or comp["n_recordings_only_b"] or comp["n_objects_not_in_both"]:
            notes.append(f"the comparison uses only what both runs were evaluated on: {comp['n_recordings_only_a']} recording(s) only in A and "
                         f"{comp['n_recordings_only_b']} only in B, {comp['n_objects_not_in_both']} label(s) not evaluated in both, are left out")
    enough = all(a["bootstrap"]["enough_data"] for a in result["answers"]) and all(c["enough_data"] for c in [result.get("comparison", {"enough_data": True})])
    result["enough_data"] = enough
    if not enough:
        result["notes"].append(f"fewer than {stats.MIN_RECORDINGS} recordings with matching objects: enough_data is false, read the bounds, "
                                "not a verdict")
    result["answer_id"] = keys.fingerprint("answer", q.id, str(q.version), rule, operating_point, json.dumps([x["match_set_id"] for x in result["answers"]]),
                                           str(draws), str(seed), json.dumps(list(bands), default=str), *([pick.key] if pick.set is not None else []))
    if save:
        from sensor_state.store import open_store
        from sensor_state.store.formats import get_format

        loc = open_existing(location)
        mm = sides[0].info["dataset"]
        fmt = get_format(mm.get("store", {}).get("format", "parquet"))
        store = open_store(location, fmt=fmt.name, options=fmt.options(**mm.get("store", {}).get("format_options", {})))
        if not store.catalog_has("answer", result["answer_id"]):
            store.commit("answer", result["answer_id"], {"kind": "answer", "tool_version": __version__, "answer_id": result["answer_id"],
                                                         "rows_inline": result, "layout_version": mm["layout_version"], "files": {}},
                         {"question": q.id, "rule": rule, "match_sets": [x["match_set_id"] for x in result["answers"]]})
        del loc
        result["saved"] = True
    return result
