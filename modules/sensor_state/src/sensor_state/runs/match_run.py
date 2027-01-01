"""``match``: a run against a dataset version, with rules (DR-02, DR-09, DR-10).

Unit of work = one recording: the three tables ``run_frame``, ``match`` and ``prediction_path`` of a recording are objects
named by their fingerprint, so a stopped match continues, recordings run in parallel and a run that grows (more recordings
later) matches only the new ones. The match set is the manifest that lists them, written last.

One matching pass per (matcher, distance, same class) at the lowest score the run stored; the score limit of a rule only sets
the result (IMPROVEMENTS.md B), so rules that differ in the limit share the pass.
"""

from __future__ import annotations

import dataclasses
import json
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pyarrow as pa

from sensor_state import __version__
from sensor_state.core import ignore_areas, keys
from sensor_state.core.errors import Problem, UsageError
from sensor_state.core.eval_range import EvalRange, Grid
from sensor_state.core.redact import safe_error
from sensor_state.core.versions import LAYOUT_VERSION
from sensor_state.facts import _path
from sensor_state.matching import classify, registry
from sensor_state.matching.port import Boxes, Matcher, MatchRule
from sensor_state.matching.rules import Rule, rules_fingerprint
from sensor_state.ports import FactStore
from sensor_state.runs import class_names, path_facts, tables
from sensor_state.runs import link as linking
from sensor_state.runs.add_run import range_problems
from sensor_state.runs.arrow_tables import to_table
from sensor_state.runs.run_store import group_entry
from sensor_state.runtime.pool import Failure, WorkerPool
from sensor_state.runtime.resources import auto_workers
from sensor_state.store import append_catalog, catalog_entries, open_existing, open_store, read_unit
from sensor_state.store.eval_range import note_range, noted
from sensor_state.store.formats import get_format
from sensor_state.store.manifest import TO_COMPARE, home, own_matches, safe_rel

MOTION_GROUP = "object_motion"  # label speed
PATH_GROUP = path_facts.PATH_GROUP


@dataclass(frozen=True)
class Job:
    """Everything a worker needs, as plain data (the manifests are read again there)."""

    location: str
    dataset_version: str
    run_id: str
    rules: tuple[dict[str, Any], ...]
    matcher: str
    plugins: tuple[str, ...]
    link_max_offset_ms: float
    path_score_min: float
    base: str | None = None  # of a results folder: the caller's path of the base
    evaluation_range: EvalRange | None = None  # labels and boxes from here on take no part (DR-45); None: not known
    ignore_areas: str = ignore_areas.OUT  # another mode only to check against the project (DR-48)


@dataclass
class Setup:
    loc: Any
    store: FactStore
    dataset: dict[str, Any]
    run: dict[str, Any]
    rules: dict[str, Rule]
    matcher: Matcher
    score_min: float
    link_ns: int
    path_score_min: float
    path_params: _path.PathParams | None
    base_doc: dict[str, Any]
    evaluation_range: EvalRange | None = None
    ignore_areas: str = ignore_areas.OUT


def _rule_from_doc(doc: Mapping[str, Any]) -> Rule:
    return Rule(doc["id"], doc["distance_m"], doc["same_class"], doc["score_min"], dict(doc["by_class"]), doc["strategy"])


def make_setup(job: Job) -> Setup:
    registry.load(job.plugins)
    loc = open_existing(job.location, base=job.base)
    dataset = read_unit(loc, "dataset", job.dataset_version)[1]  # type: ignore[index]
    run = read_unit(loc, "run", job.run_id)[1]  # type: ignore[index]
    fmt = get_format(dataset.get("store", {}).get("format", "parquet"))
    options = fmt.options(**dataset.get("store", {}).get("format_options", {}))
    store = open_store(job.location, fmt=fmt.name, options=options)
    rules = {r["id"]: _rule_from_doc(r) for r in job.rules}
    matcher = registry.get(job.matcher)
    score_min = run["limits"]["score_min"]
    path_entry = dataset["files"].get(PATH_GROUP)
    path_params = path_facts.params_from_manifest(path_entry["params"]) if path_entry else None
    base = {"tables": tables.MATCH_TABLES_VERSION, "matcher": [matcher.name, matcher.version], "rules": rules_fingerprint(rules),
            "link_ns": int(job.link_max_offset_ms * 1e6), "path_backend": path_facts.BACKEND, "path_score_min": job.path_score_min,
            "path_params": None if path_params is None else dataclasses.asdict(path_params), "limits": run["limits"],
            ignore_areas.FIELD: job.ignore_areas}
    if job.evaluation_range is not None:  # only then, so a match set without one keeps its id
        base["evaluation_range"] = job.evaluation_range.doc()
    return Setup(loc, store, dataset, run, rules, matcher, float(score_min), int(job.link_max_offset_ms * 1e6), job.path_score_min,
                 path_params, base, job.evaluation_range, job.ignore_areas)


def class_parents(run: Mapping[str, Any]) -> Mapping[str, str]:
    """Class -> the class it is counted as, as far as the run knows it (its ``class_map``)."""
    known = (run.get("reader", {}).get("settings") or {}).get("class_map")
    return known if isinstance(known, Mapping) else {}


def match_set_id(run_id: str, dataset_version: str, base: Mapping[str, Any]) -> str:
    return keys.fingerprint("match_set", run_id, dataset_version, json.dumps(base, sort_keys=True, default=str))


def _read(s: Setup, manifest: Mapping[str, Any], group: str, recording_key: str) -> pa.Table | None:
    entry = manifest["files"].get(group)
    rec = entry["recordings"].get(recording_key) if entry else None
    if rec is None:
        return None
    fmt = get_format(manifest.get("store", {}).get("format", "parquet"))
    return fmt.read(s.loc.fs, home(s.loc, manifest).path(safe_rel(rec["file"])))


def _arr(t: pa.Table, name: str, dtype: Any = np.float64) -> np.ndarray:
    a = t.column(name).to_numpy(zero_copy_only=False)
    return a.astype(dtype) if dtype is not object else np.asarray(t.column(name).to_pylist(), dtype=object)


@dataclass
class Outcome:
    recording_key: str
    files: dict[str, Mapping[str, Any]]
    counts: dict[str, dict[str, int]]  # rule -> result -> n
    frames_linked: int = 0
    frames_unlinked: int = 0
    frames_shared: int = 0
    labelled_not_evaluated: int = 0
    in_dataset: bool = True
    seconds: float = 0.0


def _fingerprints(s: Setup, rec: str) -> tuple[dict[str, str], bool]:
    ds = {g: e["recordings"][rec]["fp"] for g, e in s.dataset["files"].items() if g in ("object", "frame", MOTION_GROUP, PATH_GROUP) and rec in e["recordings"]}
    run = {t: s.run["files"][t]["recordings"][rec]["fp"] for t in ("prediction", "prediction_frame")}
    in_dataset = "object" in ds and "frame" in ds
    common = {"ds": ds, "run": run, "link": s.base_doc["link_ns"], "tables": s.base_doc["tables"]}
    return ({
        "run_frame": keys.fingerprint("match_object", "run_frame", json.dumps(common, sort_keys=True)),
        "match": keys.fingerprint("match_object", "match", json.dumps({**common, "base": s.base_doc}, sort_keys=True, default=str)),
        "prediction_path": keys.fingerprint("match_object", "prediction_path",
                                            json.dumps({**common, "path": [s.base_doc["path_backend"], s.base_doc["path_score_min"],
                                                                           s.base_doc["path_params"]]}, sort_keys=True, default=str)),
    }, in_dataset)


def match_recording(s: Setup, rec: str) -> Outcome:
    t0 = time.perf_counter()
    fps, in_dataset = _fingerprints(s, rec)
    found = {n: s.store.object_info(fp) for n, fp in fps.items()}
    pred_t = _read(s, s.run, "prediction", rec)
    pframe_t = _read(s, s.run, "prediction_frame", rec)
    assert pred_t is not None and pframe_t is not None
    done = found["match"].get("stats") if found["match"] is not None else None
    if all(found.values()) and done is not None:  # all three objects finished, and the match one says what it counted
        return Outcome(rec, {n: i for n, i in found.items() if i is not None}, done["counts"], done["frames_linked"], done["frames_unlinked"],
                       done["frames_shared"], done["labelled_not_evaluated"], in_dataset, time.perf_counter() - t0)
    ptime = _arr(pframe_t, "prediction_time_ns", np.int64)
    # --- dataset side
    obj_t = _read(s, s.dataset, "object", rec) if in_dataset else None
    frame_t = _read(s, s.dataset, "frame", rec) if in_dataset else None
    if frame_t is not None:
        order = np.argsort(_arr(frame_t, "frame_time_ns", np.int64), kind="stable")
        ftime = _arr(frame_t, "frame_time_ns", np.int64)[order]
        fkey = np.asarray(frame_t.column("frame_key").to_pylist(), dtype=object)[order]
        flab = np.asarray(frame_t.column("labelled").to_pylist(), dtype=bool)[order]
        poses = path_facts.FramePoses(ftime / 1e9, _arr(frame_t, "ego_x_m")[order], _arr(frame_t, "ego_y_m")[order],
                                      _arr(frame_t, "ego_yaw_deg")[order])
    else:
        ftime, fkey, flab = np.zeros(0, np.int64), np.zeros(0, dtype=object), np.zeros(0, dtype=bool)
        poses = path_facts.FramePoses(np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0))
    lk = linking.link_frames(ptime, ftime, flab, s.link_ns)
    # --- run_frame
    run_frame = {
        "recording_key": [rec] * len(ptime), "prediction_time_ns": ptime,
        "frame_key": _frame_keys(lk, fkey),
        "link_offset_ms": lk.offset_ms, "link_status": lk.status, "n_predictions": _arr(pframe_t, "n_predictions", np.int64),
    }
    # --- predictions
    n_pred = pred_t.num_rows
    ptime_row = _arr(pred_t, "prediction_time_ns", np.int64)
    pframe_idx = np.searchsorted(ptime, ptime_row) if n_pred else np.zeros(0, dtype=np.int64)
    pkey = np.asarray(pred_t.column("prediction_key").to_pylist(), dtype=object)
    pscore, px, py = _arr(pred_t, "score"), _arr(pred_t, "pred_x_m"), _arr(pred_t, "pred_y_m")
    pcls = np.asarray(pred_t.column("pred_class").to_pylist(), dtype=object)
    pyaw, plen, pwid = _arr(pred_t, "pred_yaw_deg"), _arr(pred_t, "pred_length_m"), _arr(pred_t, "pred_width_m")
    pvx, pvy, pz, ph = _arr(pred_t, "pred_vx_m_s"), _arr(pred_t, "pred_vy_m_s"), _arr(pred_t, "pred_z_m"), _arr(pred_t, "pred_height_m")
    # --- prediction_path (path facts of the boxes; DR-29)
    selected = (pscore >= s.path_score_min) & (lk.frame_pos[pframe_idx] >= 0 if n_pred else np.zeros(0, dtype=bool))
    if s.path_params is None or frame_t is None:
        path_cols: dict[str, Any] = path_facts.prediction_path(poses, np.full(n_pred, -1), np.zeros(n_pred, dtype=bool), px, py, pyaw, plen, pwid,
                                                               pcls.tolist(), _path.PathParams())
    else:
        path_cols = path_facts.prediction_path(poses, lk.frame_pos[pframe_idx] if n_pred else np.zeros(0, dtype=np.int64), selected,
                                               px, py, pyaw, plen, pwid, pcls.tolist(), s.path_params)
    path_table = {"prediction_key": pkey, **path_cols}
    # --- match
    counts: dict[str, dict[str, int]] = {r: defaultdict(int) for r in s.rules}
    match_cols: list[dict[str, Any]] = []
    labelled_not_evaluated = 0
    if obj_t is not None and frame_t is not None:
        ok_frames = np.flatnonzero(lk.status == linking.OK)
        labelled_not_evaluated = int(flab.sum()) - len(ok_frames)
        match_cols, counts = _match_rules(s, rec, obj_t, fkey, lk, ok_frames, pframe_idx, pkey, pscore, px, py, pz, plen, pwid, ph,
                                          pyaw, pvx, pvy, pcls, _read(s, s.dataset, MOTION_GROUP, rec))
    merged = _concat(match_cols)
    written: dict[str, Mapping[str, Any]] = {}
    stats = {"counts": {r: dict(c) for r, c in counts.items()}, "frames_linked": int((lk.status == linking.OK).sum()),
             "frames_unlinked": int((lk.status != linking.OK).sum()), "frames_shared": int(lk.shared), "labelled_not_evaluated": labelled_not_evaluated}
    for name, spec, cols in (("run_frame", tables.RUN_FRAME, run_frame), ("match", tables.MATCH, merged),
                             ("prediction_path", tables.PREDICTION_PATH, path_table)):
        info = found[name]
        if info is None:  # the counts of the match object travel in its small file (the same write that finishes it), so a repeated match can report them
            info = s.store.write(spec, fps[name], rec, to_table(spec, cols), {"stats": stats} if name == "match" else None)
        elif name == "match" and "stats" not in info:  # finished by an older version or before the counts were written: only the small file
            info = s.store.amend(fps[name], {"stats": stats})
        written[name] = info
    return Outcome(rec, written, stats["counts"], stats["frames_linked"], stats["frames_unlinked"], stats["frames_shared"],
                   labelled_not_evaluated, in_dataset, time.perf_counter() - t0)


_MATCH_NAMES = [c.name for c in tables.MATCH.columns]


def _frame_keys(lk: linking.Link, fkey: np.ndarray) -> np.ndarray:
    out = np.full(len(lk.frame_pos), None, dtype=object)
    linked = lk.frame_pos >= 0
    out[linked] = fkey[lk.frame_pos[linked]]
    return out


def _concat(parts: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not parts:
        return {n: [] for n in _MATCH_NAMES}
    out: dict[str, Any] = {}
    for n in _MATCH_NAMES:
        vals = [p[n] for p in parts]
        out[n] = np.concatenate([np.asarray(v, dtype=object) if isinstance(v, list) else v for v in vals])
    return out


def _match_rules(s: Setup, rec: str, obj_t: pa.Table, fkey: np.ndarray, lk: linking.Link, ok_frames: np.ndarray, pframe_idx: np.ndarray,
                 pkey: np.ndarray, pscore: np.ndarray, px: np.ndarray, py: np.ndarray, pz: np.ndarray, plen: np.ndarray, pwid: np.ndarray,
                 ph: np.ndarray, pyaw: np.ndarray, pvx: np.ndarray, pvy: np.ndarray, pcls: np.ndarray,
                 motion_t: pa.Table | None) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]]]:
    obj_frame_key = np.asarray(obj_t.column("frame_key").to_pylist(), dtype=object)
    kind = np.asarray(obj_t.column("kind").to_pylist(), dtype=object)
    ok_keys = {fkey[lk.frame_pos[e]]: int(e) for e in ok_frames.tolist()}  # dataset frame key -> evaluated frame
    lab_frame = np.asarray([ok_keys.get(k, -1) for k in obj_frame_key.tolist()], dtype=np.int64)
    in_eval = lab_frame >= 0
    ox, oy, oz = _arr(obj_t, "x_m"), _arr(obj_t, "y_m"), _arr(obj_t, "z_m")
    ol, ow, oh, oyaw = _arr(obj_t, "length_m"), _arr(obj_t, "width_m"), _arr(obj_t, "height_m"), _arr(obj_t, "yaw_deg")
    ocls = np.asarray(obj_t.column("class").to_pylist(), dtype=object)
    okey = np.asarray(obj_t.column("object_key").to_pylist(), dtype=object)
    ovx = np.full(len(ox), np.nan)
    ovy = np.full(len(ox), np.nan)
    if motion_t is not None:
        if motion_t.column("object_key").to_pylist() == okey.tolist():
            ovx, ovy = _arr(motion_t, "vx_m_s"), _arr(motion_t, "vy_m_s")
        else:
            at = dict(zip(motion_t.column("object_key").to_pylist(), range(motion_t.num_rows), strict=True))
            ix = np.asarray([at.get(k, -1) for k in okey.tolist()])
            vx, vy = _arr(motion_t, "vx_m_s"), _arr(motion_t, "vy_m_s")
            ovx, ovy = np.where(ix >= 0, vx[np.maximum(ix, 0)], np.nan), np.where(ix >= 0, vy[np.maximum(ix, 0)], np.nan)
    limits = s.run["limits"]
    classes = limits.get("classes")

    def supported(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        ok = np.ones(len(x), dtype=bool)
        for name, arr, op in (("range_x_min_m", x, np.greater_equal), ("range_x_max_m", x, np.less_equal),
                              ("range_y_min_m", y, np.greater_equal), ("range_y_max_m", y, np.less_equal)):
            if limits.get(name) is not None:
                ok &= op(arr, limits[name])
        return ok

    lab_ok = supported(ox, oy)
    if classes is not None:
        lab_ok &= np.isin(ocls.astype(str), np.asarray(classes, dtype=str))
    pred_ok = supported(px, py)
    # what lies outside the evaluated range leaves BEFORE the matching, so it takes no partner from inside (the order of the project's own evaluation)
    judged, parents = s.evaluation_range, class_parents(s.run)
    lab_far = np.zeros(len(ox), dtype=bool) if judged is None else lab_ok & ~judged.inside(ox, oy, ocls, parents)
    pred_far = np.zeros(len(px), dtype=bool) if judged is None else pred_ok & ~judged.inside(px, py, pcls, parents, boxes=True)
    lab_in, pred_in = lab_ok & ~lab_far, pred_ok & ~pred_far
    lab_area, pred_area = np.zeros(len(ox), dtype=bool), np.zeros(len(px), dtype=bool)  # centre in an ignore area; filled below
    class_names = sorted({c for c in [*ocls.tolist(), *pcls.tolist()] if c is not None})
    cid = {c: i for i, c in enumerate(class_names)}
    ocid = np.asarray([cid.get(c, -1) if c is not None else -1 for c in ocls.tolist()], dtype=np.int64)
    pcid = np.asarray([cid[c] for c in pcls.tolist()], dtype=np.int64)
    in_pred = (lk.status[pframe_idx] == linking.OK) if len(pframe_idx) else np.zeros(0, dtype=bool)
    lab_rows_by_frame: dict[int, np.ndarray] = {}
    for e in np.unique(lab_frame[in_eval]).tolist():
        lab_rows_by_frame[e] = np.flatnonzero(lab_frame == e)
    pred_starts = np.searchsorted(pframe_idx, np.arange(len(lk.status) + 1)) if len(pframe_idx) else np.zeros(len(lk.status) + 1, dtype=np.int64)
    if s.ignore_areas != ignore_areas.OFF:
        for e in ok_frames.tolist():
            lrows = lab_rows_by_frame.get(e, np.zeros(0, dtype=np.int64))
            areas, objects, prows = lrows[kind[lrows] == "ignore"], lrows[kind[lrows] == "object"], np.arange(pred_starts[e], pred_starts[e + 1])
            if len(areas):
                shape = (ox[areas], oy[areas], ol[areas], ow[areas], oyaw[areas])
                lab_area[objects] = ignore_areas.inside(ox[objects], oy[objects], *shape)
                pred_area[prows] = ignore_areas.inside(px[prows], py[prows], *shape)
        if s.ignore_areas == ignore_areas.BOXES:
            lab_area[:] = False
        if s.ignore_areas == ignore_areas.LABELS:
            pred_area[:] = False
        lab_area &= lab_in  # what is not supported or too far away keeps that word
        pred_area &= pred_in
        if s.ignore_areas != ignore_areas.OUT:  # the project takes them out before the pairs are made
            lab_in, pred_in = lab_in & ~lab_area, pred_in & ~pred_area
    # --- pairs, once per (matcher, distance, same class)
    groups: dict[tuple[str | None, float, bool], list[str]] = defaultdict(list)
    for rid, r in s.rules.items():
        groups[r.pairing_key()].append(rid)
    pairs_of: dict[tuple[str | None, float, bool], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for key in groups:
        rule = MatchRule(key[1], key[2])
        pl: list[np.ndarray] = []
        pp: list[np.ndarray] = []
        pd: list[np.ndarray] = []
        ab: list[np.ndarray] = []
        for e in ok_frames.tolist():
            lrows = lab_rows_by_frame.get(e, np.zeros(0, dtype=np.int64))
            prows = np.arange(pred_starts[e], pred_starts[e + 1])
            lm = lrows[lab_in[lrows] | (kind[lrows] == "ignore")]
            pm = prows[pred_in[prows]]
            if len(pm) == 0 or len(lm) == 0:
                continue
            labels = Boxes(ox[lm], oy[lm], oz[lm], ol[lm], ow[lm], oh[lm], oyaw[lm], ocid[lm], np.full(len(lm), np.nan),
                           kind[lm] == "ignore", lm.astype(np.int64))
            preds = Boxes(px[pm], py[pm], pz[pm], plen[pm], pwid[pm], ph[pm], pyaw[pm], pcid[pm], pscore[pm], np.zeros(len(pm), dtype=bool),
                          pm.astype(np.int64))
            p = s.matcher.match(labels, preds, rule)
            pl.append(p.label_row)
            pp.append(p.prediction_row)
            pd.append(p.distance_m)
            ab.append(p.absorbed)
        cat = lambda xs, dt: np.concatenate(xs) if xs else np.zeros(0, dtype=dt)  # noqa: E731
        pairs_of[key] = (cat(pl, np.int64), cat(pp, np.int64), cat(pd, np.float64), cat(ab, np.int64))
    # --- results per rule
    out: list[dict[str, Any]] = []
    counts: dict[str, dict[str, int]] = {}
    lp = np.flatnonzero(in_eval & (kind == "object"))  # the labels of evaluated frames (ignore regions never count)
    obj_pos = np.full(len(ox), -1, dtype=np.int64)
    obj_pos[lp] = np.arange(len(lp))
    n_pred = len(pscore)

    def padded(a: np.ndarray, fill: Any) -> np.ndarray:  # one extra entry at the end that stands for "no partner"
        return np.concatenate([a, np.asarray([fill], dtype=a.dtype)])

    p_key, p_score, p_x, p_y, p_len, p_yaw, p_vx, p_vy = (padded(pkey, None), padded(pscore, np.nan), padded(px, np.nan), padded(py, np.nan),
                                                          padded(plen, np.nan), padded(pyaw, np.nan), padded(pvx, np.nan), padded(pvy, np.nan))
    names = np.asarray(classify.RESULT_NAMES, dtype=object)
    for key, rule_ids in groups.items():
        lrow, prow, dist, absorbed = pairs_of[key]
        distance_of = np.full(n_pred + 1, np.nan)
        distance_of[prow] = dist
        gone = np.zeros(n_pred, dtype=bool)
        gone[absorbed] = True
        for rid in rule_ids:
            rule = s.rules[rid]
            limit_of = {c: rule.limit(s.score_min, c) for c in set(pcls.tolist())}
            plimit = np.asarray([limit_of[c] for c in pcls.tolist()], dtype=np.float64)
            code, partner = classify.classify_labels(len(lp), lab_ok[lp], obj_pos[lrow], prow, pscore, plimit)
            pcode = classify.classify_predictions(n_pred, pred_ok, prow, gone, pscore, plimit)
            code[lab_area[lp]] = classify.IGNORED
            pcode[pred_area & (pcode != classify.PAIRED)] = classify.IGNORED
            code[lab_far[lp]] = classify.OUTSIDE_RANGE
            pcode[pred_far] = classify.OUTSIDE_RANGE
            has = partner >= 0
            pr = np.where(has, partner, n_pred)
            err = classify.pair_errors(
                {"x": ox[lp], "y": oy[lp], "length": ol[lp], "yaw_deg": oyaw[lp], "vx": ovx[lp], "vy": ovy[lp]},
                {"x": p_x[pr], "y": p_y[pr], "length": p_len[pr], "yaw_deg": p_yaw[pr], "vx": p_vx[pr], "vy": p_vy[pr]})
            label_part = {
                "rule_id": np.full(len(lp), rid, dtype=object), "recording_key": np.full(len(lp), rec, dtype=object),
                "frame_key": obj_frame_key[lp], "object_key": okey[lp], "prediction_key": p_key[pr], "result": names[code],
                "score": p_score[pr], "match_distance_m": distance_of[pr], **err,
            }
            only = np.flatnonzero(in_pred & (pcode != classify.PAIRED))  # boxes without a label (nothing else has a row of its own)
            nn = np.full(len(only), np.nan)
            pred_part = {
                "rule_id": np.full(len(only), rid, dtype=object), "recording_key": np.full(len(only), rec, dtype=object),
                "frame_key": np.asarray([fkey[lk.frame_pos[e]] for e in pframe_idx[only].tolist()], dtype=object),
                "object_key": np.full(len(only), None, dtype=object), "prediction_key": pkey[only], "result": names[pcode[only]],
                "score": pscore[only], "match_distance_m": nn,
                **{k: nn for k in ("x_error_m", "y_error_m", "speed_error_m_s", "vx_error_m_s", "vy_error_m_s", "yaw_error_deg", "length_error_m")},
            }
            out.append({n: np.concatenate([label_part[n], pred_part[n]]) for n in _MATCH_NAMES})
            found, n_found = np.unique(np.concatenate([label_part["result"], pred_part["result"]]).astype(str), return_counts=True)
            counts[rid] = {str(k): int(v) for k, v in zip(found.tolist(), n_found.tolist(), strict=True)}
    return out, counts


# ---------------------------------------------------------------------------------------------------------------
# the command
# ---------------------------------------------------------------------------------------------------------------
RECORDING_TIMEOUT_S = 3600.0  # in worker processes: a recording that takes longer is ended, tried once more alone, then reported
_WORKER: dict[str, Any] = {}


def _work(job: Job, rec: str) -> Outcome:
    if _WORKER.get("job") != job:
        _WORKER.update(job=job, setup=make_setup(job))
    return match_recording(_WORKER["setup"], rec)


def match_to_compare(location: str, match_set: str, evaluation_range: EvalRange | None, *, plugins: Sequence[str] = (), workers: int = 1,
                     base: str | None = None, areas: str = ignore_areas.OUT) -> tuple[dict[str, Any], list[Problem]]:
    """``match_set`` once more, with everything as it was except the range, to compare its run with one that has a smaller range (DR-45)."""
    like = read_unit(open_existing(location, base=base), "match", match_set)[1]  # type: ignore[index]
    return run_match(location, run_id=like["run_id"], dataset_version=like["dataset_version"], rules={k: _rule_from_doc(r) for k, r in like["rules"].items()},
                     matcher=like["matcher"]["name"], plugins=plugins, link_max_offset_ms=like["link_max_offset_ms"], path_score_min=like["path"]["score_min"], workers=workers,
                     base=base, evaluation_range=evaluation_range, to_compare=True, areas=areas)


def run_match(location: str, *, run_id: str | None, dataset_version: str | None, rules: Mapping[str, Rule], matcher: str,
              plugins: Sequence[str] = (), link_max_offset_ms: float | None = None, path_score_min: float | None = None,
              workers: int = 1, base: str | None = None, evaluation_range: EvalRange | None = None, evaluation_grid: Grid | None = None,
              to_compare: bool = False, areas: str = ignore_areas.OUT) -> tuple[dict[str, Any], list[Problem]]:
    """Match a run. ``evaluation_range``: noted for the run first (a catalog entry; DR-45), then used; None: the one that is noted, if any. ``evaluation_grid``: the
    same for the grid; one of the two alone leaves the other as it is known. ``to_compare``: only
    for a comparison, so the range is not noted and the match set never answers for the run. ``areas``: how ignore areas are handled (``core.ignore_areas``); anything but
    ``out`` needs ``to_compare``."""
    if areas not in ignore_areas.MODES or (areas != ignore_areas.OUT and not to_compare):
        raise UsageError("ignore areas count nowhere in the numbers of a run; another mode is only for the check against the project")
    loc = open_existing(location, base=base)
    run_unit = read_unit(loc, "run", run_id)
    dataset_unit = read_unit(loc, "dataset", dataset_version)
    if run_unit is None:
        raise UsageError("there is no run in this store: use add-run first")
    if dataset_unit is None:
        raise UsageError("there is no finished dataset version in this store: build one first")
    rid, run = run_unit
    did, dataset = dataset_unit
    if not to_compare:  # a comparison looks for the match set of the run it was asked for
        kept = run.get("store", {})
        fmt = get_format(kept.get("format", "parquet"))
        rid, found = class_names.corrected(open_store(location, fmt=fmt.name, options=fmt.options(**kept.get("format_options", {}))), loc, rid, run)
        run = dict(found)
    registry.load(plugins)
    registry.get(matcher)
    score_min = run["limits"]["score_min"]
    if score_min is None:
        raise UsageError("the lowest score the run stored is unknown: add the run again with --limit score_min=VALUE (the saver's "
                         "confidence threshold), otherwise rules cannot be checked against what the run kept")
    resolved = {k: dataclasses.replace(r, strategy=r.strategy or matcher) for k, r in rules.items()}
    for r in resolved.values():
        registry.get(r.strategy or matcher)
        low = [v for v in [r.score_min, *r.score_min_by_class.values()] if v is not None and v < score_min]
        if low:
            raise UsageError(f"rule '{r.rule_id}' asks for scores down to {min(low):g}, but the run kept only scores from {score_min:g}: "
                             "a rule cannot count boxes that were never saved (save with a lower threshold)")
    if len({r.strategy for r in resolved.values()}) > 1:
        raise UsageError("one match set uses one matcher; run match once per matcher")
    matcher_name = next(iter({r.strategy for r in resolved.values()})) or matcher
    link_ms = float(link_max_offset_ms if link_max_offset_ms is not None else dataset.get("base", {}).get("link", {}).get("max_offset_ms", 50.0))
    # path facts for every stored box by default: lane facts then exist for the false boxes of every score limit (AP, equal false
    # alarms, any selection by lane). A higher --path-score-min saves time and is written into the match set.
    pmin = float(path_score_min if path_score_min is not None else score_min)
    known = noted(loc, rid)
    if not to_compare:  # for a comparison the range is complete as it is given
        evaluation_range = known.with_given(evaluation_range, evaluation_grid)
    job = Job(location, did, rid, tuple({**r.fingerprint_doc(), "strategy": r.strategy} for r in resolved.values()), matcher_name,
              tuple(plugins), link_ms, pmin, base, evaluation_range or known.range, areas)
    s = make_setup(job)
    sid = match_set_id(rid, did, s.base_doc)
    if evaluation_range is not None and not to_compare:
        note_range(loc, rid, evaluation_range)
    judged = s.evaluation_range
    range_doc = None if judged is None else judged.doc()
    notes = [] if judged is not None else [known.why_unknown]
    problems = [] if to_compare else range_problems(evaluation_range, run["limits"].get("classes"))  # the common range can name classes of the other model
    if s.store.catalog_has("match", sid):
        if not to_compare:
            _use_again(loc, sid, rid, did, range_doc)
        return {"status": "nothing_to_do", "match_set_id": sid, "run_id": rid, "dataset_version": did, "evaluation_range": range_doc, "notes": notes}, problems
    recs = sorted(run["files"]["prediction"]["recordings"])
    t0 = time.perf_counter()
    outcomes: dict[str, Outcome] = {}
    workers = workers if workers > 0 else auto_workers()
    if workers > 1:
        def done(key: str, value: Outcome | None, failure: Failure | None) -> None:
            if failure is None and value is not None:
                outcomes[key] = value
            else:
                problems.append(Problem("RECORDING_FAILED", f"recording {key[:12]}", failure.text if failure else "no result"))

        WorkerPool(_work, job, workers=workers, timeout_s=RECORDING_TIMEOUT_S, recycle_after=200).run(recs, done)
    else:
        for r in recs:
            try:
                outcomes[r] = match_recording(s, r)
            except Exception as exc:
                problems.append(Problem("RECORDING_FAILED", f"recording {r[:12]}", safe_error(exc)))
    if not outcomes:
        raise UsageError("no recording could be matched" + "".join(f"; {p.text}" for p in problems[:3]))
    failed = sorted(set(recs) - set(outcomes))
    if failed:  # its own id: the complete match set is not in the store yet, so the next call matches the rest
        sid = match_set_id(rid, did, {**s.base_doc, "failed_recordings": failed})
    files = {t: group_entry(t, {r: o.files[t] for r, o in sorted(outcomes.items())}) for t in ("run_frame", "match", "prediction_path")}
    missing = sorted(r for r, o in outcomes.items() if not o.in_dataset)
    if missing:
        problems.append(Problem("RECORDING_NOT_IN_DATASET", "", f"{len(missing)} sequence(s) of this model have no scene facts, so they could not "
                                                                  "be compared with labels; the others are ready"))
    wasted = sorted(r for r in dataset["files"]["frame"]["recordings"] if r not in outcomes)
    totals: dict[str, dict[str, int]] = {rid_: defaultdict(int) for rid_ in resolved}
    for o in outcomes.values():
        for rid_, c in o.counts.items():
            for k, v in c.items():
                totals[rid_][k] += v
    manifest = {
        "layout_version": LAYOUT_VERSION, "kind": "match", "tool_version": __version__, "match_set_id": sid, "run_id": rid,
        "run_family_id": run["run_family_id"], "dataset_version": did, "matcher": {"name": s.matcher.name, "version": s.matcher.version},
        "rules": {k: r.fingerprint_doc() for k, r in resolved.items()}, "rules_fingerprint": rules_fingerprint(resolved),
        "link_max_offset_ms": link_ms, "path": {"backend": path_facts.BACKEND, "score_min": pmin, "params": s.base_doc["path_params"]},
        "limits": run["limits"], "evaluation_range": range_doc, ignore_areas.FIELD: areas, "recordings": {"n": len(outcomes)}, "failed_recordings": failed, "files": files, "problems": [p.as_dict() for p in problems],
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"), "store": s.store.describe(),
    }
    s.store.commit("match", sid, manifest, {"run_id": rid, "dataset_version": did, "recordings": len(outcomes),
                                           "matcher": s.matcher.name, "rules": sorted(resolved), **({TO_COMPARE: True} if to_compare else {})})
    wall = time.perf_counter() - t0
    result = {
        "status": "matched", "match_set_id": sid, "run_id": rid, "dataset_version": did,
        "matcher": {"name": s.matcher.name, "version": s.matcher.version}, "rules": sorted(resolved),
        "recordings": len(outcomes), "frames_linked": sum(o.frames_linked for o in outcomes.values()),
        "frames_not_linked": sum(o.frames_unlinked for o in outcomes.values()),
        "frames_lost_to_a_nearer_frame": sum(o.frames_shared for o in outcomes.values()),
        "labelled_frames_not_evaluated": sum(o.labelled_not_evaluated for o in outcomes.values()),
        "dataset_recordings_without_predictions": len(wasted),
        "results": {k: dict(sorted(v.items())) for k, v in totals.items()}, "workers": workers, "wall_seconds": round(wall, 3),
        "path_backend": path_facts.BACKEND, "limits": run["limits"], "unknown_limits": run["unknown_limits"],
        "evaluation_range": range_doc, ignore_areas.FIELD: areas, "notes": notes, "store": s.store.describe(),
    }
    return result, problems


def _use_again(loc: Any, sid: str, run_id: str, dataset_version: str, range_doc: dict[str, Any] | None) -> None:
    """A match set with the asked range is there from before, but one with another range came after it, or it was made only for a comparison: enter it again,
    so that it answers now."""
    mine = next(e for e in catalog_entries(loc, "match") if e["id"] == sid)
    same = [e for e in own_matches(loc) if e.get("run_id") == run_id and e.get("dataset_version") == dataset_version]
    if mine.get(TO_COMPARE) or (same and same[-1]["id"] != sid and read_unit(loc, "match", same[-1]["id"])[1].get("evaluation_range") != range_doc):  # type: ignore[index]
        append_catalog(loc, "match", sid, {k: v for k, v in mine.items() if k not in ("kind", "id", "created_utc", TO_COMPARE)})
