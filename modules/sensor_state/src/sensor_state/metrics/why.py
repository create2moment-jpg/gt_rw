"""``why``: for a selection (or a row of the weak spot list) split every missed object and every false box into the step where it was lost,
so that the owner knows what to fix: the label, the sensor, the model or the tracking (BACKLOG W47 D4, ERROR_BUDGET.md).

How it works, in plain words (the full table of causes, their order and the reasons is ``docs/WHY.md``):

* Every missed object gets exactly ONE cause, the first check of a fixed order that fits; every false box likewise. The causes are in
  ``why_config`` (with every limit); the checks are in ``why_causes``. Unknown facts never decide: they end as "cannot be said".
* The misses of the selection are exactly the misses ``metrics`` counts for the same selection, run, score limit and distance: the
  same pairs, the same limit, the same membership. Objects whose membership is unknown are counted apart, as in ``metrics``.
* Next to each cause the share among ALL misses of the same class(es) of the run: what is special for THIS selection is the difference.
* Two runs: the change per cause, on the labels both support.

``compute`` returns a plain dictionary (schema ``why``).
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from sensor_state.core.errors import UsageError
from sensor_state.metrics import selection as sel
from sensor_state.metrics import why_causes as wc
from sensor_state.metrics import why_config as cfg
from sensor_state.metrics.engine import _parts, resolve_match_set
from sensor_state.metrics.rows import Run, open_run, outside_shared, pick_set
from sensor_state.metrics.weakspots import _pairs
from sensor_state.sets import BORDER_TEXT

SCHEMA_VERSION = "1"
KINDS = ("misses", "false", "both")
LIST_ALL = ("misses", "false")


def _round(x: float | None, n: int = 4) -> float | None:
    return None if x is None or not np.isfinite(x) else round(float(x), n)


def list_ids() -> list[str]:
    """What ``--list`` accepts: a cause, one of the four coarse groups of the metrics view, or all misses / all false boxes."""
    return [*cfg.BY_ID, *cfg.COARSE, *LIST_ALL]


# ------------------------------------------------------------------------------------------------------------------------ summary
def _spread(idx: np.ndarray, rec: np.ndarray, how_many: int) -> np.ndarray:
    """Up to ``how_many`` rows that differ: the first of each recording (evenly spaced when there are more recordings than examples),
    and when there are fewer recordings, other rows of the same ones, evenly spaced."""
    if not idx.size:
        return idx
    first = idx[np.unique(rec[idx], return_index=True)[1]]
    if first.size >= how_many:
        return first[np.linspace(0, first.size - 1, how_many).astype(int)]
    rest = np.setdiff1d(idx, first)
    more = rest[np.linspace(0, rest.size - 1, min(how_many - first.size, rest.size)).astype(int)] if rest.size else rest
    return np.sort(np.concatenate([first, np.unique(more)]))


def _row(c: wc.Classified, i: int) -> dict[str, Any]:
    key_name = "object_key" if c.kind == "misses" else "prediction_key"
    fi = c.frame_index[i]
    ft = c.frame_time_ns[i]
    return {"recording_key": str(c.recording[i]), "frame_key": str(c.frame_key[i]), "frame_index": int(fi) if np.isfinite(fi) else None,
            "frame_time_ns": int(ft) if np.isfinite(ft) else None, key_name: str(c.key[i]), "class": c.cls[i], "distance_m": _round(float(c.distance[i]), 1),
            "score": _round(float(c.score[i]), 3), "why": str(c.cause[i]), "detail": c.detail(i)}


def summarize(c: wc.Classified, limits: Mapping[str, float], *, all_causes: bool = False) -> dict[str, Any]:
    """Counts per cause for the rows of the selection, the share among all rows of the same classes, groups, owners and examples."""
    ids = cfg.MISS_IDS if c.kind == "misses" else cfg.FALSE_IDS
    inside = c.who == 1
    total = int(inside.sum())
    classes = sorted({str(x) for x in c.cls.tolist() if x is not None})
    base_n = {k: int((c.cls == k).sum()) for k in classes}
    base = {(k, i): int(((c.cls == k) & (c.cause == i)).sum()) for k in classes for i in ids}
    mix = {k: int((inside & (c.cls == k)).sum()) for k in classes}
    causes: list[dict[str, Any]] = []
    for step, cid in enumerate(ids, 1):
        mask = inside & (c.cause == cid)
        n = int(mask.sum())
        if not n and not all_causes:
            continue
        expect = sum(mix[k] / total * base[(k, cid)] / base_n[k] for k in classes if total and base_n[k]) if total else None
        share = n / total if total else None
        meta = cfg.BY_ID[cid]
        idx = np.flatnonzero(mask)
        causes.append({"id": cid, "step": step, "title": meta.title, "area": meta.area, "coarse": meta.coarse or None, "n": n, "share": _round(share),
                       "recordings": int(np.unique(c.recording[idx]).size) if n else 0, "share_all_same_class": _round(expect),
                       "ratio": _round(share / expect, 2) if share is not None and expect else None, "next": meta.next,
                       "examples": [_row(c, int(i)) for i in _spread(idx, c.recording, int(limits["examples"]))]})
    causes.sort(key=lambda x: (-x["n"], x["step"]))
    areas = [{"area": a, "title": cfg.AREAS[a][0], "n": sum(x["n"] for x in causes if x["area"] == a)} for a in cfg.AREAS]
    for a in areas:
        a["share"] = _round(a["n"] / total) if total else None
    out: dict[str, Any] = {"total": total, "unknown": int((c.who == -1).sum()), "outside": int((c.who == 0).sum()), "all": c.n, "causes": causes,
                           "areas": [a for a in areas if a["n"]], "classes": {k: mix[k] for k in classes if mix[k]}}
    if c.kind == "misses":
        out["groups"] = [{"id": g, "title": t, "n": sum(x["n"] for x in causes if x["coarse"] == g), "share": _round(sum(x["n"] for x in causes if x["coarse"] == g) / total) if total else None,
                          "causes": [x["id"] for x in causes if x["coarse"] == g]} for g, t in cfg.COARSE.items()]
    return out


def _counts(c: wc.Classified) -> dict[str, int]:
    inside = c.who == 1
    return {i: int((inside & (c.cause == i)).sum()) for i in (cfg.MISS_IDS if c.kind == "misses" else cfg.FALSE_IDS)}


def _compare(a: wc.Classified, b: wc.Classified) -> dict[str, Any]:
    ca, cb = _counts(a), _counts(b)
    rows = [{"id": i, "title": cfg.BY_ID[i].title, "area": cfg.BY_ID[i].area, "a": ca[i], "b": cb[i], "change": cb[i] - ca[i]} for i in ca if ca[i] or cb[i]]
    rows.sort(key=lambda r: (-abs(r["change"]), r["id"]))
    return {"total_a": int((a.who == 1).sum()), "total_b": int((b.who == 1).sum()), "causes": rows}


# ------------------------------------------------------------------------------------------------------------------------ the list
def _list(c: wc.Classified, list_id: str, limit: int) -> dict[str, Any]:
    if list_id in cfg.COARSE:
        want = {x.id for x in cfg.CAUSES if x.coarse == list_id}
    elif list_id in LIST_ALL:
        want = {x.id for x in cfg.CAUSES if x.kind == list_id}
    else:
        want = {list_id}
    idx = np.flatnonzero((c.who == 1) & np.isin(c.cause, sorted(want)))
    shown = idx[:limit]
    return {"id": list_id, "kind": c.kind, "total": int(idx.size), "truncated": bool(idx.size > shown.size), "rows": [_row(c, int(i)) for i in shown.tolist()]}


# ------------------------------------------------------------------------------------------------------------------------- main
def _run_info(r: Run) -> dict[str, Any]:
    return {"index": r.index, "run_name": r.run_name, "run_id": r.run_id, "match_set_id": r.match_set_id, "dataset_version": r.dataset_version,
            "lowest_stored_score": r.lowest_stored, "recordings": len(r.recordings())}


def _label_kinds(run: Run) -> list[str | None]:
    if "label_kind" not in run.views.columns["label_v"]:
        return [None]
    rows = run.con.execute("SELECT l.label_kind, count(*) c FROM ws_pairs p JOIN label_v l ON l.object_key = p.object_key AND l.kind = 'object' "
                           "GROUP BY 1 ORDER BY c DESC, 1").fetchall()
    return [r[0] for r in rows] or [None]


def compute(store: str, *, names: Sequence[str] = (), where: Sequence[str] = (), files: Sequence[str] = (), filters_dirs: Sequence[str] = (),
            runs: Sequence[str] = (), kind: str = "both", score: float | None = None, distance: float = 2.0, label_kind: str | None = None,
            limits_file: str | None = None, list_id: str | None = None, list_limit: int = 200, opened: Sequence[Run] | None = None,
            by_class: bool = False, slices_file: str | None = None, slices: Sequence[tuple[str, str]] = (),
            sensor_set: str | None = None) -> dict[str, Any]:
    """Why the objects of a selection were missed and why boxes are false, for one run (two: also the change per cause).

    The selection is the one of ``metrics`` (``names``, ``where``, ``files``, ``filters_dirs``; nothing: everything). ``score``,
    ``distance`` as in ``metrics``. ``list_id``: also list the objects (or boxes) of one cause, one coarse group, or ``misses`` / ``false``.
    ``opened``: runs already open (tests). ``by_class`` / ``slices_file`` / ``slices``: besides the answer for the selection, one answer for each class and
    for each (name, condition) on top of the selection, all from ONE calculation (one run only): ``out["slices"]``. ``sensor_set``: a set name, ``own`` or
    ``as-built``. One run: the choice of the objects and the causes. Two runs: only the choice (default the first run's set); every run is explained
    with its own set."""
    began = time.monotonic()
    if kind not in KINDS:
        raise UsageError(f"--kind: one of {', '.join(KINDS)}")
    if len(runs) > 2:
        raise UsageError("--run: give one run, or two to compare")
    if score is not None and not 0.0 <= score <= 1.0:
        raise UsageError("--score is a number from 0 to 1")
    if list_id is not None and list_id not in list_ids():
        raise UsageError(f"--list: choose one of {', '.join(list_ids())}")
    limits, classes = cfg.load(limits_file)
    parts = _parts(names, where, files, filters_dirs)
    if any(p.kind == sel.SELECT for p in parts):
        raise UsageError("a complete SELECT is a table, not a selection: use a condition")
    opened = list(opened) if opened is not None else [open_run(store, resolve_match_set(store, r) if r is not None else None, k, sensor_set)
                                                                      for k, r in enumerate(runs or [None])]
    if len(opened) == 2 and opened[0].dataset_version != opened[1].dataset_version:
        raise UsageError("the two runs were matched to different dataset versions; only runs of the same dataset version can be compared"
                         "; the one matched to older scene facts must be matched again (no GPU: `match --run RUN`)")
    cut = max(r.lowest_stored for r in opened)
    for r in opened:
        if score is not None and score < r.lowest_stored - 1e-12:
            raise UsageError(f"--score {score:g} is below the lowest score the run stored ({r.lowest_stored:g}): boxes under it were never saved")
    messages: list[dict[str, str]] = []
    first = opened[0]
    picked = pick_set(opened, sensor_set)
    for r in opened:
        r.prepare([sel.bind(r.con, p, r.views) for p in parts])
    boxes_ok = first.box_defined and all(r.box_defined for r in opened)
    want_false = kind in ("false", "both") and boxes_ok
    if kind in ("false", "both") and not boxes_ok:
        messages.append({"level": "note", "text": sel.explain_label_only(first.bound).replace("precision not defined", "false boxes not defined")})
    chosen: str | None = label_kind
    camera_ok: list[tuple[bool, bool]] = []
    picked.show_own()  # the objects are chosen (``prepare``); from here on every run shows what its own sensors could see
    for r in opened:
        seen, unseen, note = wc.camera_state(r)
        camera_ok.append((seen, unseen))
        if note:
            messages.append({"level": "warning", "text": note})
    # two runs: the frames both evaluated, the limits of the FIRST run for both, the boxes both models can have (as ``metrics`` counts them)
    frames_keep: set[str] | None = None
    outside: list[set[str]] = [set(), set()]
    if len(opened) == 2:
        fa, fb = opened[0].evaluated_frames(), opened[1].evaluated_frames()
        frames_keep = fa & fb
        if fa != fb:
            messages.append({"level": "warning", "text": f"the runs did not evaluate the same frames (A {len(fa)}, B {len(fb)}, both {len(frames_keep)}); only the common frames count"})
        outside = outside_shared(opened)
    spec = first.limit_spec()
    left_out = [0, 0]
    pair_sets: list[np.ndarray] = []
    answers: list[dict[str, Any]] = []
    misses: list[wc.Classified] = []
    falses: list[wc.Classified | None] = []
    for k, r in enumerate(opened):
        rule = r.rule_for(distance, False)
        if rule is None:
            raise UsageError(f"this match set has no rule with {distance:g} m (it has: {', '.join(f'{d:g}' for d in r.distances())})")
        _pairs(r, rule, score, cut, spec if len(opened) == 2 else None, frames_keep)
        if r is first:
            kinds = _label_kinds(r)
            if label_kind is not None and label_kind not in [k for k in kinds if k is not None]:
                raise UsageError(f"there are no {label_kind} labels in this run (it has: {', '.join(str(k) for k in kinds if k) or 'none'})")
            chosen = label_kind if label_kind is not None else kinds[0]
            if len([k for k in kinds if k is not None]) > 1:
                messages.append({"level": "note", "text": f"the labels are of two kinds ({', '.join(str(k) for k in kinds)}); manual and automatic labels are never mixed, "
                                                          f"so this answer uses {chosen} labels" + ("" if label_kind else ". Choose with --label-kind")})
        pair_sets.append(np.unique(np.asarray([x[0] for x in r.con.execute("SELECT DISTINCT object_key FROM ws_pairs WHERE object_key IS NOT NULL").fetchall()], dtype=str)))
        misses.append(wc.classify_misses(r, "ws_pairs", wc.limits_of(r, limits), classes, selection=True, label_kind=chosen, camera_known=camera_ok[k][0], unseen_known=camera_ok[k][1]))
        fc = wc.classify_false(r, "ws_pairs", limits, selection=True, label_kind=chosen, cut=cut) if want_false else None
        if fc is not None and outside[k]:
            gone = np.isin(fc.key.astype(str), np.array(sorted(outside[k]), dtype=str))
            left_out[k] = int((gone & (fc.who == 1)).sum())
            fc = wc._take(fc, ~gone)
        falses.append(fc)
    if len(opened) == 2:
        common = np.intersect1d(pair_sets[0], pair_sets[1])
        if common.size == 0:
            raise UsageError("the two runs have no labels in common")
        messages.append({"level": "note", "text": f"two runs: the misses are counted on the {common.size} labels both support; B minus A"})
        if any(left_out):
            messages.append({"level": "note", "text": f"boxes outside the range or the classes both models support are no false boxes: {left_out[0]} of A and {left_out[1]} of B "
                                                      "were left out (the other model could not have found anything there)"})
        misses = [_restrict(m, common) for m in misses]
    for r, m, f in zip(opened, misses, falses, strict=True):
        a: dict[str, Any] = {"run": r.index, "run_name": r.run_name, "label_kind": chosen}
        a["misses"] = summarize(m, limits) if kind in ("misses", "both") else None
        a["false"] = summarize(f, limits) if f is not None else None
        answers.append(a)
    if want_false and not wc.have_box_points(first):
        messages.append({"level": "note", "text": "the points inside predicted boxes are not stored (needs points in the box): false boxes that no check explains stay "
                                                  "\"cannot be said\", and \"on something real without a label\" is not told yet"})
    out: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "kind": "why", "store": store, "runs": [_run_info(r) for r in opened],
                           "selection": {"kind": sel.CONDITION, "parts": [p.describe() for p in parts]},
                           "settings": {"score": score, "distance_m": distance, "label_kind": chosen, "kind": kind, "limits": limits,
                                        "classes": {k: dict(v) for k, v in classes.items()}},
                           "answers": answers, "catalogue": cfg.catalogue(), "areas": {k: {"title": t, "meaning": m} for k, (t, m) in cfg.AREAS.items()},
                           "coarse": dict(cfg.COARSE), "compare": None, "list": None, "messages": messages,
                           "sensor_set": picked.describe(), "border": BORDER_TEXT}
    if len(opened) == 2:
        out["compare"] = {"misses": _compare(misses[0], misses[1]) if kind != "false" else None,
                          "false": _compare(falses[0], falses[1]) if want_false and falses[0] is not None and falses[1] is not None else None}
    if (by_class or slices_file or slices) and len(opened) == 1:
        out["slices"] = _slices(first, parts, misses[0], falses[0], limits, kind, by_class, [*_read_slices(slices_file), *slices])
    elif by_class or slices_file or slices:
        raise UsageError("--by-class and --slices-file work for one run")
    if list_id is not None:
        src = misses[0] if (list_id in cfg.COARSE or list_id == "misses" or (list_id in cfg.BY_ID and cfg.BY_ID[list_id].kind == "misses")) else falses[0]
        if src is None:
            raise UsageError(f"--list {list_id}: false boxes are not defined for this selection")
        out["list"] = _list(src, list_id, list_limit)
    out["seconds"] = round(time.monotonic() - began, 2)
    return _plain(out)


def _read_slices(path: str | None) -> list[tuple[str, str]]:
    if not path:
        return []
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        return [(str(x["name"]), str(x["condition"])) for x in doc]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise UsageError(f"--slices-file: '{path}' must be a JSON list of {{\"name\": ..., \"condition\": ...}}: {exc}") from exc


def _who(run: Run, kind: str, keys: np.ndarray) -> np.ndarray:
    """Membership of the rows in the selection that is prepared on ``run`` now: 1 inside, 0 outside, -1 unknown."""
    table, col = ("sel_l", "object_key") if kind == "misses" else ("sel_b", "prediction_key")
    got = {str(k): (-1 if w is None else int(bool(w))) for k, w in run.con.execute(f"SELECT {col}, who FROM {table}").fetchall()}
    return np.asarray([got.get(str(k), 0) for k in keys.tolist()], dtype=np.int8)


def _slices(run: Run, parts: Sequence[Any], m: wc.Classified, f: wc.Classified | None, limits: Mapping[str, float], kind: str, by_class: bool,
            given: list[tuple[str, str]]) -> list[dict[str, Any]]:
    """The answer of each slice: the rows are classified once, only their membership changes (the selection AND the slice)."""
    todo = list(given)
    if by_class:
        names = sorted({str(x) for c in (m, f) if c is not None for x in c.cls.tolist() if x is not None})
        todo = [(n, "class = '" + n.replace("'", "''") + "'") for n in names] + todo
    out: list[dict[str, Any]] = []
    for name, cond in todo:
        bound = [sel.bind(run.con, p, run.views) for p in [*parts, *_parts((), [cond], (), ())]]
        run.prepare(bound)
        ms = replace(m, who=_who(run, "misses", m.key))
        fs = replace(f, who=_who(run, "false", f.key)) if f is not None and run.box_defined else None
        out.append({"name": name, "condition": cond, "misses": summarize(ms, limits) if kind in ("misses", "both") else None,
                    "false": summarize(fs, limits) if fs is not None else None})
    return out


def _restrict(c: wc.Classified, keys: np.ndarray) -> wc.Classified:
    keep = np.isin(c.key.astype(str), keys)
    return wc._take(c, keep)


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
