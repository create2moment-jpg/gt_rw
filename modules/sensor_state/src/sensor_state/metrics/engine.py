"""``metrics``: one function that takes a store and a selection and returns the answer as a plain dictionary (METRICS.md).

``compute`` is the JSON of the command; :func:`sensor_state.metrics.render.render_text` writes the same answer for people.
Match first, select afterwards: the pairs of the match set are used as they are; the selection only decides what is counted.
The label decides for TP and FN, the box decides for FP, pairs across the edge of the selection are shown beside the result,
and everything unknown is in a range "if unknown counted". Two runs are compared on the frames both evaluated, the labels both
support, cut at the higher of their two lowest stored scores, at the same score limit and at equal false boxes.
"""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from sensor_state.core.errors import UsageError
from sensor_state.metrics import numbers as nb
from sensor_state.metrics import selection as sel
from sensor_state.metrics.rows import Run, band_names, has_match_set, open_facts, open_runs, outside_shared, pick_set
from sensor_state.questions import ask, stats
from sensor_state.questions.eval_range import NOT_COUNTED, said
from sensor_state.sets import describe
from sensor_state.store import Location, catalog_entries, newest_match, open_existing

SCHEMA_VERSION = "1"
LIST_KINDS = ("misses", "false", "hits", "edge")
HIGHER_IS_BETTER = {"recall": True, "precision": True, "f1": True, "fp": False, "fp_per_100_frames": False, "ap": True,
                    "position_error_m": False, "heading_error_deg": False, "velocity_error_m_s": False}


# ----------------------------------------------------------------------------------------------------------------- run names
def resolve_match_set(store: str | Location, text: str | None) -> str | None:
    """A match set id from a run name, a run id, a match set id, or the start of an id; of a run :func:`newest_match`. None: the newest match set.
    A name that fits several runs is refused with the list."""
    if text is None:
        return None
    loc = open_existing(store)
    matches = catalog_entries(loc, "match")
    runs = {e["id"]: e for e in catalog_entries(loc, "run")}
    if any(m["id"] == text for m in matches):
        return text
    if (exact := newest_match(loc, {text})) is not None:
        return exact
    named = {rid for rid, e in runs.items() if e.get("run_name") == text}
    if len(named) > 1:
        listing = "; ".join(f"{rid[:12]} ({str(runs[rid].get('created_utc', ''))[:19]})" for rid in sorted(named))
        raise UsageError(f"the name '{text}' fits {len(named)} runs: {listing}. Give the id or the start of it with --run")
    ids = named or {rid for rid in runs if rid.startswith(text)}
    by_match = {m["id"] for m in matches if m["id"].startswith(text)}
    if len(ids) == 1:
        if (found := newest_match(loc, ids)) is not None:
            return found
        raise UsageError(f"run '{text}' has no match set yet: use match first")
    if len(by_match) == 1:
        return next(iter(by_match))
    if len(ids) > 1 or len(by_match) > 1:
        raise UsageError(f"'{text}' fits more than one run or match set; give more of the id")
    have = sorted({str(e.get("run_name")) for e in runs.values() if e.get("run_name")})
    raise UsageError(f"there is no run or match set '{text}'" + (f"; run names: {', '.join(have)}" if have else ""))


# --------------------------------------------------------------------------------------------------------------------- helpers
def match_command(store: str | Location, run: Run) -> str:
    """The ``match`` command that repairs a match set: the packaged rules (they have 0.5, 1, 2 and 4 m) and path facts for every
    stored box. With a rule file of your own, add ``--rules FILE``."""
    base = f" --base {store.links[0].root}" if isinstance(store, Location) and store.links else ""  # opened with a base the caller named
    return f"sensor-state match --store {store}{base} --run {run.run_id} --path-score-min {run.lowest_stored:g}"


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


def _msg(messages: list[dict[str, str]], level: str, text: str) -> None:
    if not any(m["text"] == text for m in messages):
        messages.append({"level": level, "text": text})


def _drop_outside(rows: nb.Rows, keys: set[str]) -> tuple[nb.Rows, int]:
    """Without the boxes that have no label and lie outside what both runs support (``rows.outside_shared``), and how many were left out."""
    if not keys:
        return rows, 0
    gone = rows.is_box & ~rows.is_label & _among(rows.prediction_key, keys)
    return rows.take(~gone), int(gone.sum())


def _among(keys: np.ndarray, wanted: set[str]) -> np.ndarray:
    return np.fromiter((k in wanted for k in keys), dtype=bool, count=keys.shape[0])


def _keep(rows: nb.Rows, frames: set[str] | None) -> nb.Rows:
    if frames is None:
        return rows
    return rows.take(_among(rows.frame_key, frames))


def operating_point(run: Run, distance: float, cut: float, *, score: float | None = None, any_class: bool = False) -> dict[str, Any]:
    """The match distance and the score limits that decide what counts. ``cut``: boxes under it do not count (the highest of the lowest stored scores)."""
    default, by_class = run.limit_spec()
    return {
        "score_limit": score if score is not None else max(default, cut), "score_given": score is not None,
        "score_by_class": {} if score is not None else {k: max(v, cut) for k, v in by_class.items()},
        "distance_m": distance, "any_class": any_class, "rule": run.rule_for(distance, any_class), "lowest_stored_score": run.lowest_stored, "cut_score": cut}


# ----------------------------------------------------------------------------------------------------------------- an answer
def _block(rows: nb.Rows, limit: np.ndarray | float | None, box_defined: bool, frames: int | None, n_rec: int, args: Mapping[str, Any]) -> dict[str, Any]:
    c = nb.count(rows, limit, box_defined=box_defined)
    r = nb.ratios(c)
    inside = rows.is_label & (rows.label_in == nb.IN)
    return {
        "counts": {**c.as_dict(), "recordings": int(np.unique(rows.recording[inside]).size)},
        "recall": r["recall"], "precision": r["precision"], "f1": r["f1"], "false_boxes": nb.false_boxes(c, frames),
        "edge": c.edge(), "unknown": {"labels": c.hu + c.mu, "false_boxes": c.fu if box_defined else None},
        "interval": _intervals(rows, limit, box_defined, n_rec, args),
    }


def _intervals(rows: nb.Rows, limit: np.ndarray | float | None, box_defined: bool, n_rec: int, args: Mapping[str, Any]) -> dict[str, Any]:
    return nb.intervals(nb.per_recording(rows, limit, n_rec, box_defined=box_defined), draws=args["draws"], seed=args["seed"])


def _groups(rows: nb.Rows, box_defined: bool, interval: Callable[[nb.Rows], dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """The counts of each group; ``interval``: also its interval, the same as in the answer for that group alone."""
    out = []
    for g in sorted({str(x) for x in rows.group.tolist()}):
        part = rows.take(rows.group == g)
        c = nb.count(part, None, box_defined=box_defined)
        r = nb.ratios(c)
        out.append({"group": g, "labels": c.labels, "tp": c.tp, "fn": c.fn, "fp": c.fp if box_defined else None,
                    "recall": r["recall"]["value"], "precision": r["precision"]["value"], "f1": r["f1"]["value"],
                    **({} if interval is None else {"interval": interval(part)})})
    return sorted(out, key=lambda x: (-x["labels"], x["group"]))


ApOf = Mapping[Any, Mapping[float, Mapping[str, Mapping[str, Any]]]]  # label kind -> distance -> ``numbers.ap_by_class``


def _no_ap(store: str | Location, run: Run, *, any_class: bool, with_ap: bool) -> dict[str, Any] | None:
    """The block that says why this question has no AP (None: it has one, so the rows of every AP distance are read)."""
    low = run.lowest_stored
    uses_path = any(b.uses_path_facts for b in run.bound)
    base: dict[str, Any] = {"available": False, "reason": "", "scores_from": low, "hint": ""}
    if not with_ap:
        return {**base, "reason": "AP was not asked for"}
    if any_class:
        return {**base, "reason": "AP is not given with --any-class: a box of another class would count as found"}
    if not run.box_defined:
        return {**base, "reason": sel.explain_label_only(run.bound).replace("precision not defined", "AP not defined")}
    pmin = run.match.get("path", {}).get("score_min")
    if uses_path and pmin is not None and float(pmin) > low + 1e-12:
        return {**base, "reason": f"boxes with a score under {float(pmin):g} have no lane or path facts in this match set, so false boxes "
                                   f"between {low:g} and {float(pmin):g} are missing and AP would be too high",
                "hint": match_command(store, run)}
    return None


def _ap_block(store: str | Location, run: Run, per_distance: Mapping[float, Mapping[str, Mapping[str, Any]]]) -> dict[str, Any]:
    summary = nb.ap_summary(per_distance)
    out: dict[str, Any] = {"available": True, "reason": "", "scores_from": run.lowest_stored, "hint": "", **summary}
    missing = [float(x) for x in summary["missing_distances"]]
    if missing:
        out["hint"] = match_command(store, run)
    ign = run.run.get("ignore_regions")
    if ign not in (None, "off"):
        out["comparable_with_project"] = False
        out["note"] = "ignore regions were not off for this run: not comparable with the project's AP"
    return out


def _empty_reason(scene_status: Sequence[Mapping[str, Any]]) -> str:
    if not scene_status:
        return "0 labels: the selection matches no label of an evaluated frame"
    return "0 labels: " + "; ".join(f"{s['recordings_true']} of {s['recordings']} recordings are {s['part']}, {s['recordings_unknown']} unknown"
                                    for s in scene_status)


def _answers(store: str | Location, run: Run, main: nb.Rows, ap: ApOf | None, recs: Sequence[str], *, args: Mapping[str, Any],
             frames_by_kind: Mapping[Any, int], scene_status: Sequence[Mapping[str, Any]], messages: list[dict[str, str]]) -> list[dict[str, Any]]:
    """One answer per label kind (manual and automatic labels are never mixed in one number). ``ap`` None: this question has no AP."""
    out = []
    for kind in _kinds(main):
        rows = _of_kind(main, kind)
        frames = sum(frames_by_kind.values()) if kind is None else frames_by_kind.get(kind, 0)
        block = _block(rows, None, run.box_defined, frames, len(recs), args)
        wrong = None if args["any_class"] else run.wrong_class(rows, args["distance"])
        block["detection"] = None if wrong is None else nb.detection(rows, *wrong, box_defined=run.box_defined)
        block.update({"run": run.index, "label_kind": kind, "rule": run.rule_for(args["distance"], args["any_class"]), "errors": nb.errors(rows),
                      "why_missed": {**nb.why_missed(rows), **({"class": None} if args["any_class"] else {})},
                      "ap": _ap_block(store, run, ap[kind]) if ap is not None else _no_ap(store, run, any_class=args["any_class"], with_ap=args["with_ap"])})
        if args["by"]:
            block["by"] = _groups(rows, run.box_defined, (lambda part: _intervals(part, None, run.box_defined, len(recs), args)) if args["group_intervals"] else None)
            if wrong is not None:
                for g in block["by"]:
                    of = rows.group.astype(str) == g["group"]
                    g["detection"] = nb.detection(rows.take(of), wrong[0][of], wrong[1][of], box_defined=run.box_defined)
            if args["by"] != "distance" and args["by"] not in run.views.columns["box_v"]:
                _msg(messages, "note", f"--by {args['by']}: boxes have no {args['by']}, so precision, F1 and false boxes are not given per group")
                for g in block["by"]:
                    g["fp"] = g["precision"] = g["f1"] = None
                    if "detection" in g:
                        g["detection"].update(boxes_on_nothing=None, on_object_share=None)
            block["ap"]["parts_add_up"] = False
        if args["detail"]:
            block["by_distance"] = _groups(rows.replace(group=band_names(rows.distance, args["bands"])), run.box_defined)
        if block["counts"]["labels"] == 0 and block["unknown"]["labels"] == 0:
            block["empty_reason"] = _empty_reason(scene_status)
        out.append(block)
    return out


# ------------------------------------------------------------------------------------------------------------------- lists
def _list(run: Run, rows: nb.Rows, kind: str, recs: Sequence[str], max_rows: int) -> dict[str, Any]:
    hit = nb.hits(rows)
    why = np.full(rows.n, "", dtype=object)
    inside_label = rows.is_label & (rows.label_in == nb.IN)
    if kind == "misses":
        mask = inside_label & ~hit
        why = np.where(rows.is_box, "score", np.where(rows.near_class, "class", np.where(rows.near_pos, "position", "nothing"))).astype(object)
    elif kind == "false":
        mask = ~rows.is_label & rows.is_box & (rows.score >= rows.limit) & (rows.box_in == nb.IN)
    elif kind == "hits":
        mask = inside_label & hit
    else:
        a = rows.is_label & hit & (rows.label_in == nb.IN) & (rows.box_in == nb.OUT)
        b = rows.is_label & hit & (rows.label_in == nb.OUT) & (rows.box_in == nb.IN)
        c = rows.is_label & hit & (rows.label_in == nb.UNKNOWN) & (rows.box_in == nb.IN)
        mask = a | b | c
        why = np.where(a, "found, box outside", np.where(b, "box inside, object outside", np.where(c, "box inside, object unknown", ""))).astype(object)
    idx = np.flatnonzero(mask)
    shown = idx[:max_rows]
    info = run.frame_info([str(rows.frame_key[i]) for i in shown])
    items = []
    for i in shown.tolist():
        fi, ft = info.get(str(rows.frame_key[i]), (None, None))
        item: dict[str, Any] = {
            "recording_key": recs[int(rows.recording[i])], "frame_key": str(rows.frame_key[i]), "frame_index": fi, "frame_time_ns": ft,
            "object_key": str(rows.object_key[i]) or None, "prediction_key": str(rows.prediction_key[i]) or None, "class": rows.cls[i],
            "distance_m": float(rows.distance[i]), "score": None if np.isnan(rows.score[i]) else float(rows.score[i]),
            "position_error_m": None if np.isnan(rows.pos_err[i]) else float(rows.pos_err[i])}
        if why[i]:
            item["why" if kind == "misses" else "edge"] = str(why[i])
        items.append(item)
    return {"kind": kind, "total": int(idx.size), "truncated": int(idx.size) > len(items), "rows": items}


# ------------------------------------------------------------------------------------------------------------------- compare
def _diff(a: float | None, b: float | None, key: str) -> dict[str, Any]:
    """B minus A. ``better`` follows the direction of the metric: lower is better for false boxes and errors."""
    higher = HIGHER_IS_BETTER[key]
    if a is None or b is None:
        return {"a": a, "b": b, "difference": None, "better": None, "higher_is_better": higher}
    d = b - a
    better = "equal" if abs(d) < 1e-12 else ("b" if (d > 0) == higher else "a")
    return {"a": a, "b": b, "difference": d, "better": better, "higher_is_better": higher}


def _row_metrics(rows: nb.Rows, limit: Any, box_defined: bool, frames: int | None) -> dict[str, Any]:
    c = nb.count(rows, limit, box_defined=box_defined)
    r = nb.ratios(c)
    fb = nb.false_boxes(c, frames)
    return {"counts": c.as_dict(), "recall": r["recall"]["value"], "precision": r["precision"]["value"], "f1": r["f1"]["value"],
            "fp": fb["value"], "fp_per_100_frames": fb["per_100_frames"]}


def _mean(v: Sequence[float | None]) -> float | None:
    return float(np.mean(v)) if v and all(x is not None for x in v) else None  # type: ignore[arg-type]


def _errors_of(rows: nb.Rows, keys: set[str], limit: Any) -> dict[str, float | None]:
    m = nb.hits(rows, limit) & (rows.label_in == nb.IN) & np.isin(rows.object_key.astype(str), np.array(sorted(keys), dtype=str))
    return {"position_error_m": nb.quantiles(rows.pos_err[m])["median"], "heading_error_deg": nb.quantiles(rows.yaw_err[m])["median"],
            "velocity_error_m_s": nb.quantiles(rows.vel_err[m])["median"]}


def _of_kind(rows: nb.Rows, kind: str | None) -> nb.Rows:
    return rows if kind is None else rows.take(rows.label_kind == kind)


def _compare(runs: Sequence[Run], mains: Sequence[nb.Rows], aps: Sequence[ApOf | None], n_rec: int, *, args: Mapping[str, Any],
             cut: float, scene: Sequence[sel.Bound], common: Mapping[str, Any], answers: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One comparison per label kind (manual and automatic labels are never mixed in one number), like ``relax``."""
    kinds = _kinds(mains[0])
    return [_compare_kind(runs, [_of_kind(m, k) for m in mains], [None if a is None else a[k] for a in aps], n_rec, args=args,
                          cut=cut, scene=scene, common=common, answers=answers, kind=k) for k in kinds]


def _compare_kind(runs: Sequence[Run], mains: Sequence[nb.Rows], aps: Sequence[Mapping[float, Mapping[str, Mapping[str, Any]]] | None], n_rec: int, *, args: Mapping[str, Any],
                  cut: float, scene: Sequence[sel.Bound], common: Mapping[str, Any], answers: Sequence[Mapping[str, Any]],
                  kind: str | None) -> dict[str, Any]:
    ra, rb = mains
    box_defined = runs[0].box_defined and runs[1].box_defined
    by_a, by_b = (r.count_frames(scene, common["frames_set"]) for r in runs)
    frames_a = (sum(by_a.values()) if kind is None else by_a.get(kind, 0)) or None
    frames_b = (sum(by_b.values()) if kind is None else by_b.get(kind, 0)) or None
    # the limit where B has no more false boxes than A on all common frames, without selection
    fp_a = int((~ra.is_label & ra.is_box & (ra.score >= ra.limit)).sum())
    t, reached = nb.equal_false_boxes_limit(nb.false_box_scores(rb), fp_a, cut)
    equal_note = "" if reached else (f"B has no more false boxes than A at its lowest stored score ({cut:g}); the limit needed lies below "
                                     "what B stored, so this row uses the lowest one")
    defs = (("same_limit", "same score limit", ra.limit, rb.limit, ""), ("equal_false_boxes", "equal false boxes", ra.limit, t, equal_note))

    def row(name: str, title: str, ra: nb.Rows, rb: nb.Rows, la: Any, lb: Any, note: str) -> dict[str, Any]:
        ma, mb = _row_metrics(ra, la, box_defined, frames_a), _row_metrics(rb, lb, box_defined, frames_b)
        return {
            "name": name, "title": title, "note": note, "a_limit": float(np.min(la)) if np.size(la) else None,
            "b_limit": float(np.min(lb)) if np.size(lb) else None, "a": ma, "b": mb,
            "difference": {k: _diff(ma[k], mb[k], k) for k in ("recall", "precision", "f1", "fp", "fp_per_100_frames")},
            "interval": nb.paired_intervals(nb.per_recording(ra, la, n_rec, box_defined=box_defined), nb.per_recording(rb, lb, n_rec, box_defined=box_defined),
                                            draws=args["draws"], seed=args["seed"])}

    rows_out = [row(name, title, ra, rb, la, lb, note) for name, title, la, lb, note in defs]
    by: list[dict[str, Any]] = []
    if args["detail"] and args["by"]:
        for g in sorted({str(x) for r in (ra, rb) for x in r.group.tolist()}):
            pa, pb = ra.take(ra.group == g), rb.take(rb.group == g)
            by.append({"group": g, **row("same_limit", "same score limit", pa, pb, pa.limit, pb.limit, "")})
    hit_a = set(ra.object_key[nb.hits(ra) & (ra.label_in == nb.IN)].tolist())
    hit_b = set(rb.object_key[nb.hits(rb) & (rb.label_in == nb.IN)].tolist())
    both = hit_a & hit_b
    ea, eb = _errors_of(ra, both, None), _errors_of(rb, both, None)
    # AP is compared only when each run gives one for this label kind; otherwise its reason and hint say why not
    blocks = [next((x["ap"] for x in answers if x["run"] == r.index and x["label_kind"] == kind), {"available": False}) for r in runs]
    ap: dict[str, Any] = {"available": False}
    if all(b.get("available") for b in blocks):
        sa, sb = (nb.ap_summary(a or {}) for a in aps)
        ds = [d for d in sa["distances"] if d in sb["distances"]]
        ap = {"available": True, "distances": ds, "scores_from": cut,
              "map_by_distance": {d: _diff(sa["map_by_distance"][d], sb["map_by_distance"][d], "ap") for d in ds},
              "map": _diff(_mean([sa["map_by_distance"][d] for d in ds]), _mean([sb["map_by_distance"][d] for d in ds]), "ap") if ds else None}
    else:
        bad = [(r.index, b) for r, b in zip(runs, blocks, strict=True) if not b.get("available")]
        ap = {"available": False, "reason": "; ".join(f"run {'AB'[i] if i < 2 else i}: {b.get('reason') or 'AP not available'}" for i, b in bad),
              "hint": next((b["hint"] for _, b in bad if b.get("hint")), "")}
    return {"a": runs[0].index, "b": runs[1].index, "common": {**{k: v for k, v in common.items() if k != "frames_set"}, "labels": int(ra.is_label.sum()),
                                  **({} if kind is None else {"frames": len({str(f) for f in ra.frame_key.tolist()} | {str(f) for f in rb.frame_key.tolist()})})}, "cut_score": cut,
            "label_kind": kind, "difference_is": "B minus A", "rows": rows_out, **({"by": by} if args["detail"] else {}), "ap": ap,
            "errors_on_common_hits": {"labels_hit_by_both": len(both), **{k: _diff(ea[k], eb[k], k) for k in ea}}}


# --------------------------------------------------------------------------------------------------------------------- relax
def _kinds(rows: nb.Rows) -> list[str | None]:
    kinds = sorted({str(k) for k in rows.label_kind[rows.is_label].tolist() if k is not None})
    return list(kinds) if len(kinds) > 1 else [None]


def _relax(store: str | Location, run: Run, lines: Mapping[Any, Mapping[float, Mapping[str, Any]]]) -> dict[str, Any]:
    """One table per label kind (manual and automatic labels are never mixed in one number). ``lines``: label kind -> distance -> ``numbers.relax_row``."""
    missing = [d for d in nb.AP_DISTANCES if any(d not in of for of in lines.values())]
    tables = [{"label_kind": kind, "rows": [{"distance_m": d, "available": True, "rule": run.rule_for(d), **of[d]} if d in of else {"distance_m": d, "available": False}
                                            for d in nb.AP_DISTANCES]} for kind, of in lines.items()]
    return {"tables": tables, "missing_distances": missing, "hint": match_command(store, run) if missing else ""}


# ---------------------------------------------------------------------------------------------------------------------- main
DEFAULT_TIMEOUT_S = 300.0


def compute(store: str | Location, *args: Any, timeout_s: float | None = DEFAULT_TIMEOUT_S, **kw: Any) -> dict[str, Any]:
    """:func:`_compute` with a time limit: after ``timeout_s`` seconds (None or 0: no limit) the running DuckDB queries are interrupted
    and a usage error says so (a query that runs long is mostly a selection that is too wide or a very large store)."""
    if not timeout_s or timeout_s <= 0:
        return _compute(store, *args, **kw)
    watch: list[Run] = []
    fired = threading.Event()

    def stop() -> None:
        fired.set()
        for r in list(watch):
            r.con.interrupt()

    timer = threading.Timer(float(timeout_s), stop)
    timer.daemon = True
    timer.start()
    try:
        return _compute(store, *args, **kw, _watch=watch)
    except UsageError:
        raise
    except Exception as exc:
        if fired.is_set():
            raise UsageError(f"stopped after {timeout_s:g} s (--timeout): make the selection narrower or give more time") from exc
        raise
    finally:
        timer.cancel()


def _parts(names: Sequence[str], where: Sequence[str], files: Sequence[str | Path], dirs: Sequence[str | Path]) -> list[sel.Selection]:
    parts = [sel.load_named(n, dirs) for n in names]
    for f in files:
        p = Path(f)
        if not p.is_file():
            raise UsageError(f"the selection file '{f}' does not exist")
        parts.append(sel.parse_file(p.read_text(encoding="utf-8"), p.stem, "file"))
    return parts + [sel.from_where(w) for w in where]


def _facts_select(store: str | Location, parts: Sequence[sel.Selection], select_limit: int, sensor_set: str | None) -> dict[str, Any]:
    """A complete SELECT on a store WITHOUT a run: it reads ``label_v`` / ``frame_v`` (facts and scene); ``match_v`` and ``box_v`` do not exist."""
    facts = open_facts(store, sensor_set=sensor_set)
    text = parts[0].text
    if sel.mentions(text, ("match_v", "box_v", "match", "prediction", "run_frame")):
        raise UsageError("this query reads matches or boxes of a run, and the store has none: add a run and match it first "
                         "(python -m sensor_state add-run / match); queries on facts alone (label_v, frame_v, recording) run without")
    table = {**sel.run_select(facts.con, text, select_limit, facts.sensor), "title": parts[0].title, "purpose": parts[0].purpose, "read": parts[0].read}
    return _plain({"schema_version": SCHEMA_VERSION, "kind": "table", "store": str(store), "runs": [],
                   "selection": {"kind": sel.SELECT, "parts": [p.describe() for p in parts]}, "table": table,
                   "sensor_set": describe([facts.sensor], facts.sensor.current),
                   "messages": [{"level": "note", "text": "this store has no run: the SELECT ran on the facts only (label_v, frame_v)"},
                                *({"level": "note", "text": n} for n in facts.notes)]})


def _create_match_v(run: Run, rule: str, limit: float | None, cut: float) -> None:
    """The view ``match_v`` for complete SELECTs: the pairs of one rule with class, distance, track and ``hit`` at the score limit."""
    default, by_class = run.limit_spec()
    if limit is not None:
        lim = repr(float(limit))
    else:
        cases = " ".join("WHEN '" + c.replace("'", "''") + f"' THEN {max(v, cut)!r}" for c, v in by_class.items())
        lim = f"CASE coalesce(l.class, b.class) {cases} ELSE {max(default, cut)!r} END" if cases else repr(max(default, cut))
    run.con.execute(
        "CREATE OR REPLACE VIEW match_v AS SELECT m.*, coalesce(l.class, b.class) AS class, coalesce(l.distance_m, b.distance_m) AS distance_m, "
        "l.track_key AS track_key, l.frame_time_ns AS frame_time_ns, "
        f"(m.object_key IS NOT NULL AND m.prediction_key IS NOT NULL AND m.score >= {lim}) AS hit "
        "FROM match m LEFT JOIN label_v l ON l.object_key = m.object_key AND l.kind = 'object' "
        "LEFT JOIN box_v b ON b.prediction_key = m.prediction_key "
        f"WHERE m.rule_id = '{rule.replace(chr(39), chr(39) * 2)}' AND m.result NOT IN {NOT_COUNTED}")


def _run_info(r: Run) -> dict[str, Any]:
    return {"index": r.index, "run_name": r.run_name, "run_id": r.run_id, "match_set_id": r.match_set_id, "dataset_version": r.dataset_version,
            "lowest_stored_score": r.lowest_stored, "recordings": len(r.recordings()), "distances": r.distances(), "rules": sorted(r.rules),
            "evaluation_range": r.ranges.info(r.main_rule()), "ignore_areas": r.ranges.in_areas(r.main_rule()), "problems": [*r.run.get("problems", []), *r.match.get("problems", [])]}


def range_messages(opened: Sequence[Run]) -> list[dict[str, str]]:
    """Which evaluation range the numbers of the runs follow (DR-45)."""
    return [{"level": level, "text": text} for level, text in said([r.ranges for r in opened], [r.main_rule() for r in opened])]


def _run_messages(r: Run, two: bool, messages: list[dict[str, str]]) -> None:
    who = f"run {'AB'[r.index]}: " if two else ""
    problems = [*r.run.get("problems", []), *r.match.get("problems", [])]
    failed = [p for p in problems if p.get("code") == "RECORDING_FAILED"]
    if failed:
        _msg(messages, "warning", f"{who}{len(failed)} recordings failed and are not in the numbers: " + "; ".join(str(p.get("where", "")) for p in failed[:5]))
    for p in [p for p in problems if p not in failed][:5]:
        _msg(messages, "note", f"{who}{p.get('code', '')}: {p.get('text', '')}")
    total = int(r.con.execute("SELECT count(*) FROM recording").fetchall()[0][0])
    n = len(r.recordings())
    if n < total:
        _msg(messages, "note", f"{who}{total - n} of {total} recordings of the dataset version are not in this run: their labels are not counted as misses")
    for n_ in r.notes:
        _msg(messages, "note", n_)


def _compute(store: str | Location, *, names: Sequence[str] = (), where: Sequence[str] = (), files: Sequence[str | Path] = (),
            filters_dirs: Sequence[str | Path] = (), runs: Sequence[str] = (), score: float | None = None, distance: float = 2.0,
            any_class: bool = False, by: str | None = None, relax: bool = False, list_kind: str | None = None, list_limit: int = 200,
            bands: Sequence[float] = ask.DEFAULT_BANDS, draws: int = stats.DRAWS, seed: int = stats.SEED, select_limit: int = 1000,
            opened: Sequence[Run] | None = None, sensor_set: str | None = None, detail: bool = False, group_intervals: bool | None = None, with_ap: bool = True, _watch: list[Run] | None = None) -> dict[str, Any]:
    """The metrics of a selection, as a plain dictionary (the JSON of the command).

    ``names``: named filters; ``where``: condition texts; ``files``: selection files (conditions, or one complete SELECT); all
    parts are joined with AND. ``runs``: one or two run names or ids (two: compared, the difference is B minus A; default: the
    newest match set). ``score``: one score limit for P, R, F1 and FP (default: the release rule). ``distance``: the match distance
    in m (the match set must have the rule: 0.5, 1, 2 or 4). ``by``: ``class``, ``distance``, ``recording`` or any column.
    ``list_kind``: misses, false, hits or edge. ``opened``: runs already opened (tests, or a host that keeps connections) instead of
    opening ``runs`` from the store. ``sensor_set``: which sensor set the facts follow (a name, ``own``, ``as-built``; two runs: one set
    chooses the objects of both, by default the first run's). ``detail`` (for the report; not in the command): the rows are read once and also give the
    interval of every group, the distance bands (``by_distance``), every group of a comparison (``by``) and how many counted labels are of which kind
    (``label_kinds``). ``group_intervals=False``: ``detail`` without the interval of every group. ``with_ap=False``: no AP, so only one match distance is read (with ``relax`` all of them). Usage errors raise :class:`UsageError` with a message for people."""
    if score is not None and not 0.0 <= float(score) <= 1.0:
        raise UsageError("--score is a number from 0 to 1")
    if list_kind is not None and list_kind not in LIST_KINDS:
        raise UsageError(f"--list: choose one of {', '.join(LIST_KINDS)}")
    if len(runs) > 2:
        raise UsageError("--run: give one run, or two to compare")
    if draws < 100:
        raise UsageError("draws: at least 100")
    if any_class and relax:
        raise UsageError("--relax needs matches that use the class; it cannot be combined with --any-class")
    parts = _parts(names, where, files, filters_dirs)
    complete = [p for p in parts if p.kind == sel.SELECT]
    if complete and len(parts) > 1:
        raise UsageError("a complete SELECT stands alone: it cannot be combined with other parts")
    if complete and (len(runs) > 1 or (opened is not None and len(opened) > 1)):
        raise UsageError("a complete SELECT runs on one run")
    if complete and opened is None and not runs and not has_match_set(store):
        return _facts_select(store, parts, select_limit, sensor_set)
    opened = list(opened) if opened is not None else open_runs(store, [resolve_match_set(store, r) for r in runs or [None]], sensor_set)
    if _watch is not None:
        _watch.extend(opened)
    if len(opened) == 2 and opened[0].dataset_version != opened[1].dataset_version:
        raise UsageError("the two runs were matched to different dataset versions; only runs of the same dataset version can be compared"
                         "; the one matched to older scene facts must be matched again (no GPU: `match --run RUN`)")
    picked = pick_set(opened, sensor_set)
    args: dict[str, Any] = {"score": score, "distance": float(distance), "any_class": any_class, "by": by or "", "bands": tuple(bands),
                            "draws": draws, "seed": seed, "detail": detail, "with_ap": with_ap, "group_intervals": detail if group_intervals is None else group_intervals}
    messages: list[dict[str, str]] = range_messages(opened)
    first = opened[0]
    for r in opened:
        _run_messages(r, len(opened) == 2, messages)
    result: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "kind": "table" if complete else "metrics", "store": str(store),
                              "runs": [_run_info(r) for r in opened],
                              "selection": {"kind": sel.SELECT if complete else sel.CONDITION, "parts": [p.describe() for p in parts]}}
    for r in opened:
        if score is not None and score < r.lowest_stored - 1e-12:
            raise UsageError(f"--score {score:g} is below the lowest score the run stored ({r.lowest_stored:g}): boxes under it were never saved")
    cut = max(r.lowest_stored for r in opened)
    if complete:
        rule = first.rule_for(args["distance"], any_class)
        if rule is None:
            raise UsageError(f"this match set has no rule with {args['distance']:g} m: {match_command(store, first)}")
        _create_match_v(first, rule, score, cut)
        result["table"] = {**sel.run_select(first.con, complete[0].text, select_limit, first.sensor), "title": complete[0].title,
                           "purpose": complete[0].purpose, "read": complete[0].read}
        result["sensor_set"] = picked.describe()
        result["messages"] = messages
        return _plain(result)

    # ---- conditions
    if args["by"] and args["by"] != "distance" and args["by"] not in first.views.columns["label_v"]:
        near = sel.closest(args["by"], first.views)
        raise UsageError(f"--by {args['by']}: unknown column" + (f"; closest: {', '.join(near)}" if near else ""))
    if any_class and (args["by"] == "class" or any(sel.mentions(p.text, ("class",)) for p in parts)):
        raise UsageError("--any-class cannot be combined with a selection on class or --by class: a box of another class would count as found")
    for r in opened:
        r.prepare([sel.bind(r.con, p, r.views) for p in parts], args["by"])
    bound = first.bound
    for r in opened:
        for text in r.second_notes(r.bound):
            _msg(messages, "note", text)
    scene = [b for b in bound if b.fact_kind == sel.SCENE]
    for b in bound:
        if b.mixes_scene:
            _msg(messages, "note", f"'{b.part.label}' mixes scene and object facts: it does not reduce the frames for 'per 100 frames'; "
                                   "give scene conditions as their own part")
    if not first.box_defined:
        _msg(messages, "note", sel.explain_label_only(bound))
    if len(opened) == 2 and opened[0].box_defined != opened[1].box_defined:
        _msg(messages, "note", "a fact of the selection exists for boxes in one run and not in the other: precision is not compared")
    recs = sorted({k for r in opened for k in r.recordings()})
    rec_index = {k: i for i, k in enumerate(recs)}
    lows = [r.lowest_stored for r in opened]
    if len(opened) == 2 and abs(lows[0] - lows[1]) > 1e-12:
        _msg(messages, "note", f"the runs stored scores from {lows[0]:g} and {lows[1]:g}: both are cut at {cut:g} (the higher one)")
    frames_keep: set[str] | None = None
    if len(opened) == 2:
        fa, fb = opened[0].evaluated_frames(), opened[1].evaluated_frames()
        frames_keep = fa & fb
        only_a, only_b = set(opened[0].recordings()) - set(opened[1].recordings()), set(opened[1].recordings()) - set(opened[0].recordings())
        if fa != fb:
            _msg(messages, "warning", f"the runs did not evaluate the same frames (A {len(fa)}, B {len(fb)}, both {len(frames_keep)}); only the common "
                                      f"frames count. Recordings only in A: {len(only_a)}, only in B: {len(only_b)}")
    spec = first.limit_spec()
    # boxes outside what both models support are no false boxes of the wider one (the labels there are not supported by the narrower one)
    outside = outside_shared(opened) if len(opened) == 2 else [set(), set()]
    left_out = [0, 0]
    both: set[str] | None = None  # two runs: the labels both support

    def read(ri: int, d: float) -> nb.Rows:
        """The rows of one run at one distance: what both runs evaluated and support."""
        rule = opened[ri].rule_for(d, any_class)
        assert rule is not None
        rows, gone = _drop_outside(_keep(opened[ri].fetch_rows(rule, rec_index, score, cut, args["bands"], spec, near=d == main), frames_keep), outside[ri])
        if d == main:
            left_out[ri] = gone
        return rows if both is None else rows.take(~rows.is_label | _among(rows.object_key, both))

    main = args["distance"]
    for r in opened:
        if r.rule_for(main, any_class) is None:
            have = ", ".join(f"{x:g}" for x in r.distances())
            raise UsageError(f"this match set has no rule with {main:g} m" + (" and any class" if any_class else "")
                             + f" (distances it has: {have}); to get it: {match_command(store, r)}")
    # The rows of one distance are large, so only those of the main distance are kept; of the others only what AP and --relax need. One run: the main
    # distance is read last, when the others are gone. Two runs: first, because its labels say which count. --relax: in order, each line needs the one before.
    mains: list[nb.Rows] = [read(ri, main) for ri in range(2)] if len(opened) == 2 else []
    if any(left_out):
        _msg(messages, "note", f"boxes outside the range or the classes both models support are no false boxes: {left_out[0]} of A and {left_out[1]} of B "
                               "were left out (the other model could not have found anything there)")
    common: dict[str, Any] = {}
    if len(opened) == 2:  # only labels both runs support
        sets = [set(m.object_key[m.is_label].tolist()) for m in mains]
        both = sets[0] & sets[1]
        if sets[0] != sets[1]:
            _msg(messages, "warning", f"{len(sets[0] ^ sets[1])} labels are supported by only one of the runs; they are left out")
        mains = [m.take(~m.is_label | _among(m.object_key, both)) for m in mains]
        common = {"frames": len(frames_keep or ()), "labels": len(both), "frames_set": frames_keep,
                  "recordings": len(set(opened[0].recordings()) & set(opened[1].recordings()))}
    aps: list[ApOf | None] = []
    relaxed: dict[Any, dict[float, dict[str, Any]]] = {}
    for ri, r in enumerate(opened):
        ap: dict[Any, dict[float, dict[str, dict[str, Any]]]] | None = {} if _no_ap(store, r, any_class=any_class, with_ap=with_ap) is None else None
        lines = relax and ri == 0
        distances = [d for d in sorted({*nb.AP_DISTANCES, main}) if d == main or ((ap is not None or lines) and r.rule_for(d, any_class) is not None)]
        if not lines:
            distances.sort(key=lambda d: d == main)
        previous: nb.Rows | None = None
        for d in distances:
            rows = mains[ri] if d == main and len(mains) > ri else read(ri, d)
            for kind in _kinds(rows) if ap is not None or lines else ():
                part = _of_kind(rows, kind)
                if ap is not None:
                    ap.setdefault(kind, {})[d] = nb.ap_by_class(part)
                if lines:
                    relaxed.setdefault(kind, {})
                if lines and d in nb.AP_DISTANCES:
                    relaxed[kind][d] = nb.relax_row(part, None if previous is None else _of_kind(previous, kind), None, box_defined=r.box_defined)
                del part
            if d == main and len(mains) <= ri:
                mains.append(rows)
            previous = rows if lines and d in nb.AP_DISTANCES else previous
            del rows  # before the next distance is read
        del previous
        aps.append(ap)
    answers: list[dict[str, Any]] = []
    for r, m, ap_of in zip(opened, mains, aps, strict=True):
        answers += _answers(store, r, m, ap_of, recs, args=args, frames_by_kind=r.count_frames(scene, frames_keep),
                            scene_status=r.scene_status(scene) if scene else [], messages=messages)
    for a in answers:
        if a.get("empty_reason"):
            _msg(messages, "note", a["empty_reason"])
        if a["unknown"]["labels"] and any(b.uses_path_facts for b in bound) and a["unknown"]["labels"] >= 0.2 * (a["counts"]["labels"] + a["unknown"]["labels"]):
            _msg(messages, "note", "many labels have no known lane here: the filter `near` (labels within 40 m) has fewer unknown lanes")
    result["operating_point"] = operating_point(first, args["distance"], cut, score=score, any_class=any_class)
    result["answers"] = answers
    if detail:
        m0 = mains[0]
        kinds = m0.label_kind[m0.is_label & (m0.label_in == nb.IN)].tolist()
        result["label_kinds"] = [{"kind": k, "labels": n} for k, n in sorted(Counter(kinds).items(), key=lambda x: (-x[1], x[0] is None, str(x[0])))]
    if len(opened) == 2:
        comparisons = _compare(opened, mains, aps, len(recs), args=args, cut=cut, scene=scene, common=common, answers=answers)
        result["comparisons"] = comparisons  # one per label kind
        if len(comparisons) == 1:
            result["comparison"] = comparisons[0]  # the same object, for readers that know only `comparison`
        else:
            _msg(messages, "warning", "the runs have manual and automatic labels: there is one comparison per label kind (`comparisons`); "
                                      "there is no single `comparison`")
    if relax:
        result["relax"] = _relax(store, first, relaxed)
    if list_kind:
        result["list"] = _list(first, mains[0], list_kind, recs, list_limit)
    result["scene"] = first.scene_status(scene) if scene else []
    result["sensor_set"] = picked.describe()
    result["messages"] = messages
    return _plain(result)
