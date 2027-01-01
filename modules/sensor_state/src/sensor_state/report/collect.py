"""The numbers of the page as plain data. The only file of the report that opens a store. Precision, recall and F1 come from ``metrics.engine.compute`` (the
function ``metrics.csv`` is made from; one call for this run, one for the pair), weak spots from ``metrics.weakspots``, causes from ``metrics.why``; only the coverage (how many frames and boxes)
is counted here."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

from sensor_state import __version__
from sensor_state.core.errors import AreasDiffer, Problem, RangesDiffer, UsageError
from sensor_state.core.redact import safe_error
from sensor_state.metrics import engine, weakspots
from sensor_state.metrics import why as why_mod
from sensor_state.metrics.rows import Run, open_run, pick_set
from sensor_state.questions import stats
from sensor_state.questions.eval_range import NOT_COUNTED
from sensor_state.report import shape
from sensor_state.report.deadline import Deadline
from sensor_state.sets.label import label_of, short_run
from sensor_state.store import Location, catalog_entries, open_existing, read_unit
from sensor_state.store.eval_range import comparable
from sensor_state.store.manifest import own_matches

DISTANCE_M = 2.0
LEVEL = 0.95
AUTO, NONE = "auto", "none"
TIMEOUT_S = 800.0  # of the whole page
OTHER_VERSION = "the two runs were matched to different dataset versions"
RANGES_DIFFER = ("the two models were matched within different evaluation ranges, so there is no comparison yet. Both must be matched within {within}: compare them in Metrics "
                 "and press the button there, or use `{commands}` (no GPU), then make the page again")
AREAS_DIFFER = ("one of the two models was matched before ignore areas were left out of every number, so there is no comparison yet: press \"Match again\" on the Scorecard, or use "
                "`match --run RUN` (no GPU), then make the page again")
NO_COMMON_FRAME = "the two models evaluated no common frame"


def _one(run: Run, sql: str) -> int:
    return int(run.con.execute(sql).fetchone()[0])  # type: ignore[index]


def _failed(run: Run) -> int:
    """How many recordings failed in the import or in the matching (a number only; the messages name them by the first characters of the key)."""
    told = {str(p.get("where", "")).split(" ")[-1][:12] for p in (*run.run.get("problems", []), *run.match.get("problems", [])) if p.get("code") == "RECORDING_FAILED"}
    return len(told | {str(k)[:12] for k in run.match.get("failed_recordings") or []})


def _evaluated(run: Run) -> dict[str, str]:
    """frame -> recording of every evaluated frame: linked to a labelled frame of the dataset."""
    return dict(run.con.execute("SELECT rf.frame_key, rf.recording_key FROM run_frame rf JOIN recording r ON r.recording_key = rf.recording_key WHERE rf.link_status = 'ok'").fetchall())


def coverage(run: Run, rule: str) -> dict[str, int]:
    """What the numbers cover. ``recordings_evaluated``: of the dataset version and with an evaluated frame (a run can hold more: ``recordings_no_facts``).
    ``labelled_frames_not_evaluated``: in the recordings of the run, as ``match`` counts it. ``labels_not_supported`` / ``labels_ignored`` / ``labels_outside_range``: labels of
    evaluated frames that ``rule`` counts nowhere."""
    known = "recording_key IN (SELECT recording_key FROM recording)"
    ok = "recording_key IN (SELECT recording_key FROM run_frame WHERE link_status = 'ok')"
    out = dict(run.con.execute("SELECT m.result, count(DISTINCT m.object_key) FROM match m JOIN label_v l ON l.object_key = m.object_key AND l.kind = 'object' "
                               f"WHERE m.rule_id = ? AND m.result IN {NOT_COUNTED} GROUP BY 1", [rule]).fetchall())
    return {
        "recordings_dataset": _one(run, "SELECT count(*) FROM recording"), "recordings_run": len(run.recordings()), "recordings_failed": _failed(run),
        "recordings_evaluated": len(set(_evaluated(run).values())), "recordings_no_facts": _one(run, f"SELECT count(DISTINCT recording_key) FROM run_frame WHERE NOT {known}"),
        "frames_dataset": _one(run, "SELECT count(*) FROM frame"), "frames_labelled": _one(run, "SELECT count(*) FROM frame WHERE labelled"),
        "frames_evaluated": len(run.evaluated_frames()), "frames_not_linked": _one(run, f"SELECT count(*) FROM run_frame WHERE link_status <> 'ok' AND {known}"),
        "labelled_frames_not_evaluated": _one(run, "SELECT count(*) FROM frame WHERE labelled AND recording_key IN (SELECT recording_key FROM run_frame) "
                                                   "AND frame_key NOT IN (SELECT frame_key FROM run_frame WHERE link_status = 'ok' AND frame_key IS NOT NULL)"),
        "labels_not_supported": int(out.get("not_supported", 0)), "labels_ignored": int(out.get("ignored", 0)),
        "labels_outside_range": int(out.get("outside_range", 0)), "boxes_outside_range": run.ranges.counts(rule)["boxes_outside"],
        "boxes": _one(run, f"SELECT count(*) FROM prediction WHERE {known} AND {ok}")}


def _model(run: Run, store: str | Location) -> dict[str, Any]:
    m = run.run
    lim = m.get("limits") or {}
    return {**_model_name(run, store), "model_family": shape.clean(m.get("model_family")) or None, "score_min": run.lowest_stored, "max_boxes": lim.get("max_boxes"),
            "classes": [str(c) for c in lim.get("classes") or []], "unknown_limits": [str(x) for x in m.get("unknown_limits") or []]}


def _model_name(run: Run, store: str | Location) -> dict[str, Any]:
    m, said = run.run, label_of(open_existing(store), run.run_id)
    return {"run_name": shape.clean(run.run_name) or "(no name)", "config_name": shape.clean(m.get("config_name")) or None,
            "change_note": shape.clean(m.get("change_note")) or None, "checkpoint": str(m["checkpoint_sha256"])[:12] if m.get("checkpoint_sha256") else None,
            "training_run": shape.clean(short_run(said["training_run"])) or None, "checkpoint_name": shape.clean(said["checkpoint_name"]) or None,
            "tags": [shape.clean(t) for t in said["tags"]], "remark": shape.clean(said["remark"]) or None}


def _dataset(store: str | Location, run: Run) -> dict[str, Any]:
    unit = read_unit(open_existing(store), "dataset", run.dataset_version)
    man = unit[1] if unit else {}
    params = (man.get("reader") or {}).get("params") or (man.get("base") or {}).get("reader_params") or {}
    return {"name": shape.clean(man.get("dataset_name")) or None, "catalog": shape.clean(params.get("catalog_name")) or None, "catalog_version": params.get("catalog_version"),
            "split": shape.clean(params.get("split")) or None, "label_stream": shape.clean(params.get("label_stream")) or None}


def _rules(run: Run, op: Mapping[str, Any]) -> dict[str, Any]:
    m = run.match
    return {"matcher": str((m.get("matcher") or {}).get("name", "not known")), "rule": op["rule"], "distance_m": op["distance_m"], "same_class": bool(run.rules[op["rule"]]["same_class"]),
            "score_limit": op["score_limit"], "score_by_class": dict(op["score_by_class"]), "lowest_stored_score": op["lowest_stored_score"],
            "link_max_offset_ms": m.get("link_max_offset_ms"), "evaluation_range": None if run.ranges.made is None else run.ranges.made.words(),
            "evaluation_range_source": run.ranges.source,
            "interval": {"level": LEVEL, "draws": stats.DRAWS, "seed": stats.SEED, "min_recordings": stats.MIN_RECORDINGS}}


def _sensor_set(d: Mapping[str, Any] | None) -> dict[str, Any] | None:
    return None if not d else {**{k: d[k] for k in ("name", "source", "cameras", "radars", "lidar")}, "notes": [shape.clean_message(n) for n in d["notes"]]}


# ---------------------------------------------------------------------------------------------------------------- the other model
def _others(store: str | Location, run: Run) -> tuple[list[str], int]:
    """(newest match set of every other run family on the same dataset version, how many other families have a match set at all)."""
    loc = open_existing(store)
    family = {e["id"]: e.get("run_family_id") or e["id"] for e in catalog_entries(loc, "run")}
    mine = family.get(run.run_id, run.run_id)
    same: dict[str, str] = {}
    every: set[str] = set()
    for m in own_matches(loc):  # oldest first: the newest one stays
        fam = family.get(m["run_id"], m["run_id"])
        if fam == mine:
            continue
        every.add(fam)
        if m.get("dataset_version") == run.dataset_version:
            same[fam] = m["id"]
    return list(same.values()), len(every)


def _compare(store: str | Location, run: Run, baseline: str | None, sensor_set: str | None, deadline: Deadline, page_point: Mapping[str, Any],
             notes: list[dict[str, str]], keys: list[str]) -> dict[str, Any] | None:
    if baseline is None or baseline == NONE:
        return None
    out: dict[str, Any] = {"other": None, "difference_is": None, "skipped": None, "others_in_store": 0, "recordings": 0, "limits": None, "kinds": []}
    found, out["others_in_store"] = _others(store, run)
    if baseline == AUTO:
        if not out["others_in_store"]:
            return None
        if len(found) != 1:
            out["skipped"] = f"{len(found)} other models are in this store, so none was chosen" if found else OTHER_VERSION
            return out
        other_id = found[0]
    else:
        other_id = str(engine.resolve_match_set(store, baseline))
    deadline.check()
    try:
        ids = comparable(open_existing(store), [other_id, run.match_set_id])
    except RangesDiffer as exc:  # the page of this model stays as it is; only the comparison waits
        ids, out["skipped"] = [other_id, run.match_set_id], RANGES_DIFFER.format(within=exc.details["range_text"], commands="; ".join(m["command"] for m in exc.details["match"]))
    except AreasDiffer:
        ids, out["skipped"] = [other_id, run.match_set_id], AREAS_DIFFER
    other = deadline.watch(open_run(store, ids[0], 0, sensor_set))
    other.ranges.to_compare = ids[0] != other_id
    out["other"] = _model_name(other, store)
    if out["skipped"]:
        return out
    if other.dataset_version != run.dataset_version:
        out["skipped"] = OTHER_VERSION
        return out
    mine_too = run if ids[1] == run.match_set_id else deadline.watch(open_run(store, ids[1], 1, sensor_set))
    mine_too.ranges.to_compare = mine_too is not run
    pair = [other, replace(mine_too, index=1)]
    names = (out["other"]["run_name"], shape.clean(run.run_name) or "(no name)")
    out["difference_is"] = f"{names[1]} minus {names[0]}"

    mine, theirs = _evaluated(run), _evaluated(other)
    common = {rec for frame, rec in mine.items() if frame in theirs}
    if not common:
        out["skipped"] = NO_COMMON_FRAME
        return out
    whole = engine.compute(store, opened=pair, by="class", detail=True, with_ap=False, distance=DISTANCE_M, timeout_s=None, sensor_set=sensor_set)
    out["recordings"] = len(common)
    out["limits"] = shape.compare_limits(whole["operating_point"], page_point)
    out["kinds"] = shape.compare_blocks(whole, names)
    said = {n["text"] for n in notes}
    notes += [n for n in shape.notes_of(whole["messages"], keys, names) if n["text"].removeprefix(f"{names[1]}: ") not in said]
    return out


# ---------------------------------------------------------------------------------------------------------------------- the page
def collect(store: str | Location, *, run: str | None = None, baseline: str | None = AUTO, sensor_set: str | None = None, weak: Mapping[str, Any] | None = None,
            why: Mapping[str, Any] | None = None, top: int = 5, timeout_s: float | None = TIMEOUT_S) -> tuple[dict[str, Any], list[Problem]]:
    """The data of the page about one run (schema ``report``, field ``data``) and the parts that could not be made.

    ``run``, ``baseline``: run name, run id or the start of an id; ``baseline`` also ``auto`` (the one other model on the same dataset version, if there is
    exactly one) and ``none``. ``weak``, ``why``: results of ``weakspots`` and ``why`` made earlier; one that is about another run or other rules is
    not used. ``top``: weak spots per list. ``timeout_s``: limit of the whole page (None or 0: none); what is not ready then is missing on
    it. A part that fails is ``{"missing": reason}`` and a problem ``REPORT_PART``; only a store or run that is not there (or not matched at 2 m) raises :class:`UsageError`."""
    if not 1 <= top <= 10:
        raise UsageError("--top: a number from 1 to 10")
    if not catalog_entries(open_existing(store), "match"):
        raise UsageError("there is no match set in this store: use match first")
    me = open_run(store, engine.resolve_match_set(store, run), 0, sensor_set)
    if baseline not in (None, AUTO, NONE) and engine.resolve_match_set(store, baseline) == me.match_set_id:  # wrong use, not a missing part
        raise UsageError("--baseline names the run of the page itself; name another run, or 'none'")
    rule = me.rule_for(DISTANCE_M)
    if rule is None:
        raise UsageError(f"this match set has no rule with {DISTANCE_M:g} m: {engine.match_command(store, me)}")
    keys = me.recordings()
    roots = (str(store), *open_existing(store).roots)
    problems: list[Problem] = []
    notes: list[dict[str, str]] = []
    covered = coverage(me, rule)  # before the limit: short, and needed for any page
    point = engine.operating_point(me, DISTANCE_M, me.lowest_stored)
    sensors = pick_set([me], sensor_set).describe()  # an unknown set is wrong use, not a missing part

    with Deadline(timeout_s) as deadline:
        deadline.watch(me)

        def part(name: str, make: Callable[[], Any]) -> Any:
            try:
                return make()
            except Exception as exc:  # one part never costs the page
                if deadline.passed():
                    text = full = deadline.text
                elif isinstance(exc, UsageError):  # written for people
                    text = full = shape.clean_message(str(exc), keys, roots)
                else:  # the text of a library can quote anything: the page has the kind of error only, the text goes to the problems of the command
                    text, full = f"{type(exc).__name__} (the details are in the log of the report command)", shape.clean_message(safe_error(exc), keys, roots)
                problems.append(Problem("REPORT_PART", name, full))
                return {"missing": text}

        def given(res: Mapping[str, Any] | None, what: str, name: str, need: int) -> Mapping[str, Any] | None:
            if res is None or shape.usable(res, what, me.match_set_id, label_kinds=label_kinds, sensor_set=set_name, top=need):
                return res
            notes.append({"level": "note", "text": f"The given file with the {name} belongs to another run or to other rules, so they were calculated again."})
            return None

        def make_metrics() -> dict[str, Any]:
            deadline.check()
            return engine.compute(store, opened=[me], by="class", detail=True, distance=DISTANCE_M, timeout_s=None, sensor_set=sensor_set)

        def make_weak() -> dict[str, Any]:
            res = given(weak, "weakspots", "weak spots", top)
            if res is None:
                deadline.check()
                res = weakspots.compute(store, opened=[me], top=top, distance=DISTANCE_M, sensor_set=sensor_set)
            return shape.weak_part(res, top)

        def make_why() -> dict[str, Any]:
            res = given(why, "why", "causes", 0)
            if res is None:
                deadline.check()
                res = why_mod.compute(store, opened=[me], distance=DISTANCE_M, sensor_set=sensor_set)
            notes.extend(n for n in shape.notes_of(res["messages"], keys, roots=roots) if n not in notes)
            return shape.why_part(res)

        first = part("metrics", make_metrics)
        made = "missing" not in first
        label_kinds: list[dict[str, Any]] | None = first["label_kinds"] if made else None  # None: not known, the calculation is missing
        sensors = first["sensor_set"] if made else sensors
        set_name = (sensors or {}).get("name")
        if made:
            notes += shape.notes_of(first["messages"], keys, roots=roots)
        data: dict[str, Any] = {
            "schema_version": shape.SCHEMA_VERSION, "kind": "report", "made_utc": datetime.now(UTC).isoformat(timespec="minutes"), "tool_version": __version__,
            "model": _model(me, store), "sensor_set": _sensor_set(sensors), "dataset": _dataset(store, me), "coverage": covered, "rules": _rules(me, point),
            "label_kinds": label_kinds or [], "metrics": shape.metric_blocks(first) if made else first, "weak": part("weak spots", make_weak), "why": part("causes", make_why)}
        cmp = part("comparison", lambda: _compare(store, me, baseline, sensor_set, deadline, point, notes, keys))
    if cmp is not None and "missing" in cmp:
        cmp = {"other": None, "difference_is": None, "skipped": cmp["missing"], "others_in_store": 0, "recordings": 0, "limits": None, "kinds": []}
    data["compare"] = cmp
    data["limits"] = shape.limits(data)
    data["notes"] = notes
    return data, problems
