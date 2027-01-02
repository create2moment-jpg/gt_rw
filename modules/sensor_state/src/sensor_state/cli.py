"""Command line: parses the arguments, calls the app, prints the result. No logic of its own."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from sensor_state import __version__, app
from sensor_state.core.errors import EXIT_USAGE, Result
from sensor_state.core.versions import CONTRACT_VERSION
from sensor_state.sets.model import BORDER_TEXT
from sensor_state.sets.text import sensor_set_lines


def _envelope(res: Result) -> dict[str, Any]:
    return {
        "tool": "sensor_state",
        "version": __version__,
        "contract_version": CONTRACT_VERSION,
        "command": res.command,
        "ok": res.ok,
        "exit_code": res.exit_code,
        "result": res.result,
        "problems": [p.as_dict() for p in res.problems],
    }


def _text(res: Result) -> str:
    if res.command == "list" and "item" in res.result:
        return "\n".join(f"{k}: {json.dumps(v, sort_keys=True) if isinstance(v, dict | list) else v}" for k, v in res.result["item"].items())
    lines = [f"{res.command}: exit code {res.exit_code}"]
    words = res.result.get("contents") if res.command == "list" else None      # the description of a store is a text of its own, the same as README.txt
    for k, v in res.result.items():
        if k == "sensor_set":
            lines += [f"  {x}" for x in sensor_set_lines(v)]
        elif words is None or k != "contents":
            lines.append(f"  {k}: {json.dumps(v, sort_keys=True) if isinstance(v, dict | list) else v}")
    if words is not None:
        lines += ["", app.contents_text(words)]
    return "\n".join(lines)


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--json", action="store_true", help="print one JSON object to standard output")
    p.add_argument("--result-file", dest="result_file", metavar="PATH", help="also write that JSON object to this file")
    p.add_argument("--plugin", dest="plugins", action="append", default=[], metavar="NAME",
                   help="switch on a plug-in (module or entry-point name); repeatable. Nothing else is switched on")


def _sensor_set_arg(p: argparse.ArgumentParser, default: str = "own: the run's own set; of several runs the first one's chooses the objects") -> None:
    p.add_argument("--sensor-set", dest="sensor_set", metavar="NAME", help="which cameras, radars and lidar count: a set (see `sets list`), own, or "
                   f"as-built (the totals of the build). Default: {default}")


def _range_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--evaluation-range", dest="evaluation_range", action="append", default=[], metavar="METRES",
                   help="how far away an object may be in the evaluation the model is judged by (centre, on the ground, the limit itself is outside); one number, "
                        "and CLASS=METRES for each class that differs. Labels and boxes from there on count nowhere")
    p.add_argument("--evaluation-grid", dest="evaluation_grid", nargs=4, type=float, default=[], metavar=("X_MIN", "X_MAX", "Y_MIN", "Y_MAX"),
                   help="the rectangle around the car the project of the model loads labels from, m (x forward, y left; a maximum itself is outside). Labels beyond it "
                        "count nowhere; boxes beyond it still count")


def _base_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--base", metavar="STORE", help="of a results folder: where the store with the scene facts is (default: the path noted by `link`)")


def _named(text: str) -> tuple[str, str]:
    """``MATCH_SET=NAME`` of one model."""
    ident, sep, name = text.partition("=")
    if not (sep and ident.strip() and name.strip()):
        raise argparse.ArgumentTypeError("give MATCH_SET=NAME, for example 3f2a...=night 12")
    return ident.strip(), name.strip()


def _config_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--profile", help="named profile (1v5r, gt)")
    p.add_argument("--config", dest="config_file", help="TOML file with your own values")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="SECTION.KEY=VALUE",
                   help="single value, e.g. facts.object_radar.margin_m=0.3 (repeatable)")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m sensor_state", description="Facts about every labelled object.")
    p.add_argument("--version", action="version", version=f"sensor_state {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("doctor", help="check libraries, readers, config and access to the data")
    _common(d)
    _config_args(d)
    d.add_argument("--reader")
    d.add_argument("--data")
    d.add_argument("--recordings", action="store_true", help="with --reader and --data: also list the keys of the recordings (data.recording_keys)")

    b = sub.add_parser("build", help="compute the facts of a dataset into a store")
    _common(b)
    _config_args(b)
    b.add_argument("--reader", help="dataset reader (see `list`)")
    b.add_argument("--data", help="dataset folder (or scene name for the synthetic reader)")
    b.add_argument("--out", help="store: folder or URI (default: store.location of the config)")
    b.add_argument("--workers", help="processes that compute recordings in parallel (build.workers): a number, or `auto` (cores and free memory)")
    b.add_argument("--shard", metavar="I/N", help="build only part I of N of the recordings (split by recording key, parts counted from 0); `combine` joins the parts")
    b.add_argument("--limit-recordings", dest="limit_recordings", type=int, metavar="N",
                   help="build only N recordings: a stable choice by key, mixed over road type and time of day when the dataset tells them")
    b.add_argument("--recordings", dest="recordings_file", metavar="FILE", help="build only the recordings listed in FILE (one split hash per line, # comments)")
    b.add_argument("--dry-run", dest="dry_run", action="store_true", help="show the plan as JSON, write nothing")
    b.add_argument("--append", nargs="?", const="latest", metavar="VERSION",
                   help="after the build, combine with an earlier version (default: the latest of the same dataset name and label set)")
    b.add_argument("--progress", action="store_true", help="one JSON line per recording on standard error")

    cb = sub.add_parser("combine", help="write one new dataset version that is the union of several (only a manifest)")
    _common(cb)
    cb.add_argument("--store", required=True)
    cb.add_argument("--versions", nargs="+", required=True, metavar="VERSION")
    cb.add_argument("--from-store", dest="from_store", help="another store: versions not found in --store are taken from it, their files copied in")
    cb.add_argument("--prefer", metavar="VERSION", help="which version wins for a recording whose content differs")

    ar = sub.add_parser("add-run", help="import saved predictions of a model as a run (or add recordings to a run)")
    _common(ar)
    ar.add_argument("--store", required=True)
    _base_arg(ar)
    ar.add_argument("--reader", help="prediction reader (default: project_parquet)")
    ar.add_argument("--data", help="folder of the saved predictions (synthetic reader: the store that holds the labels)")
    ar.add_argument("--option", dest="reader_options", action="append", default=[], metavar="KEY=VALUE", help="option of the reader (repeatable)")
    ar.add_argument("--limit", dest="limits", action="append", default=[], metavar="NAME=VALUE",
                    help="a limit of the model the files do not tell (score_min, max_boxes, range_x_min_m ...); repeatable")
    _range_arg(ar)
    ar.add_argument("--run-name", dest="run_name", default="")
    ar.add_argument("--model-family")
    ar.add_argument("--config-name")
    ar.add_argument("--checkpoint-sha256")
    ar.add_argument("--change-note", dest="change_note", default="")
    ar.add_argument("--recordings", dest="recordings_file", metavar="FILE",
                    help="import only the recordings listed in FILE (one recording key per line, # comments); the others in the folder are left out")
    ar.add_argument("--append", nargs="?", const="latest", metavar="RUN",
                    help="also list the recordings of an earlier run of the same model (default: the latest)")

    mt = sub.add_parser("match", help="match a run to a dataset version with rules")
    _common(mt)
    mt.add_argument("--store", required=True)
    _base_arg(mt)
    mt.add_argument("--run", help="run name, id or start of an id (default: the newest)")
    mt.add_argument("--dataset-version", dest="dataset_version", help="dataset version id (default: the newest)")
    mt.add_argument("--rules", dest="rules_file", help="TOML file with [rule.NAME] tables (default: the packaged rules)")
    mt.add_argument("--rule", dest="rules", action="append", default=[], metavar="ID", help="use only this rule (repeatable)")
    mt.add_argument("--matcher", help="matcher (default: greedy_center_bev)")
    mt.add_argument("--link-max-offset-ms", dest="link_max_offset_ms", type=float, help="how far a frame of the model may be from a dataset frame")
    mt.add_argument("--path-score-min", dest="path_score_min", type=float, help="lowest score that gets path facts (default: the lowest score the run stored, so every box has them)")
    _range_arg(mt)
    mt.add_argument("--to-compare", dest="to_compare", metavar="MATCH_SET", help="make this match set (id) once more, the same way but within --evaluation-range, only to compare "
                    "its run with one that has a smaller range; the run keeps its own range and numbers")
    mt.add_argument("--grid-cuts-boxes", dest="grid_cuts_boxes", action="store_true", help="with --to-compare: boxes beyond --evaluation-grid count nowhere too, because the two "
                    "runs have different grids")
    mt.add_argument("--workers", type=lambda v: 0 if v == "auto" else int(v), default=1, metavar="N", help="processes, one recording each: a number, or `auto` (cores and free memory)")

    ak = sub.add_parser("ask", help="answer a question from a match set (or compare two)")
    _common(ak)
    ak.add_argument("--store", required=True)
    _base_arg(ak)
    ak.add_argument("--question", required=True, help="q1, q2, q3, q7 (or the name)")
    ak.add_argument("--match-set", dest="match_sets", action="append", default=[], metavar="ID", help="match set; twice = compare (default: the newest)")
    ak.add_argument("--rule", default="strict")
    ak.add_argument("--operating-point", dest="operating_point", choices=("release", "equal_false_alarms"), default="release")
    ak.add_argument("--bands", help="distance band edges in m, e.g. 0,20,40,60,80,inf")
    ak.add_argument("--draws", type=int, default=2000)
    ak.add_argument("--seed", type=int, default=20260101)
    _sensor_set_arg(ak)
    ak.add_argument("--save", action="store_true", help="write the answer as a unit of the store")

    me = sub.add_parser("metrics", help="precision, recall, F1, false boxes and AP for a selection of labels and boxes (one run, or two to four to compare)")
    _common(me)
    me.add_argument("--store", required=True)
    _base_arg(me)
    me.add_argument("names", nargs="*", metavar="NAME", help="named filters (see --filters-list); all parts are joined with AND")
    me.add_argument("--where", action="append", default=[], metavar="TEXT", help="a condition, a yes/no SQL expression on the columns of labels and boxes; repeatable")
    me.add_argument("--file", dest="files", action="append", default=[], metavar="FILE.sql", help="a selection file: a condition, or one complete SELECT; repeatable")
    me.add_argument("--filters", dest="filters_dirs", action="append", default=[], metavar="DIR", help="folder with more named filters and queries (*.sql); repeatable")
    me.add_argument("--run", dest="runs", action="append", default=[], metavar="NAME_OR_ID", help="run name, id or start of an id; twice = compare, up to 4 times = one table, each "
                    "compared with the first (default: the newest match set)")
    me.add_argument("--score", type=float, help="score limit 0..1 (default: the release rule of the match set)")
    me.add_argument("--distance", type=float, default=2.0, help="match distance in m: 0.5, 1, 2 or 4 (default 2)")
    me.add_argument("--any-class", dest="any_class", action="store_true", help="a box of any class counts as found (rule any_class)")
    me.add_argument("--by", help="split the answer by class, distance, recording or any column")
    me.add_argument("--relax", action="store_true", help="what changes when the match distance changes (0.5, 1, 2, 4 m); one or two runs")
    me.add_argument("--list", dest="list_kind", choices=("misses", "false", "hits", "edge"), help="list the objects or boxes behind a number; one or two runs")
    _sensor_set_arg(me)
    me.add_argument("--timeout", type=float, default=300.0, metavar="S", help="stop after S seconds (default 300; 0 = no limit)")
    me.add_argument("--filters-list", dest="filters_list", action="store_true", help="list the named filters and the queries of --filters, then stop")

    ex = sub.add_parser("export", help="write the tables of a store as Parquet files and the metrics of every condition query as one CSV")
    _common(ex)
    ex.add_argument("--store", required=True)
    _base_arg(ex)
    ex.add_argument("--out", help="output folder (default: <store>/export)")
    ex.add_argument("--run", help="run name, id or start of an id for the match columns (default: the newest match set; none in the store: facts only)")
    ex.add_argument("--distance", type=float, default=2.0, help="match distance in m of the match columns and the metrics (default 2)")
    ex.add_argument("--any-class", dest="any_class", action="store_true", help="a box of any class counts as found, as in metrics (no rows by class, no AP)")
    ex.add_argument("--filters", dest="filters_dirs", action="append", default=[], metavar="DIR", help="folder with more condition queries (*.sql); repeatable")
    _sensor_set_arg(ex)
    ex.add_argument("--version", help="dataset version id of a store without a run (default: the newest)")

    ws = sub.add_parser("weakspots", help="the situations that cost the most (misses, false boxes), ranked and confirmed on a second half of the recordings")
    _common(ws)
    ws.add_argument("--store", required=True)
    _base_arg(ws)
    ws.add_argument("--run", dest="runs", action="append", default=[], metavar="NAME_OR_ID", help="run name, id or start of an id; twice = what got better, worse, fixed, broken")
    ws.add_argument("--kind", choices=("misses", "false", "both"), default="both")
    ws.add_argument("--top", type=int, default=10, help="situations per list (default 10)")
    ws.add_argument("--min-labels", dest="min_labels", type=int, help="a situation needs this many labels (default 30)")
    ws.add_argument("--min-recordings", dest="min_recordings", type=int, help="... in this many recordings (default 10); fewer in the store: only a hint")
    ws.add_argument("--score", type=float, help="score limit 0..1 (default: the release rule of the match set)")
    ws.add_argument("--distance", type=float, default=2.0, help="match distance in m (default 2)")
    ws.add_argument("--label-kind", dest="label_kind", help="manual or auto (default: the kind with most labels)")
    _sensor_set_arg(ws)
    ws.add_argument("--bands", dest="bands_file", metavar="FILE.toml", help="your own band edges and limits (see metrics/weakspots_config.py)")

    wy = sub.add_parser("why", help="WHY objects are missed and boxes are false: every one in the step where it was lost (label, sensor, model, tracking)")
    _common(wy)
    wy.add_argument("--store", required=True)
    _base_arg(wy)
    wy.add_argument("names", nargs="*", metavar="NAME", help="named filters (see metrics --filters-list); all parts are joined with AND")
    wy.add_argument("--where", action="append", default=[], metavar="TEXT", help="a condition, a yes/no SQL expression on the columns of labels and boxes; repeatable")
    wy.add_argument("--file", dest="files", action="append", default=[], metavar="FILE.sql", help="a selection file with a condition; repeatable")
    wy.add_argument("--filters", dest="filters_dirs", action="append", default=[], metavar="DIR", help="folder with more named filters (*.sql); repeatable")
    wy.add_argument("--run", dest="runs", action="append", default=[], metavar="NAME_OR_ID", help="run name, id or start of an id; twice = the change per cause")
    wy.add_argument("--kind", choices=("misses", "false", "both"), default="both")
    wy.add_argument("--score", type=float, help="score limit 0..1 (default: the release rule of the match set)")
    wy.add_argument("--distance", type=float, default=2.0, help="match distance in m (default 2)")
    wy.add_argument("--label-kind", dest="label_kind", help="manual or auto (default: the kind with most labels)")
    wy.add_argument("--limits", dest="limits_file", metavar="FILE.toml", help="your own limits and sizes per class (see metrics/why_config.py)")
    _sensor_set_arg(wy, "own: the run's own set. Two runs: the set only chooses the objects, each run is explained with its own")
    wy.add_argument("--by-class", dest="by_class", action="store_true", help="also the answer for every class, from the same calculation (one run)")
    wy.add_argument("--slices-file", dest="slices_file", metavar="FILE.json", help="a list of {\"name\": ..., \"condition\": ...}: one answer each (on top of the selection), from the same calculation (one run)")
    wy.add_argument("--list", dest="list_id", metavar="CAUSE", help="also list the objects or boxes of one cause (id, or score / class / position / nothing, or misses / false)")

    gq = sub.add_parser("gt-quality", help="is the ground truth itself right: labels that contradict themselves, and their time against our pose; no model needed")
    _common(gq)
    gq.add_argument("--store", required=True)
    _base_arg(gq)

    ml = sub.add_parser("missing-labels", help="objects without a label that several models see, in several labelled frames in a row: suspicions, not proven errors")
    _common(ml)
    ml.add_argument("--store", required=True)
    _base_arg(ml)
    ml.add_argument("--model", dest="models", action="append", default=[], type=_named, metavar="MATCH_SET=NAME", help="id of a match set and the name of its model; at least two, of different configs (two checkpoints of one config are one opinion)")

    tu = sub.add_parser("turning", help="do the boxes lag while our car turns: the direction error of parked vehicles against our turn rate, as a time in ms")
    _common(tu)
    tu.add_argument("--store", required=True)
    _base_arg(tu)
    tu.add_argument("--run", metavar="NAME_OR_ID", help="run name, id or start of an id (default: the newest matched run)")
    tu.add_argument("--label-kind", dest="label_kind", help="manual or auto (default: the kind with most labels)")

    sc = sub.add_parser("scenarios", help="how well do one to four runs follow the objects of one driving situation: found, holes, place, motion, heading, and false boxes that stay")
    _common(sc)
    sc.add_argument("--store", required=True)
    _base_arg(sc)
    sc.add_argument("--run", dest="runs", action="append", default=[], metavar="NAME_OR_ID", help="run name, id or start of an id; up to four, each compared with the first (default: the newest matched run)")
    sc.add_argument("--where", action="append", default=[], metavar="TEXT", help="a condition on the labels, as in `metrics`, e.g. \"direction = 'oncoming'\"; repeatable, joined with AND")
    sc.add_argument("--split", default="none", choices=("none", "distance", "target_speed", "closing_speed", "target_turn", "our_turn", "our_speed"), help="what the bands are made of (default: no bands)")
    sc.add_argument("--edges", metavar="0,5,10", help="the edges of the bands, in m, m/s or deg/s; inf = open. With a negative first number write --edges=-5,0,5")
    sc.add_argument("--label-kind", dest="label_kind", help="manual or auto (default: the kind with most labels)")
    sc.add_argument("--at", default="own", choices=("own", "equal"), help="own: the score limit of each run; equal: the limit at which each run has as many false boxes as the first")
    sc.add_argument("--case-run", dest="case_run", type=int, metavar="N", help="also list the worst episodes of this run, counted from 0")
    sc.add_argument("--case-band", dest="case_band", type=int, metavar="N", help="only those of this band, counted from 0")

    ac = sub.add_parser("ap-check", help="AP per class and distance as the model's own project counts it and as this tool counts it, to check them against each other")
    _common(ac)
    ac.add_argument("--store", required=True)
    _base_arg(ac)
    ac.add_argument("--run", help="run name, id or start of an id (default: the newest match set)")
    ac.add_argument("--areas", choices=("off", "boxes", "labels", "boxes_and_labels"), default="off", help="what the project takes out in ignore areas before it makes the pairs (default off)")
    ac.add_argument("--usual-score", dest="usual_score", type=float, default=0.05, help="boxes under this score are left out of the tool's own table (default 0.05)")
    ac.add_argument("--workers", type=lambda v: 0 if v == "auto" else int(v), default=1, metavar="N", help="processes for the matching: a number, or `auto`")

    bu = sub.add_parser("budget", help="what ONE perfect repair would gain (right place, right class, no double boxes, ...): which one or two errors of a run cost the most, and where")
    _common(bu)
    bu.add_argument("--store", required=True)
    _base_arg(bu)
    bu.add_argument("names", nargs="*", metavar="NAME", help="named filters (see metrics --filters-list); all parts are joined with AND")
    bu.add_argument("--where", action="append", default=[], metavar="TEXT", help="a condition, a yes/no SQL expression on the columns of labels and boxes; repeatable")
    bu.add_argument("--file", dest="files", action="append", default=[], metavar="FILE.sql", help="a selection file with a condition; repeatable")
    bu.add_argument("--filters", dest="filters_dirs", action="append", default=[], metavar="DIR", help="folder with more named filters (*.sql); repeatable")
    bu.add_argument("--run", dest="runs", action="append", default=[], metavar="NAME_OR_ID", help="run name, id or start of an id (default: the newest match set); one run")
    bu.add_argument("--score", type=float, help="score limit 0..1 (default: the release rule of the match set)")
    bu.add_argument("--distance", type=float, default=2.0, help="match distance in m (default 2); a box in the wrong place is looked for up to 4 m")
    bu.add_argument("--any-class", dest="any_class", action="store_true", help="a box of any class counts as found, as in metrics; there is no repair of the class then")
    bu.add_argument("--label-kind", dest="label_kind", help="manual or auto (default: the kind with most labels)")
    _sensor_set_arg(bu, "own: the run's own set. It decides what counts as \"the sensors do not see it\"")

    rp = sub.add_parser("report", help="one page (HTML) about one run for a colleague: what was evaluated, the numbers, weak spots, causes, the difference to one other model")
    _common(rp)
    rp.add_argument("--store", required=True)
    _base_arg(rp)
    rp.add_argument("--run", metavar="NAME_OR_ID", help="run name, id or start of an id (default: the newest match set)")
    rp.add_argument("--baseline", default="auto", metavar="NAME_OR_ID", help="the other model to compare with; auto: the one other model of the store, if there is exactly one; none")
    rp.add_argument("--out", metavar="FILE", help="the page (default: <store>/export/report.html); the same as .md for an AI agent and its data as .json are written beside it")
    rp.add_argument("--no-file", dest="no_file", action="store_true", help="write nothing; the result has the page in `html` and in `markdown`")
    rp.add_argument("--weakspots-file", dest="weakspots_file", metavar="FILE.json", help="result file of `weakspots` for this run: not calculated again")
    rp.add_argument("--why-file", dest="why_file", metavar="FILE.json", help="result file of `why` for this run: not calculated again")
    rp.add_argument("--top", type=int, default=5, help="weak spots per list, 1 to 10 (default 5)")
    rp.add_argument("--timeout", type=float, default=800.0, metavar="S", help="limit for the whole page (default 800; 0 = none): the page is written with the parts that are ready")
    _sensor_set_arg(rp, "own: the run's own set")

    tr = sub.add_parser("trial", help="the trial for a new environment: doctor, small build, validate, runs, metrics, one report without names or paths")
    _common(tr)
    _config_args(tr)
    tr.add_argument("--reader", help="dataset reader (see `list`)")
    tr.add_argument("--data", help="dataset folder")
    tr.add_argument("--work", required=True, metavar="DIR", help="folder for the store and the report (the trial continues where it stopped)")
    tr.add_argument("-n", "--recordings", dest="n_recordings", type=int, default=20, metavar="N", help="recordings of the first build (default 20)")
    tr.add_argument("--predictions", metavar="DIR", help="folder of the saved predictions (optional; without it only facts)")
    tr.add_argument("--prediction-reader", dest="prediction_reader", help="reader of the predictions (default project_parquet)")
    tr.add_argument("--limit", dest="limits", action="append", default=[], metavar="NAME=VALUE", help="limit of the model, as in add-run (score_min=0.05 ...)")
    tr.add_argument("--filter", dest="filters", action="append", default=[], metavar="NAME", help="named filter for the metrics (repeatable; default: a few)")
    tr.add_argument("--workers", help="build workers: a number or `auto`")
    tr.add_argument("--skip-doctor-fail", dest="skip_doctor_fail", action="store_true", help="go on although the checks found a problem")
    tr.add_argument("--only", choices=("doctor", "build", "validate", "run", "metrics", "report"), help="do only this step (and the report)")

    cp = sub.add_parser("compact", help="write a read-optimised copy of a dataset version (a few big files per table; derived data)")
    _common(cp)
    cp.add_argument("--store", required=True)
    cp.add_argument("--version", help="dataset version id (default: the newest)")
    cp.add_argument("--target-mb", dest="target_mb", type=float, default=256.0, help="size of a file of the copy in MB of source data (default 256)")
    cp.add_argument("--force", action="store_true", help="write the copy again even if a complete one exists")

    lk = sub.add_parser("link", help="make a results folder: runs go into it, the scene facts stay in a base store that is only read")
    _common(lk)
    lk.add_argument("--store", required=True, metavar="RESULTS", help="the results folder (made when it does not exist)")
    lk.add_argument("--base", metavar="STORE", help="the store with the scene facts (may be left out for a folder that is linked already)")
    lk.add_argument("--dataset-version", dest="dataset_version", metavar="ID",
                    help="the version to work on, or `latest` (default: the one the folder has, else the newest)")

    tk = sub.add_parser("take-run", help="copy a run with its match sets and sensor set from another store into a results folder (same ids)")
    _common(tk)
    tk.add_argument("--from", dest="from_store", required=True, metavar="STORE", help="the store that has the run; only read")
    tk.add_argument("--run", required=True, metavar="NAME_OR_ID", help="run id, start of an id or run name")
    tk.add_argument("--store", required=True, metavar="RESULTS", help="the results folder (see `link`)")
    _base_arg(tk)

    la = sub.add_parser("label", help="note which training and checkpoint file a run comes from, its tags and a remark (the run and its id stay)")
    _common(la)
    la.add_argument("--store", required=True)
    la.add_argument("--run", required=True, metavar="NAME_OR_ID", help="run id, start of an id or run name")
    la.add_argument("--training-run", dest="training_run", metavar="ID", help="id of the training run the checkpoint is from; needs --checkpoint-name")
    la.add_argument("--checkpoint-name", dest="checkpoint_name", metavar="FILE", help="file name of the checkpoint, without its folder")
    la.add_argument("--tag", dest="tags", action="append", metavar="TEXT", help="a tag (repeatable); the given tags replace the earlier ones, --tag \"\" removes them")
    la.add_argument("--remark", metavar="TEXT", help="one line that is shown beside the model")
    _base_arg(la)

    st = sub.add_parser("sets", help="named sensor sets (which cameras, radars and lidar count) and which run uses which",
                        description="Named sensor sets and which run uses which.\n\n" + BORDER_TEXT,
                        formatter_class=argparse.RawDescriptionHelpFormatter)
    st_sub = st.add_subparsers(dest="sets_action", required=True)
    for action, text in (("list", "the sets (packaged and the store's own) and, with --store, the set of every run"),
                         ("show", "the values of one set"),
                         ("assign", "make a run use a set (a small catalog entry; the run and its id stay)"),
                         ("new", "copy a set to <store>/sets/NAME.toml to edit it by hand")):
        sp = st_sub.add_parser(action, help=text, description=text + "\n\n" + BORDER_TEXT,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
        _common(sp)
        sp.add_argument("--store", help="store folder or URI" + ("" if action in ("list", "show") else " (required)"))
        _base_arg(sp)
        if action == "show":
            sp.add_argument("name", metavar="NAME")
        if action == "assign":
            sp.add_argument("--run", required=True, help="run id, start of an id or run name")
            sp.add_argument("--set", dest="set_name", required=True, metavar="NAME")
        if action == "new":
            sp.add_argument("--from", dest="from_name", required=True, metavar="NAME", help="the set to copy")
            sp.add_argument("--name", dest="new_name", required=True, metavar="NAME", help="name of the new set")

    ls = sub.add_parser("list", help="readers, fact groups, profiles; with --store also what the store holds")
    _common(ls)
    ls.add_argument("--store")
    _base_arg(ls)
    ls.add_argument("--version", help="dataset version id (default: the newest)")
    ls.add_argument("--item", metavar="ID", help="with --store: only this one (scene facts, import or matching), by its id or the first characters of it")
    ls.add_argument("--readme", action="store_true", help="with --store: also write README.txt at the top of the store (a README of your own is kept)")

    vs = sub.add_parser("versions", help="the dataset versions of a store that differ in their data, and what changed between two of them")
    _common(vs)
    vs.add_argument("--store", required=True)
    _base_arg(vs)
    vs.add_argument("--changes", nargs="*", metavar="VERSION", help="what changed between two versions, the older one first (ids or their first characters; "
                    "none named: the two newest that differ)")
    vs.add_argument("--use", metavar="VERSION", help="make this version the one that is used when none is named (one small file is written; results that were "
                    "matched on another version have to be matched again, no GPU)")

    s = sub.add_parser("schema", help="tables and columns with units and meaning")
    _common(s)
    s.add_argument("--table")

    v = sub.add_parser("validate", help="check a store")
    _common(v)
    v.add_argument("--store", required=True)
    _base_arg(v)
    v.add_argument("--version", help="dataset version id (default: the newest)")

    w = sub.add_parser("views", help="write the view definitions of a dataset version (DuckDB or Spark SQL)")
    _common(w)
    w.add_argument("--store", required=True)
    _base_arg(w)
    w.add_argument("--dialect", choices=("duckdb", "spark"), default="duckdb")
    w.add_argument("--version", help="dataset version id (default: the newest)")
    w.add_argument("--per-recording", dest="per_recording", action="store_true", help="read the original per-recording files even when a compact copy exists")
    _sensor_set_arg(w, "none, the views are as built and are written to the store. With a set nothing is written; run the statements in the order of `order`")
    w.add_argument("--run", help="with --sensor-set own: whose own set (run id, start of an id or run name)")
    w.add_argument("--recording", metavar="KEY", help="with --sensor-set: only the files of this recording")

    g = sub.add_parser("gc", help="delete stored objects that no manifest lists (only when you run it)")
    _common(g)
    g.add_argument("--store", required=True)
    g.add_argument("--dry-run", dest="dry_run", action="store_true", help="only list what would be deleted")
    g.add_argument("--drop-compact", dest="drop_compact", action="store_true", help="also delete the compact copies that are complete (they can be made again)")

    cap = sub.add_parser("capabilities", help="commands, versions, plug-ins: hosts call this first")
    _common(cap)
    _config_args(cap)

    c = sub.add_parser("config", help="show every effective value and the layer it came from")
    _common(c)
    _config_args(c)
    return p


def _dispatch(a: argparse.Namespace) -> Result:
    overrides = list(getattr(a, "overrides", []))
    if getattr(a, "workers", None):
        n = 0 if str(a.workers).lower() == "auto" else a.workers
        overrides.append(f"build.workers={n}")
    cfg = {"profile": getattr(a, "profile", None), "config_file": getattr(a, "config_file", None), "overrides": overrides,
           "plugins": a.plugins}
    base = {"base": getattr(a, "base", None)}
    if a.command == "link":
        return app.link(store=a.store, dataset_version=a.dataset_version, **base)
    if a.command == "take-run":
        return app.take_run(from_store=a.from_store, run=a.run, store=a.store, **base)
    if a.command == "label":
        return app.label(store=a.store, run=a.run, training_run=a.training_run, checkpoint_name=a.checkpoint_name, tags=a.tags, remark=a.remark, **base)
    if a.command == "doctor":
        return app.doctor(reader=a.reader, data=a.data, recordings=a.recordings, **cfg)
    if a.command == "export":
        return app.export(store=a.store, out=a.out, run=a.run, distance=a.distance, filters_dirs=a.filters_dirs, version=a.version,
                          sensor_set=a.sensor_set, any_class=a.any_class, **base)
    if a.command == "build":
        def progress(e: dict[str, Any]) -> None:
            if a.progress:
                print(json.dumps(e), file=sys.stderr, flush=True)
            elif e["event"] == "search":
                print(f"looking for finished results of {e['older_versions']} older dataset version(s) or folder(s), {e['of']} recordings ...", file=sys.stderr, flush=True)

        return app.build(out=a.out, reader=a.reader, data=a.data, progress=progress, dry_run=a.dry_run, append=a.append, shard=a.shard,
                         limit_recordings=a.limit_recordings, recordings_file=a.recordings_file, **cfg)
    if a.command == "combine":
        return app.combine(store=a.store, versions=a.versions, from_store=a.from_store, prefer=a.prefer)
    if a.command == "add-run":
        return app.add_run(store=a.store, reader=a.reader, data=a.data, reader_options=a.reader_options, limits=a.limits, run_name=a.run_name,
                           model_family=a.model_family, config_name=a.config_name, checkpoint_sha256=a.checkpoint_sha256,
                           change_note=a.change_note, append=a.append, plugins=a.plugins,
                           recordings_file=a.recordings_file, evaluation_range=a.evaluation_range, evaluation_grid=a.evaluation_grid, **base)
    if a.command == "match":
        return app.match(store=a.store, run=a.run, dataset_version=a.dataset_version, rules_file=a.rules_file, rules=a.rules, matcher=a.matcher,
                         link_max_offset_ms=a.link_max_offset_ms, path_score_min=a.path_score_min, workers=a.workers, plugins=a.plugins,
                         evaluation_range=a.evaluation_range, evaluation_grid=a.evaluation_grid, to_compare=a.to_compare, grid_cuts_boxes=a.grid_cuts_boxes, **base)
    if a.command == "metrics":
        return app.metrics(store=a.store, names=a.names, where=a.where, files=a.files, filters_dirs=a.filters_dirs, runs=a.runs, score=a.score,
                           distance=a.distance, any_class=a.any_class, by=a.by, relax=a.relax, list_kind=a.list_kind, timeout_s=a.timeout,
                           sensor_set=a.sensor_set, **base)
    if a.command == "weakspots":
        return app.weakspots(store=a.store, runs=a.runs, kind=a.kind, top=a.top, min_labels=a.min_labels, min_recordings=a.min_recordings, score=a.score,
                             distance=a.distance, label_kind=a.label_kind, bands_file=a.bands_file, sensor_set=a.sensor_set, **base)
    if a.command == "why":
        return app.why(store=a.store, names=a.names, where=a.where, files=a.files, filters_dirs=a.filters_dirs, runs=a.runs, kind=a.kind, score=a.score,
                       distance=a.distance, label_kind=a.label_kind, limits_file=a.limits_file, list_id=a.list_id, by_class=a.by_class,
                       slices_file=a.slices_file, sensor_set=a.sensor_set, **base)
    if a.command == "gt-quality":
        return app.gt_quality(store=a.store, **base)
    if a.command == "missing-labels":
        return app.missing_labels(store=a.store, models=a.models, **base)
    if a.command == "turning":
        return app.turning(store=a.store, run=a.run, label_kind=a.label_kind, **base)
    if a.command == "scenarios":
        return app.scenarios(store=a.store, runs=a.runs, where=a.where, split=a.split, edges=a.edges, label_kind=a.label_kind, at=a.at, case_run=a.case_run, case_band=a.case_band, **base)
    if a.command == "ap-check":
        return app.ap_check(store=a.store, run=a.run, areas=a.areas, usual_score=a.usual_score, workers=a.workers, **base)
    if a.command == "budget":
        return app.budget(store=a.store, names=a.names, where=a.where, files=a.files, filters_dirs=a.filters_dirs, runs=a.runs, score=a.score, distance=a.distance,
                          any_class=a.any_class, label_kind=a.label_kind, sensor_set=a.sensor_set, **base)
    if a.command == "report":
        return app.report(store=a.store, run=a.run, baseline=a.baseline, out=a.out, no_file=a.no_file, weakspots_file=a.weakspots_file, why_file=a.why_file,
                          top=a.top, sensor_set=a.sensor_set, timeout_s=a.timeout, **base)
    if a.command == "trial":
        return app.trial(reader=a.reader, data=a.data, work=a.work, n_recordings=a.n_recordings, predictions=a.predictions,
                         prediction_reader=a.prediction_reader, limits=a.limits, filters=a.filters, workers=a.workers,
                         skip_doctor_fail=a.skip_doctor_fail, only=a.only, **cfg)
    if a.command == "ask":
        return app.ask(store=a.store, question=a.question, match_sets=a.match_sets, rule=a.rule, operating_point=a.operating_point,
                       bands=a.bands, draws=a.draws, seed=a.seed, save=a.save, sensor_set=a.sensor_set, **base)
    if a.command == "compact":
        return app.compact(store=a.store, version=a.version, target_mb=a.target_mb, force=a.force)
    if a.command == "sets":
        return app.sensor_sets(action=a.sets_action, store=a.store, name=getattr(a, "name", None), run=getattr(a, "run", None),
                        set_name=getattr(a, "set_name", None), from_name=getattr(a, "from_name", None), new_name=getattr(a, "new_name", None), **base)
    if a.command == "list":
        return app.list_contents(store=a.store, version=a.version, item=a.item, readme=a.readme, plugins=a.plugins, **base)
    if a.command == "versions":
        return app.versions(store=a.store, compare=a.changes, use=a.use, **base)
    if a.command == "schema":
        return app.schema(table=a.table, plugins=a.plugins)
    if a.command == "validate":
        return app.validate(store=a.store, version=a.version, plugins=a.plugins, **base)
    if a.command == "views":
        return app.views(store=a.store, dialect=a.dialect, version=a.version, per_recording=a.per_recording, sensor_set=a.sensor_set,
                         run=a.run, recording=a.recording, **base)
    if a.command == "gc":
        return app.gc(store=a.store, dry_run=a.dry_run, drop_compact=a.drop_compact)
    if a.command == "capabilities":
        return app.capabilities(**{k: v for k, v in cfg.items() if k != "profile"})
    return app.show_config(**cfg)


def _filters_list(args: argparse.Namespace) -> int:
    """``metrics --filters-list``: the named filters and queries, as text (the folder is the list; nothing is opened)."""
    from sensor_state.metrics.selection import list_files

    if args.json:
        print("error: --filters-list prints text only; read the folder for a list in a program", file=sys.stderr)
        return EXIT_USAGE
    try:
        files = list_files(args.filters_dirs)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    for f in files:
        print(f"{f.name:<28} {'table' if f.kind == 'select' else 'metrics':<8} {f.title}")
    return 0


@contextlib.contextmanager
def _answer_alone_on_stdout() -> Iterator[None]:
    """While a command calculates, whatever a library writes to the standard output (the progress bar of DuckDB) goes to the error output: a program reads the
    answer there, and one foreign character makes it unreadable."""
    sys.stdout.flush()
    try:
        kept = os.dup(1)
    except OSError:  # no standard output
        yield
        return
    try:
        os.dup2(2, 1)
        yield
    finally:
        sys.stdout.flush()
        os.dup2(kept, 1)
        os.close(kept)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = parser().parse_args(argv)
    except SystemExit as exc:  # argparse: wrong use -> exit code 2, nothing written; --help / --version -> 0
        return int(exc.code) if isinstance(exc.code, int) else EXIT_USAGE
    if args.command == "metrics" and args.filters_list:
        return _filters_list(args)
    refused = app.refuse_result_file(args.command, args.result_file, store=getattr(args, "store", None), base=getattr(args, "base", None)) if args.result_file else None
    with _answer_alone_on_stdout():
        res = refused or _dispatch(args)
    if args.result_file and refused is None:
        Path(args.result_file).write_text(json.dumps(_envelope(res), sort_keys=True), encoding="utf-8")
    if args.json:
        print(json.dumps(_envelope(res), sort_keys=True))
    elif res.command == "metrics" and res.result:
        from sensor_state.metrics.render import render_text

        print(render_text(res.result))
    elif res.command == "weakspots" and res.result:
        from sensor_state.metrics.weakspots_text import render_weakspots

        print(render_weakspots(res.result))
    elif res.command == "why" and res.result:
        from sensor_state.metrics.why_text import render_why

        print(render_why(res.result))
    elif res.command == "gt-quality" and res.result.get("kind") == "gt_quality":
        from sensor_state.metrics.gt_quality import render

        print(render(res.result))
    elif res.command == "missing-labels" and res.result.get("kind") == "missing_labels":
        from sensor_state.metrics.missing_labels_run import render

        print(render(res.result))
    elif res.command == "turning" and res.result.get("kind") == "turning":
        from sensor_state.metrics.turning import render

        print(render(res.result))
    elif res.command == "scenarios" and res.result.get("kind") == "scenarios":
        from sensor_state.metrics.scenarios import render

        print(render(res.result))
    elif res.command == "budget" and res.result.get("kind") == "budget":
        from sensor_state.metrics.budget_text import render_budget

        print(render_budget(res.result))
    elif res.command == "report" and res.result:
        r = res.result
        missing = ", ".join(p.where for p in res.problems) or "none"
        print(f"report: {'written ' + r['file'] if r['file'] else 'made, not written'} ({r['bytes'] / 1000:.0f} kB); sections missing: {missing}")
    elif res.command == "versions" and res.result:
        print(app.versions_text(res.result))
    elif res.command == "sets" and res.result:
        from sensor_state.sets.text import render_sets

        print(render_sets(res.result))
    elif res.command == "trial" and res.result.get("text"):
        print(res.result["text"])
    else:
        print(_text(res))
    for p in res.problems:
        print(f"{p.code}: {p.where}: {p.text}", file=sys.stderr)
    return res.exit_code
