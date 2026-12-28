"""A description of a store in plain words, and the ``README.txt`` at its top (docs/architecture/STORAGE.md, sections 1 to 3).

``contents()`` gives the facts (scene facts, models with their imports, matching, sizes) as plain data; ``render_text()`` turns them
into the README. Both only read: a store that is being written is read as far as it is finished (a unit counts when its catalog
entry exists, one that cannot be read just now is counted, not fatal). The text has no path, no sequence list and no import history.
``write_readme()`` writes ``README.txt`` through a temporary name of its own and one rename; a README that this tool did not write is
kept. ``sensor_state list --store STORE`` prints the text and ``--readme`` writes it; no other command does.
As a module: ``python -m sensor_state.store.describe STORE [--write]``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import tempfile
import textwrap
from datetime import datetime
from typing import Any

from sensor_state.core.errors import EXIT_OK, EXIT_USAGE, UsageError
from sensor_state.core.eval_range import EvalRange
from sensor_state.store.eval_range import noted_range
from sensor_state.store.location import Location
from sensor_state.store.manifest import (
    UNIT_DIRS,
    catalog_ids,
    check_layout,
    holder,
    nearest_entry,
    own_matches,
    read_json,
)
from sensor_state.store.store import open_existing

README = "README.txt"
FIRST_LINE = "RESULTS STORE - this file is written by the sensor_state tool and is made again when the store changes."
NOT_RECORDED = "not recorded"
GENERIC_NAMES = frozenset({"", "night", "run", "model", "test", "default"})  # a name that says nothing about the model
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_RUN_TABLES = ("prediction", "prediction_frame")

ONE_MINUTE = (
    "Your original data stays where it is. It is only read, never copied.",
    "Beside it you have one results store. It contains no images, lidar or radar. It holds two things:",
    "scene facts - what is true in each sequence, including the labels, computed once from your data;",
    "model boxes - what each model produced when it ran on the same sequences.",
    "Matching connects the boxes of a model with the labels. After that the model is ready to compare with other models.",
    "All data files are together in one folder, objects/. The other folders only describe them. "
    "Keep or copy the whole store, never single folders.",
    "If something is lost: model boxes need a new GPU run. Everything else is computed again on the CPU while the original data is there.",
)
DIAGRAM = (
    " ORIGINAL DATA --read--> SCENE FACTS (with labels) --+",
    " (yours, never copied)   made again: CPU             +--> MATCHING --> ready to compare",
    "        +--model run (GPU)--> MODEL BOXES ------------+    made again: CPU",
    "                              KEEP",
)
FOLDERS = (
    ("README.txt", "start here"),
    ("objects/", "ALL data files"),
    ("catalog/ datasets/ runs/ matches/", "descriptions only (small)"),
    ("compact/ export/", "faster copy, tables for other tools; the only folders that may be deleted (made again: CPU)"),
)


# -- reading ---------------------------------------------------------------------------------------------------------
def _unit(loc: Location, kind: str, ident: str) -> dict[str, Any] | None:
    """The manifest of a finished unit, or None when it cannot be read now (it may be written at this moment)."""
    try:
        return read_json(holder(loc, kind), f"{UNIT_DIRS[kind]}/{ident}/manifest.json")
    except (UsageError, OSError, ValueError):
        return None


def _ids(loc: Location, kind: str) -> list[str]:
    try:
        return catalog_ids(loc, kind)
    except OSError:
        return []


def _bytes(manifest: dict[str, Any], tables: tuple[str, ...] | None = None) -> dict[str, int]:
    """file -> size of the data files a manifest names (each file once, as the same file may serve several recordings)."""
    out: dict[str, int] = {}
    files = manifest.get("files")
    for table, entry in (files.items() if isinstance(files, dict) else ()):
        if (tables is not None and table not in tables) or not isinstance(entry, dict) or not isinstance(entry.get("recordings"), dict):
            continue
        for rec in entry["recordings"].values():
            if isinstance(rec, dict) and isinstance(rec.get("file"), str) and isinstance(rec.get("bytes"), int):
                out[rec["file"]] = rec["bytes"]
    return out


def _sequences(manifest: dict[str, Any], table: str | None = None) -> int | None:
    n = (manifest.get("recordings") or {}).get("n") if isinstance(manifest.get("recordings"), dict) else None
    if isinstance(n, int):
        return n
    entry = (manifest.get("files") or {}).get(table) if table else None
    rec = entry.get("recordings") if isinstance(entry, dict) else None
    return len(rec) if isinstance(rec, dict) else None


def _linked(manifest: dict[str, Any]) -> int | None:
    """Sequences of a matching with at least one frame of the scene facts: one that the facts do not have is in it, but with no such frame."""
    table = (manifest.get("files") or {}).get("run_frame") if isinstance(manifest.get("files"), dict) else None
    recs = table.get("recordings") if isinstance(table, dict) else None
    if not isinstance(recs, dict):
        return _sequences(manifest, "match")
    none = [r for r in recs.values() if isinstance(r, dict) and (not r.get("rows") or (r.get("unknown_share") or {}).get("frame_key") == 1.0)]
    return len(recs) - len(none)


def _date(text: Any) -> str | None:
    try:
        d = datetime.fromisoformat(str(text))
    except ValueError:
        return None
    return f"{d.day} {_MONTHS[d.month - 1]} {d.year}"


def _short(value: Any) -> str | None:
    return str(value)[:8] if isinstance(value, str) and value else None


def _scene_facts(loc: Location) -> tuple[list[dict[str, Any]], int, dict[str, int]]:
    """(versions, unreadable, bytes of their files: one file may serve several versions)."""
    rows: list[dict[str, Any]] = []
    files: dict[str, int] = {}
    unreadable = 0
    for ident in [loc.pinned] if loc.pinned else _ids(loc, "dataset"):  # a results folder works on one version
        m = _unit(loc, "dataset", ident)
        if m is None:
            unreadable += 1
            continue
        groups = m.get("files") if isinstance(m.get("files"), dict) else {}
        failed = len(m.get("failed_recordings") or []) + len(m.get("skipped_recordings") or [])
        complete = bool(groups) and not failed and all(isinstance(g, dict) and g.get("complete", True) and not g.get("failed_recordings") for g in groups.values())
        frames = (groups.get("frame") or {}).get("rows") if isinstance(groups.get("frame"), dict) else None
        rows.append({
            "id": ident, "short": ident[:8], "date": _date(m.get("created_utc")), "created_utc": m.get("created_utc"),
            "sequences": _sequences(m, "recording"), "frames": frames if isinstance(frames, int) else None,
            "source": m.get("dataset_name") if isinstance(m.get("dataset_name"), str) else None,
            "labels": m.get("label_set") if isinstance(m.get("label_set"), str) else None,
            "complete": complete, "left_out": failed, "bytes": sum(_bytes(m).values()), "newest": False, "newest_complete": False,
        })
        files.update(_bytes(m))
    if rows:
        rows[-1]["newest"] = True
        done = [r for r in rows if r["complete"]]
        if done:
            done[-1]["newest_complete"] = True
    return rows, unreadable, files


def _used(facts: list[dict[str, Any]]) -> str | None:
    """The scene facts the tool uses: the newest complete ones, else the newest."""
    return next((f["id"] for f in facts if f["newest_complete"]), facts[-1]["id"] if facts else None)


def _nearest(runs: dict[str, dict[str, Any]], head: str, matching: list[dict[str, Any]], facts: str | None) -> dict[str, Any] | None:
    """The matching that makes an import ready: on the scene facts in use, of the import itself, else of the import it continues."""
    seen: set[str] = set()
    level = [head]
    while level:
        for x in reversed(matching):
            if x["_run"] in level and x["_facts"] == facts and not x["to_compare"]:
                return x
        seen.update(level)
        before = [y for r in level for y in (runs.get(r, {}).get("appended_from") or []) if isinstance(y, str)]
        level = [y for y in dict.fromkeys(before) if y not in seen]
    return None


def _model_name(run_name: Any, config: str | None, checkpoint: str | None) -> str:
    name = run_name.strip() if isinstance(run_name, str) else ""
    if name.lower() not in GENERIC_NAMES:
        return name
    parts = [p for p in (config, f"checkpoint {checkpoint}" if checkpoint else None) if p]
    return " + ".join(parts) if parts else "unnamed model"


def _label(loc: Location, ident: str) -> dict[str, Any] | None:
    """What is noted about the run (command ``label``); None: nothing."""
    found = nearest_entry(loc, "label", ident)
    return {k: found[1].get(k) for k in ("training_run", "checkpoint_name", "tags", "remark")} if found else None


def _range(r: EvalRange | None) -> str | None:
    """How far the model is judged, in words; None: not known (DR-45)."""
    return None if r is None else r.words()


def _models(loc: Location, used: str | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, dict[str, int], dict[str, int]]:
    """(models, matching, unreadable, bytes of model boxes by file, bytes of matching by file); ``used``: the scene facts in use."""
    unreadable = 0
    runs: dict[str, dict[str, Any]] = {}
    for ident in _ids(loc, "run"):
        m = _unit(loc, "run", ident)
        if m is None:
            unreadable += 1
        else:
            runs[ident] = m
    continued = {x for m in runs.values() for x in (m.get("appended_from") if isinstance(m.get("appended_from"), list) else [])}
    matching: list[dict[str, Any]] = []
    match_bytes: dict[str, int] = {}
    match_ids = _ids(loc, "match")
    own = {e["id"] for e in own_matches(loc)} if match_ids else set()
    for ident in match_ids:
        m = _unit(loc, "match", ident)
        if m is None:
            unreadable += 1
            continue
        match_bytes.update(_bytes(m))
        rules = m.get("rules") if isinstance(m.get("rules"), dict) else {}
        matcher = m.get("matcher") if isinstance(m.get("matcher"), dict) else {}
        matching.append({
            "id": ident, "short": ident[:8], "date": _date(m.get("created_utc")), "import": _short(m.get("run_id")), "_run": m.get("run_id"),
            "_facts": m.get("dataset_version"),
            "scene_facts": _short(m.get("dataset_version")), "sequences": _linked(m), "matcher": matcher.get("name"),
            "rules": sorted(str(r) for r in rules), "evaluation_range": _range(EvalRange.from_doc(m.get("evaluation_range"))), "to_compare": ident not in own,
            "bytes": sum(_bytes(m).values()),
        })
    all_bytes: dict[str, int] = {}
    models: dict[tuple[str, str], dict[str, Any]] = {}
    for ident, m in runs.items():
        all_bytes.update(_bytes(m, _RUN_TABLES))
        if ident in continued:
            continue                                       # an older step of a chain: the newest import has all its sequences
        config = m.get("config_name") if isinstance(m.get("config_name"), str) and m.get("config_name") else None
        sha = m.get("checkpoint_sha256") if isinstance(m.get("checkpoint_sha256"), str) and m.get("checkpoint_sha256") else None
        key = ("model", f"{config}|{sha}") if config or sha else ("family", str(m.get("run_family_id") or ident))
        limits = m.get("limits") if isinstance(m.get("limits"), dict) else {}
        score, boxes = limits.get("score_min"), limits.get("max_boxes")
        newest = _nearest(runs, ident, matching, used)
        n = _sequences(m, "prediction")
        imp = {
            "id": ident, "short": ident[:8], "date": _date(m.get("created_utc")), "created_utc": m.get("created_utc"), "sequences": n,
            "lowest_score": float(score) if isinstance(score, int | float) else None, "max_boxes": boxes if isinstance(boxes, int) else None,
            "evaluation_range": _range(noted_range(loc, ident)),
            "what_changed": m.get("change_note") if isinstance(m.get("change_note"), str) and m.get("change_note") else None,
            "label": _label(loc, ident), "synthetic": m.get("source_kind") == "synthetic", "bytes": sum(_bytes(m, _RUN_TABLES).values()),
            "ready": ({"matching": newest["short"], "scene_facts": newest["scene_facts"], "sequences": newest["sequences"]} if newest else None),
        }
        model = models.setdefault(key, {"name": None, "config": config, "checkpoint": _short(sha), "family": m.get("model_family"),
                                        "imports": [], "bytes": 0})
        model["imports"].append(imp)
        model["name"] = _model_name(m.get("run_name"), config, _short(sha))
    out = list(models.values())
    for model in out:
        model["bytes"] = sum(i["bytes"] for i in model["imports"])
        model["imports"].sort(key=lambda i: str(i["created_utc"] or ""))
    out.sort(key=lambda mo: str(mo["imports"][-1]["created_utc"] or ""), reverse=True)
    for x in matching:
        del x["_run"], x["_facts"]
    return out, matching, unreadable, all_bytes, match_bytes


def contents(location: str | Location) -> dict[str, Any]:
    """What a store holds, as plain data: ``scene_facts``, ``models`` (each with its newest ``imports``), ``matching``, ``sizes`` (bytes)
    and ``unreadable`` (units that could not be read at this moment). A path or a store that has nothing yet gives empty lists."""
    loc = open_existing(location)
    layout = check_layout(loc)
    facts, bad_facts, fact_bytes = _scene_facts(loc) if layout else ([], 0, {})
    models, matching, bad_runs, box_bytes, match_bytes = _models(loc, _used(facts)) if layout else ([], [], 0, {}, {})
    return {
        "name": loc.root.rstrip("/").rsplit("/", 1)[-1], "scene_facts": facts, "models": models, "matching": matching,
        "sizes": {"scene_facts": sum(fact_bytes.values()), "model_boxes": sum(box_bytes.values()), "matching": sum(match_bytes.values())},
        "unreadable": bad_facts + bad_runs,
        **({"base": {"name": loc.links[0].root.rsplit("/", 1)[-1], "dataset_version": loc.pinned}} if loc.links else {}),
    }


# -- words -----------------------------------------------------------------------------------------------------------
def human_size(n: int | None) -> str:
    if n is None:
        return NOT_RECORDED
    size = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1000 or unit == "GB":
            return f"{int(size)} B" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1000
    return f"{size:.1f} GB"


def _count(n: int | None, word: str) -> str:
    return NOT_RECORDED if n is None else f"{n} {word}{'' if n == 1 else 's'}"


def item(doc: dict[str, Any], ident: str) -> dict[str, Any]:
    """One thing of ``contents()`` by the first characters of its id (as printed, 8 characters): ``{"kind", ...}``. A model is found by its import."""
    found: list[dict[str, Any]] = [{"kind": "scene facts", **f} for f in doc["scene_facts"]]
    found += [{"kind": "import", "model": m["name"], "config": m["config"], "checkpoint": m["checkpoint"], **i} for m in doc["models"] for i in m["imports"]]
    found += [{"kind": "matching", **x} for x in doc["matching"]]
    hits = [x for x in found if ident and x["id"].startswith(ident)]
    if len(hits) != 1:
        raise UsageError(f"{ident[:80]!r} names {'more than one thing' if hits else 'nothing'} in this store; the ids are printed by `list --store`")
    return hits[0]


def _wrap(text: str, indent: str = "", more: str | None = None) -> list[str]:
    return textwrap.wrap(text, width=100, initial_indent=indent, subsequent_indent=indent if more is None else more) or [indent.rstrip()]


def render_text(doc: dict[str, Any]) -> str:
    """The README text of ``contents()``: the one-minute text, then scene facts, models with imports, matching. ASCII only."""
    out = [FIRST_LINE, ""]
    for line in ONE_MINUTE:
        out += _wrap(line)
    if "base" in doc:
        out += ["", *_wrap(f"THIS IS A RESULTS FOLDER: the scene facts below are not in it, they are in the store {doc['base']['name']!r}, which is only read. "
                           "Deleting this folder deletes the runs in it and nothing else.")]
    out += ["", *DIAGRAM, "", "FOLDERS (data is only in objects/; keep and copy the store as a whole)"]
    out += [f"  {name:<36}{what}" for name, what in FOLDERS]
    out += ["", "SCENE FACTS - what is true in each sequence, with the labels", "  (a sequence is one continuous piece of a drive)"]
    if not doc["scene_facts"]:
        out.append("  none yet. Models are listed below, but cannot be compared before scene facts exist.")
    for f in reversed(doc["scene_facts"]):
        marks = []
        if f["newest"] and f["newest_complete"]:
            marks.append("newest, complete (used by the tool)")
        else:
            marks += (["newest"] if f["newest"] else []) + (["newest complete (used by the tool)"] if f["newest_complete"] else [])
        out += _wrap(f"facts {f['short']}  {f['date'] or NOT_RECORDED}, {_count(f['sequences'], 'sequence')}, {_count(f['frames'], 'frame')}, "
                     f"{human_size(f['bytes'])}", "  ", "      ")
        if marks:
            out.append(f"      [{'; '.join(marks)}]")
        out += _wrap(f"labels: {f['labels'] or NOT_RECORDED}; original dataset: {f['source'] or NOT_RECORDED}", "      ")
        if not f["complete"]:
            out += _wrap(f"NOT COMPLETE: {f['left_out'] or 'some'} sequence(s) or tables were left out. The tool prefers a complete version.", "      ")
    out += ["", "MODELS - what each model produced", "  (an import is one set of saved boxes of a model, with its limits)"]
    if not doc["models"]:
        out.append("  none yet.")
    for model in doc["models"]:
        synth = any(i["synthetic"] for i in model["imports"])
        out.append(f"  {model['name']}{'  (synthetic: made from the labels plus known noise, not a real model)' if synth else ''}")
        out.append(f"      config: {model['config'] or NOT_RECORDED}, checkpoint: {model['checkpoint'] or NOT_RECORDED}, "
                   f"family: {model['family'] or NOT_RECORDED}")
        for i in reversed(model["imports"]):
            score = NOT_RECORDED if i["lowest_score"] is None else f"{i['lowest_score']:g}"
            boxes = NOT_RECORDED if i["max_boxes"] is None else str(i["max_boxes"])
            out += _wrap(f"import {i['short']}  {i['date'] or NOT_RECORDED}, boxes for {_count(i['sequences'], 'sequence')}, "
                         f"lowest score {score}, maximum boxes {boxes}, evaluation range {i['evaluation_range'] or NOT_RECORDED}, {human_size(i['bytes'])}", "      ", "          ")
            out.append(f"          what changed: {i['what_changed'] or NOT_RECORDED}")
            said = i["label"] or {}
            for text in (f"training run {said['training_run']}, checkpoint file {said['checkpoint_name']}" if said.get("training_run") else "",
                         f"tags: {', '.join(said['tags'])}" if said.get("tags") else "", f"remark: {said['remark']}" if said.get("remark") else ""):
                if text:
                    out += _wrap(text, "          ", "          ")
            r = i["ready"]
            if r is None:
                out.append("          NOT READY to compare: the boxes are not connected with the labels yet (no matching on the scene facts in use).")
            else:
                of = "" if i["sequences"] is None or r["sequences"] is None else f" of {i['sequences']}"
                out += _wrap(f"ready to compare: {r['sequences'] if r['sequences'] is not None else NOT_RECORDED}{of} sequences "
                             f"(matching {r['matching']} on facts {r['scene_facts'] or NOT_RECORDED})", "          ")
    out += ["", "MATCHING - connects the boxes of an import with the labels of scene facts"]
    if not doc["matching"]:
        out.append("  none yet.")
    for x in reversed(doc["matching"]):
        rules = ", ".join(x["rules"]) if x["rules"] else NOT_RECORDED
        out += _wrap(f"matching {x['short']}  {x['date'] or NOT_RECORDED}, import {x['import'] or NOT_RECORDED} against facts "
                     f"{x['scene_facts'] or NOT_RECORDED}, {_count(x['sequences'], 'sequence')}, matcher {x['matcher'] or NOT_RECORDED}, "
                     f"rules: {rules}, evaluation range {x['evaluation_range'] or NOT_RECORDED}{' (only for comparisons)' if x['to_compare'] else ''}, {human_size(x['bytes'])}", "  ", "      ")
    s = doc["sizes"]
    out += ["", f"SIZE of the data files: scene facts {human_size(s['scene_facts'])}, model boxes {human_size(s['model_boxes'])}, "
                f"matching {human_size(s['matching'])}."]
    if doc["unreadable"]:
        out += _wrap(f"{doc['unreadable']} item(s) could not be read just now (something may be writing to the store). "
                     "Make this file again later.")
    out += ["", "NIGHT WORK FOLDERS"]
    out += _wrap(f"Folders beside this one whose name starts with {doc['name']}.night hold the work of night runs. Do not touch one while a "
                 "night run is still adding sequences. After the night is checked it can be deleted; the boxes then exist only in this store, "
                 "so a loss means a new GPU run.")
    return "\n".join(out) + "\n"


# -- writing ---------------------------------------------------------------------------------------------------------
def _is_ours(loc: Location, path: str) -> bool:
    try:
        return loc.read_bytes(path)[:400].decode("utf-8", "replace").lstrip("﻿").startswith(FIRST_LINE)
    except OSError:
        return False


def write_readme(location: str | Location) -> str:
    """Write ``README.txt`` at the top of the store: ``written``, or ``kept`` when a README that is not ours is there. The text goes to
    a temporary name that no other writer uses, then one rename (an object store: one put)."""
    loc = open_existing(location)
    text = render_text(contents(loc)).encode("utf-8")
    target = loc.path(README)
    if loc.exists(target) and not _is_ours(loc, target):
        return "kept"
    if not loc.is_local:
        loc.write_bytes(target, text)
        return "written"
    fd, tmp = tempfile.mkstemp(prefix=f"{README}.", suffix=".partial", dir=loc.root)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(text)
        with contextlib.suppress(OSError):
            os.chmod(tmp, 0o644)
        os.replace(tmp, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    return "written"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sensor_state.store.describe", description="Describe a results store in plain words.")
    ap.add_argument("store", help="the store folder")
    ap.add_argument("--write", action="store_true", help=f"write {README} into the store instead of printing the text")
    a = ap.parse_args(argv)
    try:
        if a.write:
            print(json.dumps({"readme": write_readme(a.store)}))
        else:
            sys.stdout.buffer.write(render_text(contents(a.store)).encode("utf-8"))
    except UsageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
