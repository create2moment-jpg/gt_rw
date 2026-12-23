"""Build the scene facts of a Loomy dataset into a sensor state store: no checkpoint, no torch, no GPU (``commands/64_scene_facts.sh``).

Scene facts depend on the data only (docs/architecture/STORAGE.md section 2). Which sensors a model has is chosen when asking
(docs/architecture/SENSOR_SETS.md). NIGHT_CAMERAS (default fc1, read by both this tool and the night) only says which
cameras the as-built totals count. The arguments given to ``python -m sensor_state build`` come from
``overnight.facts_build_args``, the function the night uses too: the same settings give the same facts, so a later night
finds them and computes nothing again.

Modes: ``check`` (reads the dataset, writes nothing), ``try`` (a few sequences into ``<store>_rehearsal``), ``build``
(all, or the first N). Calling it again continues: the engine computes only what is missing; a stop (Ctrl-C) is safe.
Standard library only; state and logs in ``<store>.facts`` (``<store>.facts_rehearsal`` for a try).
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import signal
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
ov: Any = importlib.import_module("overnight")  # the night's helpers and its argument functions

MODES = ("check", "try", "build")
TRY_SEQUENCES = 3
RESULT_TAG = "SCENE_FACTS_USE "  # the line the workbench reads to offer "Open in player" (JSON: store, data, split)
FACTS_DIR = ov.SS_SRC / "sensor_state" / "facts"
SPINE = ("recording", "frame", "object", "track")


def fact_groups() -> list[str]:
    """The names of the fact groups the installed sensor_state offers (one file each)."""
    return sorted(p.stem for p in FACTS_DIR.glob("*.py") if not p.name.startswith("_"))


def parse_groups(text: str) -> list[str]:
    """``'object_radar, object_lidar'`` -> the names; empty or ``all`` -> ``[]`` (all groups). A wrong name is a ``ValueError``."""
    names = [x.strip() for x in text.replace(";", ",").replace(" ", ",").split(",") if x.strip()]
    if not names or [x.lower() for x in names] == ["all"]:
        return []
    known = fact_groups()
    bad = [x for x in names if x not in known]
    if bad:
        raise ValueError(f"unknown fact group {', '.join(bad)}; the groups are: {', '.join(known)}")
    return list(dict.fromkeys(names))


def settings_from_args(a: argparse.Namespace) -> ov.Settings:
    s = ov.Settings()
    s.data = a.data.strip()
    s.split = a.split.strip().upper()
    s.reader_split = ov.SPLIT_FOLDERS.get(s.split, s.split.lower())
    s.dataset_name = a.dataset_name.strip() or s.dataset_name
    s.dataset_version = str(a.dataset_version).strip() or s.dataset_version
    s.labels = a.labels.strip() or "auto"
    s.cameras = ov._env("NIGHT_CAMERAS", s.cameras)  # not a form field: only the as-built totals count these; the sensor set of a model is chosen when asking
    s.workers = a.workers.strip() or "auto"
    s.groups = parse_groups(a.groups)
    base = a.store.strip()
    s.store = base + ("_rehearsal" if a.mode == "try" else "")
    suffix = ".facts_rehearsal" if a.mode == "try" else ".facts"
    s.work = base + suffix
    s.ss_python = a.python or sys.executable
    return s


def problems_of(s: ov.Settings, base_store: str) -> list[str]:
    """What stops everything before a dataset is read (plain words)."""
    bad: list[str] = []
    if not s.data or not Path(s.data).is_dir():
        bad.append(f"the dataset folder is not a folder: '{s.data}'")
    if not base_store or base_store in (".", "/"):
        bad.append("give a result folder (a new folder for the results store)")
    elif s.data and Path(s.data).is_dir():
        d, r = Path(s.data).resolve(), Path(base_store).resolve()
        if r == d or d in r.parents:
            bad.append("the results store must not be inside the dataset folder (the dataset stays read only)")
        if r == ov.WS or r in ov.WS.parents:
            bad.append("the results store must be a folder of its own, outside the workbench")
    if s.split not in ov.SPLIT_FOLDERS:
        bad.append(f"the split '{s.split}' is not one of {', '.join(ov.SPLIT_FOLDERS)}")
    if not s.dataset_version.isdigit():
        bad.append("the dataset version must be a number")
    if s.workers != "auto" and not (s.workers.isdigit() and int(s.workers) >= 1):
        bad.append("workers must be 'auto' or a number of at least 1")
    return bad


def folder_bytes(path: Path) -> int:
    total = 0
    for p in path.rglob("*"):
        with contextlib.suppress(OSError):
            if p.is_file():
                total += p.stat().st_size
    return total


def fmt_size(n: float) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{n / 1e6:.1f} MB"


def newest_manifest(store: Path) -> dict[str, Any] | None:
    docs: list[dict[str, Any]] = []
    for f in store.glob("datasets/*/manifest.json"):
        with contextlib.suppress(OSError, ValueError):
            docs.append(json.loads(f.read_text(encoding="utf-8")))
    return max(docs, key=lambda m: str(m.get("created_utc", ""))) if docs else None


def unknown_lines(manifest: dict[str, Any] | None) -> list[str]:
    """Per fact group: the mean share of unknown values over its columns and the worst column ("unknown" = the data cannot tell)."""
    out: list[str] = []
    for name, entry in ((manifest or {}).get("files") or {}).items():
        if name in SPINE:
            continue
        share = {k: v for k, v in (entry.get("unknown_share") or {}).items() if isinstance(v, int | float)}
        if not share:
            continue
        worst = max(share, key=lambda k: share[k])
        out.append(f"  {name}: {100 * sum(share.values()) / len(share):.0f}% unknown on average (most unknown: {worst} {100 * share[worst]:.0f}%)")
    return out


def plan_of(n: ov.Night, hashes: list[str]) -> dict[str, Any] | None:
    """The engine's dry run (writes nothing): per group how many sequences still have to be computed."""
    s = n.s
    rec = ov.write_recordings_file(n, hashes)
    rc, doc = n.ss("plan", [*ov.facts_build_args(s, rec, "1"), "--dry-run"])
    if doc is None or rc not in (0, 1):
        return None
    return doc.get("result") or None


def todo_sequences(plan: dict[str, Any]) -> int:
    return max((int(g.get("recordings_to_compute", 0)) for g in plan.get("groups", [])), default=0)


def log_tail(n: ov.Night, name: str) -> str:
    f = n.work / "logs" / f"{name}.log"
    try:
        lines = [x for x in f.read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()]
    except OSError:
        return ""
    return " | ".join(lines[-3:])


def choose(hashes: list[str], count: str, mode: str) -> tuple[list[str], str]:
    """The sequences to build: all, the first N (N given), or a few (try). Returns (hashes, error)."""
    if count.strip():
        if not count.strip().isdigit() or int(count) < 1:
            return [], "number of sequences must be a whole number of at least 1 (empty = all)"
        return hashes[:int(count)], ""
    return (hashes[:TRY_SEQUENCES] if mode == "try" else hashes), ""


def watch(n: ov.Night, total: int, before: int, t0: float, stop: threading.Event, every_s: float) -> None:
    """A progress line every ``every_s`` seconds: the store grows by one file per group and sequence."""
    objects = Path(n.s.store) / "objects"
    while not stop.wait(every_s):
        done = max(0, len(list(objects.glob("*.parquet"))) - before) if objects.is_dir() else 0
        frac = min(1.0, done / total) if total else 0.0
        el = time.time() - t0
        eta = f", about {ov.fmt_s(el / frac - el)} to go" if frac > 0.02 else ""
        n.say(f"progress: about {100 * frac:.0f}% of the work is written, {ov.fmt_s(el)} so far{eta}")


def report(n: ov.Night, mode: str, hashes: list[str], doc: dict[str, Any] | None, rc: int, seconds: float) -> int:
    """The closing lines (plain words); returns the exit code."""
    s = n.s
    store = Path(s.store)
    manifest = newest_manifest(store)
    skipped = sorted((manifest or {}).get("skipped_recordings") or [])
    failed_groups = [g for g, e in ((manifest or {}).get("files") or {}).items() if e.get("failed_recordings")]
    problems = [p for p in (doc or {}).get("problems", []) if isinstance(p, dict)]
    done = 0 if doc is None else len(hashes) - len(skipped)
    lines = [f"sequences done: {done} of {len(hashes)}"]
    if skipped or problems or doc is None:
        notes = [p for p in problems if p.get("code") in ov.NOTES]  # said about sequences that are in the store
        real = [p for p in problems if p.get("code") not in ov.NOTES]
        lines.append((f"failed: {len(skipped)} sequence(s)" if skipped or real or doc is None else "failed: none")
                     + ("" if doc is not None else "; the build did not answer: " + log_tail(n, "build")))
        for p in real[:10]:
            lines.append(f"  {p.get('where') or p.get('code', '')}: {p.get('text', '')}")
        if len(real) > 10:
            lines.append(f"  and {len(real) - 10} more (see {n.work / 'logs' / 'build.log'})")
        for code, text in ov.NOTES.items():
            if n_seq := sum(1 for p in notes if p.get("code") == code):
                lines.append(f"note: in {n_seq} sequence(s) {text} (nothing to do; details in {n.work / 'logs' / 'build.log'})")
        if failed_groups:
            lines.append(f"  groups with missing sequences: {', '.join(failed_groups)}")
    else:
        lines.append("failed: none")
    rows = {t: int(((manifest or {}).get("files") or {}).get(t, {}).get("rows") or 0) for t in ("object", "frame")}
    lines.append(f"labelled objects in the store: {rows['object']} in {rows['frame']} frames")
    if doc is not None and not rows["object"]:
        lines.append("  NOTHING TO SHOW: no labelled object was found, so this store has no facts. Check the split, the dataset name and version.")
    size = folder_bytes(store) if store.is_dir() else 0
    lines.append(f"size of the store: {fmt_size(size)} ({store})")
    lines.append(f"time: {ov.fmt_s(seconds)}" + (f", about {ov.fmt_s(seconds / max(1, done))} per sequence" if done else ""))
    shares = unknown_lines(manifest)
    if shares:
        lines.append("unknown values (the data cannot tell; they stay unknown, they are not guessed):")
        lines += shares
    if done:
        (n.work / "measure.json").write_text(json.dumps({"seconds_per_sequence": round(seconds / done, 2), "mb_per_sequence": round(size / 1e6 / done, 2)}),
                                             encoding="utf-8")
    real = [p for p in problems if p.get("code") not in ov.NOTES]
    ok = doc is not None and not skipped and not real and rc in (0, 1) and rows["object"] > 0  # 1 = the build has something to say; a note is no failure
    if mode == "try":
        lines.append("next: look at the numbers above; if they are fine, run again with the mode 'build' (all sequences, into the result folder without _rehearsal).")
    elif ok:
        lines.append("next: 'Open in player' (Run Control, below this log, or the play button of the run) shows the facts; 'Add a model' fills the form of a model run "
                     "(terminal: sh commands/63_overnight.sh, same dataset folder and result folder). It finds these facts and computes none of them again.")
    else:
        lines.append("next: run the same command again; it computes only what is missing. The lines above say what failed.")
    for ln in lines:
        n.say(ln)
    if rows["object"]:
        print(RESULT_TAG + json.dumps({"store": str(store), "data": s.data, "split": s.reader_split}), flush=True)
    return 0 if ok else 1


def run_check(n: ov.Night, base_store: str) -> tuple[list[str], list[str]]:
    """The checks (writes nothing outside n.work): returns (problems, hashes)."""
    s = n.s
    bad = problems_of(s, base_store)
    for label, path in (("results store", base_store),):
        if path:
            n.say(f"free disk at the {label}: {ov.free_gb(path):.0f} GB")
    hashes: list[str] = []
    if not bad:
        hashes, why = ov.doctor_keys(s, n)
        if not hashes:
            bad.append("the dataset cannot be read by the sensor_state Loomy reader, or the split has no sequences"
                       f"{': ' + why if why else ''} (see {n.work / 'logs' / 'doctor.log'}; check the split, dataset name and version)")
        else:
            n.say(f"dataset: {len(hashes)} sequences found in split '{s.reader_split}'" + (f" ({why})" if why else ""))
    return bad, hashes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="scene_facts", description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=MODES, default="check")
    ap.add_argument("--data", default="", help="the Loomy dataset folder (read only)")
    ap.add_argument("--store", default="", help="the results store folder (new or an earlier one: the build continues)")
    ap.add_argument("--split", default="TEST")
    ap.add_argument("--dataset-name", default="dyo_ground_truth")
    ap.add_argument("--dataset-version", default="14")
    ap.add_argument("--labels", default="auto", help="auto, or the label stream that counts (label_dyo, label_dyo_ground_truth)")
    ap.add_argument("--sequences", default="", help="build only the first N sequences (empty = all)")
    ap.add_argument("--groups", default="", help="fact groups, comma separated (empty = all)")
    ap.add_argument("--workers", default="auto")
    ap.add_argument("--python", default="", help="python that runs sensor_state (default: this one)")
    ap.add_argument("--progress-every", type=float, default=60.0, help="seconds between progress lines")
    a = ap.parse_args(argv)
    try:
        s = settings_from_args(a)
    except ValueError as exc:
        print(f"CHECK FAILED: {exc}", flush=True)
        return 2
    base_store = a.store.strip()
    keep = None
    if a.mode == "check":  # writes nothing: its notes go to a folder that is removed at the end
        keep = tempfile.TemporaryDirectory(prefix="scene_facts_check_")
        s.work = keep.name
    try:
        return _run(a, s, base_store)
    finally:
        if keep is not None:
            keep.cleanup()


def _run(a: argparse.Namespace, s: ov.Settings, base_store: str) -> int:
    bad_early = problems_of(s, base_store)
    if bad_early:  # before any folder is made
        for p in bad_early:
            print("CHECK FAILED: " + p, flush=True)
        return 2
    n = ov.Night(s)

    def handler(_signum: int, _frame: Any) -> None:
        ov.STOP.set()
        if n.child is not None:
            ov.terminate(n.child)

    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)
    n.say(f"workbench version {ov.version_text()}")
    n.say(f"mode {a.mode}: dataset {s.data}, split {s.split}, store {s.store}, "
          f"groups {', '.join(s.groups) if s.groups else 'all'}")
    if s.groups:
        n.say("only some fact groups are built: this store is incomplete until it is built again with all groups (the night does that too)", warn=True)
    bad, hashes = run_check(n, base_store)
    if not bad:
        place = {k: i for i, k in enumerate(s.label_order)}  # "the first N" are the first N of the player's list (by time)
        hashes, err = choose(sorted(hashes, key=lambda k: place.get(k, len(place))), a.sequences, a.mode)
        if err:
            bad.append(err)
    for p in bad:
        n.say("CHECK FAILED: " + p, warn=True)
    if bad:
        return 2
    plan = plan_of(n, hashes)
    if plan is None:
        n.say(f"CHECK FAILED: the plan could not be made ({log_tail(n, 'plan')})", warn=True)
        return 2
    todo = todo_sequences(plan)
    n.say(f"plan: {len(hashes)} sequences chosen; {len(hashes) - todo} already have all their facts in the store, {todo} still to compute")
    open_groups = [g for g in plan.get("groups", []) if g.get("action") == "compute"]
    if open_groups and len({(g["recordings_to_compute"], g.get("reason")) for g in open_groups}) == 1:
        n.say(f"  all {len(open_groups)} groups: {open_groups[0]['recordings_to_compute']} sequences to compute ({open_groups[0].get('reason', '')})")
    else:
        for g in open_groups:
            n.say(f"  {g['name']}: {g['recordings_to_compute']} sequences to compute ({g.get('reason', '')})")
    if plan.get("unreadable_recordings"):
        n.say(f"{plan['unreadable_recordings']} sequence(s) cannot be read; they will be listed as failed", warn=True)
    est = Path(base_store + ".facts_rehearsal") / "measure.json"
    if todo and est.is_file():
        with contextlib.suppress(OSError, ValueError, KeyError):
            m = json.loads(est.read_text(encoding="utf-8"))
            n.say(f"estimate from the try: about {ov.fmt_s(m['seconds_per_sequence'] * todo)} and {m['mb_per_sequence'] * todo / 1000:.1f} GB for what is left")
    elif todo and a.mode != "try":
        n.say("estimate: none yet; run the mode 'try' first and it is printed here")
    if a.mode == "check":
        n.say("check passed; nothing was written")
        n.say("next: run again with 'build' (Run Control: Build now)" if todo else "next: nothing to build (Run Control: Open in player)")
        return 0
    if not todo:
        n.say("nothing to compute: the facts of these sequences are all there")
        return report(n, a.mode, hashes, {"result": {"status": "nothing_to_do"}, "problems": []}, 0, 0.0)
    free = ov.free_gb(s.store)
    if free < 5:
        n.say(f"only {free:.1f} GB free at the store: the build may stop for lack of space", warn=True)
    objects = Path(s.store) / "objects"
    before = len(list(objects.glob("*.parquet"))) if objects.is_dir() else 0
    total = sum(int(g.get("recordings_to_compute", 0)) for g in plan.get("groups", []))
    n.status(f"building the facts of {todo} sequences")
    stop, t0 = threading.Event(), time.time()
    watcher = threading.Thread(target=watch, args=(n, total, before, t0, stop, a.progress_every), daemon=True)
    watcher.start()
    try:
        rc = ov.build_facts(n, hashes, ov.facts_workers(s))
    finally:
        stop.set()
    seconds = time.time() - t0
    doc = None
    res = n.work / "ss_build.json"
    with contextlib.suppress(OSError, ValueError):
        doc = json.loads(res.read_text(encoding="utf-8"))
    if ov.STOP.is_set():
        n.say("stopped: what is written is kept; run the same command again to continue")
        return 130
    return report(n, a.mode, hashes, doc, rc, seconds)


if __name__ == "__main__":
    raise SystemExit(main())
