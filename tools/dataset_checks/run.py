"""Run one dataset check over many recordings, or all of them (``commands/66_dataset_check.sh``, docs/dataset_checks/README.md).

A check is one file in this folder with ``TITLE``, ``VERSION``, ``measure(reader, key) -> dict`` (one recording; ``{"why": ...}`` when it cannot be
measured), ``summary(results) -> dict``, ``lines(summary) -> list[str]`` (the table for the log) and ``verdict(summary) -> str``; if it can, ``worst(result) -> float``;
with limits in a file of their own, ``RULES_FILE``. This runner adds: parallel work, progress, stop and continue, the report.

The dataset is only read. In ``<out>/<check>``: ``results.jsonl`` (one line per recording, written at once, so a stop loses nothing),
``settings.json``, ``report.json``. Calling it again continues; recordings that failed to read are tried again. A changed rule file never continues older results.
The test split is refused: checks may lead to design choices.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import json
import multiprocessing
import os
import re
import signal
import sys
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, BrokenExecutor, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TRY_RECORDINGS = 5
MAX_AUTO_WORKERS = 16
_reader: Any = None


def checks() -> list[str]:
    return sorted(p.stem for p in HERE.glob("*.py") if p.stem != "run" and not p.stem.startswith("_"))


def load(name: str) -> Any:
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    return importlib.import_module(name)


def open_reader(p: dict[str, Any]) -> Any:
    for src in ("sensor_state", "sensor_state_loomy"):
        path = str(ROOT / "modules" / src / "src")
        if path not in sys.path:
            sys.path.insert(0, path)
    from sensor_state.core.spec import LinkConfig
    from sensor_state_loomy.reader import LoomyReader

    return LoomyReader(p["data"], p["split"], LinkConfig(), label_stream=p["label_stream"], catalog_name=p["dataset_name"],
                       catalog_version=p["dataset_version"])


def _start(p: dict[str, Any]) -> None:
    global _reader
    for s in (signal.SIGINT, signal.SIGTERM):  # a stop reaches the whole group; the main process decides
        signal.signal(s, signal.SIG_IGN)
    if sys.platform != "win32":
        os.nice(10)
    _reader = open_reader(p)


def _one(check: str, key: str) -> dict[str, Any]:
    try:
        return load(check).measure(_reader, key)
    except Exception as e:  # one bad recording must not end a run over thousands; it is counted and reported
        return {"failed": type(e).__name__}


def tag(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def text_digest(path: Path) -> str:
    """sha256 of a text file, the same on Windows and Linux."""
    return hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()


def settings_of(check: Any, name: str, params: dict[str, Any]) -> dict[str, Any]:
    """What results must share to stand in one folder: the data, the check with its version and, if it has one, its rule file."""
    rules = {"rules_sha256": text_digest(Path(check.RULES_FILE))} if hasattr(check, "RULES_FILE") else {}
    return {**params, "check": name, "version": check.VERSION, **rules}


def why_not_continue(old: dict[str, Any], new: dict[str, Any]) -> str:
    """Why results with the settings ``old`` cannot be continued with ``new``; "" = they can. Runs from before the digest was stored have none and go on."""
    if {**old, "rules_sha256": ""} != {**new, "rules_sha256": ""}:
        return "holds results of other settings or of another version of the check"
    if "rules_sha256" in old and old["rules_sha256"] != new.get("rules_sha256"):
        return "holds results made with other rules: the rule file has changed since then, and old and new numbers must not be mixed"
    return ""


def read_results(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            with contextlib.suppress(ValueError):  # the last line can be cut off by a stop
                row = json.loads(line)
                out[row.pop("id")] = row
    return out


def choose(rows: list[tuple[str, str]], n: int) -> list[tuple[str, str]]:
    """``n`` recordings spread over the whole list (0 = all)."""
    if n <= 0 or n >= len(rows):
        return rows
    return [rows[i] for i in np.linspace(0, len(rows) - 1, n).astype(int)]


def choose_per_kind(rows: list[tuple[str, str]], n: int) -> list[tuple[str, str]]:
    """``n`` recordings of every kind of label, each spread over its list (0 = all): the few manual ones are never drowned by the automatic ones."""
    kinds = sorted({kind for _, kind in rows}, key=lambda k: (k != "manual", k))
    return [r for kind in kinds for r in choose([x for x in rows if x[1] == kind], n)]


def versions_there(data: Path, split: str) -> list[str]:
    """Names of the dataset versions in the folder, for the error text."""
    with contextlib.suppress(OSError):
        for base in (data / split, data):
            if (base / "dataset").is_dir():
                return sorted(n for n in os.listdir(base / "dataset") if re.search(rf"_{split}_v\d+$", n))
    return []


def auto_workers() -> int:
    """Half of the cores, and not more than half of the free memory holds (every process opens the dataset tables once)."""
    n = min(MAX_AUTO_WORKERS, (os.cpu_count() or 2) // 2)
    with contextlib.suppress(OSError, KeyError, ValueError):  # Linux only; elsewhere the cores decide
        def kb(path: str, name: str) -> int:
            return int(dict(x.split(":", 1) for x in Path(path).read_text(encoding="utf-8").splitlines() if ":" in x)[name].split()[0])

        n = min(n, kb("/proc/meminfo", "MemAvailable") // 2 // (kb("/proc/self/status", "VmRSS") + 1_000_000))
    return max(1, n)


def report(check: Any, results: list[dict[str, Any]], chosen: int, params: dict[str, Any]) -> dict[str, Any]:
    good = [r for r in results if "failed" not in r]
    s = check.summary(good)
    doc = {"check": check.TITLE, "version": check.VERSION, "split": params["split"], "dataset_version": params["dataset_version"] or "newest", "recordings_chosen": chosen, "recordings_done": len(good),
           "failed_to_read": dict(Counter(r["failed"] for r in results if "failed" in r)), "verdict": check.verdict(s), "summary": s}
    if len(good) < chosen:
        doc["verdict"] = f"PARTIAL ({len(good)} of {chosen} recordings). {doc['verdict']}"
    return doc


def write_for_page(name: str, mode: str, doc: dict[str, Any], table: list[str]) -> None:
    """The report once more in the folder of this run (``RUN_DIR``), where the page "GT quality" of the workbench reads it. Without such a folder: nothing."""
    run = os.environ.get("RUN_DIR", "")
    if run and Path(run).is_dir():
        (Path(run) / "report").mkdir(exist_ok=True)
        page = {"schema": "gtwb.dataset_check/1", "name": name, "mode": mode, "lines": table, **{k: v for k, v in doc.items() if k != "summary"}}
        (Path(run) / "report" / "dataset_check.json").write_text(json.dumps(page, indent=1), encoding="utf-8")


def write_worst(check: Any, folder: Path, rows: list[tuple[str, str]], have: dict[str, dict[str, Any]]) -> Path | None:
    """``worst.csv``: the recordings by name, the worst first, for checks with ``worst(result) -> float | None``. It stays beside the results; the report has no names."""
    if not hasattr(check, "worst"):
        return None
    got = [(v, key, kind) for key, kind in rows if (r := have.get(tag(key))) and "failed" not in r and (v := check.worst(r))]
    path = folder / "worst.csv"
    path.write_text("\n".join(["recording,labels,share", *(f"{key},{kind},{v:.5f}" for v, key, kind in sorted(got, key=lambda g: (-g[0], g[1])))]) + "\n", encoding="utf-8")
    return path if got else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", required=True, choices=checks())
    ap.add_argument("--mode", default="try", choices=["try", "run"], help=f"try: {TRY_RECORDINGS} recordings with a time estimate; run: all, or --recordings")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True, help="a folder of its own, outside the dataset")
    ap.add_argument("--split", default="TRAIN", help="TRAIN or VAL")
    ap.add_argument("--labels", default="manual", choices=["manual", "auto", "all"])
    ap.add_argument("--recordings", default="", help="empty or 0 = all; else so many of each kind of label, spread over the list")
    ap.add_argument("--workers", default="auto")
    ap.add_argument("--label-stream", default="label_dyo_ground_truth")
    ap.add_argument("--dataset-name", default="")
    ap.add_argument("--dataset-version", type=int, default=0, help="0 = the newest")
    a = ap.parse_args(argv)
    split = a.split.lower()
    if split not in ("train", "val"):
        print("CHECK FAILED: only the splits TRAIN and VAL; test recordings must not lead to design choices.")
        return 2
    data, out = Path(a.data).resolve(), Path(a.out).resolve()
    if not data.is_dir():
        print("CHECK FAILED: the dataset folder is not a folder.")
        return 2
    if out == data or data in out.parents:
        print("CHECK FAILED: the result folder must be outside the dataset (the dataset stays read only).")
        return 2
    if a.workers != "auto" and not (a.workers.isdigit() and int(a.workers) >= 1):
        print("CHECK FAILED: workers must be 'auto' or a number of at least 1.")
        return 2
    if a.recordings and not a.recordings.isdigit():
        print("CHECK FAILED: the number of recordings must be a whole number (empty = all).")
        return 2
    check = load(a.check)
    params = {"data": str(data), "split": split, "label_stream": a.label_stream, "dataset_name": a.dataset_name, "dataset_version": a.dataset_version}
    try:
        rows = [(r.recording_key, r.label_kind or "none") for r in open_reader(params).recordings()]
    except ValueError as e:
        print(f"CHECK FAILED: {e}. In the folder: {', '.join(versions_there(data, split)) or 'no dataset versions'}. Set the dataset version to one of them.")
        return 2
    counts = Counter(kind for _, kind in rows)
    print(f"dataset: {len(rows)} recordings in {split}, version {a.dataset_version or 'newest'} ({', '.join(f'{v} {k}' for k, v in counts.items())})", flush=True)
    rows = choose_per_kind([r for r in rows if a.labels in ("all", r[1])], TRY_RECORDINGS if a.mode == "try" else int(a.recordings or 0))
    if not rows:
        print(f"CHECK FAILED: no recordings with {a.labels} labels in {split}. Choose other labels.")
        return 2

    folder = out / (a.check + ("_try" if a.mode == "try" else ""))
    folder.mkdir(parents=True, exist_ok=True)
    settings = settings_of(check, a.check, params)
    sf, rf = folder / "settings.json", folder / "results.jsonl"
    old = json.loads(sf.read_text(encoding="utf-8")) if sf.is_file() else None
    if old is not None and (why := why_not_continue(old, settings)):
        if a.mode == "run":
            print(f"CHECK FAILED: {folder} {why}. Choose a new result folder.")
            return 2
        rf.unlink(missing_ok=True)  # a try is only a try: start it afresh
        old = None
    if old is not None and "rules_sha256" in settings and "rules_sha256" not in old:
        print("note: these results are from before the rule file was recorded. If the rules have changed since, this folder will hold results of two versions.")
    if old is None:  # else the file stays: today's digest would claim something about the results that are already there
        sf.write_text(json.dumps(settings, indent=1), encoding="utf-8")
    have = read_results(rf)
    todo = [r for r in rows if "failed" in have.get(tag(r[0]), {"failed": ""})]
    n = int(a.workers) if a.workers != "auto" else auto_workers()
    n = max(1, min(n, len(todo)))
    print(f"plan: {len(rows)} recordings, {len(rows) - len(todo)} already done, {len(todo)} to do with {n} processes", flush=True)

    stop = died = False

    def on_stop(_s: int, _f: Any) -> None:
        nonlocal stop
        stop = True

    old = {s: signal.signal(s, on_stop) for s in (signal.SIGINT, signal.SIGTERM)}
    t0 = last = time.time()
    done = 0
    try:
        if todo:
            with rf.open("a", encoding="utf-8") as f, ProcessPoolExecutor(n, multiprocessing.get_context("spawn"), _start, (params,)) as pool:
                if rf.stat().st_size and not rf.read_bytes().endswith(b"\n"):
                    f.write("\n")  # a line cut off by an earlier stop
                queue, running = iter(todo), {}
                while True:
                    while not stop and len(running) < 2 * n and (nxt := next(queue, None)):
                        running[pool.submit(_one, a.check, nxt[0])] = nxt
                    if not running:
                        break
                    for fut in wait(running, timeout=5, return_when=FIRST_COMPLETED).done:
                        key, kind = running.pop(fut)
                        row = {"id": tag(key), "labels": kind, **fut.result()}
                        have[row["id"]] = {k: v for k, v in row.items() if k != "id"}
                        f.write(json.dumps(row) + "\n")
                        f.flush()
                        done += 1
                    if done and (time.time() - last > 30 or done == len(todo)):
                        last = time.time()
                        left = (last - t0) / done * (len(todo) - done) / 60
                        print(f"progress: {done} of {len(todo)} done, about {left:.0f} min to go", flush=True)
    except BrokenExecutor:  # a process was killed from outside, most often because the memory was full
        died = True
    finally:
        for s, h in old.items():
            signal.signal(s, h)
    doc = report(check, [have[t] for k, _ in rows if (t := tag(k)) in have], len(rows), params)
    table = check.lines(doc["summary"])
    (folder / "report.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    write_for_page(a.check, a.mode, doc, table)
    worst = write_worst(check, folder, rows, have)
    for line in table:
        print(line)
    if doc["failed_to_read"]:
        print(f"failed to read: {doc['failed_to_read']}")
    print(f"RESULT: {doc['verdict']}\nreport: {folder / 'report.json'} (no recording names, places or paths inside)")
    if worst:
        print(f"worst recordings by name, only for this machine: {worst}")
    if died:
        print("CHECK FAILED: a process was killed, most likely the memory was full. Start it again with fewer workers; it continues.")
        return 1
    if stop:
        print("next: stopped. Start it again with the same settings; it continues.")
        return 1
    if a.mode == "try" and done:
        total = sum(v for k, v in counts.items() if a.labels in ("all", k))
        print(f"next: mode run. All {total} recordings take about {(time.time() - t0) / done * total / 3600:.1f} hours with {n} processes.")
    if doc["failed_to_read"]:
        print("next: start it again; only the recordings that failed to read are tried again.")
    return 0 if doc["recordings_done"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
