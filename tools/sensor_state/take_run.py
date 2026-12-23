"""Give an earlier model run a results folder of its own (``commands/65_take_run.sh``): no GPU, no new evaluation.

``take`` makes the results folder, links it to the store with the scene facts, and copies the run with its sensor set and matches into it.
``match`` compares the boxes of a run that is in the folder with the scene facts again (CPU), for a run that was matched to other scene facts.
The store the run comes from and the store with the scene facts are only read.

Exit: 0 = the run is there and matched to the scene facts of the folder; 1 = the run is there and must be matched again (mode ``match``);
2 = refused, nothing was taken; 3 = failed. Calling it again continues. Standard library only; logs in ``<results>/taken``.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import re
import signal
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
ov: Any = importlib.import_module("overnight")  # the night's helpers

MODES = ("take", "match")
RESULT_TAG = "TAKE_RUN_USE "  # the line the workbench reads to offer "Show results" (JSON: run_id, run_name)
RUN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}")


def problem_of(a: argparse.Namespace) -> str:
    """What is wrong with the choices; "" = fine. Asked before any folder is made."""
    if not RUN.fullmatch(a.run):
        return "Run: the name or id of a model run (letters, digits, _ . -)"
    if not a.store or not a.base:
        return "choose the Results folder and the Sensor state"
    if not (Path(a.base) / "store.json").is_file():
        return f"no scene facts in {a.base}: choose the store of a finished 'Build scene facts' as Sensor state"
    if ov.is_below(a.store, a.base) or ov.is_below(a.base, a.store):
        return f"the results folder must be apart from the scene facts: choose another Results folder, for example {Path(a.base).resolve()}_results/{a.run}"
    if link := ov.link_into(a.store, a.base):
        return f"{link} is a link into the scene facts, which are only read: remove this link, or choose another Results folder"
    if a.mode == "match":
        return "" if ov.linked_version(a.store) else f"{a.store} is no results folder yet: choose 'Take the run over' first"
    if not (Path(a.source) / "store.json").is_file():
        return f"no results in {a.source or '(empty)'}: choose the store that has the run"
    if ov.is_below(a.store, a.source) or ov.is_below(a.source, a.store):
        return "the results folder must be apart from the store the run comes from: choose another Results folder"
    return "" if not ov.base_versions(a.store) else f"{a.store} has scene facts of its own: choose a new Results folder"


def matched(store: str, run_id: str) -> bool:
    """Has this run a match set on the scene facts the folder works on?"""
    pin = ov.linked_version(store)
    for f in Path(store).glob("matches/*/manifest.json"):
        with contextlib.suppress(OSError, ValueError, AttributeError):
            m = json.loads(f.read_text(encoding="utf-8"))
            if m.get("dataset_version") == pin and m.get("run_id") == run_id:
                return True
    return False


def run_in(store: str, run: str) -> tuple[str, str]:
    """(id, name) of the run in the folder with this name, id or start of an id; the newest when a name is there twice; ("", "") = none."""
    found = []
    for f in Path(store).glob("runs/*/manifest.json"):
        with contextlib.suppress(OSError, ValueError, AttributeError):
            m = json.loads(f.read_text(encoding="utf-8"))
            if run == m.get("run_name") or f.parent.name.startswith(run):
                found.append((str(m.get("created_utc")), f.parent.name, str(m.get("run_name") or "")))
    return max(found)[1:] if found else ("", "")


def said(n: Any, name: str, rc: int, doc: dict[str, Any] | None) -> None:
    """Why a command of the module failed."""
    why = "; ".join(str(p.get("text")) for p in (doc or {}).get("problems", []) if isinstance(p, dict))
    n.say(why or f"{name} did not answer (exit {rc}); see {n.work / 'logs' / (name + '.log')}", warn=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="take_run", description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=MODES, default="take")
    ap.add_argument("--from", dest="source", default="", help="the store that has the run (only read)")
    ap.add_argument("--run", default="", help="run name, run id or the start of an id")
    ap.add_argument("--store", default="", help="the results folder of this run")
    ap.add_argument("--base", default="", help="the store with the scene facts (only read)")
    ap.add_argument("--python", default="", help="python that runs sensor_state (default: this one)")
    a = ap.parse_args(argv)
    if why := problem_of(a):
        print("CHECK FAILED: " + why, flush=True)
        return 2
    s = ov.Settings()
    s.store, s.base, s.work = a.store, a.base, str(Path(a.store) / "taken")
    s.ss_python = a.python or sys.executable
    n = ov.Night(s)

    def handler(_signum: int, _frame: Any) -> None:
        ov.STOP.set()
        if n.child is not None:
            ov.terminate(n.child)

    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)
    try:
        return take(n, a) if a.mode == "take" else match(n, a.run)
    except OSError as exc:
        n.say(f"{type(exc).__name__}: {exc}; what is finished is kept, start it again to continue", warn=True)
        return 3


def ended(rc: int) -> int:
    return 130 if ov.STOP.is_set() else 2 if rc == 2 else 3


def use(run_id: str, name: str) -> None:
    print(RESULT_TAG + json.dumps({"run_id": run_id, "run_name": name}), flush=True)


def take(n: Any, a: argparse.Namespace) -> int:
    n.status("taking the run over")
    rc, doc = n.ss("link", ["link", "--store", a.store])
    if doc is None or rc != 0:
        said(n, "link", rc, doc)
        return ended(rc)
    rc, doc = n.ss("take", ["take-run", "--from", a.source, f"--run={a.run}", "--store", a.store])
    result = (doc or {}).get("result") or {}
    if doc is None or rc not in (0, 1) or not result.get("run_id"):
        said(n, "take", rc, doc)
        return ended(rc)
    use(result["run_id"], result.get("run_name") or "")
    n.say(f"the run {result.get('run_name') or result['run_id'][:8]} is in {a.store}: {result.get('recordings')} sequences")
    if matched(a.store, result["run_id"]):
        for text in result.get("notes") or []:
            n.say(f"note: {text}")
        n.status("finished")
        n.say("next: Show results")
        return 0
    n.status("finished")
    n.say("the run was matched to other scene facts. Next: 'Match again' compares its boxes with these scene facts (CPU only, the model does not run again)")
    return 1


def match(n: Any, run: str) -> int:
    run_id, name = run_in(n.s.store, run)
    if not run_id:
        n.say(f"CHECK FAILED: the run {run} is not in {n.s.store}: choose 'Take the run over' first", warn=True)
        return 2
    n.status("matching")
    rc, doc = n.ss("match", ["match", "--store", n.s.store, f"--run={run_id}"])
    if doc is None or rc not in (0, 1):
        said(n, "match", rc, doc)
        return ended(rc)
    r = doc.get("result") or {}
    use(run_id, name)
    if "frames_linked" in r:
        n.say(f"{r['frames_linked']} frames are linked to the scene facts, {r.get('frames_not_linked', 0)} are not")
        if not r["frames_linked"]:
            n.say("no frame of this run belongs to these scene facts: choose the scene facts of the same dataset as Sensor state", warn=True)
            return 3
    n.status("finished")
    n.say("next: Show results")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
