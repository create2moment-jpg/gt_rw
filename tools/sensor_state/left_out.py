"""Why do some recordings of a night have no result? The project leaves a recording out without a word; this applies its rules to what the dataset lists.

    python left_out.py --work <results folder>/night        one run
    python left_out.py --runs <command runs>                the newest overnight run

A reason only counts when no evaluated recording has the same fault: then the project does leave such recordings out. Everything else stays "not explained".
The rules are those of the project (xtorch_common/datasets/loomy/multimodal_dataset.py, _get_recordings_per_iterator and frame_acceptor). It reads the index of
the dataset, never a sensor file; it writes only the file of ``--json``. Recordings are named by the start of their split hash.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves the folder of the script out
import read_ahead as RA  # pyrefly: ignore[missing-import]
import run_folder as RF  # pyrefly: ignore[missing-import]

WS = Path(__file__).resolve().parents[2]
FOLDERS = {"TRAINING": "train", "VALIDATION": "val", "TEST": "test"}  # usage of the evaluator -> folder of the dataset
TASKS = {"label_dyo_ground_truth": "dyo_ground_truth", "label_dyo": "dyo"}  # label stream -> task, as in sensor_state_loomy/reader.py
WINDOW_NS = 50_000_000
NOT_EXPLAINED = "not explained"
_ODOMETRY = re.compile(r"^\s*-?\s*batch_key:\s*\S*odom", re.I | re.M)
_FILTER = re.compile(r"^\s*recording_filter_function_name:\s*['\"]?(\w+)", re.M)
_WINDOW = re.compile(r"default_synchronization_time_window:\s*\n\s*-\s*(\d+)")


class NotPossible(RuntimeError):
    """The check cannot be made; the text says why."""


@dataclass(frozen=True)
class Needs:
    """What the evaluator asks of a recording, from the settings it resolved."""

    label: str  # stream with the boxes
    streams: tuple[str, ...]  # sensors; the two radars count as one
    filtered: bool = False  # the config names a function that chooses recordings by the kind of their labels
    window_ns: int = WINDOW_NS

    @classmethod
    def of(cls, config: str) -> Needs:
        found = RA.streams_of(config)
        label = next((s for s in found if s in TASKS), "")
        if not label:
            raise NotPossible("the settings of the evaluator name no stream with labelled objects")
        window = _WINDOW.search(config)
        return cls(label, (*(s for s in found if not s.startswith("label")), *(("gt_odometry",) if _ODOMETRY.search(config) else ())),
                   bool(_FILTER.search(config)), int(window[1]) if window else WINDOW_NS)

    def alternatives(self) -> list[list[tuple[str, ...]]]:
        """Sets of sensors, one of which must be complete: images of short and of long exposure (``_a``, ``_b``) replace each other. A sensor is a tuple of names, any will do."""
        radar = tuple(s for s in self.streams if s in RA.RADARS)
        rest = [s for s in self.streams if s not in RA.RADARS]
        a, b = ([s for s in rest if s.startswith("image_") and s.endswith(end)] for end in ("_a", "_b"))
        always = [(s,) for s in rest if s not in a and s not in b] + ([radar] if radar else [])
        return [always + [(s,) for s in images] for images in (a, b) if images] or [always]


@dataclass(frozen=True)
class Fault:
    rule: str  # the same fault has the same rule
    text: str


def _words(sensor: Sequence[str]) -> str:
    return " or ".join(sensor)


def fault_of(row: dict[str, Any], needs: Needs, times: Callable[[dict[str, Any], str], Sequence[int]] | None = None) -> Fault | None:
    """The first rule this entry of the dataset breaks. ``times(row, stream)``: times of the samples in ns, sorted; None = do not compare times."""
    has = row.get("streams_info") or {}
    task = TASKS[needs.label]
    if row.get("tasks") is not None and task not in row["tasks"]:
        return Fault("task", f"not labelled for the task {task}")
    if needs.label not in has:
        return Fault("labels", f"no labels ({needs.label})")
    if needs.filtered and any(i.get("task") == task and i.get("task_info") == "auto" for i in row.get("intervals") or []):
        return Fault("auto", "automatic labels: this config evaluates manual labels only")
    choices = needs.alternatives()
    lacking = min(([s for s in c if not any(x in has for x in s)] for c in choices), key=len)
    if lacking:
        return Fault("sensor " + ",".join(map(_words, lacking)), "no " + ", no ".join(map(_words, lacking)))
    if times is None:
        return None
    return _never_together(row, needs, [c for c in choices if all(any(x in has for x in s) for s in c)], times)


def _never_together(row: dict[str, Any], needs: Needs, choices: list[list[tuple[str, ...]]], times: Callable[[dict[str, Any], str], Sequence[int]]) -> Fault | None:
    """Every frame needs its labels and all sensors within the time window; without one such frame nothing is evaluated."""
    import numpy as np

    has = row.get("streams_info") or {}
    labels = np.asarray(times(row, needs.label), dtype=np.int64)
    if not labels.size:
        return Fault("no label samples", "the labels are listed, but have no frame")
    worst = ""
    for choice in choices:
        good = np.ones(labels.size, dtype=bool)
        for sensor in choice:
            t = np.sort(np.concatenate([np.asarray(times(row, x), dtype=np.int64) for x in sensor if x in has]))
            if t.size:
                at = np.searchsorted(t, labels)
                near = np.minimum(np.abs(t[np.clip(at, 0, t.size - 1)] - labels), np.abs(t[np.clip(at - 1, 0, t.size - 1)] - labels)) <= needs.window_ns
            else:
                near = np.zeros(labels.size, dtype=bool)
            if good.any() and not (good & near).any():
                worst = worst or _words(sensor)
            good &= near
        if good.any():
            return None
    return Fault("time", f"no labelled frame has all sensors within {needs.window_ns // 1_000_000} ms (first missing: {worst})")


def explain(left: Iterable[str], evaluated: Iterable[str], rows: Sequence[dict[str, Any]], needs: Needs,
            times: Callable[[dict[str, Any], str], Sequence[int]] | None = None) -> dict[str, str]:
    """Recording -> why it was left out, or ``NOT_EXPLAINED``."""
    entries: dict[str, list[dict[str, Any]]] = {}
    for r in rows:  # a dataset for several tasks lists a drive once per task
        entries.setdefault(str(r.get("split_hash")), []).append(r)

    def fault(key: str) -> Fault | None:
        if key not in entries:
            return Fault("dataset", "not in this version of the dataset")
        found = [fault_of(r, needs, times) for r in entries[key]]
        return None if None in found else found[-1]

    faults = {h: fault(h) for h in left}
    if not any(faults.values()):
        return dict.fromkeys(faults, NOT_EXPLAINED)
    good = list(evaluated)
    refuted = {f.rule for h in good if (f := fault(h))}
    sure = bool(good)  # nothing evaluated: then nothing shows that the rule is the cause
    return {h: f.text if f and sure and f.rule not in refuted else NOT_EXPLAINED for h, f in faults.items()}


# ------------------------------------------------------------------------------------------------ the folder of a run
def sets_of(state: dict[str, Any]) -> tuple[list[str], list[str]]:
    """(recordings an evaluation that worked did not give, recordings with a result) of a run."""
    chunks = list(state.get("chunks", {}).values())
    good = {h for c in chunks if c.get("frames") for h in c.get("hashes", []) if h not in c.get("missing", [])}
    good |= {h for kept in state.get("kept", {}).values() for h in kept}
    left = {h for c in chunks if c.get("frames") or (c.get("exit") == 0 and c.get("status") == "failed" and not c.get("mixed") and not c.get("reason"))
            for h in c.get("missing", [])}
    return sorted(left - good), sorted(good)


def look(work: Path) -> dict[str, str]:
    """``explain`` for the run in this work folder."""
    state = RF.read_json(work / "state.json")
    sig = state.get("sig") or {}
    if not sig.get("data"):
        raise NotPossible(f"no run in {work}")
    left, good = sets_of(state)
    if not left:
        return {}
    configs = [p for p in sorted(work.glob("chunks/*/outputs/composed_config.yaml")) if p.stat().st_size]
    if not configs:
        raise NotPossible("the evaluator left no composed_config.yaml")
    config = configs[0].read_text(encoding="utf-8", errors="replace")
    for src in ("sensor_state", "sensor_state_loomy"):
        sys.path.insert(0, str(WS / "modules" / src / "src"))
    from sensor_state_loomy.catalog import Catalog, CatalogError  # pyrefly: ignore[missing-import]

    name = re.search(r"^\s*local_dataset_name:\s*['\"]?([\w.\-]+)", config, re.M)
    try:
        catalog = Catalog(sig["data"], FOLDERS.get(sig["split"], str(sig["split"]).lower()), name[1] if name else "", int(sig["version"]))

        def times(row: dict[str, Any], stream: str) -> Sequence[int]:
            found = catalog.stream(row, stream)
            return catalog.sample_times(found).tolist() if found else ()

        return explain(left, good, catalog.recordings(), Needs.of(config), times)
    except (CatalogError, OSError, KeyError, ValueError) as exc:
        raise NotPossible(f"the dataset could not be read: {type(exc).__name__}: {exc}") from exc


def newest(runs: Path) -> Path:
    """The work folder of the newest overnight run that evaluated something. The run says where it writes; an older one names the log of a part."""
    for folder in sorted(runs.glob("*_63_overnight*"), key=lambda p: p.stat().st_mtime, reverse=True)[:RF.MAX_RUNS]:
        store = RF.read_json(folder / "results_folder.json").get("store")
        places = [Path(store) / "night", Path(store + ".night")] if isinstance(store, str) and store else []
        try:
            text = (folder / "log.txt").read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = ""
        places += [Path(m).parents[2] for m in re.findall(r"Full log: (.+?[/\\]chunks[/\\][^/\\]+[/\\]log\.txt)", text)[-1:]]
        for p in places:
            if RF.read_json(p / "state.json").get("chunks"):
                return p
    raise NotPossible(f"no overnight run with results in {runs}. Give its results folder")


def work_in(folder: Path) -> Path:
    """The work folder for a folder someone chose: itself, the ``night`` in it, or that of the newest run below it."""
    for p in (folder, folder / "night", Path(str(folder) + ".night"), *(run / "night" for run in sorted(folder.glob("*_*"), reverse=True)[:RF.MAX_RUNS])):
        if RF.read_json(p / "state.json").get("chunks"):
            return p
    raise NotPossible(f"no overnight run with results in {folder}")


def lines_of(found: dict[str, str]) -> list[str]:
    """One line per reason, the most frequent first, with the recordings below it."""
    out: list[str] = []
    for reason, count in Counter(found.values()).most_common():
        out.append(f"{count} x {reason}")
        out.append("      " + ", ".join(h[:10] for h, r in found.items() if r == reason))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--work", type=Path, help="results folder of a run, or its night folder")
    where.add_argument("--runs", type=Path, help="folder of the command runs: the newest overnight run")
    ap.add_argument("--json", type=Path, help="write {recording: reason} to this file")
    a = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        work = work_in(a.work) if a.work else newest(a.runs)
        found = look(work)
    except NotPossible as exc:
        print(f"CHECK NOT POSSIBLE: {exc}")
        return 2
    if a.json:
        a.json.write_text(json.dumps(found), encoding="utf-8")
    good = len(sets_of(RF.read_json(work / "state.json"))[1])
    print(f"run: {work}")
    print(f"{good} recordings have results, {len(found)} were left out")
    if not found:
        print("RESULT: every recording that was evaluated has a result. Parts that failed: use 'Why did it fail?'")
        return 0
    print()
    print("\n".join(lines_of(found)))
    print()
    unknown = sum(r == NOT_EXPLAINED for r in found.values())
    if unknown:
        print(f"RESULT: {unknown} of {len(found)} are not explained by the dataset. Look at 'Why did it fail?', or start the night again with Continue: only these are tried")
    else:
        print("RESULT: all are left out by the rules of the project, not by an error. Evaluating them again gives the same. The results of the others are complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
