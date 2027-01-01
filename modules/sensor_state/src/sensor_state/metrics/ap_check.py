"""AP per class and match distance of a run, counted twice: as the model's own project counts it, and as every other number of this tool is counted. For the
check against the project's mAP (``ap-check``, DR-48); the comparison itself is made where the project's file is read (``tools/sensor_state/project_ap.py``)."""

from __future__ import annotations

from typing import Any

from sensor_state.core import ignore_areas
from sensor_state.metrics import numbers as nb
from sensor_state.metrics.rows import Run, open_run
from sensor_state.store.manifest import Location

SCHEMA_VERSION = "1"


def table(run: Run, score_min: float) -> dict[str, Any]:
    """AP of every class with a label, whatever its number of labels, over all recordings and label kinds together, from the boxes with at least ``score_min``.
    ``map``: the mean over these classes and the distances. A class without labels has no AP here (the project counts it as 0)."""
    run.prepare([])
    recs = {r: i for i, r in enumerate(run.recordings())}
    classes: dict[str, dict[str, Any]] = {}
    for d in nb.AP_DISTANCES:
        rule = run.rule_for(d)
        if rule is None:
            continue
        for name, got in nb.ap_by_class(run.fetch_rows(rule, recs, None, score_min, near=False), min_labels=1).items():
            of = classes.setdefault(name, {"labels": got["labels"], "ap": {}})
            of["ap"][f"{d:g}"] = got["ap"]
    known = [v for c in classes.values() for v in c["ap"].values() if v is not None]
    return {"match_set_id": run.match_set_id, "ignore_areas": run.match.get(ignore_areas.FIELD), "score_min": score_min, "recordings": len(recs), "frames": len(run.evaluated_frames()),
            "labels": sum(c["labels"] for c in classes.values()), "classes": dict(sorted(classes.items())), "map": sum(known) / len(known) if known else None}


def compute(store: str | Location, *, own: str, as_project: str, areas: str, usual_score: float) -> dict[str, Any]:
    """``own``: the match set that answers for the run. ``as_project``: the same with ignore areas handled the project's way (``areas``). ``usual_score``: the lowest
    score a night usually stores; the tool's own table leaves boxes under it out, so it is what the pages show."""
    theirs = open_run(store, as_project)
    try:
        first = table(theirs, theirs.lowest_stored)
        name, run_id, low = theirs.run_name, theirs.run_id, theirs.lowest_stored
    finally:
        theirs.con.close()
    mine = open_run(store, own)
    try:
        second = table(mine, max(low, usual_score))
    finally:
        mine.con.close()
    return {"schema_version": SCHEMA_VERSION, "kind": "ap_check", "run_name": name, "run_id": run_id, "distances": list(nb.AP_DISTANCES), "areas": areas,
            "as_project": first, "own": second}


__all__ = ["compute", "table"]
