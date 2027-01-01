"""The subclasses of the model's own project, counted as their main class (DR-50).

A model that predicts subclasses gives them numbers after the main classes (bus 5 ... motorbike 10, ``DyoLabelClasses`` of the project). The project's
prediction saver knows only the main classes and writes ``unknown_9``; the project's own metric maps the subclass to its parent before it counts.
So does this module: a bicycle on a label ``RidableVehicle`` is a hit, not a wrong class. The name of the subclass stays in ``pred_source_class``.

``main_class`` / ``own_name``    for the reader, when predictions are imported
``corrected``                    for a run imported before this rule: a run that continues it (same family, same boxes, same keys) with the right classes
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

import pyarrow as pa

from sensor_state.core import keys
from sensor_state.ports import FactStore
from sensor_state.runs import tables
from sensor_state.runs.run_store import group_entry, run_id_of
from sensor_state.store.formats import get_format
from sensor_state.store.manifest import home, safe_rel

FIELD = "class_names"  # of a run manifest: the version of this rule its boxes were imported with
RULE = 1
READER = "project_parquet"
_SUBCLASSES: Mapping[str, tuple[str, str]] = {  # name the saver writes -> (main class, own name)
    "unknown_5": ("LargeVehicle", "Bus"), "unknown_6": ("LargeVehicle", "Truck"), "unknown_7": ("LargeVehicle", "Train"),
    "unknown_8": ("LargeVehicle", "OtherLargeVehicle"), "unknown_9": ("RidableVehicle", "Bicycle"), "unknown_10": ("RidableVehicle", "Motorbike"),
    "unknown_11": ("RidableVehicle", "OtherRidableVehicle"),
}
_LOOK_AT = 20  # recordings: a model with subclasses never gives the main class of a vehicle that has some, so a few show it


def main_class(name: str) -> str:
    return _SUBCLASSES[name][0] if name in _SUBCLASSES else name


def own_name(name: str) -> str:
    return _SUBCLASSES[name][1] if name in _SUBCLASSES else name


def _read(loc: Any, run: Mapping[str, Any], rec: str) -> pa.Table:
    fmt = get_format(run.get("store", {}).get("format", "parquet"))
    return fmt.read(loc.fs, home(loc, run).path(safe_rel(run["files"]["prediction"]["recordings"][rec]["file"])))


def _has_subclasses(loc: Any, run: Mapping[str, Any]) -> bool:
    recs = sorted(run["files"]["prediction"]["recordings"])
    return any(not _SUBCLASSES.keys().isdisjoint(_read(loc, run, r).column("pred_class").unique().to_pylist()) for r in recs[:: max(1, len(recs) // _LOOK_AT)][:_LOOK_AT])


def corrected(store: FactStore, loc: Any, run_id: str, run: Mapping[str, Any]) -> tuple[str, Mapping[str, Any]]:
    """The run to match: itself, or the run with the right classes that continues it, which is written first when it is not there yet. Nothing of the old one changes."""
    if run.get(FIELD) == RULE or (run.get("reader") or {}).get("name") != READER or not _has_subclasses(loc, run):
        return run_id, run
    objects: dict[str, Mapping[str, Any]] = {}
    for rec, entry in run["files"]["prediction"]["recordings"].items():
        fp = keys.fingerprint("run_object", "prediction", tables.PREDICTION_VERSION, run["run_family_id"], rec, f"{FIELD}-{RULE}", entry["fp"])
        info = store.object_info(fp)
        if info is None:
            t = _read(loc, run, rec)
            for column, rename in (("pred_source_class", own_name), ("pred_class", main_class)):
                at = t.schema.get_field_index(column)
                t = t.set_column(at, t.schema.field(at), pa.array([rename(v) for v in t.column(column).to_pylist()], t.schema.field(at).type))
            info = store.write(tables.PREDICTION, fp, rec, t)
        objects[rec] = info
    new_id = run_id_of(run["run_family_id"], {r: o["fp"] for r, o in objects.items()})
    doc = {**run, "run_id": new_id, FIELD: RULE, "appended_from": [run_id], "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
           "notes": [*run.get("notes", []), "subclasses (bus, truck, bicycle, motorbike ...) count as their main class"],
           "files": {**run["files"], "prediction": group_entry("prediction", objects)}}
    if not store.catalog_has("run", new_id):
        store.commit("run", new_id, doc, {"run_family_id": run["run_family_id"], "run_name": run["run_name"], "recordings": len(objects), "source_kind": run["source_kind"]})
    return new_id, doc


__all__ = ["FIELD", "RULE", "corrected", "main_class", "own_name"]
