"""Setting declaration of the sensor state view (named in a manifest, builtin_plugins/*.toml). Stdlib only."""
from __future__ import annotations

from typing import Any

OWNER = "backend/gtdebug_backend/sensor_state_view (sensor state table and scene view)"
_G = "advanced"
MAX_PATH = 1024
MIN_CACHE_MB = 16


def _folder(label: str):
    def check(value, get) -> str | None:
        v = str(value or "")
        if not v.strip():
            return None                        # empty = not set yet (the tab says what to set)
        if "\0" in v or len(v) > MAX_PATH:
            return f"{label}: not a usable folder name"
        return None
    return check


def _split(value, get) -> str | None:
    v = str(value or "")
    if v and (len(v) > 64 or not all(c.isalnum() or c in "_-." for c in v) or v.startswith(".")):
        return "split: use letters, digits, _ - . only (for example train)"
    return None


SETTINGS: list[dict] = [
    {"key": "sensor_state.enabled", "type": "bool", "default": False, "label": "Sensor state in the player",
     "description": "Shows the stored facts of every labelled object in the Sensor Player (box colours, facts, table) and offers the "
                    "original dataset as a read-only run. Off: the routes (/api/x/sensor_state) answer that the feature is off and no "
                    "folder is read.",
     "group": _G, "owner": OWNER, "apply": "reload", "locked": True},
    {"key": "sensor_state.store_folder", "type": "str", "default": "", "label": "Sensor state store folder",
     "description": "The folder that holds the sensor state store (it contains catalog/, datasets/ and objects/). Read only. "
                    "Build one with the module's command line: python -m sensor_state build --reader NAME --data <dataset folder> "
                    "--out <this folder>.",
     "group": _G, "owner": OWNER, "locked": True, "validate": _folder("store folder")},
    {"key": "sensor_state.results_folder", "type": "str", "default": "", "label": "Results folder of one model",
     "description": "The folder with the results of one model that was run on the scene facts of the store folder ('Sensor state, read-only' in Run "
                    "Control). Read for its runs and matches; the scene facts still come from the store folder. Empty: the results in the store folder. "
                    "'Show results' in Run Control sets it.",
     "group": _G, "owner": OWNER, "locked": True, "validate": _folder("results folder")},
    {"key": "sensor_state.dataset_folder", "type": "str", "default": "", "label": "Original dataset folder",
     "description": "The folder of the original dataset the store was built from. Its recordings appear as the run original.<split>; images "
                    "and points are read when a frame is shown (nothing is copied). Read only. Without it the facts still work on run "
                    "bundles of the same recordings.",
     "group": _G, "owner": OWNER, "locked": True, "validate": _folder("dataset folder")},
    {"key": "sensor_state.split", "type": "str", "default": "train", "label": "Dataset split",
     "description": "The split (usage) of the original dataset the store was built from, for example train.",
     "group": _G, "owner": OWNER, "locked": True, "validate": _split},
    {"key": "sensor_state.cache_mb", "type": "int", "default": 256, "min": MIN_CACHE_MB, "max": 8192, "unit": "MB",
     "label": "Point cache of the original data",
     "description": "Most memory the point clouds read from the original dataset may use (about 13 MB per frame). Older frames are "
                    "dropped first; they are read again from the dataset when needed.",
     "group": _G, "owner": OWNER, "locked": True, "apply": "live"},
    {"key": "sensor_state.metrics_timeout_s", "type": "int", "default": 120, "min": 5, "max": 3600, "unit": "s",
     "label": "Time limit of the metrics",
     "description": "How long one calculation in Query & Cohorts (sensor state), or What changed in the Results store, may take before it is stopped.",
     "group": _G, "owner": OWNER, "locked": True, "apply": "live"},
    {"key": "sensor_state.missing_labels_timeout_s", "type": "int", "default": 900, "min": 30, "max": 7200, "unit": "s",
     "label": "Time limit of the search for missing labels",
     "description": "How long the search for objects that several models see and nobody labelled (GT quality) may take before it is stopped. It reads every model "
                    "result it compares, one after the other.",
     "group": _G, "owner": OWNER, "locked": True, "apply": "live"},
    {"key": "sensor_state.match_timeout_min", "type": "int", "default": 120, "min": 1, "max": 1440, "unit": "min",
     "label": "Time limit of matching",
     "description": "How long \"match again\" in Query & Cohorts (sensor state) may take before it is stopped.",
     "group": _G, "owner": OWNER, "locked": True, "apply": "live"},
]


def value(key: str) -> Any:
    """The effective value of one of the settings above."""
    from ..settings.registry import get
    return get(key, next(d["default"] for d in SETTINGS if d["key"] == key))
