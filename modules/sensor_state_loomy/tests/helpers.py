"""Reading store tables in the tests of the plug-in."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import sensor_state

PLUGIN = "sensor_state_loomy"


def table(store: Path | str, group: str) -> dict[str, list[Any]]:
    """One table of the newest dataset version, read through the manifest."""
    return sensor_state.read_table(str(store), group).to_pydict()


def joined(store: Path | str, group: str) -> list[dict[str, Any]]:
    """Object rows (in file order) merged with the rows of an object-level group."""
    t, o = table(store, group), table(store, "object")
    g = {k: {c: t[c][i] for c in t} for i, k in enumerate(t["object_key"])}
    return [{**{c: o[c][i] for c in o}, **g[k]} for i, k in enumerate(o["object_key"])]
