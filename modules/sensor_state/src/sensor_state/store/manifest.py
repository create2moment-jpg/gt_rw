"""Reading the manifest of a finished store (the same for every layout and location)."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from sensor_state.core.errors import UsageError, VersionMismatch
from sensor_state.store.location import Location

MANIFEST_NAME = "manifest.json"
SCHEMA_MAJOR = "1"
_BAD_PATH = re.compile(r"^/|(^|/)\.\.(/|$)|\\|:")


def read_manifest(loc: Location) -> dict[str, Any] | None:
    """The manifest of a finished store; None if there is none (not finished, or not a store)."""
    path = loc.path(MANIFEST_NAME)
    if not loc.is_file(path):
        return None
    try:
        manifest = json.loads(loc.read_bytes(path).decode("utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("not a JSON object")
    except (OSError, ValueError) as exc:
        raise UsageError(f"{MANIFEST_NAME} cannot be read: {exc}") from exc
    major = str(manifest.get("schema_version", "")).split(".")[0]
    if major != SCHEMA_MAJOR:
        raise VersionMismatch(
            f"the store has schema version '{manifest.get('schema_version')}', this program reads {SCHEMA_MAJOR}.x"
        )
    return manifest


def store_block(manifest: dict[str, Any]) -> dict[str, Any]:
    """The ``store`` block of the manifest; stores of part 1 have none (swap layout, Parquet)."""
    block = manifest.get("store")
    return block if isinstance(block, dict) else {}


def entry_rel(group: str, entry: Mapping[str, Any], default_ext: str = "parquet") -> str:
    """Path of a group's table relative to the store; it must stay inside the store."""
    rel = str(entry.get("path") or f"facts/{group}.{default_ext}")
    if _BAD_PATH.search(rel):
        raise UsageError(f"{MANIFEST_NAME}: the path of '{group}' leaves the store")
    return rel


def entry_path(loc: Location, group: str, entry: Mapping[str, Any]) -> str:
    return loc.path(entry_rel(group, entry))
