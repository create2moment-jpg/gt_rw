"""View definitions for a dataset version (DR-03): consumers who use SQL need no path patterns, only these views."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from sensor_state.core.errors import UsageError
from sensor_state.store.location import Location
from sensor_state.store.manifest import safe_rel

DIALECTS = ("duckdb", "spark")


def _quote(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def view_sql(loc: Location, manifest: Mapping[str, Any], dialect: str) -> dict[str, str]:
    """One statement per table of the dataset version, listing exactly the files of the manifest.
    The location is the redacted one: login comes from the environment of whoever runs the SQL."""
    if dialect not in DIALECTS:
        raise UsageError(f"unknown dialect '{dialect}'; choose one of {', '.join(DIALECTS)}")
    base = (loc.root if loc.is_local else loc.redacted).rstrip("/")
    out: dict[str, str] = {}
    for group, entry in sorted(manifest["files"].items()):
        files = [f"{base}/{safe_rel(f['file'])}" for _, f in sorted(entry["recordings"].items())]
        if not files:
            continue
        if dialect == "duckdb":
            listing = ", ".join(_quote(f) for f in files)
            out[group] = f"CREATE OR REPLACE VIEW {group} AS SELECT * FROM read_parquet([{listing}], union_by_name = true);"
        else:
            parts = [f"SELECT * FROM parquet.`{f}`" for f in files]
            out[group] = f"CREATE OR REPLACE VIEW {group} AS " + " UNION ALL BY NAME ".join(parts) + ";"
    return out
