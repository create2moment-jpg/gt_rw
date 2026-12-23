"""View definitions for a dataset version (DR-03): consumers who use SQL need no path patterns, only these views."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any

from sensor_state.core.errors import UsageError
from sensor_state.core.levels import get_level, levels
from sensor_state.store.location import Location
from sensor_state.store.manifest import home, safe_rel

DIALECTS = ("duckdb", "spark")


def _quote(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def data_base(loc: Location) -> str:
    """What the file names of a manifest are relative to, as SQL reads it (never with a login)."""
    return (loc.root if loc.is_local else loc.redacted).rstrip("/")


def view_sql(loc: Location, manifest: Mapping[str, Any], dialect: str,
             compact: Mapping[str, Sequence[str]] | None = None) -> dict[str, str]:
    """One statement per table of the dataset version, listing exactly the files of the manifest, or, for a table that is
    in ``compact`` (the files of a complete compact copy, same rows), those few files.
    The location is the redacted one: login comes from the environment of whoever runs the SQL."""
    if dialect not in DIALECTS:
        raise UsageError(f"unknown dialect '{dialect}'; choose one of {', '.join(DIALECTS)}")
    base = data_base(home(loc, manifest))
    out: dict[str, str] = {}
    for group, entry in sorted(manifest["files"].items()):
        if compact is not None and group in compact:
            files = [f"{base}/{safe_rel(r)}" for r in compact[group]]
        else:
            files = [f"{base}/{safe_rel(f['file'])}" for _, f in sorted(entry["recordings"].items())]
        if not files:
            continue
        if dialect == "duckdb":
            listing = ", ".join(_quote(f) for f in files)
            out[group] = f"CREATE OR REPLACE VIEW {group} AS SELECT * FROM read_parquet([{listing}], union_by_name = true);"
        else:
            parts = [f"SELECT * FROM parquet.`{f}`" for f in files]
            out[group] = f"CREATE OR REPLACE VIEW {group} AS " + " UNION ALL BY NAME ".join(parts) + ";"
    joined = objects_view(manifest, dialect)
    if joined and "object" in out:
        out["objects"] = joined
    return out


def objects_view(manifest: Mapping[str, Any], dialect: str, sensor_view: str = "",
                 sensor_columns: Mapping[str, Collection[str]] | None = None) -> str | None:
    """The ready-joined view ``objects``: one row per row of the object table, with every other object-level fact group
    (LEFT JOIN on its key) and the tables of the other levels whose key is a column of the object table (frame,
    recording, track: LEFT JOIN on that key). Made from the manifest and the level registry, so a new object-level fact
    group appears by itself. Key columns appear once. When a later table has a column with a name already taken it is
    renamed ``<level>_<column>`` (other levels) or ``<group>_<column>`` (fact groups); a name that is still taken stops the
    statement with an error, so a column is never dropped or overwritten silently. ``sensor_view``: the object-level relation that
    gives ``sensor_columns`` (fact group -> columns) instead of these groups (a sensor set, DR-36); names and order stay the same."""
    files = manifest["files"]
    spines = {e["level"]: g for g, e in files.items() if e.get("spine")}
    if "object" not in spines:
        return None
    q = (lambda n: f"`{n}`") if dialect == "spark" else (lambda n: f'"{n}"')
    base = spines["object"]
    names: list[str] = list(files[base]["columns"])
    select, joins = ["o.*"], []

    def add(alias: str, group: str, key_col: str, on: str, prefix: str) -> None:
        masked = (sensor_columns or {}).get(group, ())
        if not masked or any(c != key_col and c not in masked for c in files[group]["columns"]):
            joins.append(f"LEFT JOIN {group} AS {alias} ON o.{q(on)} = {alias}.{q(key_col)}")
        for c in files[group]["columns"]:
            if c == key_col or (c.endswith("_key") and c in names):
                continue  # a key column is shown once
            out = c if c not in names else f"{prefix}_{c}"
            if out in names:
                raise UsageError(f"the view 'objects' cannot name column '{c}' of '{group}': '{out}' is taken too")
            names.append(out)
            source = "sv" if c in masked else alias
            select.append(f"{source}.{q(c)}" + (f" AS {q(out)}" if out != c else ""))

    if sensor_columns:
        joins.append(f"LEFT JOIN {sensor_view} AS sv ON o.{q('object_key')} = sv.{q('object_key')}")
    n = 0
    for g in sorted(files):  # object-level fact groups
        e = files[g]
        if e["level"] == "object" and not e.get("spine"):
            n += 1
            add(f"t{n}", g, e["key"], get_level("object").key, g)
    chain, lv = [], get_level("object")
    while lv.parent:  # ancestors first (frame, recording), then other levels whose key is in the object table
        chain.append(lv.parent)
        lv = get_level(lv.parent)
    rest = sorted(x for x in levels() if x != "object" and x not in chain)
    for level in [*chain, *rest]:
        g = spines.get(level)
        if g is not None and get_level(level).key in files[base]["columns"]:
            n += 1
            add(f"t{n}", g, files[g]["key"], get_level(level).key, level)
    return f"CREATE OR REPLACE VIEW objects AS SELECT {', '.join(select)} FROM {base} AS o {' '.join(joins)};"
