"""Composition root: the only place that connects config, readers, fact groups and the store.

Every command is a plain function that returns a ``Result``; the command line only prints it.
"""

from __future__ import annotations

import dataclasses
import difflib
import functools
import platform
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

import duckdb
import numpy
import pyarrow

from sensor_state import SCHEMA_VERSION, __version__, config, facts, readers
from sensor_state import plugins as plugin_names
from sensor_state.core import pipeline, planner
from sensor_state.core.errors import (
    EXIT_PROBLEMS,
    EXIT_STOPPED,
    Problem,
    Result,
    SensorStateError,
    UsageError,
)
from sensor_state.core.redact import redact_location, safe_error, scrub
from sensor_state.core.spec import FactSpec, ReaderSpec
from sensor_state.ports import DatasetReader, FactStore
from sensor_state.store import open_existing, open_store, option_sections, read_manifest
from sensor_state.store.validate import validate_store

Progress = Callable[[dict[str, Any]], None]


def _guard(command: str) -> Callable[[Callable[..., Result]], Callable[..., Result]]:
    """Turn errors into a Result with the right exit code, so that no command ever raises to its caller."""

    def deco(fn: Callable[..., Result]) -> Callable[..., Result]:
        @functools.wraps(fn)
        def run(*args: Any, **kw: Any) -> Result:
            try:
                return fn(*args, **kw)
            except SensorStateError as exc:
                return Result(command, exc.exit_code, {}, [Problem(exc.code, "", scrub(str(exc)))])
            except KeyboardInterrupt:
                return Result(command, EXIT_STOPPED, {}, [Problem("STOPPED", "", "stopped; nothing was changed, run again")])
            except Exception as exc:
                return Result(command, EXIT_STOPPED, {}, [Problem("FAILED", "", safe_error(exc))])

        return run

    return deco


def _registries(fact_specs: Mapping[str, FactSpec] | None, reader_specs: Mapping[str, ReaderSpec] | None,
                plugins: Sequence[str] = (), config_file: str | None = None, overrides: Sequence[str] = ()):
    """Load the plug-ins (``--plugin``, ``[plugins] modules`` of the config file or ``--set``), then find everything."""
    plugin_names.load([*plugins, *config.plugin_modules(config_file, overrides)])
    return (dict(fact_specs) if fact_specs is not None else facts.discover(),
            dict(reader_specs) if reader_specs is not None else readers.discover())


def _config(f: Mapping[str, FactSpec], r: Mapping[str, ReaderSpec], profile: str | None, config_file: str | None,
            overrides: Sequence[str]) -> config.Effective:
    params: dict[str, type] = {f"facts.{n}": s.params for n, s in f.items()}
    params.update({f"reader.{n}": s.params for n, s in r.items()})
    params.update(option_sections())  # store.<format>
    return config.load(params, profile=profile, user_file=config_file, sets=overrides)


# ---------------------------------------------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------------------------------------------
def _open_reader(reader: str | DatasetReader | None, data: str | None, eff: config.Effective,
                 readers_: Mapping[str, ReaderSpec]) -> tuple[DatasetReader, str, Any]:
    if reader is not None and not isinstance(reader, str):
        return reader, reader.describe().reader, None
    name = reader or eff.section("build").reader
    if not name:
        raise UsageError("no reader chosen: use --reader NAME (or build.reader in a config file)")
    if name not in readers_:
        hit = difflib.get_close_matches(name, list(readers_), n=1)
        raise UsageError(f"unknown reader '{name}'" + (f" (closest: '{hit[0]}')" if hit else "") + f"; available: {', '.join(readers_)}")
    if not data:
        raise UsageError(f"reader '{name}' needs --data")
    params = eff.section(f"reader.{name}")
    try:
        return readers_[name].factory(data, params, eff.section("link")), name, params
    except SensorStateError:
        raise
    except Exception as exc:
        raise UsageError(f"cannot open the data with reader '{name}': {safe_error(exc)}") from exc


def _open_store(eff: config.Effective, location: str | None) -> FactStore:
    """The store chosen by ``[store]`` and ``[store.<format>]``; ``location`` (``--out``) wins over store.location."""
    sc = eff.section("store")
    options = eff.section(f"store.{sc.format}") if f"store.{sc.format}" in eff.classes else None
    return open_store(location or sc.location, commit=sc.commit, fmt=sc.format, keep_builds=sc.keep_builds,
                      options=options, lock_timeout_s=sc.lock_timeout_s)


@_guard("build")
def build(
    *,
    out: str | None = None,
    reader: str | DatasetReader | None = None,
    data: str | None = None,
    profile: str | None = None,
    config_file: str | None = None,
    overrides: Sequence[str] = (),
    plugins: Sequence[str] = (),
    progress: Progress | None = None,
    dry_run: bool = False,
    fact_specs: Mapping[str, FactSpec] | None = None,
    reader_specs: Mapping[str, ReaderSpec] | None = None,
) -> Result:
    """Compute the fact groups of a dataset into the store at ``out`` (a path or URI; default: ``store.location``);
    groups that are up to date are not touched. With ``dry_run`` nothing is written: the result is the plan."""
    f, r = _registries(fact_specs, reader_specs, plugins, config_file, overrides)
    eff = _config(f, r, profile, config_file, overrides)
    store = _open_store(eff, out)  # first: a wrong store setting must not cost a read of the dataset
    rd, reader_name, reader_params = _open_reader(reader, data, eff, r)
    info = rd.describe()
    selected = eff.section("build").facts or list(f)
    ordered = planner.order(f, selected)
    params = {s.name: eff.section(f"facts.{s.name}") for s in ordered}
    base = {
        "schema": SCHEMA_VERSION,
        "dataset": info.name,
        "dataset_version": info.version,
        "reader": info.reader,
        "reader_version": info.reader_version,
        "reader_params": dataclasses.asdict(reader_params) if reader_params is not None else {},
        "link": dataclasses.asdict(eff.section("link")),
    }
    keys = planner.cache_keys(ordered, params, base)
    previous = store.previous_manifest()
    prev_files = (previous or {}).get("files", {})
    reasons = planner.dirty_groups(ordered, keys, prev_files, store.group_file_ok, params, base, (previous or {}).get("base"))
    dirty = set(reasons)
    names = [s.name for s in ordered]
    if dry_run:
        return _plan(rd, ordered, reasons, prev_files, eff.hash())
    if not dirty:
        store.repair()
        return Result("build", 0, {"status": "nothing_to_do", "recomputed": [], "reused": names, "store": "unchanged",
                                   "location": store.describe()["location"]}, [])

    session = store.begin()
    reused: dict[str, str] = {}
    carried: dict[str, str] = {}
    try:
        for name in prev_files:  # groups that are not part of this build stay as they are
            if name not in names:
                carried[name] = session.reuse(name)
        for spec in ordered:
            reused[spec.name] = session.reuse(spec.name) if spec.name not in dirty else ""
            if spec.name in dirty:
                session.open(spec)
        report = pipeline.run(rd, ordered, params, dirty, session, progress)
        stats = session.stats()
        files: dict[str, Any] = {}
        for spec in ordered:
            if spec.name in dirty:
                failed = sorted(set(report.failed.get(spec.name, [])))
                files[spec.name] = {
                    **stats[spec.name],
                    "group_version": spec.version,
                    "cache_key": keys[spec.name],
                    "complete": not failed,
                    "failed_recordings": failed,
                    "level": spec.level,
                    "needs": list(spec.needs),
                    "not_computed_columns": [c.name for c in spec.columns if not c.computed],
                    "columns": {c.name: c.type for c in spec.columns},
                    "params": dataclasses.asdict(params[spec.name]),
                }
            else:
                files[spec.name] = {**prev_files[spec.name], "path": reused[spec.name]}
        for name, path in carried.items():
            files[name] = {**prev_files[name], "path": path}
        problems = list(report.problems) + [Problem(c, "store", t) for c, t in session.notes]
        for name, entry in files.items():
            if not entry.get("complete", True):
                problems.append(Problem("GROUP_INCOMPLETE", name, f"{len(entry['failed_recordings'])} recording(s) have no rows"))
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "tool_version": __version__,
            "dataset_name": info.name,
            "dataset_version": info.version,
            "reader": {"name": reader_name, "version": info.reader_version},
            "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "config": {**eff.values, "store": {**eff.values["store"], "location": redact_location(eff.values["store"]["location"])}},
            "config_hash": eff.hash(),
            "store": {**store.describe(), "build_id": session.build_id},
            "base": base,
            "recordings": {"n": report.n_recordings},
            "files": files,
            "problems": [p.as_dict() for p in problems],
            "skipped_recordings": sorted(set(report.skipped_recordings)),
        }
        session.commit(manifest)
    except BaseException:
        session.abort()
        raise
    seconds = {k: round(v, 3) for k, v in sorted(report.seconds.items())}
    result = {
        "status": "built",
        "recomputed": [n for n in names if n in dirty],
        "reused": [n for n in names if n not in dirty],
        "recordings": report.n_recordings,
        "frames": report.frames,
        "rows": {n: files[n]["rows"] for n in names},
        "seconds": seconds,
        "config_hash": eff.hash(),
        "store": {**store.describe(), "build_id": session.build_id},
    }
    return Result("build", EXIT_PROBLEMS if problems else 0, result, problems)


def _plan(rd: DatasetReader, ordered: Sequence[FactSpec], reasons: Mapping[str, str],
          prev_files: Mapping[str, Any], config_hash: str) -> Result:
    """The plan of a build: what would be computed and why, and how many rows. Reads labels, never writes."""
    infos = rd.recordings()
    pipeline.check_recordings(infos)
    counts = {"recording": len(infos), "frame": 0, "object": 0, "track": 0}
    unreadable = 0
    for info in infos:
        try:
            frames = rd.frames(info.recording_key)
            tracks: set[Any] = set()
            for f in frames:
                boxes = rd.labels(info.recording_key, f.index)
                counts["object"] += len(boxes)
                tracks.update(b.track_id for b in boxes if b.kind == "object" and b.track_id is not None)
            counts["frame"] += len(frames)
            counts["track"] += len(tracks)
        except Exception:
            unreadable += 1
    groups = []
    for spec in ordered:
        todo = spec.name in reasons
        groups.append({
            "name": spec.name,
            "action": "compute" if todo else "up_to_date",
            "reason": reasons.get(spec.name, "same version, parameters, dataset and inputs"),
            "estimated_rows": counts.get(spec.level, 0) if todo else prev_files[spec.name]["rows"],
        })
    result = {"status": "dry_run", "recordings": len(infos), "unreadable_recordings": unreadable, "groups": groups,
              "estimated_rows": sum(g["estimated_rows"] for g in groups if g["action"] == "compute"),
              "config_hash": config_hash}
    return Result("build", 0, result, [])


# ---------------------------------------------------------------------------------------------------------------
# doctor, list, schema, validate, config
# ---------------------------------------------------------------------------------------------------------------
@_guard("doctor")
def doctor(
    *,
    reader: str | None = None,
    data: str | None = None,
    profile: str | None = None,
    config_file: str | None = None,
    overrides: Sequence[str] = (),
    fact_specs: Mapping[str, FactSpec] | None = None,
    reader_specs: Mapping[str, ReaderSpec] | None = None,
) -> Result:
    """Check the environment: Python, libraries, readers, fact groups, config and (when given) access to the data."""
    checks: list[dict[str, Any]] = []

    def check(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "ok": ok, "detail": detail})

    check("python", sys.version_info >= (3, 12), platform.python_version())
    for lib, mod in (("numpy", numpy), ("pyarrow", pyarrow), ("duckdb", duckdb)):
        check(lib, True, str(mod.__version__))
    f, r = _registries(fact_specs, reader_specs)
    check("readers", bool(r), ", ".join(sorted(r)))
    try:
        ordered = planner.order(f, list(f))
        check("fact_groups", True, ", ".join(s.name for s in ordered))
    except SensorStateError as exc:
        check("fact_groups", False, str(exc))
    try:
        eff = _config(f, r, profile, config_file, overrides)
        check("config", True, f"hash {eff.hash()}")
        if data:
            rd, _, _ = _open_reader(reader, data, eff, r)
            recs = rd.recordings()
            check("data", True, f"{rd.describe().name}: {len(recs)} recording(s)")
    except SensorStateError as exc:
        check("config" if not data else "data", False, str(exc))
    bad = [c for c in checks if not c["ok"]]
    problems = [Problem("CHECK_FAILED", c["check"], c["detail"]) for c in bad]
    return Result("doctor", EXIT_PROBLEMS if bad else 0, {"checks": checks}, problems)


@_guard("list")
def list_contents(
    *,
    store: str | None = None,
    fact_specs: Mapping[str, FactSpec] | None = None,
    reader_specs: Mapping[str, ReaderSpec] | None = None,
) -> Result:
    """Without a store: readers, fact groups and profiles that exist. With a store: what it holds."""
    f, r = _registries(fact_specs, reader_specs)
    res: dict[str, Any] = {
        "readers": {n: {"version": s.version, "description": s.description} for n, s in sorted(r.items())},
        "fact_groups": {n: {"version": s.version, "level": s.level, "needs": list(s.needs), "description": s.description}
                        for n, s in f.items()},
        "profiles": config.packaged_profiles(),
    }
    if store is not None:
        manifest = read_manifest(open_existing(store))
        if manifest is None:
            res["store"] = {"finished": False}
        else:
            res["store"] = {
                "finished": True,
                "dataset_name": manifest["dataset_name"],
                "dataset_version": manifest["dataset_version"],
                "reader": manifest["reader"],
                "recordings": manifest["recordings"]["n"],
                "created_utc": manifest["created_utc"],
                "config_hash": manifest["config_hash"],
                "store": manifest.get("store", {}),
                "tables": {n: {"rows": e["rows"], "group_version": e["group_version"], "complete": e["complete"],
                               "not_computed_columns": e["not_computed_columns"]} for n, e in manifest["files"].items()},
            }
    return Result("list", 0, res, [])


@_guard("schema")
def schema(*, table: str | None = None, fact_specs: Mapping[str, FactSpec] | None = None) -> Result:
    """Tables and columns with type, unit, meaning, unknown rule, source and trust."""
    f = dict(fact_specs) if fact_specs is not None else facts.discover()
    if table is not None and table not in f:
        hit = difflib.get_close_matches(table, list(f), n=1)
        raise UsageError(f"unknown table '{table}'" + (f" (closest: '{hit[0]}')" if hit else ""))
    tables = {}
    for name, s in f.items():
        if table is not None and name != table:
            continue
        tables[name] = {
            "version": s.version,
            "level": s.level,
            "needs": list(s.needs),
            "description": s.description,
            "columns": [dataclasses.asdict(c) for c in s.columns],
        }
    return Result("schema", 0, {"schema_version": SCHEMA_VERSION, "tables": tables}, [])


@_guard("validate")
def validate(*, store: str, fact_specs: Mapping[str, FactSpec] | None = None) -> Result:
    """Check a store: finished, files and hashes, columns, unique keys, complete object tables, status values."""
    f = dict(fact_specs) if fact_specs is not None else facts.discover()
    problems, summary = validate_store(open_existing(store), f)
    return Result("validate", EXIT_PROBLEMS if problems else 0, summary, problems)


@_guard("config")
def show_config(
    *,
    profile: str | None = None,
    config_file: str | None = None,
    overrides: Sequence[str] = (),
    fact_specs: Mapping[str, FactSpec] | None = None,
    reader_specs: Mapping[str, ReaderSpec] | None = None,
) -> Result:
    """Every effective value and the layer it came from."""
    f, r = _registries(fact_specs, reader_specs)
    eff = _config(f, r, profile, config_file, overrides)
    shown = eff.as_json()
    shown["values"] = {**shown["values"], "store": {**shown["values"]["store"],
                                                    "location": redact_location(shown["values"]["store"]["location"])}}
    return Result("config", 0, {**shown, "config_hash": eff.hash(), "profiles": config.packaged_profiles()}, [])


__all__ = ["build", "doctor", "list_contents", "schema", "show_config", "validate"]
