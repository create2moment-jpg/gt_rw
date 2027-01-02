"""Composition root: the only place that connects config, plug-ins, readers, fact groups and the store.

Every command is a plain function that returns a ``Result``; the command line only prints it.
"""

from __future__ import annotations

import contextlib
import dataclasses
import difflib
import functools
import json
import platform
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy
import pyarrow

from sensor_state import __version__, config, facts, readers
from sensor_state import plugins as plugin_api
from sensor_state.core import choose, engine, keys, names, planner, spine
from sensor_state.core.engine import RecordingResult
from sensor_state.core.errors import (
    EXIT_PROBLEMS,
    EXIT_STOPPED,
    Problem,
    Result,
    SensorStateError,
    UsageError,
)
from sensor_state.core.levels import get_level
from sensor_state.core.redact import redact_location, safe_error, scrub
from sensor_state.core.shard import parse_shard, shard_of
from sensor_state.core.spec import FactSpec, ReaderSpec
from sensor_state.core.versions import CONTRACT_VERSION, CORE_TABLE_VERSION, LAYOUT_VERSION, PLUGIN_API
from sensor_state.ports import DatasetReader, FactStore
from sensor_state.runtime import resources
from sensor_state.runtime.pool import Failure, WorkerPool
from sensor_state.store import (
    DIALECTS,
    Location,
    append_catalog,
    collect,
    compact_version,
    complete_files,
    describe,
    duckdb_compat,
    known_formats,
    link_store,
    newer_note,
    open_existing,
    open_location,
    open_store,
    option_sections,
    read_group,
    read_unit,
    refuse_below_base,
    refuse_link,
    view_sql,
)
from sensor_state.store import catalog_entries as _catalog
from sensor_state.store.combine import combine as _combine
from sensor_state.store.compact import copy_note
from sensor_state.store.link import LinkError, LinkVersionError
from sensor_state.store.validate import validate_store
from sensor_state.store.versions import changes, list_versions, render_versions
from sensor_state.store.versions import use as use_version

Progress = Callable[[dict[str, Any]], None]
COMMANDS = ("add-run", "ap-check", "ask", "budget", "capabilities", "build", "combine", "compact", "config", "doctor", "export", "gc", "gt-quality", "label", "link", "list", "match", "metrics", "missing-labels", "report", "scenarios", "schema", "sets", "take-run",
            "trial", "turning", "validate", "versions", "views", "weakspots", "why")


def _guard(command: str) -> Callable[[Callable[..., Result]], Callable[..., Result]]:
    """Turn errors into a Result with the right exit code, so that no command ever raises to its caller."""

    def deco(fn: Callable[..., Result]) -> Callable[..., Result]:
        @functools.wraps(fn)
        def run(*args: Any, **kw: Any) -> Result:
            try:
                return fn(*args, **kw)
            except SensorStateError as exc:
                return Result(command, exc.exit_code, dict(exc.details), [Problem(exc.code, str(getattr(exc, "where", "")), scrub(str(exc)))])
            except KeyboardInterrupt:
                return Result(command, EXIT_STOPPED, {}, [Problem("STOPPED", "", "stopped; finished work is kept, run again to continue")])
            except Exception as exc:
                return Result(command, EXIT_STOPPED, {}, [Problem("FAILED", "", safe_error(exc))])

        return run

    return deco


def _at(store: str, base: str | None) -> str | Location:
    """What the reading functions take: the store as named, or, with ``base``, the results folder opened with that base."""
    return store if base is None else open_existing(store, base=base)


def _registries(fact_specs: Mapping[str, FactSpec] | None, reader_specs: Mapping[str, ReaderSpec] | None,
                plugins: Sequence[str] = (), config_file: str | None = None, overrides: Sequence[str] = ()):
    """Switch on the plug-ins (``--plugin``, ``[plugins] enabled`` of the config file or ``--set``), then find everything.
    The spine groups come from the core and are always there."""
    names = [*plugins, *config.plugin_names(config_file, overrides)]
    plugin_api.load(names)
    own = dict(fact_specs) if fact_specs is not None else facts.discover()
    clash = sorted(set(own) & set(spine.SPECS))
    if clash and fact_specs is None:
        raise UsageError(f"fact group '{clash[0]}' has the name of a spine group, which only the core makes")
    f = {**own, **spine.SPECS}
    planner.check_specs(f, PLUGIN_API)
    return f, (dict(reader_specs) if reader_specs is not None else readers.discover())


def _plugin_problems(plugins: Sequence[str], config_file: str | None, overrides: Sequence[str]) -> list[Problem]:
    names = {*plugins, *config.plugin_names(config_file, overrides)}
    return [Problem("PLUGIN_FAILED", n, why) for n, why in sorted(plugin_api.failures().items()) if n in names]


def _section(spec: FactSpec) -> str:
    return f"{'spine' if spec.spine else 'facts'}.{spec.name}"


def _config(f: Mapping[str, FactSpec], r: Mapping[str, ReaderSpec], profile: str | None, config_file: str | None,
            overrides: Sequence[str]) -> config.Effective:
    params: dict[str, type] = {_section(s): s.params for s in f.values()}
    params.update({f"reader.{n}": s.params for n, s in r.items()})
    params.update(option_sections())  # store.<format>
    return config.load(params, profile=profile, user_file=config_file, sets=overrides)


# ---------------------------------------------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------------------------------------------
def _open_reader(reader: str | DatasetReader | None, data: str | None, eff: config.Effective,
                 readers_: Mapping[str, ReaderSpec], plugins: Sequence[str] = ()) -> tuple[DatasetReader, str, Any]:
    if reader is not None and not isinstance(reader, str):
        return reader, reader.describe().reader, None
    name = reader or eff.section("build").reader
    if not name:
        raise UsageError("no reader chosen: use --reader NAME (or build.reader in a config file)")
    if name not in readers_:
        hit = difflib.get_close_matches(name, list(readers_), n=1)
        failed = "".join(f"; plug-in '{n}' failed: {why}" for n, why in plugin_api.failures().items())
        raise UsageError(f"unknown reader '{name}'" + (f" (closest: '{hit[0]}')" if hit else "")
                         + f"; available: {', '.join(readers_)}{failed}")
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
    store = open_store(location or sc.location, fmt=sc.format, options=options)
    refuse_link(store.loc, "build")
    return store


@dataclasses.dataclass
class _Setup:
    reader: DatasetReader
    reader_name: str
    reader_params: Any
    dataset: Any
    ordered: list[FactSpec]
    params: dict[str, Any]
    base: dict[str, Any]
    store: FactStore
    eff: config.Effective
    name_base: dict[str, Any]  # ``base`` without the reader settings that change no fact: what the results are named with
    old_bases: list[dict[str, Any]]  # the settings in older names of the same data
    reader_spec: ReaderSpec | None = None
    data: str | None = None


def _setup(*, out: str | None, reader: str | DatasetReader | None, data: str | None, profile: str | None,
           config_file: str | None, overrides: Sequence[str], plugins: Sequence[str],
           fact_specs: Mapping[str, FactSpec] | None, reader_specs: Mapping[str, ReaderSpec] | None) -> _Setup:
    f, r = _registries(fact_specs, reader_specs, plugins, config_file, overrides)
    eff = _config(f, r, profile, config_file, overrides)
    store = _open_store(eff, out)  # first: a wrong store setting must not cost a read of the dataset
    rd, reader_name, reader_params = _open_reader(reader, data, eff, r, plugins)
    info = rd.describe()
    selected = list(eff.section("build").facts)
    if not selected:
        raise UsageError("build.facts is empty: list the fact groups to build (in the config file or a profile); "
                         "nothing is built just because it is installed")
    ordered = planner.order(f, [*spine.SPECS, *selected])
    params = {s.name: eff.section(_section(s)) for s in ordered}
    planner.check_params(ordered, params)
    base = {
        "core_table_version": CORE_TABLE_VERSION,
        "reader": info.reader,
        "reader_version": info.reader_version,
        "reader_params": dataclasses.asdict(reader_params) if reader_params is not None else {},
        "link": dataclasses.asdict(eff.section("link")),
        "label_set": info.label_set,
        "frame_clock": info.frame_clock,
    }
    spec = r.get(reader_name) if reader_params is not None else None
    name_base = names.name_base(base, (*spec.place_params, *spec.version_params) if spec is not None else ())
    return _Setup(rd, reader_name, reader_params, info, ordered, params, base, store, eff, name_base, [base] if name_base != base else [], spec, data)


OLD_VERSIONS = 20  # dataset versions of the store that are looked at for results to take over, newest first


def _older_bases(s: _Setup) -> dict[str, tuple[dict[str, Any], list[dict[str, Any]]]]:
    """The build settings of the store's dataset versions whose results may still hold, by the version of the dataset they were made from:
    key -> (its ``version_params``, the settings). Nothing for a reader without versions."""
    loc = getattr(s.store, "loc", None)
    out: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]] = {}
    if s.reader_spec is None or not s.old_bases or loc is None or not loc.exists(loc.root):
        return out
    left_out = (*s.reader_spec.place_params, *s.reader_spec.version_params)
    seen = {json.dumps(s.base, sort_keys=True, default=str)}
    for e in reversed(_catalog(loc, "dataset")[-OLD_VERSIONS:]):
        try:
            base = (read_unit(loc, "dataset", e["id"]) or ("", {}))[1].get("base") or {}
        except SensorStateError:
            continue  # a damaged description of an old version must not stop a build
        text = json.dumps(base, sort_keys=True, default=str)
        if text in seen or not isinstance(base.get("reader_params"), dict) or names.name_base(base, left_out) != s.name_base:
            continue  # the same settings, or facts made in another way
        seen.add(text)
        version = {p: base["reader_params"].get(p) for p in s.reader_spec.version_params}
        out.setdefault(json.dumps(version, sort_keys=True), (version, []))[1].append(base)
    return out


def _take_over(s: _Setup, infos: Sequence[Any], keep: bool, progress: Progress | None = None) -> tuple[dict[str, set[str]], dict[str, int]]:
    """Look for results of other versions of the dataset that still hold (``names.find``) and, with ``keep``, note them so that the workers find
    them. (recording -> groups that need no computing; sequences taken over and versions that are not in the data folder any more). One older
    version is open at a time, and only while recordings miss something."""
    sources = _older_bases(s)
    have: dict[str, set[str]] = {}
    taken: set[str] = set()
    lost = 0
    if not sources:
        return have, {}
    if progress:
        progress({"event": "search", "older_versions": len(sources), "of": len(infos)})

    def look(keys_: Sequence[str], older: Sequence[names.Older]) -> list[str]:
        left = []
        for key in keys_:
            try:
                _, found, n = names.find(s.store, s.ordered, s.params, s.name_base, s.reader, key, old_bases=s.old_bases, older=older, keep=keep)
            except Exception:
                continue  # the build meets the same trouble and reports it
            have.setdefault(key, set()).update(found)
            if n and older:
                taken.add(key)
            if len(have[key]) < len(s.ordered):
                left.append(key)
        return left

    left = look([i.recording_key for i in infos], ())
    now = json.dumps({p: getattr(s.reader_params, p) for p in s.reader_spec.version_params}, sort_keys=True) if s.reader_spec else ""
    for key, (version, bases) in sources.items():
        if not left:
            break
        rd: DatasetReader | None = s.reader if key == now else None
        if rd is None and s.reader_spec is not None:
            with contextlib.suppress(Exception):  # where the data is: as now; which version: as it was then
                rd = s.reader_spec.factory(s.data or "", dataclasses.replace(s.reader_params, **version), s.eff.section("link"))
        if rd is None:
            lost += 1
            continue
        left = look(left, [(rd, b) for b in bases])
        del rd  # its tables are released before the next one is opened
    return have, {"sequences": len(taken), "versions_not_found": lost} if taken or lost else {}


_WORKER: dict[str, Any] = {}


def _work(args: dict[str, Any], recording_key: str) -> RecordingResult:
    """One recording in a worker process. The worker builds the same set-up as the coordinator, once."""
    key = json.dumps(args, sort_keys=True)
    if _WORKER.get("key") != key:
        s = _setup(**args, fact_specs=None, reader_specs=None)
        _WORKER.update(key=key, setup=s, infos={i.recording_key: i for i in s.reader.recordings()})
    s = _WORKER["setup"]
    return engine.process_recording(s.reader, s.dataset, _WORKER["infos"][recording_key], s.ordered, s.params, s.name_base, s.store, s.old_bases)


def _group_entry(spec: FactSpec, params: Any, results: Sequence[RecordingResult]) -> dict[str, Any]:
    recs: dict[str, Any] = {}
    failed: list[str] = []
    for r in results:
        info = r.files.get(spec.name)
        if info is None:
            failed.append(r.recording_key)
        else:
            recs[r.recording_key] = {k: info[k] for k in ("file", "fp", "rows", "bytes", "sha256", "unknown_share")}
    rows = sum(e["rows"] for e in recs.values())
    unknown = {c.name: (sum((e["unknown_share"].get(c.name) or 0.0) * e["rows"] for e in recs.values()) / rows if rows else None)
               for c in spec.columns}
    return {
        "version": spec.version,
        "level": spec.level,
        "key": spec.key_column,
        "spine": spec.spine,
        "needs": list(spec.needs),
        "sensors": list(spec.sensors),
        "params": dataclasses.asdict(params),
        "columns": {c.name: c.type for c in spec.columns},
        "not_computed_columns": [c.name for c in spec.columns if not c.computed],
        "complete": not failed,
        "failed_recordings": sorted(failed),
        "rows": rows,
        "unknown_share": unknown,
        "recordings": recs,
    }


@_guard("build")
def build(*, append: str | None = None, **kw: Any) -> Result:
    """``build_only``, then, with ``append`` (``"latest"`` or a version id), combine the result with an earlier version of the
    same dataset name and label set: one command for "process the new recordings and add them to what is there"."""
    res = _build(**kw)
    if append is None or kw.get("dry_run") or res.exit_code not in (0, 1) or "dataset_version" not in res.result:
        return res
    loc = open_existing(kw["out"]) if kw.get("out") else None
    if loc is None:
        raise UsageError("--append needs --out (the store)")
    new_id = res.result["dataset_version"]
    new = read_unit(loc, "dataset", new_id)[1]  # type: ignore[index]
    same = [e["id"] for e in _catalog(loc, "dataset")
            if e["id"] != new_id and e.get("dataset_name") == new["dataset_name"] and e.get("label_set") == new["label_set"]]
    if append != "latest":
        if not any(e["id"] == append for e in _catalog(loc, "dataset")):
            raise UsageError(f"--append {append}: there is no such dataset version in this store (the new data is built as version {new_id})")
        target = append
    elif same:
        target = same[-1]
    else:
        res.result["append"] = {"status": "nothing_to_append_to", "note": "no earlier version of this dataset name and label set: an ordinary build"}
        return res
    combined, problems = _combine(loc, [target, new_id])
    res.result["append"] = combined
    res.result["built_version"] = new_id
    res.result["dataset_version"] = combined["dataset_version"]
    res.problems += problems
    return Result("build", EXIT_PROBLEMS if res.problems else 0, res.result, res.problems)


@_guard("combine")
def combine(*, store: str, versions: Sequence[str], from_store: str | None = None, prefer: str | None = None) -> Result:
    """Write one new dataset version that is the union of ``versions`` (only a manifest; fact files are shared). With
    ``from_store``, versions that are not in ``store`` are taken from that store and their missing files copied in."""
    loc = open_location(store) if from_store else open_existing(store, linked=False)
    other = open_existing(from_store, linked=False) if from_store else None
    for place in (loc, *([other] if other else [])):
        refuse_link(place, "combine")
    result, problems = _combine(loc, list(versions), other=other, prefer=prefer)
    return Result("combine", EXIT_PROBLEMS if problems else 0, result, problems)


def _build(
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
    shard: str | None = None,
    limit_recordings: int | None = None,
    recordings_file: str | None = None,
    fact_specs: Mapping[str, FactSpec] | None = None,
    reader_specs: Mapping[str, ReaderSpec] | None = None,
) -> Result:
    """Compute the fact groups of a dataset into the store at ``out`` (a path or URI; default: ``store.location``).
    Only the (group, recording) objects that are missing are computed, so a stopped build continues where it stopped.
    With ``dry_run`` nothing is written: the result is the plan. With ``shard`` ``"I/N"`` only the recordings of part I of N
    are built (stable split by recording key; ``combine`` joins the parts). ``recordings_file`` (one split hash per line) keeps only
    those recordings; ``limit_recordings`` keeps N of them, mixed over road type and time of day (``core/choose.py``)."""
    s = _setup(out=out, reader=reader, data=data, profile=profile, config_file=config_file, overrides=overrides,
               plugins=plugins, fact_specs=fact_specs, reader_specs=reader_specs)
    infos = s.reader.recordings()
    engine.check_recordings(infos)
    part = parse_shard(shard)
    if part is not None:
        infos = [i for i in infos if shard_of(i.recording_key, part[1]) == part[0]]
    not_found = 0
    if recordings_file:
        infos, not_found = choose.from_file(infos, choose.parse_keys(_read_keys_file(recordings_file)))
    if limit_recordings is not None:
        infos = choose.limit(infos, limit_recordings, getattr(s.reader, "metadata", None))
    groups = [x.name for x in s.ordered]
    if dry_run:
        return _plan(s, infos)
    bs = s.eff.section("build")
    workers = resources.auto_workers() if bs.workers == 0 else max(1, bs.workers)
    t0 = time.perf_counter()
    taken_over = _take_over(s, infos, True, progress)[1]
    results: dict[str, RecordingResult] = {}
    peak_worker_mb = None
    if workers > 1 or bs.isolate:
        if not isinstance(reader, str | None) or fact_specs is not None or reader_specs is not None:
            raise UsageError("build.workers > 1 (and build.isolate) need a reader chosen by name (--reader) and the installed fact groups")
        args = {"out": out, "reader": reader, "data": data, "profile": profile, "config_file": config_file,
                "overrides": list(overrides), "plugins": list(plugins)}
        def done(key: str, value: RecordingResult | None, failure: Failure | None) -> None:
            res = value if failure is None and value is not None else _lost(key, groups, failure)
            results[key] = res
            _progress(progress, len(results), len(infos), res)

        pool = WorkerPool(_work, args, workers=workers, timeout_s=bs.recording_timeout_s, recycle_after=bs.recycle_after)
        pool.run([i.recording_key for i in infos], done)
        peak_worker_mb = pool.peak_mb or None
    else:
        for i, info in enumerate(infos):
            results[info.recording_key] = engine.process_recording(s.reader, s.dataset, info, s.ordered, s.params, s.name_base, s.store, s.old_bases)
            _progress(progress, i + 1, len(infos), results[info.recording_key])
    ordered_results = [results[i.recording_key] for i in infos]
    files = {x.name: _group_entry(x, s.params[x.name], ordered_results) for x in s.ordered}
    problems = [p for r in ordered_results for p in r.problems]
    problems += _plugin_problems(plugins, config_file, overrides)
    for name, entry in files.items():
        if not entry["complete"]:
            problems.append(Problem("GROUP_INCOMPLETE", name, f"{len(entry['failed_recordings'])} recording(s) have no rows"))
    listing = sorted((g, rec, e["fp"]) for g, ent in files.items() for rec, e in ent["recordings"].items())
    version_id = keys.fingerprint(json.dumps([listing, [[g, e["failed_recordings"]] for g, e in sorted(files.items())],
                                              s.dataset.name, s.base], sort_keys=True, default=str))
    recomputed = [n for n in groups if any(n in r.computed for r in ordered_results)]
    seconds: dict[str, float] = {}
    for r in ordered_results:
        for k, v in r.seconds.items():
            seconds[k] = seconds.get(k, 0.0) + v
    frames = sum(r.frames for r in ordered_results)
    shown = s.store.describe()
    if not recomputed and not problems and s.store.catalog_has("dataset", version_id):
        again = _make_newest(s, version_id, {i.recording_key for i in infos})
        return Result("build", 0, {"status": "nothing_to_do", "dataset_version": version_id, "recomputed": [],
                                   "reused": groups, "store": shown, **({"made_newest": True} if again else {})}, [])
    eff = s.eff
    manifest = {
        "layout_version": LAYOUT_VERSION,
        "core_table_version": CORE_TABLE_VERSION,
        "tool_version": __version__,
        "dataset_name": s.dataset.name,
        "dataset_version": version_id,
        "label_set": s.dataset.label_set,
        "frame_clock": s.dataset.frame_clock,
        "reader": {"name": s.reader_name, "version": s.dataset.reader_version,
                   "params": s.base["reader_params"], "content_version": s.dataset.version},
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": {**eff.values, "store": {**eff.values["store"], "location": redact_location(eff.values["store"]["location"])}},
        "config_hash": eff.hash(),
        "base": s.base,
        "recordings": {"n": len(infos)},
        "files": files,
        "problems": [p.as_dict() for p in problems],
        "skipped_recordings": sorted(r.recording_key for r in ordered_results if r.skipped),
        "store": shown,
        **({"shard": {"index": part[0], "of": part[1]}} if part is not None else {}),
    }
    s.store.commit("dataset", version_id, manifest, {"dataset_name": s.dataset.name, "label_set": s.dataset.label_set,
                                                    "recordings": len(infos)})
    wall = time.perf_counter() - t0
    result = {
        "status": "built",
        "dataset_version": version_id,
        "recomputed": recomputed,
        "reused": [n for n in groups if n not in recomputed],
        "recordings": len(infos),
        "recordings_computed": sum(bool(r.computed) for r in ordered_results),
        "frames": frames,
        "rows": {n: files[n]["rows"] for n in groups},
        "seconds": {k: round(v, 3) for k, v in sorted(seconds.items())},
        "wall_seconds": round(wall, 3),
        "workers": workers,
        "config_hash": eff.hash(),
        "store": shown,
    }
    if taken_over:
        result["taken_over"] = taken_over
    if part is not None:
        result["shard"] = {"index": part[0], "of": part[1]}
    if limit_recordings is not None or recordings_file:
        result["chosen"] = {"limit": limit_recordings, "from_file": bool(recordings_file), "keys_not_in_dataset": not_found}
    if peak_worker_mb is not None:
        result["peak_worker_mb"] = peak_worker_mb
    if frames:
        result["seconds_per_frame"] = round(wall / frames, 4)
    return Result("build", EXIT_PROBLEMS if problems else 0, result, problems)


def _make_newest(s: _Setup, version_id: str, recordings: set[str]) -> bool:
    """When the newest dataset version is an incomplete build of the same recordings with the same settings, the complete one gets a new catalog
    entry, so that it is the newest again. Nothing else is written."""
    loc = getattr(s.store, "loc", None)
    unit = read_unit(loc, "dataset") if loc is not None else None
    if loc is None or unit is None or unit[0] == version_id or unit[1].get("base") != s.base:
        return False
    groups = list(unit[1]["files"].values())
    if all(g["complete"] for g in groups) or {r for g in groups for r in (*g["recordings"], *g["failed_recordings"])} != recordings:
        return False
    entry = next(e for e in _catalog(loc, "dataset") if e["id"] == version_id)
    append_catalog(loc, "dataset", version_id, {k: v for k, v in entry.items() if k not in ("kind", "id", "created_utc")})
    return True


def _read_keys_file(path: str) -> str:
    p = Path(path)
    if not p.is_file():
        raise UsageError("--recordings: the file does not exist")
    return p.read_text(encoding="utf-8")


def _lost(key: str, names: Sequence[str], failure: Failure | None) -> RecordingResult:
    """A recording whose worker died, hung or failed twice: like any recording that cannot be computed (M-45)."""
    why = failure or Failure("WORKER_ERROR", "no result")
    res = RecordingResult(key, skipped=True, failed=list(names))
    res.problems.append(Problem(why.code, f"recording {key[:12]}", why.text))
    return res


def _progress(progress: Progress | None, i: int, n: int, r: RecordingResult) -> None:
    if progress:
        progress({"event": "recording", "index": i, "of": n, "recording": r.recording_key, "frames": r.frames,
                  "computed": r.computed, "seconds": {k: round(v, 2) for k, v in r.seconds.items()}})


def _plan(s: _Setup, infos: Sequence[Any]) -> Result:
    """The plan of a build: which groups have recordings to compute and why, and how many rows. Writes nothing."""
    unit = _latest_files(s.store)
    todo: dict[str, int] = {}
    counts = {"recording": 0, "frame": 0, "object": 0, "track": 0}
    unreadable = 0
    rows: dict[str, int] = {}
    have, _ = _take_over(s, infos, False)
    for info in infos:
        found = names.find(s.store, s.ordered, s.params, s.name_base, s.reader, info.recording_key, old_bases=s.old_bases, keep=False)[1]
        missing = [x for x in s.ordered if x.name not in found and x.name not in have.get(info.recording_key, ())]
        counts["recording"] = 1
        if missing:
            try:
                frames = s.reader.frames(info.recording_key)
                tracks: set[Any] = set()
                n_obj = 0
                for fr in frames:
                    boxes = s.reader.labels(info.recording_key, fr.index)
                    n_obj += len(boxes)
                    tracks.update(b.track_id for b in boxes if b.kind == "object" and b.track_id is not None)
                counts.update(frame=len(frames), object=n_obj, track=len(tracks))
            except Exception:
                unreadable += 1
                counts.update(frame=0, object=0, track=0)
        for x in missing:
            todo[x.name] = todo.get(x.name, 0) + 1
            rows[x.name] = rows.get(x.name, 0) + counts.get(x.level, 0)
    why = planner.reasons(s.ordered, s.params, unit, todo)
    unknown_rows = {x.name for x in s.ordered if x.name in todo and get_level(x.level).within}  # not known before the build: null, not 0
    groups = [{"name": x.name, "action": "compute" if x.name in todo else "up_to_date",
               "reason": why.get(x.name, "same version, settings and recordings"),
               "recordings_to_compute": todo.get(x.name, 0),
               "estimated_rows": None if x.name in unknown_rows else rows.get(x.name, 0) if x.name in todo else (unit.get(x.name) or {}).get("rows", 0)}
              for x in s.ordered]
    result = {"status": "dry_run", "recordings": len(infos), "unreadable_recordings": unreadable, "groups": groups,
              "estimated_rows": sum(g["estimated_rows"] or 0 for g in groups if g["action"] == "compute"),
              "config_hash": s.eff.hash()}
    return Result("build", 0, result, [])


def _per_second_words(rd: DatasetReader, recs: Sequence[Any], found: dict[str, int], sample: int) -> str:
    """Whether facts per second (seconds until / since a roundabout and so on) are available, in words."""
    no = ("NOT available: the dataset has no scene stream, so roundabout_in_s and the other 'in / ago' columns stay unknown "
          "(the facts per recording still work)")
    stream = getattr(rd, "scene_stream_name", None)  # a reader that lists its streams names the one it reads
    if found and stream:  # no need to read any recording
        n = int(found.get(stream, 0))
        if not n:
            return no
        return f"available: the stream {stream} is in {n} of {len(recs)} recordings (the clock is checked for each; recordings without it stay unknown)"
    tried = [r.recording_key for r in recs[:sample]]
    have = 0
    for key in tried:
        try:
            sc = rd.scene_seconds(key)  # type: ignore[attr-defined]
            have += bool(sc is not None and sc.seconds)
        except Exception:
            pass
    if not tried or not have:
        return no
    return f"available: scene seconds found in {have} of {len(tried)} recordings tried"


def dataset_probe(rd: DatasetReader, recs: Sequence[Any], sample: int = 3) -> list[dict[str, Any]]:
    """What a build needs from the data, asked of the reader: which streams exist (a reader that has ``streams()`` tells, as counts
    of recordings per stream name), and whether the calibration can be read (a few recordings are tried). No names, no paths."""
    out: list[dict[str, Any]] = []
    streams = getattr(rd, "streams", None)
    found: dict[str, int] = {}
    if callable(streams):
        try:
            found = dict(streams())
            out.append({"check": "streams", "ok": bool(found), "detail": ", ".join(f"{k} ({v})" for k, v in sorted(found.items())) or "none"})
        except Exception as exc:
            out.append({"check": "streams", "ok": False, "detail": safe_error(exc)})
    if callable(getattr(rd, "scene_seconds", None)):  # not blocking: without the stream the facts per second stay unknown
        out.append({"check": "facts_per_second", "ok": True, "detail": _per_second_words(rd, recs, found, sample)})
    tried = [r.recording_key for r in recs[:sample]]
    cams = lidar = 0
    for key in tried:
        try:
            cal = rd.calibration(key)
            cams += bool(cal.cameras)
            lidar += cal.lidar_origin_m is not None
        except Exception:
            pass
    if tried:
        found_any = bool(cams or lidar)
        out.append({"check": "calibration", "ok": True,  # not blocking: the facts that need it stay unknown, the report says so
                    "detail": ("" if found_any else "WARNING: none found; ") + f"of {len(tried)} recordings tried: cameras known in {cams}, "
                              f"lidar position known in {lidar}" + ("" if cams else " (without cameras the camera facts stay unknown)")})
    return out


def _latest_files(store: FactStore) -> dict[str, Any]:
    loc = getattr(store, "loc", None)
    unit = read_unit(loc, "dataset") if loc is not None and loc.exists(loc.root) else None
    return unit[1]["files"] if unit else {}


# ---------------------------------------------------------------------------------------------------------------
# doctor, list, schema, validate, config, views, gc, capabilities
# ---------------------------------------------------------------------------------------------------------------
@_guard("doctor")
def doctor(
    *,
    reader: str | None = None,
    data: str | None = None,
    profile: str | None = None,
    config_file: str | None = None,
    overrides: Sequence[str] = (),
    plugins: Sequence[str] = (),
    fact_specs: Mapping[str, FactSpec] | None = None,
    reader_specs: Mapping[str, ReaderSpec] | None = None,
    recordings: bool = False,
) -> Result:
    """Check the environment: Python, libraries, plug-ins, readers, fact groups, config and (when given) access to the data."""
    checks: list[dict[str, Any]] = []
    found: dict[str, Any] = {}

    def check(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "ok": ok, "detail": detail})

    check("python", sys.version_info >= (3, 12), platform.python_version())
    for lib, mod in (("numpy", numpy), ("pyarrow", pyarrow), ("duckdb", duckdb)):
        check(lib, True, str(mod.__version__))
    for name, p in duckdb_compat.probe().items():  # by feature, not by version number: says exactly what this DuckDB lacks
        check(f"duckdb feature {name}", p["ok"], p["detail"] if p["ok"] else f"missing ({p['detail']}); needed for: {p['needed_for']}")
    try:
        f, r = _registries(fact_specs, reader_specs, plugins, config_file, overrides)
    except SensorStateError as exc:
        check("fact_groups", False, scrub(str(exc)))
        f, r = {}, {}
    for p in _plugin_problems(plugins, config_file, overrides):
        check(f"plugin {p.where}", False, p.text)
    for n in plugin_api.loaded():
        check(f"plugin {n}", True, "loaded")
    if r or f:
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
                rd, _, _ = _open_reader(reader, data, eff, r, plugins)
                recs = rd.recordings()
                found["recordings"] = len(recs)
                if recordings:  # additive: the split-hash keys of the recordings the reader sees, sorted
                    found["recording_keys"] = sorted(r.recording_key for r in recs)
                    labelled = getattr(rd, "labelled_recordings", None)
                    if callable(labelled):  # additive: label stream -> keys of the recordings with labelled objects
                        found["labelled"] = labelled()
                check("data", True, f"{rd.describe().name}: {len(recs)} recording(s)")
                for c in dataset_probe(rd, recs):
                    check(c["check"], c["ok"], c["detail"])
        except SensorStateError as exc:
            check("config" if not data else "data", False, scrub(str(exc)))
    bad = [c for c in checks if not c["ok"]]
    problems = [Problem("CHECK_FAILED", c["check"], c["detail"]) for c in bad]
    return Result("doctor", EXIT_PROBLEMS if bad else 0, {"checks": checks, **({"data": found} if found else {})}, problems)


@_guard("list")
def list_contents(
    *,
    store: str | None = None,
    version: str | None = None,
    item: str | None = None,
    readme: bool = False,
    base: str | None = None,
    plugins: Sequence[str] = (),
    fact_specs: Mapping[str, FactSpec] | None = None,
    reader_specs: Mapping[str, ReaderSpec] | None = None,
) -> Result:
    """Without a store: readers, fact groups and profiles that exist. With a store: its dataset versions, what the newest (or the
    named) one holds, and ``contents`` (scene facts, models with imports, matching, sizes). ``item``: one of these by its id;
    ``readme``: also write ``README.txt`` at the top of the store (the only thing `list` ever writes)."""
    if store is None and (item is not None or readme):
        raise UsageError("--item and --readme describe a store: name it with --store")
    f, r = _registries(fact_specs, reader_specs, plugins)
    res: dict[str, Any] = {
        "readers": {n: {"version": s.version, "description": s.description} for n, s in sorted(r.items())},
        "fact_groups": {n: {"version": s.version, "level": s.level, "needs": list(s.needs), "description": s.description}
                        for n, s in f.items()},
        "profiles": config.packaged_profiles(),
    }
    if store is not None:
        loc = open_existing(store, base=base)
        unit = read_unit(loc, "dataset", version)
        res["dataset_versions"] = [_version_line(loc, e) for e in _catalog(loc, "dataset")]
        if unit is None:
            res["store"] = {"finished": False}
        else:
            version_id, manifest = unit
            res["store"] = {
                "finished": True,
                "dataset_name": manifest["dataset_name"],
                "dataset_version": version_id,
                "label_set": manifest["label_set"],
                "frame_clock": manifest["frame_clock"],
                "reader": manifest["reader"],
                "recordings": manifest["recordings"]["n"],
                "combined_from": manifest.get("combined_from", []),
                "created_utc": manifest["created_utc"],
                "config_hash": manifest["config_hash"],
                "layout_version": manifest["layout_version"],
                "store": manifest.get("store", {}),
                "tables": {n: {"rows": e["rows"], "group_version": e["version"], "complete": e["complete"],
                               "recordings": len(e["recordings"]), "not_computed_columns": e["not_computed_columns"]}
                           for n, e in manifest["files"].items()},
            }
        res["contents"] = describe.contents(loc)
        if loc.links:
            res["link"] = {"dataset_version": loc.pinned, "note": newer_note(loc)}
        if item is not None:
            res["item"] = describe.item(res["contents"], item)
        if readme:
            res["readme"] = describe.write_readme(loc)
    return Result("list", 0, res, [])


def contents_text(contents: Mapping[str, Any]) -> str:
    """``contents`` of `list` as the text of ``README.txt``."""
    return describe.render_text(dict(contents)).rstrip()


@_guard("versions")
def versions(*, store: str, compare: Sequence[str] | None = None, use: str | None = None, base: str | None = None) -> Result:
    """The dataset versions of a store that differ in their data, newest first. ``compare``: what changed
    between two of them (ids or their first characters, the older one first; empty: the two newest that differ).
    ``use``: make this version the one every command works on when none is named; not in a results folder (``link`` moves that)."""
    loc = open_existing(store, base=base)
    if use is not None:
        if compare is not None:
            raise UsageError("--use and --changes do not go together")
        refuse_link(loc, "versions --use")
        return Result("versions", 0, {"used": use_version(loc, use)}, [])
    if compare is None:
        return Result("versions", 0, {"versions": list_versions(loc)}, [])
    if len(compare) not in (0, 2):
        raise UsageError("--changes needs two versions, the older one first (or none: the two newest that differ)")
    return Result("versions", 0, {"changes": changes(loc, *compare)}, [])


def versions_text(result: Mapping[str, Any]) -> str:
    return render_versions(result)


def _version_line(loc: Any, e: Mapping[str, Any]) -> dict[str, Any]:
    """One dataset version in ``list``: id, time, name, how many recordings, what it was combined from."""
    n, src = e.get("recordings"), e.get("combined_from")
    if n is None:  # an entry from before these fields: read its manifest
        m = read_unit(loc, "dataset", e["id"])[1]  # type: ignore[index]
        n, src = m["recordings"]["n"], m.get("combined_from", [])
    return {"id": e["id"], "created_utc": e["created_utc"], "dataset_name": e.get("dataset_name", ""), "recordings": n,
            "combined_from": src or []}


@_guard("schema")
def schema(*, table: str | None = None, plugins: Sequence[str] = (),
           fact_specs: Mapping[str, FactSpec] | None = None) -> Result:
    """Tables and columns with type, unit, meaning, unknown rule, source and trust."""
    f, _ = _registries(fact_specs, None, plugins)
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
            "key": s.key_column,
            "scope": s.scope,
            "needs": list(s.needs),
            "description": s.description,
            "columns": [dataclasses.asdict(c) for c in s.columns],
        }
    return Result("schema", 0, {"core_table_version": CORE_TABLE_VERSION, "tables": tables}, [])


@_guard("sets")
def sensor_sets(*, action: str, store: str | None = None, name: str | None = None, run: str | None = None, set_name: str | None = None,
         from_name: str | None = None, new_name: str | None = None, base: str | None = None) -> Result:
    """Named sensor sets and which run uses which. ``list`` and ``show`` only read (a store is optional: without it the packaged
    sets); ``assign`` appends one catalog entry (the run and its id stay); ``new`` copies a set to ``<store>/sets/NAME.toml``."""
    from sensor_state import sets as sensor_sets_pkg

    if action not in ("list", "show", "assign", "new"):
        raise UsageError(f"unknown action '{action}'; choose list, show, assign or new")
    loc = open_existing(store, base=base) if store is not None else None
    border = sensor_sets_pkg.BORDER_TEXT

    def packed(s: Any) -> dict[str, Any]:
        return {"name": s.set.name, "origin": s.origin, "values": s.set.as_dict()}

    def set_of(run_id: str) -> dict[str, Any]:
        """The set of a run for showing; an assigned set that cannot be loaded is named with its problem, so it can be repaired."""
        try:
            r = sensor_sets_pkg.resolve(loc, run_id)  # type: ignore[arg-type]
        except sensor_sets_pkg.SetError as exc:
            found = sensor_sets_pkg.assignment_of(loc, run_id)  # type: ignore[arg-type]
            return {"run_id": run_id, "config_name": None, "set": str(found[1].get("set")) if found else "", "fingerprint": None,
                    "source": "assigned", "notes": [], "problem": str(exc)}
        return {"run_id": run_id, "config_name": r.config_name, "set": r.set.name, "fingerprint": r.set.fingerprint, "source": r.source,
                "notes": list(r.notes)}

    if action == "list":
        good, bad = sensor_sets_pkg.list_sets(loc)
        res: dict[str, Any] = {"action": "list", "sets": [packed(s) for s in good], "invalid": bad, "border": border}
        if loc is not None:
            res["runs"] = [{"run_name": e.get("run_name", ""), **set_of(e["id"])} for e in _catalog(loc, "run")]
        return Result("sets", 0, res, [])
    if action == "show":
        if name is None:
            raise UsageError("`sets show` needs the name of a set")
        return Result("sets", 0, {"action": "show", "set": packed(sensor_sets_pkg.load_set(name, loc)), "border": border}, [])
    if loc is None:
        raise UsageError(f"`sets {action}` writes into a store: name it with --store")
    if action == "assign":
        if run is None or set_name is None:
            raise UsageError("`sets assign` needs --run and --set")
        run_id, _ = sensor_sets_pkg.find_run(loc, run)
        before = {k: v for k, v in set_of(run_id).items() if k in ("set", "source", "problem")}
        entry = sensor_sets_pkg.assign(loc, run_id, set_name)
        after = sensor_sets_pkg.resolve(loc, run_id)
        return Result("sets", 0, {"action": "assign", "run_id": run_id, "assigned_set": after.set.name, "fingerprint": after.set.fingerprint,
                                  "before": before, "after": after.as_dict(),
                                  "entry": entry, "border": border}, [])
    if from_name is None or new_name is None:
        raise UsageError("`sets new` needs --from and --name")
    made = sensor_sets_pkg.new_set(loc, from_name, new_name)
    return Result("sets", 0, {"action": "new", "name": new_name, "from": from_name, "file": f"sets/{new_name}.toml",
                              "set": packed(made), "border": border}, [])


@_guard("validate")
def validate(*, store: str, version: str | None = None, base: str | None = None, plugins: Sequence[str] = (),
             fact_specs: Mapping[str, FactSpec] | None = None) -> Result:
    """Check a dataset version: files listed in the manifest and their hashes, columns, unique keys, complete rows."""
    f, _ = _registries(fact_specs, None, plugins)
    problems, summary = validate_store(open_existing(store, base=base), f, version)
    return Result("validate", EXIT_PROBLEMS if problems else 0, summary, problems)


@_guard("compact")
def compact(*, store: str, version: str | None = None, target_mb: float = 256.0, force: bool = False) -> Result:
    """Write the read-optimised copy of a dataset version (a few big files per table, derived data; DR-26). ``views`` uses
    it when it is complete. The per-recording files stay the truth."""
    loc = open_existing(store, linked=False)
    refuse_link(loc, "compact")
    unit = read_unit(loc, "dataset", version)
    if unit is None:
        raise UsageError("there is no finished dataset version in this store")
    t0 = time.perf_counter()
    result = compact_version(loc, unit[0], unit[1], target_mb=target_mb, force=force)
    return Result("compact", 0, {**result, "seconds": round(time.perf_counter() - t0, 3)}, [])


@_guard("views")
def views(*, store: str, dialect: str = "duckdb", version: str | None = None, per_recording: bool = False, sensor_set: str | None = None,
          run: str | None = None, recording: str | None = None, base: str | None = None) -> Result:
    """Write the view definitions of a dataset version (one statement per table) and return them. When the version has a
    complete compact copy the views read it (same rows, far fewer files); ``per_recording`` reads the original files.
    With ``sensor_set`` (a name, ``own`` of ``run``, ``as-built``) nothing is written: the statements also have ``sensor_view`` and
    ``sensor_lines``, ``objects`` follows the set, and ``order`` says in which order to run them; ``recording`` limits them to one recording.
    Of a results folder the statements are only returned (``file`` is None)."""
    if dialect not in DIALECTS:
        raise UsageError(f"unknown dialect '{dialect}'; choose one of {', '.join(DIALECTS)}")
    loc = open_existing(store, base=base)
    unit = read_unit(loc, "dataset", version)
    if unit is None:
        raise UsageError("there is no finished dataset version in this store")
    version_id, manifest = unit
    if sensor_set is not None:
        return _sensor_views(loc, version_id, manifest, dialect, per_recording, sensor_set, run, recording)
    if run is not None or recording is not None:
        raise UsageError("--run and --recording belong to --sensor-set: name a set, own or as-built")
    copy = None if per_recording else complete_files(loc, version_id, manifest)
    statements = view_sql(loc, manifest, dialect, copy)
    if loc.links:
        return Result("views", 0, {"dialect": dialect, "dataset_version": version_id, "file": None, "statements": statements, "compact": copy is not None,
                                   "notes": [n for n in [None if per_recording else copy_note(loc, version_id, manifest)] if n]}, [])
    rel = f"datasets/{version_id}/views.{dialect}.sql"
    loc.put_small(loc.path(rel), ("\n".join(statements.values()) + "\n").encode("utf-8"))
    return Result("views", 0, {"dialect": dialect, "dataset_version": version_id, "file": rel, "statements": statements,
                               "compact": copy is not None}, [])


def _sensor_views(loc: Any, version_id: str, manifest: Mapping[str, Any], dialect: str, per_recording: bool, asked: str, run: str | None,
                  recording: str | None) -> Result:
    """``views --sensor-set``: the one source of the mask SQL for consumers with their own connection (the facts card)."""
    from sensor_state import sets
    from sensor_state.sets.mask_sql import Built

    if dialect != "duckdb":
        raise UsageError("--sensor-set gives DuckDB statements only")
    run_id = None if run is None else sets.find_run(loc, run)[0]
    if run_id is None and asked.strip().lower() == "own":
        raise UsageError("--sensor-set own needs --run: whose own set?")
    manifest, advice = sets.with_parts(loc, manifest)
    whole = Built(manifest["files"])
    if recording is not None:
        if recording not in manifest["files"].get("recording", {}).get("recordings", {}):
            raise UsageError("--recording: the dataset version has no such recording")
        manifest = {**manifest, "files": {g: {**e, "recordings": {k: f for k, f in e["recordings"].items() if k == recording}}
                                          for g, e in manifest["files"].items()}}
    chosen = sets.choose(loc, whole, run_id, asked, advice=advice, noted=Built(manifest["files"]))
    copy = None if per_recording or recording is not None else complete_files(loc, version_id, manifest)
    statements = sets.view_statements(loc, manifest, view_sql(loc, manifest, dialect, copy), chosen)
    return Result("views", 0, {"dialect": dialect, "dataset_version": version_id, "file": None, "statements": statements, "order": list(statements),
                               "compact": copy is not None, "recording": recording,
                               "sensor_set": {**chosen.values(), "notes": list(chosen.notes), "selection": None}}, [])


@_guard("add-run")
def add_run(*, store: str, reader: str | None = None, data: str | None = None, reader_options: Sequence[str] = (),
            limits: Sequence[str] = (), run_name: str = "", model_family: str | None = None, config_name: str | None = None,
            checkpoint_sha256: str | None = None, change_note: str = "", append: str | None = None,
            plugins: Sequence[str] = (), recordings_file: str | None = None, base: str | None = None,
            evaluation_range: Sequence[str] = (), evaluation_grid: Sequence[float] = ()) -> Result:
    """Import the saved predictions of a model as a run (primary data); with ``append`` add recordings to a run of the same model.
    ``evaluation_range``: how far the model is judged, ``["100"]`` or ``["100", "Pedestrian=60"]`` in m (DR-45).
    ``evaluation_grid``: x_min, x_max, y_min, y_max in m, the rectangle its project loads labels from (x forward, y left; boxes beyond it still count)."""
    from sensor_state.runs import commands

    result, problems = commands.add_run(store=store, reader=reader, data=data, reader_options=reader_options, limits=limits,
                                        run_name=run_name, model_family=model_family, config_name=config_name,
                                        checkpoint_sha256=checkpoint_sha256, change_note=change_note, append=append, plugins=plugins,
                                        recordings_file=recordings_file, base=base, evaluation_range=evaluation_range, evaluation_grid=evaluation_grid)
    return Result("add-run", EXIT_PROBLEMS if problems else 0, result, problems)


@_guard("match")
def match(*, store: str, run: str | None = None, dataset_version: str | None = None, rules_file: str | None = None,
          rules: Sequence[str] = (), matcher: str | None = None, link_max_offset_ms: float | None = None,
          path_score_min: float | None = None, workers: int = 1, plugins: Sequence[str] = (), base: str | None = None,
          evaluation_range: Sequence[str] = (), evaluation_grid: Sequence[float] = (), to_compare: str | None = None, grid_cuts_boxes: bool = False) -> Result:
    """Match a run to a dataset version with rules; writes the match set (matches, run frames, path facts of the boxes).
    ``evaluation_range`` (as in :func:`add_run`): noted for the run, then used; labels and boxes from there on count nowhere.
    ``evaluation_grid`` (as in :func:`add_run`): the same; one of the two alone leaves the other as it is known. ``grid_cuts_boxes``: only with ``to_compare``.
    ``run``: id, start of an id or run name. ``to_compare``: a match set id; it is made once more, the same way but within ``evaluation_range``, only for
    comparisons with another run: the range of the run and the match set that answers for it stay."""
    from sensor_state import sets
    from sensor_state.runs import commands

    if to_compare is not None:
        if run or dataset_version or rules_file or rules or matcher or link_max_offset_ms is not None or path_score_min is not None:
            raise UsageError("--to-compare takes run, scene facts, rules and matcher from the match set: give it with --evaluation-range and --evaluation-grid only")
        result, problems = commands.match_to_compare(store=store, match_set_id=to_compare, evaluation_range=evaluation_range, evaluation_grid=evaluation_grid,
                                                      grid_cuts_boxes=grid_cuts_boxes, workers=workers, plugins=plugins, base=base)
        return Result("match", EXIT_PROBLEMS if problems else 0, result, problems)
    if grid_cuts_boxes:
        raise UsageError("--grid-cuts-boxes is only for --to-compare: the project of a model judges boxes beyond the grid too")

    run = None if run is None else sets.find_run(open_existing(store, base=base), run)[0]
    result, problems = commands.match(store=store, run=run, dataset_version=dataset_version, rules_file=rules_file, rule_ids=rules,
                                      matcher=matcher, link_max_offset_ms=link_max_offset_ms, path_score_min=path_score_min,
                                      workers=workers, plugins=plugins, base=base, evaluation_range=evaluation_range, evaluation_grid=evaluation_grid)
    return Result("match", EXIT_PROBLEMS if problems else 0, result, problems)


@_guard("ask")
def ask(*, store: str, question: str, match_sets: Sequence[str] = (), rule: str = "strict", operating_point: str = "release",
        bands: str | None = None, draws: int = 2000, seed: int = 20260101, save: bool = False,
        sensor_set: str | None = None, base: str | None = None) -> Result:
    """Answer one of the first questions from a match set (or compare two match sets, paired over recordings)."""
    from sensor_state.questions import ask as asking

    result = asking.ask(_at(store, base), question, match_sets=list(match_sets) or [None], rule=rule, operating_point=operating_point,
                        bands=asking.parse_bands(bands), draws=draws, seed=seed, save=save, sensor_set=sensor_set)
    return Result("ask", 0, result, [])


@_guard("metrics")
def metrics(*, store: str, names: Sequence[str] = (), where: Sequence[str] = (), files: Sequence[str] = (), filters_dirs: Sequence[str] = (),
            runs: Sequence[str] = (), score: float | None = None, distance: float = 2.0, any_class: bool = False, by: str | None = None,
            relax: bool = False, list_kind: str | None = None, list_limit: int = 200, timeout_s: float | None = 300.0,
            sensor_set: str | None = None, base: str | None = None) -> Result:
    """Precision, recall, F1, false boxes and AP of a selection of labels and boxes, for one run or two to four (METRICS.md).
    The result is the answer of :func:`sensor_state.metrics.engine.compute` (schema ``metrics``)."""
    from sensor_state.metrics import engine

    result = engine.compute(_at(store, base), names=names, where=where, files=files, filters_dirs=filters_dirs, runs=runs, score=score, distance=distance,
                            any_class=any_class, by=by, relax=relax, list_kind=list_kind, list_limit=list_limit, timeout_s=timeout_s, sensor_set=sensor_set)
    return Result("metrics", 0, result, [])


@_guard("export")
def export(*, store: str, out: str | None = None, run: str | None = None, distance: float = 2.0, filters_dirs: Sequence[str] = (),
           version: str | None = None, sensor_set: str | None = None, base: str | None = None, any_class: bool = False) -> Result:
    """Write tables of a store as Parquet files and the metrics of every condition query as one CSV (see ``sensor_state.export``).
    ``any_class``: as in :func:`metrics`, a box of any class counts as found.
    Exit 1 when the files are written but a query failed."""
    from sensor_state import export_tables as exporting

    meanings: dict[str, str] = {}
    for table in schema().result["tables"].values():
        for c in table["columns"]:
            meanings.setdefault(c["name"], str(c.get("meaning", "")) + (f" [{c['unit']}]" if c.get("unit") else ""))
    result, problems = exporting.export(_at(store, base), out=out, run=run, distance=distance, filters_dirs=filters_dirs, version=version, meanings=meanings,
                                        sensor_set=sensor_set, any_class=any_class)
    return Result("export", EXIT_PROBLEMS if problems else 0, result, problems)


@_guard("weakspots")
def weakspots(*, store: str, runs: Sequence[str] = (), kind: str = "both", top: int = 10, min_labels: int | None = None, min_recordings: int | None = None,
              score: float | None = None, distance: float = 2.0, label_kind: str | None = None, bands_file: str | None = None,
              sensor_set: str | None = None, base: str | None = None) -> Result:
    """The situations that cost the most: misses and false boxes, ranked, confirmed on a second half of the recordings; with two runs also what
    changed and the lists FIXED and BROKEN. The result is the answer of :func:`sensor_state.metrics.weakspots.compute` (schema ``weakspots``)."""
    from sensor_state.metrics import weakspots as ws

    result = ws.compute(_at(store, base), runs=runs, kind=kind, top=top, min_labels=min_labels, min_recordings=min_recordings, score=score, distance=distance,
                        label_kind=label_kind, bands_file=bands_file, sensor_set=sensor_set)
    return Result("weakspots", 0, result, [])


@_guard("why")
def why(*, store: str, names: Sequence[str] = (), where: Sequence[str] = (), files: Sequence[str] = (), filters_dirs: Sequence[str] = (), runs: Sequence[str] = (),
        kind: str = "both", score: float | None = None, distance: float = 2.0, label_kind: str | None = None, limits_file: str | None = None,
        list_id: str | None = None, by_class: bool = False, slices_file: str | None = None, sensor_set: str | None = None,
        base: str | None = None) -> Result:
    """Why objects of a selection were missed and why boxes are false: every one counted once, in the step where it was lost (label, sensor,
    model, tracking). The result is the answer of :func:`sensor_state.metrics.why.compute` (schema ``why``)."""
    from sensor_state.metrics import why as why_mod

    result = why_mod.compute(_at(store, base), names=names, where=where, files=files, filters_dirs=filters_dirs, runs=runs, kind=kind, score=score, distance=distance,
                             label_kind=label_kind, limits_file=limits_file, list_id=list_id, by_class=by_class, slices_file=slices_file,
                             sensor_set=sensor_set)
    return Result("why", 0, result, [])


@_guard("ap-check")
def ap_check(*, store: str, run: str | None = None, areas: str = "off", usual_score: float = 0.05, workers: int = 1, base: str | None = None) -> Result:
    """AP per class and match distance of one run as the model's own project counts it (``areas``: what it takes out in ignore areas before the pairs are made:
    ``off``, ``boxes``, ``labels``, ``boxes_and_labels``) and as this tool counts it, to check one against the other (schema ``ap-check``). It matches the run once
    more for that; this match set never answers for the run. ``usual_score``: boxes under it are left out of the tool's own table."""
    from sensor_state import sets
    from sensor_state.core import ignore_areas
    from sensor_state.metrics import ap_check as checking
    from sensor_state.runs import match_run
    from sensor_state.store.manifest import own_matches

    if areas not in ignore_areas.MODES or areas == ignore_areas.OUT:
        raise UsageError(f"--areas must be one of {', '.join(m for m in ignore_areas.MODES if m != ignore_areas.OUT)}")
    loc = open_existing(store, base=base)
    entries = own_matches(loc)
    if run is not None:
        run_id = sets.find_run(loc, run)[0]
        entries = [e for e in entries if e.get("run_id") == run_id]
    if not entries:
        raise UsageError("this run was not matched yet: use `match` first")
    own = str(entries[-1]["id"])
    if (read_unit(loc, "match", own) or ("", {}))[1].get(ignore_areas.FIELD) != ignore_areas.OUT:
        raise UsageError("this run was matched before ignore areas were left out of every number: match it again first (no GPU: `match --run RUN`)")
    made, problems = match_run.match_to_compare(store, own, None, workers=workers, base=base, areas=areas)
    result = checking.compute(_at(store, base), own=own, as_project=made["match_set_id"], areas=areas, usual_score=usual_score)
    return Result("ap-check", EXIT_PROBLEMS if problems else 0, result, problems)


@_guard("gt-quality")
def gt_quality(*, store: str, base: str | None = None) -> Result:
    """Is the ground truth itself right: labels that contradict themselves, and their time against our pose, without a model
    (:func:`sensor_state.metrics.gt_quality.compute`, schema ``gt-quality``)."""
    from sensor_state.metrics import gt_quality as check

    return Result("gt-quality", 0, check.compute(_at(store, base)), [])


@_guard("missing-labels")
def missing_labels(*, store: str, models: Sequence[tuple[str, str]], base: str | None = None) -> Result:
    """Which objects do several models see that have no label. ``models``: (match set id, name) of at least two different models
    (:func:`sensor_state.metrics.missing_labels_run.compute`, schema ``missing-labels``)."""
    from sensor_state.metrics import missing_labels_run as check

    return Result("missing-labels", 0, check.compute(_at(store, base), models), [])


@_guard("turning")
def turning(*, store: str, run: str | None = None, label_kind: str | None = None, base: str | None = None) -> Result:
    """Do the boxes of a run lag while our car turns: the direction error of parked vehicles against our turn rate, as a time in ms
    (:func:`sensor_state.metrics.turning.compute`, schema ``turning``)."""
    from sensor_state.metrics import turning as check

    return Result("turning", 0, check.compute(_at(store, base), run=run, label_kind=label_kind), [])


@_guard("scenarios")
def scenarios(*, store: str, runs: Sequence[str] = (), where: Sequence[str] = (), split: str = "none", edges: str | None = None, label_kind: str | None = None, at: str = "own",
              case_run: int | None = None, case_band: int | None = None, base: str | None = None) -> Result:
    """How well do one to four runs follow the objects of one driving situation: found, without holes, place, motion, heading and the false boxes that stay
    (:func:`sensor_state.metrics.scenarios.compute`, schema ``scenarios``). ``edges``: ``0,5,10`` in the unit of the split."""
    from sensor_state.metrics import scenarios as check

    result = check.compute(_at(store, base), runs=runs, where=where, split=split, edges=None if edges is None else check.parse_edges(edges), label_kind=label_kind, at=at,
                           case_run=case_run, case_band=case_band)
    return Result("scenarios", 0, result, [])


@_guard("budget")
def budget(*, store: str, names: Sequence[str] = (), where: Sequence[str] = (), files: Sequence[str] = (), filters_dirs: Sequence[str] = (), runs: Sequence[str] = (),
           score: float | None = None, distance: float = 2.0, any_class: bool = False, label_kind: str | None = None, sensor_set: str | None = None,
           base: str | None = None) -> Result:
    """What one perfect repair of the model would gain, for one run (:func:`sensor_state.metrics.budget_run.compute`, schema ``budget``). Exit 1
    ``BUDGET_MISMATCH``: its counts are not those of ``metrics``."""
    from sensor_state.metrics import budget_run

    result = budget_run.compute(_at(store, base), names=names, where=where, files=files, filters_dirs=filters_dirs, runs=runs, score=score, distance=distance,
                                any_class=any_class, label_kind=label_kind, sensor_set=sensor_set)
    return Result("budget", 0, result, [])


@_guard("report")
def report(*, store: str, run: str | None = None, baseline: str | None = "auto", out: str | None = None, no_file: bool = False, weakspots_file: str | None = None,
           why_file: str | None = None, top: int = 5, sensor_set: str | None = None, timeout_s: float | None = 800.0,
           base: str | None = None) -> Result:
    """One page (HTML) about one run, for a colleague: what was evaluated, the numbers with intervals, weak spots, causes, the difference to one other model
    (``sensor_state.report``). ``weakspots_file``, ``why_file``: results of those commands made earlier (``--result-file``), used when they fit.
    Beside the page (``report.html``) the same as ``report.md``, for an AI agent, and its data as ``report.json``.
    ``timeout_s``: of the whole page (0: no limit); a part that is not ready then is missing on it. Exit 1 when the page is made but a part of it is missing."""
    from sensor_state import report as page

    if out is not None and no_file:
        raise UsageError("--out and --no-file cannot be combined")
    began = time.monotonic()
    place = _at(store, base)
    if not no_file:
        refuse_below_base(open_existing(place), out or str(Path(open_existing(place).root) / "export"))
    data, problems = page.collect(place, run=run, baseline=baseline, sensor_set=sensor_set, weak=_earlier(weakspots_file, "--weakspots-file"),
                                  why=_earlier(why_file, "--why-file"), top=top, timeout_s=timeout_s)
    text = page.render(data)
    target: Path | None = None
    if not no_file:
        target = Path(out) if out else Path(open_existing(place).root) / "export" / "report.html"
        page.write(text, target)
        page.write(page.for_agent(text), target.with_suffix(".md"))  # the same page for an AI agent, and the data for a program
        page.write(json.dumps(data, indent=1, ensure_ascii=False) + "\n", target.with_suffix(".json"))
    result = {"schema_version": page.SCHEMA_VERSION, "kind": "report", "file": target.name if target else None, "bytes": len(text.encode("utf-8")),
              "html": text if no_file else None, "markdown": page.for_agent(text) if no_file else None, "data": data, "seconds": round(time.monotonic() - began, 2)}
    return Result("report", EXIT_PROBLEMS if problems else 0, result, problems)


def _earlier(path: str | None, option: str) -> dict[str, Any] | None:
    """The result inside an envelope that a command wrote with ``--result-file``. A file without a usable result gives an empty one: the page says so and
    calculates again."""
    if path is None:
        return None
    if not Path(path).is_file():
        raise UsageError(f"{option}: the file does not exist")
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    found = doc.get("result") if isinstance(doc, dict) else None
    return found if isinstance(found, dict) else {}


@_guard("trial")
def trial(**kw: Any) -> Result:
    """The trial run for a new environment (``sensor_state.trial``): doctor, small build, validate, runs, metrics, one report file."""
    from sensor_state.trial import run

    return run.trial(**kw)


@_guard("link")
def link(*, store: str, base: str | None = None, dataset_version: str | None = None) -> Result:
    """Make ``store`` a results folder of ``base``: runs, match sets and sensor sets go into it, the scene facts stay in the base, which is only read
    (``sensor_state.store.link``). Called again it moves the folder to another base or ``dataset_version`` (an id or ``latest``); its runs stay."""
    return Result("link", 0, link_store(store, base=base, dataset_version=dataset_version), [])


@_guard("take-run")
def take_run(*, from_store: str, run: str, store: str, base: str | None = None) -> Result:
    """Copy a run (name, id or start of an id) with its match sets, its sensor set, its label and its evaluation range from any store into the results folder ``store``: same ids,
    ``from_store`` is only read. Exit 1: the run is there, but match sets stayed behind (their dataset version is not in the base, or a file is
    damaged) and it has none on the dataset version of the folder."""
    from sensor_state import sets
    from sensor_state.runs.take_run import take_run as take
    from sensor_state.sets.label import take_label
    from sensor_state.store.eval_range import take_range

    dst = open_existing(store, base=base)
    if not dst.links:
        raise UsageError("take-run copies into a results folder, and --store is none: use link first")
    try:
        src = open_existing(from_store)
    except LinkVersionError:
        raise
    except LinkError:  # a results folder whose base is not here: its runs are complete without it
        src = open_existing(from_store, linked=False)
    entry = sets.find_run(src, run)[1]
    result, problems = take(src, dst, entry, sets.take_assignment(src, dst, entry["id"]))
    noted = [take_label(src, dst, entry["id"]), take_range(src, dst, entry["id"])]
    if any(noted) and result["status"] == "nothing_to_do":
        result["status"] = "taken"
    return Result("take-run", EXIT_PROBLEMS if problems else 0, {**result, "sensor_set": sets.assigned_set(dst, entry["id"])}, problems)


@_guard("label")
def label(*, store: str, run: str, training_run: str | None = None, checkpoint_name: str | None = None, tags: Sequence[str] | None = None,
          remark: str | None = None, base: str | None = None) -> Result:
    """Note which training and checkpoint file a run (name, id or start of an id) comes from, its tags and a remark: one catalog entry, the run and its id
    stay (``sensor_state.sets.label``). A given value replaces the earlier one."""
    from sensor_state.sets.label import label as note

    return Result("label", 0, note(open_existing(store, base=base), run, training_run=training_run, checkpoint_name=checkpoint_name, tags=tags, remark=remark), [])


def refuse_result_file(command: str, path: str, *, store: str | None, base: str | None) -> Result | None:
    """The result file of the command line may not be written into the base of a results folder. None: it is not; a store that cannot be opened is
    the matter of the command itself."""
    try:
        if store is None:
            return None
        loc = dataclasses.replace(open_location(store), links=(open_location(base),)) if command == "link" and base else open_existing(store, base=base)
    except (SensorStateError, OSError, ValueError):
        return None
    try:
        refuse_below_base(loc, path, "--result-file")
    except LinkError as exc:
        return Result(command, exc.exit_code, {}, [Problem(exc.code, exc.where, str(exc))])
    return None


@_guard("gc")
def gc(*, store: str, dry_run: bool = False, drop_compact: bool = False) -> Result:
    """Delete the stored objects that no manifest lists and the compact copies that are incomplete or belong to no version
    (``drop_compact``: all copies). Only when asked; ``dry_run`` lists them and deletes nothing."""
    return Result("gc", 0, collect(open_existing(store, linked=False), dry_run, drop_compact), [])


@_guard("capabilities")
def capabilities(*, plugins: Sequence[str] = (), config_file: str | None = None, overrides: Sequence[str] = (),
                 fact_specs: Mapping[str, FactSpec] | None = None,
                 reader_specs: Mapping[str, ReaderSpec] | None = None) -> Result:
    """What this program offers; hosts call it first and check the versions."""
    f, r = _registries(fact_specs, reader_specs, plugins, config_file, overrides)
    names = {*plugins, *config.plugin_names(config_file, overrides)}
    result = {
        "tool": "sensor_state",
        "version": __version__,
        "contract_version": CONTRACT_VERSION,
        "layout_version": LAYOUT_VERSION,
        "core_table_version": CORE_TABLE_VERSION,
        "plugin_api": PLUGIN_API,
        "commands": list(COMMANDS),
        "readers": {n: s.version for n, s in sorted(r.items())},
        "fact_groups": {n: s.version for n, s in sorted(f.items())},
        "formats": known_formats(),
        "plugins": {"enabled": sorted(names), "loaded": plugin_api.loaded(),
                    "failed": [{"name": n, "reason": why} for n, why in sorted(plugin_api.failures().items()) if n in names]},
    }
    return Result("capabilities", 0, result, [])


@_guard("config")
def show_config(
    *,
    profile: str | None = None,
    config_file: str | None = None,
    overrides: Sequence[str] = (),
    plugins: Sequence[str] = (),
    fact_specs: Mapping[str, FactSpec] | None = None,
    reader_specs: Mapping[str, ReaderSpec] | None = None,
) -> Result:
    """Every effective value and the layer it came from."""
    f, r = _registries(fact_specs, reader_specs, plugins, config_file, overrides)
    eff = _config(f, r, profile, config_file, overrides)
    shown = eff.as_json()
    shown["values"] = {**shown["values"], "store": {**shown["values"]["store"],
                                                    "location": redact_location(shown["values"]["store"]["location"])}}
    return Result("config", 0, {**shown, "config_hash": eff.hash(), "profiles": config.packaged_profiles()}, [])


def read_table(store: str, group: str, version: str | None = None, *, base: str | None = None) -> pyarrow.Table:
    """All rows of one table of a dataset version (the newest unless ``version`` is given), read through its manifest. ``base``: for a results
    folder, where the store with its scene facts is (as ``--base`` of the commands); without it the place in its link is used."""
    loc = open_existing(store, base=base)
    unit = read_unit(loc, "dataset", version)
    if unit is None:
        raise UsageError("there is no finished dataset version in this store")
    if group not in unit[1]["files"]:
        raise UsageError(f"the dataset version has no table '{group}'; it has: {', '.join(unit[1]['files'])}")
    return read_group(loc, unit[1], group)


__all__ = ["build", "capabilities", "combine", "compact", "doctor", "gc", "link", "list_contents", "metrics", "read_table", "schema", "show_config",
           "take_run", "trial", "validate", "views"]
