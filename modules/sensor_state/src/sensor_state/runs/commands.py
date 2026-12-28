"""Bodies of the commands ``add-run``, ``match`` and ``ask``: arguments in, ``(result, problems)`` out. ``app.py`` wraps them
(error to exit code, as for every command)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from sensor_state.core.errors import Problem, UsageError
from sensor_state.core.eval_range import GRID_BOXES_OPTION, GRID_OPTION, OPTION, EvalRange, Grid
from sensor_state.matching import registry
from sensor_state.matching.rules import Rule, RuleError, default_rules, parse_rules
from sensor_state.runs import add_run as add_run_mod
from sensor_state.runs import match_run, options, readers
from sensor_state.store import open_existing, open_store, read_unit
from sensor_state.store.formats import get_format

DEFAULT_READER = "project_parquet"
DEFAULT_MATCHER = "greedy_center_bev"


def _store_for(location: str, base: str | None = None):
    """A store for new runs: the table format of the newest dataset version of the store, else parquet with its defaults."""
    there = _exists(location)
    if base is not None and not there:
        raise UsageError("--base belongs to a results folder, and --store does not exist: use link first")
    loc = open_existing(location, base=base) if there else None
    unit = read_unit(loc, "dataset") if loc is not None else None
    store_doc = unit[1].get("store", {}) if unit else {}
    fmt = get_format(store_doc.get("format", "parquet"))
    return open_store(location, fmt=fmt.name, options=fmt.options(**store_doc.get("format_options", {})))


def _exists(location: str) -> bool:
    from sensor_state.store.location import open_location

    loc = open_location(location)
    return loc.exists(loc.root)


def add_run(*, store: str, reader: str | None, data: str | None, reader_options: Sequence[str] = (), limits: Sequence[str] = (),
            run_name: str = "", model_family: str | None = None, config_name: str | None = None,
            checkpoint_sha256: str | None = None, change_note: str = "", append: str | None = None,
            plugins: Sequence[str] = (), recordings_file: str | None = None, base: str | None = None,
            evaluation_range: Sequence[str] = (), evaluation_grid: Sequence[float] = ()) -> tuple[dict[str, Any], list[Problem]]:
    del plugins  # prediction readers of plug-ins are added with readers.register by the host
    available = readers.discover()
    name = reader or DEFAULT_READER
    if name not in available:
        raise UsageError(f"unknown prediction reader '{name}'; choose one of {', '.join(sorted(available))}")
    if data is None:
        raise UsageError("--data: the folder (or, for the synthetic reader, the store with the labels) is needed")
    spec = available[name]
    params = options.build_params(spec.params, reader_options)
    given = add_run_mod.parse_limits(limits)
    grid = _grid(evaluation_grid)
    judged = EvalRange.parse(evaluation_range, grid)
    if grid is not None and judged is None:
        raise UsageError(f"{GRID_OPTION} needs the evaluation range too: give {OPTION} METRES with it")
    only: set[str] | None = None
    if recordings_file is not None:
        path = Path(recordings_file)
        if not path.is_file():
            raise UsageError(f"--recordings: '{recordings_file}' is not a file")
        only = {ln.split("#")[0].strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.split("#")[0].strip()}
    src = spec.factory(data, params)
    return add_run_mod.add_run(_store_for(store, base), src, run_name=run_name, model_family=model_family, config_name=config_name,
                               checkpoint_sha256=checkpoint_sha256, change_note=change_note, given_limits=given, append=append, only=only, evaluation_range=judged)


def _grid(sides: Sequence[float], *, boxes: bool = False) -> Grid | None:
    if not sides:
        return None
    if len(sides) != 4:
        raise UsageError(f"{GRID_OPTION} takes four numbers: X_MIN X_MAX Y_MIN Y_MAX, m")
    return Grid(*sides, boxes=boxes)


def load_rules(rules_file: str | None) -> dict[str, Rule]:
    if rules_file is None:
        return default_rules()
    path = Path(rules_file)
    if not path.is_file():
        raise UsageError(f"--rules: '{rules_file}' is not a file")
    try:
        return parse_rules(path.read_text(encoding="utf-8"))
    except RuleError as exc:
        raise UsageError(f"--rules: {exc}") from exc


def match(*, store: str, run: str | None, dataset_version: str | None, rules_file: str | None, rule_ids: Sequence[str] = (),
          matcher: str | None = None, link_max_offset_ms: float | None = None, path_score_min: float | None = None,
          workers: int = 1, plugins: Sequence[str] = (), base: str | None = None, evaluation_range: Sequence[str] = (),
          evaluation_grid: Sequence[float] = ()) -> tuple[dict[str, Any], list[Problem]]:
    judged, grid = EvalRange.parse(evaluation_range), _grid(evaluation_grid)
    registry.load(plugins)
    rules = load_rules(rules_file)
    if rule_ids:
        missing = [r for r in rule_ids if r not in rules]
        if missing:
            raise UsageError(f"unknown rule(s) {', '.join(missing)}; the rules are {', '.join(sorted(rules))}")
        rules = {k: v for k, v in rules.items() if k in rule_ids}
    return match_run.run_match(store, run_id=run, dataset_version=dataset_version, rules=rules, matcher=matcher or DEFAULT_MATCHER,
                               plugins=plugins, link_max_offset_ms=link_max_offset_ms, path_score_min=path_score_min, workers=workers, base=base,
                               evaluation_range=judged, evaluation_grid=grid)


def match_to_compare(*, store: str, match_set_id: str, evaluation_range: Sequence[str], evaluation_grid: Sequence[float] = (), grid_cuts_boxes: bool = False, workers: int = 1, plugins: Sequence[str] = (),
                     base: str | None = None) -> tuple[dict[str, Any], list[Problem]]:
    grid = _grid(evaluation_grid, boxes=grid_cuts_boxes)
    if grid is None and grid_cuts_boxes:
        raise UsageError(f"{GRID_BOXES_OPTION} needs {GRID_OPTION}")
    judged = EvalRange.parse(evaluation_range, grid)
    if judged is None:
        raise UsageError("--to-compare needs --evaluation-range: the smaller range of the two runs, as the refused comparison names it")
    registry.load(plugins)
    return match_run.match_to_compare(store, match_set_id, judged, plugins=plugins, workers=workers, base=base)
