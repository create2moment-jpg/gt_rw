"""Command line: parses the arguments, calls the app, prints the result. No logic of its own."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from sensor_state import __version__, app
from sensor_state.core.errors import EXIT_USAGE, Result
from sensor_state.core.versions import CONTRACT_VERSION


def _envelope(res: Result) -> dict[str, Any]:
    return {
        "tool": "sensor_state",
        "version": __version__,
        "contract_version": CONTRACT_VERSION,
        "command": res.command,
        "ok": res.ok,
        "exit_code": res.exit_code,
        "result": res.result,
        "problems": [p.as_dict() for p in res.problems],
    }


def _text(res: Result) -> str:
    lines = [f"{res.command}: exit code {res.exit_code}"]
    for k, v in res.result.items():
        lines.append(f"  {k}: {json.dumps(v, sort_keys=True) if isinstance(v, dict | list) else v}")
    return "\n".join(lines)


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--json", action="store_true", help="print one JSON object to standard output")
    p.add_argument("--result-file", dest="result_file", metavar="PATH", help="also write that JSON object to this file")
    p.add_argument("--plugin", dest="plugins", action="append", default=[], metavar="NAME",
                   help="switch on a plug-in (module or entry-point name); repeatable. Nothing else is switched on")


def _config_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--profile", help="named profile (1v5r, gt)")
    p.add_argument("--config", dest="config_file", help="TOML file with your own values")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="SECTION.KEY=VALUE",
                   help="single value, e.g. facts.object_radar.margin_m=0.3 (repeatable)")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m sensor_state", description="Facts about every labelled object.")
    p.add_argument("--version", action="version", version=f"sensor_state {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("doctor", help="check libraries, readers, config and access to the data")
    _common(d)
    _config_args(d)
    d.add_argument("--reader")
    d.add_argument("--data")

    b = sub.add_parser("build", help="compute the facts of a dataset into a store")
    _common(b)
    _config_args(b)
    b.add_argument("--reader", help="dataset reader (see `list`)")
    b.add_argument("--data", help="dataset folder (or scene name for the synthetic reader)")
    b.add_argument("--out", help="store: folder or URI (default: store.location of the config)")
    b.add_argument("--workers", type=int, help="processes that compute recordings in parallel (build.workers)")
    b.add_argument("--dry-run", dest="dry_run", action="store_true", help="show the plan as JSON, write nothing")
    b.add_argument("--append", nargs="?", const="latest", metavar="VERSION",
                   help="after the build, combine with an earlier version (default: the latest of the same dataset name and label set)")
    b.add_argument("--progress", action="store_true", help="one JSON line per recording on standard error")

    cb = sub.add_parser("combine", help="write one new dataset version that is the union of several (only a manifest)")
    _common(cb)
    cb.add_argument("--store", required=True)
    cb.add_argument("--versions", nargs="+", required=True, metavar="VERSION")
    cb.add_argument("--from-store", dest="from_store", help="another store: versions not found in --store are taken from it, their files copied in")
    cb.add_argument("--prefer", metavar="VERSION", help="which version wins for a recording whose content differs")

    ls = sub.add_parser("list", help="readers, fact groups, profiles; with --store also what the store holds")
    _common(ls)
    ls.add_argument("--store")
    ls.add_argument("--version", help="dataset version id (default: the newest)")

    s = sub.add_parser("schema", help="tables and columns with units and meaning")
    _common(s)
    s.add_argument("--table")

    v = sub.add_parser("validate", help="check a store")
    _common(v)
    v.add_argument("--store", required=True)
    v.add_argument("--version", help="dataset version id (default: the newest)")

    w = sub.add_parser("views", help="write the view definitions of a dataset version (DuckDB or Spark SQL)")
    _common(w)
    w.add_argument("--store", required=True)
    w.add_argument("--dialect", choices=("duckdb", "spark"), default="duckdb")
    w.add_argument("--version", help="dataset version id (default: the newest)")

    g = sub.add_parser("gc", help="delete stored objects that no manifest lists (only when you run it)")
    _common(g)
    g.add_argument("--store", required=True)
    g.add_argument("--dry-run", dest="dry_run", action="store_true", help="only list what would be deleted")

    cap = sub.add_parser("capabilities", help="commands, versions, plug-ins: hosts call this first")
    _common(cap)
    _config_args(cap)

    c = sub.add_parser("config", help="show every effective value and the layer it came from")
    _common(c)
    _config_args(c)
    return p


def _dispatch(a: argparse.Namespace) -> Result:
    overrides = list(getattr(a, "overrides", []))
    if getattr(a, "workers", None):
        overrides.append(f"build.workers={a.workers}")
    cfg = {"profile": getattr(a, "profile", None), "config_file": getattr(a, "config_file", None), "overrides": overrides,
           "plugins": a.plugins}
    if a.command == "doctor":
        return app.doctor(reader=a.reader, data=a.data, **cfg)
    if a.command == "build":
        progress = (lambda e: print(json.dumps(e), file=sys.stderr, flush=True)) if a.progress else None
        return app.build(out=a.out, reader=a.reader, data=a.data, progress=progress, dry_run=a.dry_run, append=a.append, **cfg)
    if a.command == "combine":
        return app.combine(store=a.store, versions=a.versions, from_store=a.from_store, prefer=a.prefer)
    if a.command == "list":
        return app.list_contents(store=a.store, version=a.version, plugins=a.plugins)
    if a.command == "schema":
        return app.schema(table=a.table, plugins=a.plugins)
    if a.command == "validate":
        return app.validate(store=a.store, version=a.version, plugins=a.plugins)
    if a.command == "views":
        return app.views(store=a.store, dialect=a.dialect, version=a.version)
    if a.command == "gc":
        return app.gc(store=a.store, dry_run=a.dry_run)
    if a.command == "capabilities":
        return app.capabilities(**{k: v for k, v in cfg.items() if k != "profile"})
    return app.show_config(**cfg)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = parser().parse_args(argv)
    except SystemExit as exc:  # argparse: wrong use -> exit code 2, nothing written; --help / --version -> 0
        return int(exc.code) if isinstance(exc.code, int) else EXIT_USAGE
    res = _dispatch(args)
    if args.result_file:
        Path(args.result_file).write_text(json.dumps(_envelope(res), sort_keys=True), encoding="utf-8")
    if args.json:
        print(json.dumps(_envelope(res), sort_keys=True))
    else:
        print(_text(res))
    for p in res.problems:
        print(f"{p.code}: {p.where}: {p.text}", file=sys.stderr)
    return res.exit_code
