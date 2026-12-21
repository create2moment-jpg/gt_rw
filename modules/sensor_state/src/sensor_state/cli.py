"""Command line: parses the arguments, calls the app, prints the result. No logic of its own."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any

from sensor_state import SCHEMA_VERSION, __version__, app
from sensor_state.core.errors import EXIT_USAGE, Result


def _envelope(res: Result) -> dict[str, Any]:
    return {
        "tool": "sensor_state",
        "version": __version__,
        "schema_version": SCHEMA_VERSION,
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
    b.add_argument("--dry-run", dest="dry_run", action="store_true", help="show the plan as JSON, write nothing")
    b.add_argument("--progress", action="store_true", help="one JSON line per recording on standard error")

    ls = sub.add_parser("list", help="readers, fact groups, profiles; with --store also what the store holds")
    _common(ls)
    ls.add_argument("--store")

    s = sub.add_parser("schema", help="tables and columns with units and meaning")
    _common(s)
    s.add_argument("--table")

    v = sub.add_parser("validate", help="check a store")
    _common(v)
    v.add_argument("--store", required=True)

    c = sub.add_parser("config", help="show every effective value and the layer it came from")
    _common(c)
    _config_args(c)
    return p


def _dispatch(a: argparse.Namespace) -> Result:
    cfg = {"profile": getattr(a, "profile", None), "config_file": getattr(a, "config_file", None),
           "overrides": getattr(a, "overrides", [])}
    if a.command == "doctor":
        return app.doctor(reader=a.reader, data=a.data, **cfg)
    if a.command == "build":
        progress = (lambda e: print(json.dumps(e), file=sys.stderr, flush=True)) if a.progress else None
        return app.build(out=a.out, reader=a.reader, data=a.data, progress=progress, dry_run=a.dry_run, **cfg)
    if a.command == "list":
        return app.list_contents(store=a.store)
    if a.command == "schema":
        return app.schema(table=a.table)
    if a.command == "validate":
        return app.validate(store=a.store)
    return app.show_config(**cfg)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = parser().parse_args(argv)
    except SystemExit as exc:  # argparse: wrong use -> exit code 2, nothing written; --help / --version -> 0
        return int(exc.code) if isinstance(exc.code, int) else EXIT_USAGE
    res = _dispatch(args)
    if args.json:
        print(json.dumps(_envelope(res), sort_keys=True))
    else:
        print(_text(res))
    for p in res.problems:
        print(f"{p.code}: {p.where}: {p.text}", file=sys.stderr)
    return res.exit_code
