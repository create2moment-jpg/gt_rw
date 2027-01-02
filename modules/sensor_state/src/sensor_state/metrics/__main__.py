"""``python -m sensor_state.metrics``: try the metrics from a terminal. The real command (``sensor_state metrics``) is built in a
later part; this entry only prints what :func:`sensor_state.metrics.engine.compute` returns (text, or ``--json``)."""

from __future__ import annotations

import argparse
import json
import sys

from sensor_state.core.errors import SensorStateError
from sensor_state.metrics.engine import compute
from sensor_state.metrics.render import render_text
from sensor_state.metrics.selection import list_files


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m sensor_state.metrics", description=__doc__)
    p.add_argument("--store", required=True)
    p.add_argument("names", nargs="*", help="named filters (see --filters-list)")
    p.add_argument("--where", action="append", default=[], metavar="TEXT", help="a condition (yes/no SQL expression); repeatable")
    p.add_argument("--file", action="append", default=[], dest="files", metavar="FILE.sql", help="a selection file; repeatable")
    p.add_argument("--filters", action="append", default=[], metavar="DIR", help="folder with more named filters / queries; repeatable")
    p.add_argument("--run", action="append", default=[], dest="runs", metavar="NAME_OR_ID", help="run name, id or start of an id; twice = compare, up to 4 times = one table")
    p.add_argument("--score", type=float)
    p.add_argument("--distance", type=float, default=2.0)
    p.add_argument("--any-class", action="store_true")
    p.add_argument("--by")
    p.add_argument("--relax", action="store_true")
    p.add_argument("--list", dest="list_kind", choices=["misses", "false", "hits", "edge"])
    p.add_argument("--sensor-set", dest="sensor_set", metavar="NAME", help="sensor set: a name, own (default) or as-built")
    p.add_argument("--json", action="store_true")
    p.add_argument("--filters-list", action="store_true", help="list the named filters and queries, then stop")
    a = p.parse_args(argv)
    try:
        if a.filters_list:
            for s in list_files(a.filters):
                print(f"{s.name:<28} {s.kind:<9} {s.title}")
            return 0
        res = compute(a.store, names=a.names, where=a.where, files=a.files, filters_dirs=a.filters, runs=a.runs, score=a.score,
                      distance=a.distance, any_class=a.any_class, by=a.by, relax=a.relax, list_kind=a.list_kind, sensor_set=a.sensor_set)
    except SensorStateError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.exit_code
    print(json.dumps(res, indent=2) if a.json else render_text(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
