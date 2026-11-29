"""CLI: run studies on a run directory and print (or write) the JSON result document.

    cd backend
    py -3.13 -B -m gtdebug_backend.studies --runs-dir ../artifacts/runs --run synthetic_baseline [--run-b X]
        [--category temporal] [--id tt.end_reasons] [--out result.json] [--list]
"""
from __future__ import annotations

import argparse
import json
import sys

from ..hypotheses import Params
from ..store import Store
from . import catalogue, run_studies


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="gtdebug_backend.studies")
    ap.add_argument("--runs-dir", default="artifacts/runs")
    ap.add_argument("--run")
    ap.add_argument("--run-b")
    ap.add_argument("--category", action="append")
    ap.add_argument("--id", action="append")
    ap.add_argument("--score-thr", type=float, default=0.3)
    ap.add_argument("--dist-thr", type=float, default=2.0)
    ap.add_argument("--out")
    ap.add_argument("--list", action="store_true", help="print the catalogue")
    a = ap.parse_args(argv)
    if a.list:
        doc = catalogue()
    else:
        if not a.run:
            ap.error("--run is required unless --list")
        st = Store(a.runs_dir)
        doc = run_studies(st.get(a.run), Params(dist_thr=a.dist_thr, score_thr=a.score_thr),
                          st.get(a.run_b) if a.run_b else None, ids=a.id, categories=a.category)
    txt = json.dumps(doc, indent=1, default=str)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(txt)
        print(f"wrote {a.out}", file=sys.stderr)
    else:
        print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
