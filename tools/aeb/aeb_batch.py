"""Batch bookkeeping of the AEB review store (the overnight workflow's small helpers; no GPU, no server).

    python tools/aeb/aeb_batch.py report --batch NAME [--out artifacts/aeb]
        writes artifacts/aeb/batches/<batch>/{batch.html,batch.csv,batch.json}: recordings done / failed, hours and km, the
        false-activation candidates per hour / km with an exact Poisson interval, causes and the events with links to the clips
    python tools/aeb/aeb_batch.py mark-failed --batch NAME --night YYYY-MM-DD --recording NAME [--run ID] [--error TEXT]
        records a recording that could not be captured or reported (listed in the batch report)

Exit 0 = done, 2 = bad input / unknown batch. Prints one line ``GTDEBUG_AEB_BATCH {json}``. Stdlib + the backend package.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(os.path.dirname(HERE))
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(WS, "backend"))

from gtdebug_backend.aeb import batch_report as BR  # noqa: E402
from gtdebug_backend.aeb import review as RV  # noqa: E402
from gtdebug_backend.aeb import review_store as RS  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="aeb_batch", description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--out", default=os.path.join(WS, "artifacts", "aeb"), help="AEB root (default artifacts/aeb)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report", help="write the batch report")
    r.add_argument("--batch", required=True)
    m = sub.add_parser("mark-failed", help="record a failed recording")
    m.add_argument("--batch", required=True)
    m.add_argument("--night", default="")
    m.add_argument("--recording", required=True)
    m.add_argument("--run", default="")
    m.add_argument("--error", default="")
    a = ap.parse_args(argv)
    try:
        with RS.open_store(os.path.join(a.out, "review.sqlite")) as store:
            if a.cmd == "report":
                paths = BR.write_batch_report(store, a.batch, a.out)
                line = {"batch": a.batch, "report": paths["batch.html"], "csv": paths["batch.csv"]}
            else:
                RV.failed_recording(store, batch=a.batch, night=a.night, recording=a.recording, run=a.run, error=a.error)
                line = {"batch": a.batch, "recording": a.recording, "status": "failed"}
    except KeyError:
        print(f"aeb_batch: no recordings in batch {a.batch!r}", file=sys.stderr)
        return 2
    except (RS.StoreError, OSError, sqlite3.Error) as e:
        print(f"aeb_batch: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    print("GTDEBUG_AEB_BATCH " + json.dumps(line), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
