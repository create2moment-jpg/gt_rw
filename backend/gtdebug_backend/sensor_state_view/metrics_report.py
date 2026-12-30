"""The page about one run (``sensor_state report``) for the button "Report": a request is checked, translated into the arguments of the command and its
page kept. The page comes back as text and is not written into the store (``--no-file``); the night writes its own.

Same runner (one calculation at a time, cancel), same answer cache and the same guards as the metrics (``metrics.py``)."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from ..api.errors import BadRequest, StoreError
from . import linked as LK
from . import metrics_cli as CLI
from . import results as R
from . import sets as SETS
from .catalog import set_stamp
from .metrics import NoResults, client_of
from .metrics_run import TooSlow, parse
from .settings import value

FIELDS = {"run", "baseline", "sensor_set", "client"}
TIME_FACTOR = 5            # the page is several calculations in one process
CALC_SHARE = 0.85          # of the time limit: then the command stops calculating and gives the page with the parts that are ready
MAX_BYTES = 2_000_000


class ReportRequest:
    def __init__(self, doc: dict[str, Any], root: Path) -> None:
        extra = set(doc) - FIELDS
        if extra:
            raise BadRequest(f"unknown field {sorted(extra)[0]!r}")
        self.client = client_of(doc)
        self.run, self.baseline = doc.get("run"), doc.get("baseline") or ""
        if not isinstance(self.run, str) or not self.run or not isinstance(self.baseline, str) or self.run == self.baseline:
            raise BadRequest("run: one match set; baseline: another one, or empty")
        sets = {r["match_set_id"]: r for r in R.overview(root)["match_sets"]}
        if not sets:
            raise NoResults("This store has no matched run yet, so there is nothing to report.")
        if any(r not in sets for r in (self.run, self.baseline) if r):
            raise BadRequest("this match set is not in the store any more; load the list of runs again")
        self.name = "report_" + (re.sub(r"[^A-Za-z0-9_.-]+", "_", str(sets[self.run]["run_name"])).strip("._") or "run")[:80] + ".html"
        self.sensor_set = SETS.check_name(doc["sensor_set"]) if doc.get("sensor_set") else ""

    def key(self, root: Path, timeout: float) -> tuple:
        return ("report", str(root), set_stamp(root), self.run, self.baseline, self.sensor_set, timeout)  # more time can give a page with more parts

    def args(self, root: Path, timeout: float) -> list[str]:
        a = [*LK.store_args(root), f"--run={self.run}", f"--baseline={self.baseline or 'none'}", "--no-file", f"--timeout={CALC_SHARE * timeout:g}", "--json"]
        return [*a, f"--sensor-set={self.sensor_set}"] if self.sensor_set else a


def parse_report(code: int, out: bytes, err: bytes) -> tuple[str, str]:
    """(page, the same as Markdown for an AI agent) of a finished command. Exit code 1 is a page too: a part of it is missing, and the page says which."""
    if code == 1:
        try:
            doc = json.loads(out)
        except ValueError:
            doc = None
        if isinstance(doc, dict) and isinstance(doc.get("result"), dict) and doc["result"].get("html"):
            code = 0
    got = parse(code, out, err)
    html = got.get("html") if isinstance(got, dict) else None
    if not isinstance(html, str) or not html:
        raise StoreError("The sensor_state module gave no page. Is its version older than the workbench?")
    if len(html.encode("utf-8")) > MAX_BYTES:
        raise StoreError("The report is larger than 2 MB and is not shown. Make it with the command line: python -m sensor_state report")
    text = got.get("markdown")
    return html, text if isinstance(text, str) else ""


def run(metrics: Any, doc: dict[str, Any]) -> dict[str, Any]:
    """``{html, markdown, name, seconds, cached}``. ``metrics``: the :class:`~.metrics.Metrics` that owns the runner and the cache."""
    root = metrics._root()
    q = ReportRequest(doc, root)
    timeout = TIME_FACTOR * float(value("sensor_state.metrics_timeout_s"))
    key = q.key(root, timeout)
    hit = metrics._cache.get(key)
    if hit is not None:
        return {**hit, "cached": True}
    began = time.monotonic()
    try:
        got = metrics._runner.run(q.client, CLI.command(CLI.REPORT, *q.args(root, timeout)), timeout, done=lambda: metrics._cache.get(key), read=parse_report)
    except TooSlow:
        raise TooSlow(f"The report took longer than {timeout:g} s. Raise 'Time limit of the metrics' in Settings, or open the report the night wrote: "
                      "export/report.html in the store folder.") from None
    if isinstance(got, dict):                                     # somebody else made the same page while this one waited
        return {**got, "cached": True}
    out = {"html": got[0], "markdown": got[1], "name": q.name, "seconds": round(time.monotonic() - began, 2), "cached": False}
    metrics._cache.put(key, out)
    return out
