"""The wrong labels as a table for the label team. It contains recording keys, so it stays on this machine until somebody sends it."""
from __future__ import annotations

import csv
import io
import math
from collections.abc import Iterable, Mapping
from typing import Any

from .core import Answer, Case, state_of

COLUMNS = ("recording_key", "label_stream", "label_kind", "usage", "dataset_version", "track_id", "class", "frame_index", "frame_time_ns", "x_m", "y_m", "distance_m", "rule", "what",
           "value", "unit", "note", "reviewer", "judged_at", "state")
STATES = {"counts": "as judged", "changed": "changed since"}
NOT_LISTED = "not in the cases shown now"          # corrected, or another store, or pushed out of the list by new data: the list cannot tell which


def label_errors_csv(answers: Mapping[str, Answer], usage: str, now: Iterable[Case], words: Mapping[tuple[str, str], str]) -> bytes:
    """One line per label that was judged wrong, oldest first. ``now``: the cases as they are; ``words``: (source, rule) -> what may be wrong."""
    cases = {c.case_id: c for c in now}
    out = io.StringIO()
    table = csv.DictWriter(out, COLUMNS, extrasaction="ignore", lineterminator="\r\n")
    table.writeheader()
    for case_id, a in sorted(answers.items(), key=lambda item: item[1].at):
        if a.verdict != "label_wrong" or a.record["usage"] != usage:
            continue
        x, y = a.seen.get("x_m"), a.seen.get("y_m")
        case = cases.get(case_id)
        row = {**a.record, **a.seen, "distance_m": None if x is None or y is None else round(math.hypot(x, y), 1), "judged_at": a.at,
               "what": words.get((str(a.record.get("source")), str(a.record.get("rule"))), ""), "state": NOT_LISTED if case is None else STATES[state_of(case, a)]}
        table.writerow({k: _cell(row.get(k)) for k in COLUMNS})
    return b"\xef\xbb\xbf" + out.getvalue().encode("utf-8")


def _cell(v: Any) -> Any:
    """A text that a spreadsheet would run as a formula starts with an apostrophe."""
    return "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@", "\t", "\r")) else v
