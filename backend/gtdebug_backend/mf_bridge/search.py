"""Find runs with Model Forensic's own index: ``mf search [--limit N] --json -- QUERY`` (a list of run documents). The answer is never trusted:
each run is reduced to a few checked fields (run id rule of runs.py, short strings, finite numbers). ``mf sync`` (a job, runner.py) fills the index
from Azure ML."""
from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import Any

from . import runs as R

MAX_QUERY = 200
MAX_LIMIT = 100
DEFAULT_LIMIT = 40
SEARCH_TIMEOUT_S = 60
MAX_OUTPUT = 16_000_000
METRICS = ("NDS", "mAP")                    # the summary metrics shown in the run list (the first one present)
_TEXT = 160


def check_query(query: Any) -> str:
    """A search text: at most MAX_QUERY characters, no control characters. It is passed after ``--``, so it can never be an option."""
    if query is None:
        return ""
    if not isinstance(query, str):
        raise ValueError("query must be text")
    q = query.strip()
    if len(q) > MAX_QUERY:
        raise ValueError(f"query: at most {MAX_QUERY} characters")
    if any(ord(c) < 32 or ord(c) == 127 for c in q):
        raise ValueError("query: no control characters")
    return q


def check_limit(limit: Any) -> int:
    if limit is None:
        return DEFAULT_LIMIT
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_LIMIT:
        raise ValueError(f"limit: a whole number from 1 to {MAX_LIMIT}")
    return limit


def argv_for(program: Sequence[str], query: str, limit: int) -> list[str]:
    return [*program, "search", "--limit", str(limit), "--json", "--", query]


def _text(v: Any) -> str:
    return v[:_TEXT] if isinstance(v, str) else ""


def _num(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def _run(doc: Any) -> dict | None:
    if not isinstance(doc, dict):
        return None
    ref = doc.get("ref")
    if not isinstance(ref, dict):
        return None
    backend, rid = ref.get("backend"), ref.get("run_id")
    try:
        key = R.validate_run_id(f"{backend}:{rid}") if isinstance(backend, str) and backend else R.validate_run_id(rid)
    except ValueError:
        return None
    metrics = doc.get("summary_metrics") if isinstance(doc.get("summary_metrics"), dict) else {}
    metric = next(((k, _num(metrics.get(k))) for k in METRICS if _num(metrics.get(k)) is not None), None)
    return {"run": key, "backend": backend if isinstance(backend, str) else "", "run_id": rid,
            "name": _text(doc.get("display_name")) or _text(doc.get("name")), "experiment": _text(doc.get("experiment")),
            "status": _text(doc.get("status")), "kind": _text(doc.get("kind")), "user": _text(doc.get("user")),
            "created_at": _text(doc.get("created_at")), "metric": {"name": metric[0], "value": metric[1]} if metric else None}


def parse(output: str) -> list[dict]:
    """The runs of ``mf search --json`` output: the JSON list starts at the first line that begins with ``[`` (MF may print notes before it)."""
    lines = output.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.startswith("[")), None)
    if start is None:
        raise ValueError("Model Forensic's search answer has no run list (see the output)")
    try:
        doc = json.loads("\n".join(lines[start:]))
    except (ValueError, RecursionError):
        raise ValueError("Model Forensic's search answer could not be read") from None
    if not isinstance(doc, list):
        raise ValueError("Model Forensic's search answer is not a list")
    out, seen = [], set()
    for d in doc[:MAX_LIMIT]:
        r = _run(d)
        if r is not None and r["run"] not in seen:
            seen.add(r["run"])
            out.append(r)
    return out
