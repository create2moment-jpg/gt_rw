"""The report of the trial: what it holds, how it is cleaned and how it is written for people. It never holds a recording name or
key, a folder or file name, a user or machine name: texts are cleaned (:func:`clean`) and the finished report is checked
(:func:`leaks`) before it is written."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from sensor_state.core.redact import scrub

_HEX = re.compile(r"(?<![0-9A-Za-z.])(?=[0-9a-f]*[a-f])[0-9a-f]{8,}(?![0-9A-Za-z])")
_URI = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://\S+")


def clean(text: Any, forbidden: Iterable[str] = ()) -> str:
    """A message without paths, URIs, keys (runs of 8 or more hex digits) and the strings in ``forbidden`` (folders given by the user)."""
    out = str(text)
    for f in sorted({x for x in forbidden if x and len(x) >= 3}, key=len, reverse=True):
        for variant in {f, f.replace("\\", "/"), f.replace("/", "\\")}:
            out = out.replace(variant, "<path>")
    out = _URI.sub("<uri>", out)
    out = scrub(out)
    return _HEX.sub("<id>", out)


def leaks(text: str, forbidden: Iterable[str] = ()) -> list[str]:
    """What is still in a finished report that must not be: a long hex key, a drive or root path, a folder the user gave."""
    found = []
    if re.search(r"(?<![0-9A-Za-z.])(?=[0-9a-fA-F]*[a-fA-F])[0-9a-fA-F]{12,}(?![0-9A-Za-z])", text):
        found.append("a key of 12 or more hex digits")
    if re.search(r"[A-Za-z]:[\\/]|\\\\|(?<![\w.:/-])/(?:home|mnt|data|users|tmp|var|usr|opt|workspace)\b", text, re.I):
        found.append("a path")
    if _URI.search(text):
        found.append("a URI")
    for f in forbidden:
        if f and len(f) >= 3 and (f in text or f.replace("\\", "/") in text):
            found.append("a folder or name the user gave")
    return found


def _n(v: Any, d: int = 3) -> str:
    return "n/a" if v is None else (f"{v:.{d}f}" if isinstance(v, float) else str(v))


def _hours(seconds: float | None) -> str:
    if seconds is None:
        return "n/a"
    return f"{seconds:.0f} s" if seconds < 600 else f"{seconds / 3600:.1f} h"


def text(r: Mapping[str, Any]) -> str:
    """The report as plain text, in the order a reader needs it: verdict, environment, steps, timing, unknown shares, metrics."""
    lines: list[str] = ["SENSOR STATE TRIAL REPORT", f"version {r['tool_version']}, report format {r['report_version']}", ""]
    lines.append("VERDICT: " + r["verdict"])
    lines += [f"  {p}" for p in r.get("blocking", [])]
    lines.append("")
    env = r["environment"]
    lines += ["SOURCES (a copy has no git: match these hashes to a gt_rw state; change in gt_rw and copy again, never edit the copy)"]
    lines += [f"  {n} {v['version'] or '-'} content {v['content']}" for n, v in r["environment"].get("sources", {}).items()]
    lines += [""]
    lines += ["ENVIRONMENT",
              f"  python {env['python']} on {env['platform']}; cores {env['cores']}; free memory {_n(env['free_memory_gb'], 1)} GB; "
              f"free disk {_n(env['free_disk_gb'], 1)} GB",
              "  libraries: " + ", ".join(f"{k} {v}" for k, v in env["libraries"].items())]
    for name, c in env["checks"].items():
        lines.append(f"  [{'ok' if c['ok'] else 'PROBLEM'}] {name}: {c['detail']}")
    lines.append("")
    lines.append("STEPS")
    for name, s in r["steps"].items():
        lines.append(f"  {name:<9} {s['status']}" + (f"  ({s['note']})" if s.get("note") else ""))
    b = r.get("build")
    if b:
        lines += ["", "BUILD (facts)",
                  f"  {b['recordings']} of {b['dataset_recordings']} recordings, {b['frames']} frames, {b['labels']} labels; "
                  f"{_hours(b['wall_seconds'])} wall, {_n(b['seconds_per_frame'], 3)} s per frame, {_n(b['seconds_per_recording'], 1)} s per recording, "
                  f"{b['workers']} worker(s), peak {_n(b['peak_worker_mb'], 0)} MB per worker",
                  f"  store: {_n(b['store_mb'], 1)} MB for {b['recordings']} recordings",
                  f"  whole dataset ({b['dataset_recordings']} recordings), estimated: {_hours(b['estimate']['build_seconds'])} on this machine, "
                  f"{_n(b['estimate']['store_gb'], 2)} GB store (an estimate from the sample: recordings differ in length)"]
        if b.get("group_seconds"):
            lines.append("  seconds per group: " + ", ".join(f"{k} {v}" for k, v in b["group_seconds"].items()))
    m = r.get("match")
    if m:
        lines += ["", "RUN AND MATCH (synthetic or real predictions as given)",
                  f"  run: {m['run_recordings']} recordings, {m['predictions']} boxes, {m['evaluated_frames']} evaluated frames; "
                  f"match: {_hours(m['wall_seconds'])}, {m['frames_linked']} frames linked, {m['frames_not_linked']} not linked",
                  f"  estimated for the whole dataset: {_hours(m['estimate_seconds'])}"]
    u = r.get("unknown_share")
    if u:
        lines += ["", "UNKNOWN SHARE PER COLUMN (share of rows where the value is not known; only columns with some unknown)"]
        for g, cols in u.items():
            shown = ", ".join(f"{c} {v:.0%}" for c, v in cols["columns"].items() if v)
            lines.append(f"  {g} ({cols['rows']} rows): {shown or 'nothing unknown'}")
    f = r.get("facts")
    if f:
        lines += ["", "WHAT THE FACTS SAY (counts of labels; no predictions needed)"]
        for col, vals in f.items():
            lines.append(f"  {col}: " + ", ".join(f"{k} {v}" for k, v in vals.items()))
    mt = r.get("metrics")
    if mt:
        lines += ["", "METRICS (one line per label kind: auto = machine labels, manual = checked by people; distance 2 m, release score; 'unknown' widens the range, never counts as outside)"]
        for row in mt:
            if row.get("error"):
                lines.append(f"  {row['filter']:<14} not computed: {row['error']}")
                continue
            kind = row.get("label_kind") or ""
            lines.append(f"  {row['filter']:<14} {kind:<7} labels {row['labels']:>6}  found {row['tp']:>6}  missed {row['fn']:>6}  false boxes {_n(row['fp']):>6}  "
                         f"recall {_n(row['recall'])}  precision {_n(row['precision'])}  F1 {_n(row['f1'])}  unknown labels {row['unknown_labels']}"
                         + (f"  [{row['empty_reason']}]" if row.get("empty_reason") else ""))
    rx = r.get("relax")
    if rx:
        lines += ["", "MATCH DISTANCE (everything selected, per label kind)"]
        for kind in dict.fromkeys(x.get("label_kind") for x in rx):
            lines.append(f"  {kind or '-':<7} " + "; ".join(f"{x['distance_m']:g} m: found {x['tp']}, false boxes {_n(x['fp'])}" for x in rx if x.get("label_kind") == kind))
    if r.get("problems"):
        lines += ["", "PROBLEMS (cleaned: no names, no paths)"] + [f"  {p['code']} x{p['count']}: {p['text']}" for p in r["problems"]]
    if r.get("messages"):
        lines += ["", "NOTES"] + [f"  {x}" for x in r["messages"]]
    lines += ["", "This report holds no recording names, keys, folders or file names. Send this file only."]
    return "\n".join(lines)


def group_problems(problems: Sequence[Mapping[str, Any]], forbidden: Iterable[str], limit: int = 25) -> list[dict[str, Any]]:
    """Problems grouped by code and cleaned text, with a count."""
    counts: dict[tuple[str, str], int] = {}
    for p in problems:
        k = (str(p.get("code", "")), clean(p.get("text", ""), forbidden)[:300])
        counts[k] = counts.get(k, 0) + 1
    rows = [{"code": c, "text": t, "count": n} for (c, t), n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    return rows[:limit]
