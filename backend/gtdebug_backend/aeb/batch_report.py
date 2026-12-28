"""Morning report of one batch (one overnight run over many recordings): HTML + CSV + JSON from the review store. Stdlib only.

Contents: recordings processed / failed (with the error), hours and km of the known-negative recordings, the AEB activations
found there (= false-activation candidates) per hour and per km with an exact Poisson interval (report.rate_interval), counts by
triage / cause / stage, and the events table with links to the clips. The surrogate label is on top. Verdicts the owner has
already set are shown, so the report can be regenerated after a review session.
"""
from __future__ import annotations

import csv
import html
import io
import json
import os
from typing import Any

from .model import SURROGATE_LABEL
from .report import _csv_cell, rate_interval
from .review_store import ReviewStore

SCHEMA = "gtdebug.aeb.batch/1"


def batch_document(store: ReviewStore, batch: str, include_coarse: bool = False) -> dict:
    recs = store.recordings(batch)
    if not recs:
        raise KeyError(batch)
    ok = [r for r in recs if r["status"] != "failed"]
    all_kn = [r for r in ok if r["known_negative"]]
    kn = [r for r in all_kn if include_coarse or not r["coarse"]]              # coarse recordings (> 0.25 s spacing): a separate row
    coarse = [r for r in all_kn if r["coarse"] and not include_coarse]
    hours, km = sum(r["hours"] for r in kn), sum(r["km"] for r in kn)
    rows = store.query({"batch": batch}, sort="t_start_s", desc=False, limit=500)
    n_kn = sum(r["events"] for r in kn)
    allrows = store.keys({"batch": batch})
    return {
        "schema": SCHEMA, "label": SURROGATE_LABEL, "batch": batch, "night": min((r["night"] for r in recs if r["night"]), default=""),
        "recordings": {"total": len(recs), "done": len(ok), "failed": len(recs) - len(ok), "known_negative": len(kn),
                       "not_tested": sum(1 for r in ok if r["duration_s"] > 0 and r["hours"] <= 0 and not r["events"])},
        "hours": round(sum(r["hours"] for r in ok), 4), "km": round(sum(r["km"] for r in ok), 2),
        "known_negative_exposure": {"hours": round(hours, 4), "km": round(km, 2), "activations": n_kn,
                                    "per_hour": rate_interval(n_kn, hours), "per_km": rate_interval(n_kn, km)},
        "coarse": {"label": "coarse (timing approximate)", "recordings": len(coarse), "hours": round(sum(r["hours"] for r in coarse), 4),
                   "km": round(sum(r["km"] for r in coarse), 2), "activations": sum(r["events"] for r in coarse),
                   "in_headline": include_coarse},
        "events": len(allrows), "facets": {k: v for k, v in store.facets({"batch": batch}).items() if k in ("triage", "stage", "target_class", "suppressor", "mi_hint", "verdict")},
        "causes": store.cause_counts({"batch": batch}), "failed_recordings": [{"recording": r["recording"], "error": r["error"]} for r in recs if r["status"] == "failed"],
        "table": rows["rows"], "table_truncated": rows["total"] > len(rows["rows"]),
    }


def _rate(x: dict, unit: str) -> str:
    if x["rate"] is None:
        return "n/a (no exposure)"
    return f"{x['rate']:.4g} / {unit} (95 % CI {x['lo']:.4g} to {x['hi']:.4g})"


def render_csv(doc: dict) -> bytes:
    cols = ["night", "run", "recording", "seq", "event_id", "t_start_s", "stage", "ego_speed_m_s", "target_class", "target_range_m",
            "target_rel_speed_m_s", "ttc_s", "triage", "suppressor", "mi_hint", "verdict", "note", "clip_path"]
    buf = io.StringIO(newline="")
    w = csv.writer(buf, lineterminator="\r\n")
    w.writerow(cols)
    for r in doc["table"]:
        w.writerow([_csv_cell(r.get(c)) for c in cols])
    return buf.getvalue().encode("utf-8")


def render_html(doc: dict, clip_base: str = "../../clips/") -> str:
    e = html.escape
    kn = doc["known_negative_exposure"]
    rec = doc["recordings"]
    head = [f"<p class=\"warn\"><b>{e(SURROGATE_LABEL)}</b>. Provisional thresholds: an activation is a question about the predictions.</p>",
            f"<h1>AEB morning report: batch {e(doc['batch'])}</h1>",
            f"<p>{rec['done']} of {rec['total']} recordings done, {rec['failed']} failed; {doc['hours']:.2f} h, {doc['km']:.1f} km; "
            f"{doc['events']} activation(s). Hours and km count only the time in which the function could react.</p>",
            f"<p>Known-negative recordings ({rec['known_negative']}): {kn['hours']:.2f} h, {kn['km']:.1f} km, {kn['activations']} "
            f"activation(s) = false-activation candidates: {e(_rate(kn['per_hour'], 'h'))}; {e(_rate(kn['per_km'], 'km'))}.</p>"]
    if rec["not_tested"]:
        head.append(f"<p class=\"warn\"><b>{rec['not_tested']} recording(s) could not be tested</b>: neither good nor bad. The reason is in the AEB report "
                    "of the run (AEB simulator tab, view Run).</p>")
    cs = doc["coarse"]
    if cs["recordings"]:
        head.append(f"<p><b>{e(cs['label'])}</b>: {cs['recordings']} known-negative recording(s) with a frame spacing above 0.25 s, {cs['hours']:.2f} h, "
                    f"{cs['activations']} activation(s); not in the rate above.</p>")
    if doc["failed_recordings"]:
        head.append("<h2>Failed recordings</h2><table><tr><th>recording</th><th>error</th></tr>" + "".join(
            f"<tr><td>{e(f['recording'])}</td><td>{e(f['error'])}</td></tr>" for f in doc["failed_recordings"]) + "</table>")
    head.append("<h2>Causes</h2><table>" + "".join(f"<tr><td>{e(str(c['cause']))}</td><td>{c['n']}</td></tr>" for c in doc["causes"]) + "</table>")
    rows = []
    for r in doc["table"]:
        link = f"<a href=\"{e(clip_base + r['clip_path'], quote=True)}\">clip</a>" if r["clip_path"] and ".." not in r["clip_path"] else ""
        rows.append("<tr>" + "".join(f"<td>{e('' if r.get(c) is None else str(r[c]))}</td>" for c in
                                      ("run", "seq", "t_start_s", "stage", "target_class", "target_range_m", "ttc_s", "triage", "suppressor", "mi_hint", "verdict")) + f"<td>{link}</td></tr>")
    head.append("<h2>Events</h2><table><tr><th>run</th><th>seq</th><th>t (s)</th><th>stage</th><th>target</th><th>range (m)</th><th>TTC (s)</th>"
                "<th>triage</th><th>suppressor</th><th>MI</th><th>verdict</th><th></th></tr>" + "".join(rows) + "</table>")
    if doc["table_truncated"]:
        head.append("<p>Only the first 500 events are listed; the CSV export of the review view has all of them.</p>")
    return ("<!doctype html><html><head><meta charset=\"utf-8\"><title>AEB batch " + e(doc["batch"]) + "</title>"
            "<style>body{font-family:sans-serif;margin:1.5em}td,th{border:1px solid #999;padding:2px 8px}table{border-collapse:collapse}"
            ".warn{background:#fff3cd;padding:6px}</style></head><body>" + "".join(head) + "</body></html>")


def write_batch_report(store: ReviewStore, batch: str, root: str) -> dict[str, str]:
    """Write batch.html / batch.csv / batch.json to ``<root>/batches/<batch>/``; returns {name: path}."""
    doc = batch_document(store, batch)
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in batch)
    d = os.path.join(root, "batches", safe)
    os.makedirs(d, exist_ok=True)
    files: dict[str, Any] = {"batch.html": render_html(doc).encode("utf-8"), "batch.csv": render_csv(doc),
                             "batch.json": json.dumps(doc, indent=1, default=str).encode("utf-8")}
    out = {}
    for name, blob in files.items():
        p = os.path.join(d, name)
        with open(p + ".tmp", "wb") as fh:
            fh.write(blob)
        os.replace(p + ".tmp", p)
        out[name] = p
    return out


__all__ = ["SCHEMA", "batch_document", "render_csv", "render_html", "write_batch_report"]
