"""Screening of many runs: the aggregate over their AEB reports, the review queue and its exports. Python stdlib only.

Input: the run reports of :func:`report.run_report` (``reports``) plus the runs that failed (``errors``). Output
(``screen_document``): hours and km, activations by stage, the false-activation rate per hour and per km of the KNOWN-NEGATIVE
sequences with a Poisson interval (rule of three at zero events), counts by triage category, class, birth slot, sector,
range bin, minimal suppressor and MI hint (all from :func:`report.summarize`), a table per run, and the review queue: the
activations nobody expected, full brake first, then the lowest TTC. The queue exports as CSV and as a workbench session
(``gtdebug.session`` 1.0.0, bookmarks) that the Sessions tab opens. Deterministic: no clock (the session's ``created`` is a
parameter), no random.

Every output carries the label "surrogate AEB (gtdebug), not the production AEB".
"""
from __future__ import annotations

import hashlib
import html
import json

from . import render as RD
from . import report as RP
from .model import SURROGATE_LABEL, stage_rank

SCREEN_SCHEMA = "gtdebug.aeb.screen/2"          # /2: judged by gtdebug.aeb.report/2 (judge.py)
SESSION_SCHEMA = "gtdebug.session"
SESSION_VERSION = "1.0.0"
MAX_QUEUE = 5000
QUEUE_COLUMNS = ["rank", "run", "seq", "event_id", "peak_stage", "min_ttc_s", "t_start_s", "triage", "class", "track_id",
                 "range_m", "sector", "birth_slot_type", "minimal_suppressor", "mi_hint", "expectation", "peak_frame", "link",
                 "tag", "note"]


def _is_reviewable(seq_row: dict, event: dict) -> bool:
    """An activation nobody expected: known-negative / unknown sequences, or the extra events of an activation window."""
    if seq_row["expectation"]["kind"] == "activation":
        return event["event_id"] in seq_row["verdict"]["unexpected"]
    return True


def review_queue(reports: list[dict]) -> list[dict]:
    """Unexpected activations over all runs, full brake first, then the lowest TTC (events without TTC last), then ids."""
    rows: list[dict] = []
    for rep in reports:
        for q in rep["sequences"]:
            for e in q["events"]:
                if not _is_reviewable(q, e):
                    continue
                c = e["card"]
                t, o = c.get("target") or {}, c.get("origin") or {}
                rows.append({
                    "run": rep["run"]["id"], "seq": q["seq"], "event_id": e["event_id"], "peak_stage": e["peak_stage"],
                    "min_ttc_s": e["min_ttc_s"], "t_start_s": e["t_start_s"], "t_end_s": e["t_end_s"],
                    "triage": e["triage"], "class": t.get("class"), "track_id": t.get("track_id"), "det_id": t.get("det_id"),
                    "range_m": t.get("range_m"), "sector": o.get("sector"), "birth_slot_type": o.get("birth_slot_type"),
                    "slot": o.get("slot"), "minimal_suppressor": (c.get("minimal_suppressor") or {}).get("gate"),
                    "mi_hint": (c.get("mi_hint") or {}).get("id"), "expectation": q["expectation"]["kind"],
                    "peak_frame": e["peak_index"], "link": (c.get("links") or {}).get("aeb", ""),
                    "links": c.get("links") or {}})
    rows.sort(key=lambda r: (-stage_rank(r["peak_stage"]), r["min_ttc_s"] is None,
                             r["min_ttc_s"] if r["min_ttc_s"] is not None else 0.0, r["run"], r["seq"], r["event_id"]))
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    return rows


def screen_document(reports: list[dict], errors: list[dict] | None = None, *, profile: dict | None = None,
                    expect: str = "", include_coarse: bool = False) -> dict:
    """Aggregate of ``reports`` (see the module doc). ``errors``: [{"run", "error"}] of runs that could not be simulated."""
    if profile is None and reports:
        profile = {k: reports[0]["profile"][k] for k in ("name", "key8", "description", "label")}
    seq_rows = [q for rep in reports for q in rep["sequences"]]
    summ = RP.summarize(seq_rows, include_coarse)
    queue = review_queue(reports)
    per_run = []
    for rep in reports:
        s = rep["summary"]
        per_run.append({"run": rep["run"]["id"], "sequences": s["sequences"], "hours": s["hours"], "km": s["km"],
                        "events": s["events"], "false_activations": s["known_negative"]["false_activations"],
                        "verdicts": s["verdicts"], "has_gt": rep["run"]["has_gt"],
                        "not_testable": s.get("not_testable"), "missed": s.get("missed"), "checks": s.get("checks"), "old_rule": RD.is_old(rep),
                        "coarse_sequences": s["coarse"]["sequences"],
                        "input_quality": rep.get("input_quality")})
    key = hashlib.sha256(json.dumps(
        {"schema": SCREEN_SCHEMA, "runs": [(r["run"]["id"], r["run"]["signature"], r["expectation_digest"]) for r in reports],
         "profile": (profile or {}).get("key8"), "expect": expect}, sort_keys=True).encode()).hexdigest()
    return {"schema": SCREEN_SCHEMA, "label": SURROGATE_LABEL, "key": key, "profile": profile, "expect": expect or "per run", "include_coarse": include_coarse,
            "runs": len(reports), "summary": summ, "per_run": per_run, "errors": list(errors or []),
            "queue": queue[:MAX_QUEUE], "queue_total": len(queue), "queue_truncated": len(queue) > MAX_QUEUE,
            "limitations": list(RP.LIMITATIONS)}


# ------------------------------------------------------------------------------------------------ exports
def queue_csv(doc: dict) -> bytes:
    """The review queue as CSV (formula-guarded cells, CRLF); ``tag`` and ``note`` are empty columns to fill in."""
    rows = [[r["rank"], r["run"], r["seq"], r["event_id"], r["peak_stage"], r["min_ttc_s"], r["t_start_s"], r["triage"],
             r["class"], r["track_id"], r["range_m"], r["sector"], r["birth_slot_type"], r["minimal_suppressor"],
             r["mi_hint"], r["expectation"], r["peak_frame"], r["link"], "", ""] for r in doc["queue"]]
    return RP._csv(rows, QUEUE_COLUMNS)


def session_document(doc: dict, created: str, limit: int = 200) -> dict:
    """A workbench session (Sessions tab format) whose bookmarks are the first ``limit`` queue entries: opening it lists
    them with their notes; the bookmark opens the Detections tab at the event's peak frame."""
    bms = []
    for r in doc["queue"][:limit]:
        ttc = "-" if r["min_ttc_s"] is None else f"{r['min_ttc_s']:.2f} s"
        bms.append({"run": r["run"], "seq": r["seq"], "frame": r["peak_frame"], "det": r["det_id"], "query": r["slot"],
                    "track": r["track_id"] if r["track_id"] is not None and r["track_id"] >= 0 else None, "tab": "detections",
                    "tag": "", "created": created,
                    "note": f"AEB {r['peak_stage']} min TTC {ttc} [{r['triage']}] {r['class'] or '?'} "
                            f"event {r['event_id']} ({SURROGATE_LABEL})"})
    s = doc["summary"]["known_negative"]
    return {"schema": SESSION_SCHEMA, "schema_version": SESSION_VERSION, "id": f"aeb_screen_{doc['key'][:8]}",
            "title": f"AEB screening review queue ({doc['queue_total']} activations, {doc['runs']} runs)",
            "created": created, "updated": created, "runs": {"a": None, "b": None}, "manifest_hashes": {}, "state": {},
            "notes": f"{SURROGATE_LABEL}. Known-negative exposure {s['hours']} h / {s['km']} km, "
                     f"{s['false_activations']} false activation(s). Profile {(doc['profile'] or {}).get('name')}.",
            "bookmarks": bms, "verdicts": {}, "view_state": {}}


def _rate(x: dict) -> str:
    return RP._rate(x)


def render_markdown(doc: dict) -> str:
    s = doc["summary"]
    kn = s["known_negative"]
    p = doc["profile"] or {}
    L = [f"# AEB screening report ({doc['runs']} run(s))", "", f"> **{SURROGATE_LABEL}.** Provisional thresholds; an "
         "activation here is a question about the predictions, not a statement about the vehicle.", "",
         f"Profile `{p.get('name')}` ({p.get('key8')}); expectation: {RP._md(doc['expect'])}", "", "## Exposure and rates", "",
         f"- {s['sequences']} sequence(s), {s['hours']} h, {s['km']} km; activations {s['events']} in "
         f"{s['activated_sequences']} sequence(s); verdicts {json.dumps(s['verdicts'])}",
         *RD.judgement_lines(s),
         f"- known-negative exposure (tested time only): {kn['sequences']} sequence(s), {kn['hours']} h, {kn['km']} km, "
         f"{kn['false_activations']} false activation(s)",
         f"- false activations per hour: {_rate(kn['per_hour'])}", f"- false activations per km: {_rate(kn['per_km'])}",
         f"- hard braking without simulated activation: {s['hard_braking_without_activation']}", ""]
    for k, title in (("by_stage", "stage"), ("by_category", "triage category"), ("by_class", "class"),
                     ("by_birth_slot", "birth slot"), ("by_sector", "FOV sector"), ("by_range", "range"),
                     ("by_minimal_suppressor", "minimal suppressor"), ("by_mi_hint", "MI hint")):
        L.append(f"- by {title}: {json.dumps(s[k])}")
    L += ["", "## Runs", "", "| run | sequences | hours | km | activations | false activations | missed | not testable |", "|---|---|---|---|---|---|---|---|"]
    for r in doc["per_run"]:
        L.append(f"| {RP._md(r['run'])} | {r['sequences']} | {r['hours']} | {r['km']} | {r['events']} | {r['false_activations']} | "
                 f"{RD.missed_count(r['missed'])} | {'?' if r['not_testable'] is None else r['not_testable']} |")
    for e in doc["errors"]:
        L.append(f"| {RP._md(e['run'])} | ERROR: {RP._md(e['error'])} | | | | | | |")
    old = [r["run"] for r in doc["per_run"] if r["old_rule"]]
    if old:
        L += ["", f"> **{RD.OLD_RULE}** Runs: {RP._md(', '.join(old))}"]
    L += ["", f"## Review queue ({doc['queue_total']}, full brake first, then lowest TTC)", ""]
    if not doc["queue"]:
        L.append("None.")
    else:
        L += ["| # | run | event | peak | min TTC s | triage | class | range m | suppressor | MI |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in doc["queue"][:200]:
            L.append(f"| {r['rank']} | {RP._md(r['run'])} | {RP._md(r['event_id'])} | {r['peak_stage']} | {r['min_ttc_s']} | "
                     f"{r['triage']} | {RP._md(r['class'])} | {r['range_m']} | {RP._md(r['minimal_suppressor'])} | "
                     f"{RP._md(r['mi_hint'])} |")
        if doc["queue_total"] > 200:
            L.append(f"\n... {doc['queue_total'] - 200} more in the CSV.")
    L += ["", "## Limitations", ""] + [f"- {x}" for x in doc["limitations"]] + [""]
    return "\n".join(L)


def render_html(doc: dict) -> str:
    e = html.escape
    rows = "".join(f"<tr><td>{e(str(r['rank']))}</td><td>{e(r['run'])}</td><td>{e(r['event_id'])}</td>"
                   f"<td>{e(r['peak_stage'])}</td><td>{e(str(r['min_ttc_s']))}</td><td>{e(r['triage'])}</td></tr>"
                   for r in doc["queue"][:200])
    return ("<!doctype html><html><head><meta charset=\"utf-8\"><title>AEB screening</title>"
            "<style>body{font-family:sans-serif;margin:1.5em}td,th{border:1px solid #999;padding:2px 8px}"
            "table{border-collapse:collapse}.warn{background:#fff3cd;padding:6px}pre{white-space:pre-wrap}</style></head><body>"
            f"<p class=\"warn\"><b>{e(SURROGATE_LABEL)}</b></p><h1>AEB screening report</h1>"
            "<table><tr><th>#</th><th>run</th><th>event</th><th>peak</th><th>min TTC s</th><th>triage</th></tr>"
            f"{rows}</table><pre>{e(render_markdown(doc))}</pre></body></html>")


def screen_files(doc: dict, created: str) -> dict[str, bytes]:
    """name -> bytes of every screening output (written by the CLI under artifacts/aeb/_screen/<name>_<key8>/)."""
    return {"screen.json": json.dumps(doc, indent=1, ensure_ascii=False).encode("utf-8"),
            "screen.md": render_markdown(doc).encode("utf-8"), "review_queue.csv": queue_csv(doc),
            "review_session.json": json.dumps(session_document(doc, created), indent=1, ensure_ascii=False).encode("utf-8"),
            "screen.html": render_html(doc).encode("utf-8")}


__all__ = ["MAX_QUEUE", "SCREEN_SCHEMA", "queue_csv", "render_html", "render_markdown", "review_queue", "screen_document",
           "screen_files", "session_document"]
