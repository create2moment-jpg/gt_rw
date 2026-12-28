"""The run report as Markdown, CSV and HTML (moved out of report.py; report.py re-exports the functions). Python stdlib only.

Reports of the old judging rule (``gtdebug.aeb.report/1``) stay readable: missing fields are left out and the page says on top
that its verdicts come from the old rule.
"""
from __future__ import annotations

import csv
import html
import io
import json
import math
from typing import Any

from .judge import LABEL_REASONS, REPORT_SCHEMA
from .model import SURROGATE_LABEL

OLD_RULE = ("Judged by the old rule (before report version 2): a late activation can be counted as false and missed, a label without speed "
            "counts as standing, and a sequence that could not be tested shows PASS. Fix: run the report again.")


def _csv_cell(v: Any) -> Any:
    """Text starting with = + - @ tab or CR gets a leading ' (spreadsheet formula injection; as ext/insights._csv_cell)."""
    if isinstance(v, str) and v[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + v
    return v


def is_old(r: dict) -> bool:
    return r.get("schema") != REPORT_SCHEMA


def check_text(c: dict) -> str:
    """The comparison of one activation with its reference, in words."""
    out = str(c.get("class")).replace("_", " ")
    if c.get("ref_kind"):
        out += f" ({c['ref_kind']})"
    if c.get("offset_s") is not None:
        out += f", {c['offset_s']:+.2f} s" + (" late" if c.get("late") else " early" if c.get("early") else "")
    basis = {"same_time": "compared at the same moment", "time": "compared by time only"}.get(str(c.get("basis")))
    if basis:
        out += f", {basis}" + (f", {c['distance_m']} m apart" if c.get("distance_m") is not None else "")
    why = {"no_label": "no labelled object there", "label_no_activation": "the label there is no reason to brake"}.get(c.get("reason") or "")
    out += f" ({c['note']})" if c.get("note") else ""
    return out + (f": {why or LABEL_REASONS.get(c['reason'], c['reason'])}" if c.get("reason") else "")


def of_time(part_s: float | None, all_s: float) -> str:
    """"26.1 of 28.0 s"; a part that is not everything is rounded down, so it never reads as everything."""
    if part_s is None:
        return "?"
    return f"{part_s if part_s >= all_s - 1e-3 else math.floor(part_s * 10) / 10:.1f} of {all_s:.1f} s"


def missed_lines(rows: list[tuple[str, dict]]) -> list[str]:
    return [f"- {_md(seq)}: {m['t0_s']:.2f}-{m['t1_s']:.2f} s, {_md(', '.join(m.get('sources') or [m['kind']]))}"
            + (f", {_md(m['class'])} track {m['track_id']} at {m['range_m']} m" if m.get("class") else "")
            + (f": {_md(m['reason'])}" if m.get("reason") else "") for seq, m in rows]


def _md(v: Any) -> str:
    return str(v).replace("|", "\\|").replace("\n", " ")


def render_markdown(r: dict) -> str:
    s = r["summary"]
    L = [f"# AEB simulation report: run {r['run']['id']}", "", f"> **{SURROGATE_LABEL}.** Provisional thresholds; an "
         "activation here is a question about the predictions, not a statement about the vehicle.", "",
         *([f"> **{OLD_RULE}**", ""] if is_old(r) else []),
         f"Profile `{r['profile']['name']}` ({r['profile']['key8']}): {r['profile']['description']}  ",
         f"GT side: {'on' if r['run']['has_gt'] else 'off (no ground truth used)'}", "", "## Verdict per sequence", "",
         "| sequence | expectation (source) | verdict | events | missed | max stage | duration s | tested s | distance m |",
         "|---|---|---|---|---|---|---|---|---|"]
    for q in r["sequences"]:
        e = q["expectation"]
        ex = e["kind"] + (f" {e['t0_s']}-{e['t1_s']} s" if e["t0_s"] is not None or e["t1_s"] is not None else "")
        v = q["verdict"]
        vt = v["verdict"] + (f" ({v['n_events']})" if v["verdict"] == "FALSE_ACTIVATION" else
                             (f" ({v['offset_s']:+.2f} s)" if v.get("offset_s") is not None else ""))
        L.append(f"| {_md(q['seq'])} | {_md(ex)} ({_md(e['source'])}) | **{vt}**, tested {of_time(q.get('tested_s'), q['duration_s'])} | "
                 f"{len(q['events'])} | {missed_cell(q)} | {q['max_stage']} | {q['duration_s']} | {q.get('tested_s', '?')} | {q['distance_m']} |")
    blind = [q for q in r["sequences"] if q["verdict"]["verdict"] == "NOT_TESTABLE"]
    if blind:
        L += ["", "## Not testable (neither good nor bad)", ""] + [f"- {_md(q['seq'])}: {_md(q['verdict']['detail'])}" for q in blind]
    kn = s["known_negative"]
    L += ["", "## Summary", "", f"- sequences {s['sequences']}, {s['hours']} h, {s['km']} km, activations {s['events']} in "
          f"{s['activated_sequences']} sequence(s); verdicts {json.dumps(s['verdicts'])}",
          *([f"- not tested: {s['untested_s']:.1f} s; every verdict is for the tested time beside it"] if s.get("untested_s") else []),
          *judgement_lines(s),
          f"- known-negative exposure (tested time only) {kn['sequences']} sequence(s), {kn['hours']} of {kn.get('all_hours', kn['hours'])} h, {kn['km']} km: "
          f"{kn['false_activations']} false activation(s); per hour {_rate(kn['per_hour'])}; per km {_rate(kn['per_km'])}",
          *([f"- unexpected activations next to an expected one (not in the rates): {s['unexpected_activations']}"] if s.get("unexpected_activations") else []),
          f"- hard braking without simulated activation: {s['hard_braking_without_activation']}"]
    cs = s.get("coarse") or {"sequences": 0}
    if cs["sequences"]:
        L.append(f"- **{cs['label']}**: {cs['sequences']} sequence(s), {cs['hours']} h, {cs['km']} km, {cs['events']} activation(s), "
                 f"{cs['false_activations']} false; " + ("included in the rates above" if cs["in_headline"] else "NOT in the rates above (--include-coarse)"))
    iq = r.get("input_quality")
    if iq:
        L += ["", "## Input quality", "", f"- data source: {iq['data_source']}; ego sources {json.dumps(iq['ego_sources'])}; median frame spacing "
              f"{iq['median_dt_s']} s; radar points available: {'yes' if iq['radar_points'] else 'no'}"] + [f"- WARNING: {_md(w)}" for w in iq["warnings"]]
    for k in ("by_category", "by_class", "by_birth_slot", "by_sector", "by_range", "by_minimal_suppressor", "by_mi_hint"):
        if s[k]:
            L.append(f"- {k[3:].replace('_', ' ')}: {json.dumps(s[k])}")
    for title, key in (("Missed activations", "missed_references"), ("Expected activations that could not be judged", "not_judged_references")):
        rows = [(q["seq"], m) for q in r["sequences"] for m in q.get(key) or []]
        if rows:
            L += ["", f"## {title}", "", *missed_lines(rows)]
    evs = [(q, e) for q in r["sequences"] for e in q["events"]]
    L += ["", "## Activations", ""]
    if not evs:
        L.append("None.")
    else:
        L += ["| event | triage | class | track | range m | min TTC s | peak | minimal suppressor | MI hint | check |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for _q, e in evs:
            c = e["card"]
            t = c.get("target") or {}
            L.append(f"| {_md(e['event_id'])} | **{e['triage']}** | {_md(t.get('class'))} | {_md(t.get('track_id'))} | "
                     f"{_md(t.get('range_m'))} | {_md(e['min_ttc_s'])} | {e['peak_stage']} | "
                     f"{_md((c['minimal_suppressor'] or {}).get('gate') or '-')} | {_md((c['mi_hint'] or {}).get('id') or '-')} | "
                     f"{_md(e['classify']['class'])} |")
        for _q, e in evs:
            L += ["", f"### {e['event_id']}: {e['triage']}", ""]
            c = e["card"]
            t, o, ss = c.get("target") or {}, c.get("origin") or {}, c.get("sensor_support") or {}
            L.append(f"- t = {e['t_start_s']:.2f}-{e['t_end_s']:.2f} s, peak {e['peak_stage']}, min TTC {e['min_ttc_s']} s; "
                     f"target det {t.get('det_id')} track {t.get('track_id')} {t.get('class')} score {t.get('score')} at "
                     f"{t.get('range_m')} m, speed {t.get('speed_m_s')} m/s, track age {t.get('track_age_frames')}")
            L.append(f"- origin: slot {o.get('slot_type')} (birth {o.get('birth_slot_type')}), sector {o.get('sector')}; "
                     f"radar: {json.dumps(ss)}")
            if c["yaw_flips"]:
                L.append(f"- yaw flips > 30 deg: {json.dumps(c['yaw_flips'])}")
            L.append(f"- check: {_md(check_text(e['classify']))}")
            for g in c["gates"]:
                st = {True: "pass", False: "FAIL", None: "unavailable"}[g["passed"]]
                L.append(f"- gate {g['name']} [{g['mode']}]: {st}, value {g['value']} vs {g['threshold']}: {_md(g['reason'])}")
            if c["counterfactuals"]:
                L.append("- counterfactuals: " + ", ".join(f"{k} {'REMOVES' if v['removed'] else 'keeps'} the event"
                                                           for k, v in c["counterfactuals"].items()))
            ms = c["minimal_suppressor"]
            if ms and ms["per_gate"]:
                L.append(f"- minimal suppressor (one gate enforced alone): {ms['gate'] or 'none'}"
                         + (f" (all four together remove it: {ms['all_gates_remove']})" if ms["gate"] is None else ""))
            h = c["mi_hint"]
            L.append(f"- MI hint (hypothesis): {h.get('id') or 'none'}: {_md(h.get('text'))} [{_md(h.get('rule'))}]")
            L.append("- triage rules: " + "; ".join(f"{x['rule']} {'YES' if x['applies'] else 'no'} ({_md(x['detail'])})"
                                                    for x in e["rules"]))
            if e["signals_note"]:
                L.append(f"- note: {e['signals_note']}")
            if c["links"]:
                L.append("- jump: " + ", ".join(f"[{k}]({v})" for k, v in c["links"].items()))
    hb = [(q["seq"], h) for q in r["sequences"] for h in q["hard_braking_without_activation"]]
    L += ["", "## Hard braking without simulated activation", ""]
    L += ["None."] if not hb else [f"- {sq}: {h['t_start_s']:.2f}-{h['t_end_s']:.2f} s, ax down to {h['min_ax_m_s2']} m/s2"
                                   for sq, h in hb]
    warn = [f"{q['seq']}: {w}" for q in r["sequences"] for w in q["warnings"]]
    if warn:
        L += ["", "## Warnings", ""] + [f"- {_md(w)}" for w in warn]
    L += ["", "## Limitations", ""] + [f"- {x}" for x in r["limitations"]] + [""]
    return "\n".join(L)


def missed_cell(q: dict) -> str:
    """Missed activations of a sequence with the judged time; "not known" only when nothing was judged."""
    n, s = len(q.get("missed_references") or []), q.get("judged_s")
    return _missed(n, s, q["duration_s"])


def _missed(n: int, judged_s: float | None, all_s: float) -> str:
    if judged_s:
        return f"{n} in the judged {of_time(judged_s, all_s)}"
    return str(n) if n else "not known" + ("" if judged_s is None else f" (judged {of_time(judged_s, all_s)})")


def missed_count(m: dict | None) -> str:
    """Missed activations of a run summary: the number, or "not known" when nothing could tell."""
    if not m:
        return "?"
    return _missed(m["total"], m["judged_s"], m["duration_s"])


def judgement_lines(s: dict) -> list[str]:
    """Missed, late and not judged activations of a summary, one line each; [] for a summary of the old rule."""
    if "missed" not in s:
        return []
    m, c, u = s["missed"], s["checks"], s["label_speed_unknown"]
    kinds = ", ".join(f"{k} {n}" for k, n in m["by_kind"].items())
    L = [f"- missed activations: {missed_count(m)}" + (f" ({kinds})" if kinds else "") + f", judged in {m['judged_sequences']} of {s['sequences']} sequence(s)"
         if m["judged_sequences"] or m["total"] else f"- missed activations: {missed_count(m)}: no expected activation, and no labels that are complete (speed, track id, every frame)",
         f"- activations compared with a reference: {c['true']} true ({c['late']} of them late), {c['false']} false, {c['not_judged']} not judged"]
    if m["not_judged"]:
        L.append(f"- expected activations that could not be judged: {m['not_judged']}")
    if u["boxes"]:
        L.append(f"- labels without a speed: {u['objects']} tracked object(s), {u['boxes']} boxes; they neither confirm nor refute")
    if s["not_testable"]:
        L.append(f"- not testable: {s['not_testable']} sequence(s), not counted as passed")
    return L


def _rate(x: dict) -> str:
    return "n/a" if x["rate"] is None else f"{x['rate']:.3g} (95% {x['lo']:.3g} to {x['hi']:.3g})"


EVENT_COLUMNS = ["run", "seq", "expectation", "sequence_verdict", "event_id", "t_start_s", "t_end_s", "peak_stage", "min_ttc_s",
                 "triage", "class", "track_id", "score", "range_m", "speed_m_s", "slot_type", "birth_slot_type", "sector",
                 "radar_points", "gates_failed", "counterfactual_removes", "minimal_suppressor", "mi_hint", "check",
                 "offset_s", "check_basis", "check_reason"]
SEQ_COLUMNS = ["run", "seq", "expectation", "expectation_source", "verdict", "events", "max_stage", "duration_s", "distance_m",
               "hard_braking_without_activation", "missed", "expected_not_judged", "tested_s", "verdict_detail", "judged_s", "bridged_frames"]


def _csv(rows: list[list[Any]], header: list[str]) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\r\n")
    w.writerow(header)
    for row in rows:
        w.writerow([_csv_cell(v) for v in row])
    return buf.getvalue().encode("utf-8")


def render_events_csv(r: dict) -> bytes:
    rows = []
    for q in r["sequences"]:
        for e in q["events"]:
            c = e["card"]
            t, o, ss = c.get("target") or {}, c.get("origin") or {}, c.get("sensor_support") or {}
            rows.append([r["run"]["id"], q["seq"], q["expectation"]["kind"], q["verdict"]["verdict"], e["event_id"],
                         e["t_start_s"], e["t_end_s"], e["peak_stage"], e["min_ttc_s"], e["triage"], t.get("class"),
                         t.get("track_id"), t.get("score"), t.get("range_m"), t.get("speed_m_s"), o.get("slot_type"),
                         o.get("birth_slot_type"), o.get("sector"), ss.get("radar_points"),
                         ";".join(g["name"] for g in c["gates"] if g["passed"] is False),
                         ";".join(k for k, v in c["counterfactuals"].items() if v["removed"]),
                         (c["minimal_suppressor"] or {}).get("gate"), (c["mi_hint"] or {}).get("id"),
                         e["classify"]["class"], e["classify"]["offset_s"], e["classify"].get("basis"), e["classify"].get("reason")])
    return _csv(rows, EVENT_COLUMNS)


def render_sequences_csv(r: dict) -> bytes:
    return _csv([[r["run"]["id"], q["seq"], q["expectation"]["kind"], q["expectation"]["source"], q["verdict"]["verdict"],
                  len(q["events"]), q["max_stage"], q["duration_s"], q["distance_m"],
                  len(q["hard_braking_without_activation"]),
                  len(q.get("missed_references") or []) if q.get("judged_s") or q.get("missed_references") else "not known",
                  len(q.get("not_judged_references") or []), q.get("tested_s"),
                  q["verdict"].get("detail"), q.get("judged_s"), q.get("bridged_frames")] for q in r["sequences"]], SEQ_COLUMNS)


def render_html(r: dict) -> str:
    """One self-contained page: the Markdown report as escaped preformatted text plus the verdict table (no scripts)."""
    e = html.escape
    rows = "".join(
        f"<tr><td>{e(q['seq'])}</td><td>{e(q['expectation']['kind'])} ({e(q['expectation']['source'])})</td>"
        f"<td><b>{e(q['verdict']['verdict'])}</b>, tested {of_time(q.get('tested_s'), q['duration_s'])}</td>"
        f"<td>{len(q['events'])}</td><td>{missed_cell(q)}</td><td>{e(q['max_stage'])}</td></tr>"
        for q in r["sequences"])
    return ("<!doctype html><html><head><meta charset=\"utf-8\"><title>AEB report " + e(r["run"]["id"]) + "</title>"
            "<style>body{font-family:sans-serif;margin:1.5em}td,th{border:1px solid #999;padding:2px 8px}"
            "table{border-collapse:collapse}.warn{background:#fff3cd;padding:6px}pre{white-space:pre-wrap}</style></head><body>"
            f"<p class=\"warn\"><b>{e(SURROGATE_LABEL)}</b></p><h1>AEB simulation report: {e(r['run']['id'])}</h1>"
            "<table><tr><th>sequence</th><th>expectation</th><th>verdict</th><th>events</th><th>missed</th><th>max stage</th></tr>"
            f"{rows}</table><pre>{e(render_markdown(r))}</pre></body></html>")


__all__ = ["OLD_RULE", "check_text", "is_old", "judgement_lines", "missed_cell", "missed_count", "of_time", "render_events_csv", "render_html", "render_markdown",
           "render_sequences_csv"]
