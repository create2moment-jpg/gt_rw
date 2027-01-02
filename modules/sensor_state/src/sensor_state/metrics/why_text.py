"""The text of a ``why`` answer for people (the same answer, as a dictionary, is the JSON of the command)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from sensor_state.core.run_names import run_letter
from sensor_state.sets.text import sensor_set_lines


def _pct(x: float | None) -> str:
    return "  -" if x is None else f"{100 * x:3.0f}%"


def _block(head: str, b: Mapping[str, Any], areas: Mapping[str, Any], out: list[str]) -> None:
    out += ["", f"{head}: {b['total']} in the selection" + (f", {b['unknown']} more with unknown membership (not counted)" if b["unknown"] else "")]
    if not b["causes"]:
        out.append("    nothing to explain")
        return
    out.append(f"    {'cause':<44}{'n':>6} {'share':>6} {'all of class':>13} {'recs':>5}   fix area")
    for c in b["causes"]:
        out.append(f"    {c['title']:<44}{c['n']:>6} {_pct(c['share']):>6} {_pct(c['share_all_same_class']):>13} {c['recordings']:>5}   {areas[c['area']]['title']}")
        out.append(f"      -> {c['next']}")
        for e in c["examples"][:2]:
            where = f"frame {e['frame_index']}" if e["frame_index"] is not None else e["frame_key"][:12]
            out.append(f"         e.g. {e['class']} at {e['distance_m']} m, recording {e['recording_key'][:10]}, {where}" + (f": {e['detail']}" if e["detail"] else ""))
    if b.get("groups"):
        out.append("    groups: " + ", ".join(f"{g['title']} {g['n']}" for g in b["groups"] if g["n"]))
    out.append("    fix areas: " + ", ".join(f"{a['title']} {a['n']}" for a in b["areas"]))


def _change(head: str, rows: Sequence[Mapping[str, Any]], out: list[str]) -> None:
    out += ["", f"{head}: change per cause (B minus A)"]
    for r in rows:
        out.append(f"    {r['title']:<44}{r['a']:>6} -> {r['b']:<6} ({r['change']:+d})")


def render_why(res: Mapping[str, Any]) -> str:
    runs = ", ".join(r["run_name"] or r["run_id"][:8] for r in res["runs"])
    parts = " AND ".join(p["title"] for p in res["selection"]["parts"]) or "everything"
    out = [f"why, run {runs}: selection {parts}; match distance {res['settings']['distance_m']:g} m"]
    out += sensor_set_lines(res.get("sensor_set"))
    out += [f"{m['level']}: {m['text']}" for m in res["messages"]]
    for a in res["answers"]:
        if len(res["answers"]) > 1:
            out += ["", f"=== run {run_letter(a['run'])}: {a['run_name']}"]
        if a.get("misses"):
            _block("MISSED OBJECTS", a["misses"], res["areas"], out)
        if a.get("false"):
            _block("FALSE BOXES", a["false"], res["areas"], out)
    cmp = res.get("compare")
    if cmp:
        if cmp.get("misses"):
            _change("MISSED OBJECTS", cmp["misses"]["causes"], out)
        if cmp.get("false"):
            _change("FALSE BOXES", cmp["false"]["causes"], out)
    if res.get("list"):
        lst = res["list"]
        out += ["", f"LIST {lst['id']}: {lst['total']}" + (" (the first ones)" if lst["truncated"] else "")]
        out += [f"    {r['class']:<14}{r['distance_m'] if r['distance_m'] is not None else '-':>6} m  {r['recording_key'][:10]} frame {r['frame_index']}  {r['why']}: {r['detail']}" for r in lst["rows"]]
    if res.get("border"):
        out += ["", res["border"]]
    out.append(f"\n{res['seconds']} s")
    return "\n".join(out)
