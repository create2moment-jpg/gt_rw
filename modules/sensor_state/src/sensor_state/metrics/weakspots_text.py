"""The text of a ``weakspots`` answer for people (the same answer, as a dictionary, is the JSON of the command)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from sensor_state.sets.text import sensor_set_lines


def _mark(r: Mapping[str, Any]) -> str:
    return {True: "confirmed", False: "not confirmed", None: "not tested (too little data)"}[r["confirmed"]]


def _iv(r: Mapping[str, Any]) -> str:
    return f" (95 % interval {r['cost_interval'][0]:g} to {r['cost_interval'][1]:g})" if r.get("cost_interval") else ""


def render_weakspots(res: Mapping[str, Any]) -> str:
    d, s = res["data"], res["settings"]
    out = [f"weak spots of {', '.join(r['run_name'] or r['run_id'][:8] for r in res['runs'])}: {d['labels']} labels in {d['recordings']} recordings, {d['misses']} missed"
           + (f", {d['false_boxes']} false boxes" if d.get("false_boxes") is not None else ""),
           f"find half {d['find_recordings']} recordings, confirm half {d['confirm_recordings']}; at least {s['min_labels']} labels in {s['min_recordings']} recordings"]
    out += sensor_set_lines(res.get("sensor_set"))
    out += [f"{m['level']}: {m['text']}" for m in res["messages"]]
    if res.get("misses"):
        out += ["", "MISSED (cost = misses above what the same class and distance band have outside the situation; numbers from the confirm half)"]
        for r in res["misses"]["rows"]:
            out += [f"{r['rank']:>2}. {r['title']}", f"    cost {r['cost']:g}{_iv(r)}, {_mark(r)}; recall {r['recall']:.2f} against {r['recall_similar']:.2f} for similar objects; "
                    f"{r['n']} labels in {r['recordings']} recordings; {r['share_of_class'] * 100 if r['share_of_class'] is not None else 0:.0f} % of the misses of the class",
                    "    why missed: " + ", ".join(f"{k} {v}" for k, v in r["why"].items()), f"    where: {r['condition']}"]
            if r["also_count"]:
                out.append(f"    grouped with {r['also_count']} overlapping situations, e.g. {r['also'][0]}")
    if res.get("false"):
        out += ["", "FALSE BOXES"]
        for r in res["false"]["rows"]:
            out += [f"{r['rank']:>2}. {r['title']}", f"    {r['false_boxes']} false boxes, {r['per_100_frames']} per 100 frames, {(r['share_of_all_false'] or 0) * 100:.0f} % of all false boxes, "
                    f"{r['episodes'] if r['episodes'] is not None else 'n/a'} track episodes; cost {r['cost']:g}{_iv(r)}, {_mark(r)}", f"    where: {r['condition']}"]
    cmp = res.get("compare")
    if cmp and cmp.get("misses"):
        out += ["", "A TO B (misses; B minus A, paired interval over recordings)"]
        for r in cmp["misses"]["rows"][:15]:
            out.append(f"    {r['verdict']:<16} {r['events_a']:>4} -> {r['events_b']:<4} {r['title']}")
        fb = cmp["misses"]["fixed_broken"]
        out.append(f"    FIXED (missed by A, found by B): {fb['fixed']['total']}   BROKEN (found by A, missed by B): {fb['broken']['total']}")
    out.append(f"\n{res['seconds']} s")
    return "\n".join(out)
