"""The text of the `sets` command and the lines about the sensor set in other answers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def _sensors(v: Any) -> str:
    return v if isinstance(v, str) else ", ".join(str(x) for x in v)


def _line(s: Mapping[str, Any]) -> str:
    return (f"{s['name']:<14} cameras: {_sensors(s['cameras'])}; radars: {_sensors(s['radars'])}; lidar: {'yes' if s['lidar'] else 'no'}"
            f"  [{s['origin']}]")


def sensor_set_lines(d: Mapping[str, Any] | None) -> list[str]:
    """Which set answered, for people: the field ``sensor_set`` of an answer (None: hand-made tables, no line)."""
    if not d:
        return []
    limits = [f"camera range {d['camera_range_m']:g} m"] if d["camera_range_m"] is not None else []
    limits += [f"radar points up to {d['radar_max_age_ms']:g} ms old"] if d["radar_max_age_ms"] is not None else []
    from_ = "" if d["source"] == "as_built" else f" ({d['source'].replace('_', ' ')})"
    out = [f"sensor set: {d['name']}{from_}: " + "; ".join([f"cameras {_sensors(d['cameras'])}", f"radars {_sensors(d['radars'])}",
                                                            "lidar" if d["lidar"] else "no lidar", *limits])]
    if d["selection"]:
        out.append("  " + d["selection"]["text"])
    return out + [f"  note: {n}" for n in d["notes"]]


def render_sets(result: Mapping[str, Any]) -> str:
    action = result.get("action")
    lines: list[str] = []
    if action == "list":
        lines += [_line({**s["values"], "origin": s["origin"]}) for s in result["sets"]]
        lines += [f"not usable: {b['name']}: {b['problem']}" for b in result.get("invalid", [])]
        for a in result.get("runs", []):
            lines.append(f"run {a['run_id'][:8]} {a.get('run_name') or ''}: {a['set']} ({a['source']})" + (f"  NOT USABLE: {a['problem']}" if a.get("problem") else ""))
    elif action == "show":
        s = result["set"]
        lines += [_line({**s["values"], "origin": s["origin"]}), f"fingerprint: {s['values']['fingerprint']}",
                  f"description: {s['values']['description']}", f"thresholds: {s['values']['thresholds']}",
                  f"camera_range_m: {s['values']['camera_range_m']}  radar_max_age_ms: {s['values']['radar_max_age_ms']}"]
    elif action == "assign":
        lines.append(f"run {result['run_id'][:8]} now uses set '{result['assigned_set']}' (was: {result['before']['set']} from {result['before']['source']})")
    elif action == "new":
        lines.append(f"written {result['file']}: edit the values there")
    lines += ["", result["border"]]
    return "\n".join(lines)
