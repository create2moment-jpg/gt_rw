"""The text of a ``metrics`` answer for people. The two kinds of range are always written in words: ``if unknown counted`` and
``95 % interval``, never only a bracket. The same answer, as a dictionary, is the JSON of the command."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from sensor_state.core.run_names import run_letter
from sensor_state.sets.text import sensor_set_lines


def _n(v: Any, digits: int = 3) -> str:
    return "n/a" if v is None else (f"{v:.{digits}f}" if isinstance(v, float) else str(v))


number = _n  # the same rounding for other texts of the same numbers (report)


def _range(m: Mapping[str, Any]) -> str:
    if m.get("value") is None and m.get("low") is None:
        return ""
    if m.get("low") is None or m.get("high") is None:
        return ""
    return f"if unknown counted: {_n(m['low'])} to {_n(m['high'])}"


def _limit_text(op: Mapping[str, Any]) -> str:
    by = op.get("score_by_class") or {}
    extra = " (" + ", ".join(f"{k} {v:g}" for k, v in sorted(by.items())) + ")" if by else ""
    return f"{op['distance_m']:g} m{', any class' if op.get('any_class') else ''}, score >= {op['score_limit']:g}{extra}"


def _answer_lines(a: Mapping[str, Any], op: Mapping[str, Any], names: Sequence[str]) -> list[str]:
    c = a["counts"]
    tag = " ".join(x for x in (names[a["run"]] if len(names) > 1 else "", f"[{a['label_kind']} labels]" if a.get("label_kind") else "") if x)
    fb = a["false_boxes"]
    head = (f"{c['labels']} labels in {c['recordings']} recordings: found {c['tp']}, missed {c['fn']}, false boxes "
            f"{_n(c['fp']) if c['fp'] is not None else 'n/a'}")
    out = [(tag + ": " if tag else "") + head, f"  counted at {_limit_text(op)}"]
    u = a["unknown"]
    unk = f"not placed (a fact of the selection is unknown): {u['labels']} labels" + (f", {u['false_boxes']} false boxes" if u["false_boxes"] is not None else "")
    for name, key in (("recall", "recall"), ("precision", "precision"), ("F1", "f1")):
        out.append(f"{name:<10} {_n(a[key]['value'])}    {_range(a[key])}".rstrip())
    if u["labels"] or (u["false_boxes"] or 0):
        out.append(f"{unk}; they only widen the ranges")
    if fb["value"] is not None:
        per = f", {fb['per_100_frames']:.2f} per 100 frames ({fb['frames']} frames)" if fb.get("per_100_frames") is not None else ""
        high = f"    if unknown counted: {fb['value']} to {fb['high']}" if fb["high"] != fb["value"] else ""
        out.append(f"false boxes {fb['value']}{per}{high}")
    e = a["edge"]
    if e["found_box_outside"] is not None:
        out.append(f"found, but box outside the selection: {e['found_box_outside']}   box inside, but object outside: "
                   f"{e['box_inside_object_outside']}   (object unknown: {e['box_inside_object_unknown']})")
    er = a["errors"]
    if er["hits"]:
        p, h, v = er["position_m"], er["heading_deg"], er["velocity_m_s"]
        out.append(f"errors of {er['hits']} hits: position median {_n(p['median'], 2)} m, 90 % value {_n(p['p90'], 2)} m; heading median "
                   f"{_n(h['median'], 1)} deg, 90 % value {_n(h['p90'], 1)} deg; sideways {_n(er['sideways_share'], 2)}, flipped "
                   f"{_n(er['flipped_share'], 2)} ({er['n_flipped']} of {er['n_with_heading']}); velocity median {_n(v['median'], 2)} m/s")
    d = a.get("detection")
    if d:
        out.append(f"found at all: {_n(d['found_share'], 2)} ({d['found']} of {d['labels']}, whatever the class)   right class: {_n(d['right_class_share'], 2)} of the found ones "
                   f"({d['wrong_class']} found as another class)")
    w = a["why_missed"]
    if w["missed"]:
        out.append(f"why missed ({w['missed']}): score {w['score']}, class {_n(w['class'])}, position {w['position']}, nothing near {w['nothing']}")
    out += _ap_lines(a["ap"])
    iv = a["interval"]
    if iv["interval"] is None:
        out.append(f"no 95 % interval: {iv['recordings']} recordings, {iv['needed']} needed")
    else:
        out.append("95 % interval (recordings " + str(iv["recordings"]) + "): " + ", ".join(
            f"{k} {_n(v[0])} to {_n(v[1])}" for k, v in iv["interval"].items() if v is not None))
    if a.get("by"):
        out.append("by " + ", ".join(f"{g['group']}: found {g['tp']}/{g['labels']}" for g in a["by"][:12]) + "   (AP parts do not add up; counts do)")
    return out


def _ap_lines(ap: Mapping[str, Any]) -> list[str]:
    if not ap.get("available"):
        return [f"AP not given: {ap['reason']}"] + ([f"  to repair: {ap['hint']}"] if ap.get("hint") else [])
    ds = ap["distances"]
    parts = " ".join(_n(ap["map_by_distance"][d]) for d in ds)
    mean = ("n/a (a class needs 20 labels)" if ap["map"] is None else _n(ap["map"])
            + ("" if len(ds) == 4 else f" of {len(ds)} distances"))
    out = [f"AP {'/'.join(ds)} m: {parts}, mean {mean} (scores >= {ap['scores_from']:g}), classes: "
           f"{', '.join(ap['shown_classes']) or 'none shown'}"]
    if ap["hidden_classes"]:
        out.append(f"  AP hidden for fewer than {ap['min_labels']} labels: {', '.join(ap['hidden_classes'])}")
    if ap["false_boxes_without_labels"]:
        out.append("  false boxes of classes without labels: " + ", ".join(f"{k} {v}" for k, v in ap["false_boxes_without_labels"].items()))
    if len(ds) < 4:
        out.append(f"  AP only for {', '.join(ds)} m; the rest needs: {ap['hint']}")
    if ap.get("note"):
        out.append("  " + ap["note"])
    return out


def _compare_lines(c: Mapping[str, Any]) -> list[str]:
    kind = f" [{c['label_kind']} labels]" if c.get("label_kind") else ""
    out = [f"compare A and B{kind} on {c['common']['frames']} common frames, {c['common']['labels']} common labels, scores cut at {c['cut_score']:g}; "
           "difference is B minus A"]
    for row in c["rows"]:
        out.append(f"-- {row['title']} (A score >= {_n(row['a_limit'], 2)}, B score >= {_n(row['b_limit'], 2)})" + (f"  [{row['note']}]" if row["note"] else ""))
        for k, name in (("recall", "recall"), ("precision", "precision"), ("f1", "F1"), ("fp", "false boxes"), ("fp_per_100_frames", "false boxes per 100 frames")):
            d = row["difference"][k]
            better = {"a": "A better", "b": "B better", "equal": "equal", None: ""}[d["better"]]
            iv = row["interval"]["interval"]
            ivt = ""
            if iv is not None and k in iv and iv[k] is not None:
                ivt = f"   95 % interval of the difference {_n(iv[k][0])} to {_n(iv[k][1])}"
            elif k == "recall" and iv is None:
                ivt = f"   no 95 % interval: {row['interval']['recordings']} recordings, {row['interval']['needed']} needed"
            out.append(f"   {name:<26} A {_n(d['a'])}  B {_n(d['b'])}  difference {_n(d['difference'])}  {better}{ivt}")
    ap = c["ap"]
    if ap.get("available") and ap.get("map"):
        d = ap["map"]
        out.append(f"-- AP (scores >= {ap['scores_from']:g}): A {_n(d['a'])}  B {_n(d['b'])}  difference {_n(d['difference'])}")
    e = c["errors_on_common_hits"]
    out.append(f"-- errors on the {e['labels_hit_by_both']} labels both found (median): " + ", ".join(
        f"{k.replace('_', ' ')} A {_n(e[k]['a'], 2)} B {_n(e[k]['b'], 2)}" for k in ("position_error_m", "heading_error_deg", "velocity_error_m_s")))
    return out


_MANY = (("recall", "found", 3), ("precision", "correct", 3), ("f1", "F1", 3), ("fp", "false boxes", 0), ("fp_per_100_frames", "per 100 frames", 2), ("map", "mAP", 3),
         ("position_error_m", "position error m", 2))


def _many_lines(result: Mapping[str, Any], names: Sequence[str]) -> list[str]:
    """Three or four runs: one table per label kind with one row per run, then what each differs from A with its interval."""
    chosen = result["first_decides"]["sensor_set"]
    decides = [*([] if result["operating_point"]["score_given"] else ["score limits"]), *([f"sensor set '{chosen}'"] if chosen else [])]
    out = [f"the {' and the '.join(decides)} of A hold for all"] if decides else []
    for t in result["many"]:
        g = t["ground"]
        out.append(f"{len(names)} models{f' [{t['label_kind']} labels]' if t['label_kind'] else ''}, counted on what all of them cover: {g['frames']} frames, {g['labels']} labels, "
                   f"{g['recordings']} recordings; {g['hit_by_all']} selected labels found by all (the position error is on these)")
        pairs = {c["b"]: {r["name"]: r for r in c["rows"]} for c in result["comparisons"] if c["label_kind"] == t["label_kind"]}
        rows = [["", *(title for _, title, _ in _MANY), "found at A's number of false boxes", "left out: frames / labels / boxes"]]
        for m in t["models"]:
            equal = pairs[m["run"]]["equal_false_boxes"] if m["run"] in pairs else None
            lost = m["left_out"]
            rows.append([f"{run_letter(m['run'])} {names[m['run']]}", *(_n(m[k], digits) for k, _, digits in _MANY),
                         _n(m["recall"] if equal is None else equal["b"]["recall"]) + (" (limit not reached)" if equal is not None and equal["note"] else ""),
                         f"{lost['frames']} / {lost['labels']} / {lost['boxes']}"])
        out += [f"  {line}" for line in _columns(rows)]
        for b, by_name in pairs.items():
            same, equal = by_name["same_limit"], by_name["equal_false_boxes"]
            parts = [_difference(same, k, title) for k, title in (("recall", "found"), ("precision", "correct"), ("f1", "F1"), ("fp", "false boxes"))]
            out.append(f"  {run_letter(b)} minus A: " + "; ".join([*parts, _difference(equal, "recall", "found at A's number of false boxes")]))
            if same["interval"]["interval"] is None:
                out.append(f"    no 95 % interval: {same['interval']['recordings']} recordings, {same['interval']['needed']} needed")
        out.append("  mAP over " + (", ".join(f"{d:g}" for d in t["map_distances"]) + " m" if t["map_distances"] else "no distance: not given"))
    return [*out, "Each interval is 95 %, not corrected for the number of models or queries."]


def _difference(row: Mapping[str, Any], key: str, title: str) -> str:
    iv = (row["interval"]["interval"] or {}).get(key)
    d = row["difference"][key]["difference"]
    digits = 1 if key == "fp" else 3  # false boxes are a count
    return f"{title} {'n/a' if d is None else f'{d:+.3f}' if isinstance(d, float) else f'{d:+d}'}" + (f" ({_n(iv[0], digits)} to {_n(iv[1], digits)})" if iv is not None else "")


def _columns(rows: Sequence[Sequence[str]]) -> list[str]:
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return ["  ".join(v.ljust(w) if i == 0 else v.rjust(w) for i, (v, w) in enumerate(zip(r, widths, strict=True))).rstrip() for r in rows]


def _relax_lines(rx: Mapping[str, Any]) -> list[str]:
    out = []
    for t in rx["tables"]:
        out += [f"relax{' [' + t['label_kind'] + ' labels]' if t['label_kind'] else ''}: what changes when the match distance changes",
                "  distance   found  missed  false  precision  recall      F1  position error   newly found (other lane / lane unknown)   took another box"]
        for r in t["rows"]:
            if not r["available"]:
                out.append(f"  {r['distance_m']:>5g} m   (not in this match set: see the command below)")
                continue
            if r["new_hits"] is None:
                new = f"{'-':>12}{'':<30}{'-':>16}"
            else:
                new = f"{r['new_hits']:>12}   ({r['new_hits_other_lane']} / {r['new_hits_lane_unknown']})".ljust(42) + f"{r['label_changed_box']:>10}"
            out.append(f"  {r['distance_m']:>5g} m  {r['tp']:>6} {r['fn']:>7} {_n(r['fp']):>6}  {_n(r['precision']):>9}  {_n(r['recall']):>6}  {_n(r['f1']):>6}"
                       f"  {_n(r['position_error_m'], 2) + ' m':>14}   {new}")
    if rx["hint"]:
        out.append(f"  missing distances: {', '.join(f'{d:g}' for d in rx['missing_distances'])}; to get them: {rx['hint']}")
    return out


def _table_lines(t: Mapping[str, Any]) -> list[str]:
    cols = t["columns"]
    widths = [max(len(str(c)), *(len(_cell(r[i])) for r in t["rows"][:50])) if t["rows"] else len(str(c)) for i, c in enumerate(cols)]
    out = ["  ".join(str(c).ljust(w) for c, w in zip(cols, widths, strict=True))]
    out += ["  ".join(_cell(v).ljust(w) for v, w in zip(r, widths, strict=True)) for r in t["rows"]]
    out.append(f"({t['n_rows']} rows" + (", more rows are cut" if t["truncated"] else "") + ")")
    if t.get("read"):
        out.append("how to read: " + t["read"])
    return out


def _cell(v: Any) -> str:
    return "" if v is None else (f"{v:.4g}" if isinstance(v, float) else str(v))


def _list_lines(lst: Mapping[str, Any]) -> list[str]:
    out = [f"list {lst['kind']}: {lst['total']}" + (f" (first {len(lst['rows'])} shown)" if lst["truncated"] else "")]
    for r in lst["rows"]:
        out.append(f"  {r['recording_key'][:8]} frame {r['frame_index']} {r['class']} {r['distance_m']:.1f} m score {_n(r['score'], 2)}"
                   + (f" ({r.get('why') or r.get('edge')})" if r.get("why") or r.get("edge") else ""))
    return out


def render_text(result: Mapping[str, Any]) -> str:
    """The answer of :func:`sensor_state.metrics.engine.compute` as text."""
    lines: list[str] = []
    names = [(r["run_name"] or r["run_id"][:8]) for r in result["runs"]]
    sel_parts = result["selection"]["parts"]
    lines.append("selection: " + (" AND ".join(p["name"] or p["text"].strip() for p in sel_parts) if sel_parts else "everything"))
    for p in sel_parts:
        if p.get("title") and p["title"] != (p["name"] or p["text"].strip()) and p["name"]:
            lines.append(f"  {p['name']}: {p['title']}" + (f" - {p['purpose']}" if p.get("purpose") else ""))
    if not names:
        lines.append("run: none (facts only)")
    else:
        lines.append("run: " + " | ".join(names) + f"   match set {result['runs'][0]['match_set_id'][:8]}   lowest stored score {result['runs'][0]['lowest_stored_score']:g}")
    lines += sensor_set_lines(result.get("sensor_set"))
    if result["kind"] == "table":
        t = result["table"]
        lines += [t["title"] or "query", *(["  " + t["purpose"]] if t["purpose"] else []), *_table_lines(t)]
    else:
        if len(names) > 1:
            lines.append(", ".join(f"{run_letter(i)} = {name}" for i, name in enumerate(names)))
        if "many" in result:
            lines += _many_lines(result, names)
        for a in result["answers"]:
            lines += _answer_lines(a, result["operating_point"], names)
        for comp in () if "many" in result else result.get("comparisons") or ([result["comparison"]] if "comparison" in result else []):
            lines += _compare_lines(comp)
        if "relax" in result:
            lines += _relax_lines(result["relax"])
        if "list" in result:
            lines += _list_lines(result["list"])
    for m in result.get("messages", []):
        lines.append(f"{m['level']}: {m['text']}")
    return "\n".join(lines)
