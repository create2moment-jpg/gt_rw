"""The text of a ``budget`` answer for people (the same answer, as a dictionary, is the JSON of the command)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from sensor_state.sets.text import sensor_set_lines

ALL = "all"
WIDTH = 42
_KINDS = {"auto": "automatic", None: "unknown kind of"}


def _n(x: int | None) -> str:
    return "-" if x is None else f"{x:+d}" if x else "0"


def _sequences(n: int) -> str:
    return f"{n} sequence{'' if n == 1 else 's'}"


def _line(name: str, r: Mapping[str, Any], rates: bool) -> str:
    out = f"  {name:<{WIDTH}}{_n(r['hits_added']):>8}{_n(-r['false_removed'] if r['false_removed'] is not None else None):>13}"
    if not rates:
        return out
    if r["d_f1"] is None:
        return f"{out}{'-':>10}"
    span = "" if r["d_f1_low"] is None else f"[{r['d_f1_low']:+.3f}, {r['d_f1_high']:+.3f}]"
    share = "" if r["top2_share"] is None else f"{100 * r['top2_share']:.0f} %"
    return f"{out}{r['d_f1']:>+10.3f}   {span:<18}{share:>16}".rstrip()


def _size(r: Mapping[str, Any]) -> tuple[float, int]:
    return (r["d_f1"] or 0.0, (r["hits_added"] or 0) + (r["false_removed"] or 0) + (r["labels_left"] or 0))


def _today(t: Mapping[str, Any]) -> str:
    text = f"Today: {t['tp']} of {t['labels']} objects found, {t['fn']} missed, {t['fp']} false boxes"
    if t["interval"] and t["f1"] is not None:
        low, high = t["interval"]["f1"]
        text += f"; F1 {t['f1']:.3f}" + (f" [{low:.3f}, {high:.3f}]" if low is not None else "")
    unknown = t["unknown_labels"] + t["unknown_false"]
    return text + (f" ({unknown} more objects or boxes have unknown facts for this selection and are not counted)" if unknown else "")


def _score_note(r: Mapping[str, Any], t: Mapping[str, Any]) -> list[str]:
    """Is a lower score limit the repair? The honest comparison beside the row ``score``."""
    out = [f"      {r['under_half']} of these {r['hits_added']} boxes have less than half the score limit"]
    if r["limit_f1"] is not None:
        helps = r["limit_f1"] > t["f1"]
        out.append(f"      lowering the limit for all boxes{'' if helps else ' does not help'}: best F1 {r['limit_f1']:.3f} at limit {r['limit_best']:g} (today {t['f1']:.3f})")
    return out


def _overlap(o: Mapping[str, Any] | None) -> list[str]:
    if not o or not o["labels"] + o["boxes"]:
        return []
    parts = [f"{o[k]} of the {o['of_' + k]} {name} are the same" for k, name in (("labels", "objects"), ("boxes", "false boxes")) if o[k]]
    return [f"They overlap: {' and '.join(parts)}" + (": treat them as one." if o["same"] else ".")]


def _verdict(res: Mapping[str, Any]) -> list[str]:
    state, largest = res["verdict"]["state"], res["verdict"]["largest"]
    whole = {r["repair"]: r for r in res["rows"] if r["class"] == ALL and r["band"] == ALL}
    title = lambda i: res["repairs"][i]["title"]  # noqa: E731
    out: list[str] = []
    if res["ruler_first"]:
        out.append(f"Correct the measurement first: \"{'\" and \"'.join(title(i) for i in res['ruler_first'])}\" clearly changes F1 more than the second largest repair of the model.")
    if state == "clear" and len(largest) > 1:
        out.append(f"Clearly the two largest repairs of the model: \"{title(largest[0])}\" and \"{title(largest[1])}\". Clearly means that both are among the two largest in at least "
                   "95 % of the draws of sequences, not which of them is first.")
        out += _overlap(res["verdict"]["overlap"])
    elif state == "clear":
        out.append(f"Only one repair of the model gains anything: \"{title(largest[0])}\".")
    elif state == "one_clear":
        out.append(f"Clearly one of the two largest: \"{title(largest[0])}\". The other one is not separated: more sequences are needed to name it.")
    elif state == "not_separated":
        out.append("The two largest repairs are not separated: with other sequences the order could be another one. Do not choose a training from this order.")
    elif state == "few_sequences":
        out.append(f"Counts only: this selection has {_sequences(res['today']['sequences'])}, and a gain with its interval needs {res['today']['sequences_needed']}. Do not choose a training from these counts.")
    if "score" in largest and whole["score"]["limit_f1"] is not None:
        r, now = whole["score"], res["today"]["f1"]
        by_limit = r["limit_f1"] - now
        if by_limit >= 0.5 * r["d_f1"]:
            out.append(f"\"{title('score')}\": try the score limit first. {r['limit_best']:g} for all boxes gives {by_limit:+.3f} of the {r['d_f1']:+.3f} without a training.")
        else:
            out.append(f"\"{title('score')}\" needs a model that gives these objects a higher score: " + (
                f"a lower limit alone gives only {by_limit:+.3f} of the {r['d_f1']:+.3f}." if by_limit > 0 else "a lower limit alone does not help."))
    if res["verdict"]["rest_large"]:
        second = sorted((r for r in whole.values() if r["kind"] == "model" and (r["d_f1"] or 0) > 0), key=lambda r: -r["d_f1"])[1:2]
        out.append(f"warning: {whole['rest']['untouched_false']} false boxes are in no repair" + (f", more than \"{title(second[0]['repair'])}\" removes ({second[0]['false_removed']})" if second else "")
                   + ". The table does not say what they cost: look at them too.")
    return out


def _where(rows: Sequence[Mapping[str, Any]], repair: str) -> str:
    cells = [r for r in rows if r["repair"] == repair and r["class"] != ALL and r["band"] != ALL and _size({**r, "d_f1": 0.0})[1]]
    cells.sort(key=lambda r: (-_size({**r, "d_f1": 0.0})[1], r["class"], r["band"]))
    return "; ".join(f"{r['class']} {r['band']} m ({_n(r['hits_added'])} found, {_n(-(r['false_removed'] or 0))} false)" for r in cells[:3])


def render_budget(res: Mapping[str, Any]) -> str:
    run, s, t = res["runs"][0], res["settings"], res["today"]
    parts = " AND ".join(p["title"] for p in res["selection"]["parts"]) or "everything"
    limit = "the release rule" if s["score_limit"] is None else f"{s['score_limit']:g}"
    out = [f"error budget, run {run['run_name'] or run['run_id'][:8]}: {parts}",
           f"{_sequences(t['sequences'])}, {_KINDS.get(s['label_kind'], str(s['label_kind']))} labels, match distance {s['distance_m']:g} m{', any class' if s['any_class'] else ''}, score limit {limit}, "
           f"evaluation range: {run['evaluation_range']['text'] or 'not known'}"]
    out += sensor_set_lines(res.get("sensor_set"))
    out += [f"{m['level']}: {m['text']}" for m in res["messages"]]
    out += ["", _today(t), ""]
    whole = [r for r in res["rows"] if r["class"] == ALL and r["band"] == ALL]
    if res["verdict"]["state"] == "no_labels":
        return "\n".join([*out, "No labelled object is in this selection, so no gain can be given. Make the selection wider."])
    rates = any(r["d_f1"] is not None for r in whole)
    model = sorted((r for r in whole if r["kind"] == "model"), key=_size, reverse=True)
    ruler = sorted((r for r in whole if r["kind"] == "ruler"), key=_size, reverse=True)
    helps = [r for r in model if _size(r)[1]]
    head = f"{'found':>8}{'false boxes':>13}" + (f"{'F1 gain':>10}   {'95 % interval':<18}" if rates else "")
    if helps:
        out.append(f"{'If the model had this ...':<{WIDTH + 2}}{head}{'  in the top two' if rates else ''}")
        for r in helps:
            out += [_line(res["repairs"][r["repair"]]["title"], r, rates), f"      today: {res['repairs'][r['repair']]['today']}"]
            out += _score_note(r, t) if r["repair"] == "score" else []
        out += [_line(res["repairs"][r["repair"]]["title"], r, rates) for r in whole if r["repair"] == ALL]
        nothing = [res["repairs"][r["repair"]]["title"] for r in model if not _size(r)[1]]
        out += [f"  no gain: {', '.join(nothing)}"] if nothing else []
    elif t["fn"] or t["fp"]:
        out.append("No repair of the model explains what is wrong here.")
    else:
        out.append("The model has nothing to repair here: every object is found and there is no false box.")
    for r in whole:
        if r["untouched_false"]:
            out.append(f"  {res['repairs']['rest']['title']}: {r['untouched_false']}" if r["repair"] == "rest" else f"      {r['untouched_false']}: {res['repairs'][r['repair']]['title']}")
    counted = [r for r in ruler if _size(r)[1]]
    if counted:
        out += ["", f"{'If we measured ...':<{WIDTH + 2}}{head}".rstrip()]
        for r in counted:
            left = f"      {r['labels_left']} labels would leave the measurement, found or not: " if r["labels_left"] else "      today: "
            out += [_line(res["repairs"][r["repair"]]["title"], r, rates), left + res["repairs"][r["repair"]]["today"]]
    out += [f"not known: \"{res['repairs'][r['repair']]['title']}\": {r['reason']}" for r in ruler if r["labels_left"] is None and r["reason"]]
    if helps:
        out += ["", "These are upper limits and do not add up: one object can be in several lines, and a training reaches only a part of one."]
    elif counted:
        out.append("")
    out += _verdict(res)
    where = [(res["repairs"][r["repair"]]["title"], _where(res["rows"], r["repair"])) for r in helps[:2]]
    if any(w for _, w in where):
        out += ["", "Where most of it is:", *(f"  {name}: {w}" for name, w in where if w)]
    return "\n".join([*out, "", f"{res['seconds']} s"])
