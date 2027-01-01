"""The page data as one HTML document. Pure except :func:`write`. Every value goes through :func:`esc`; the page has no script and no outside resource, and
its own content policy forbids both. Cells with a number carry ``data-k``, so that a test (or a program) can read them."""

from __future__ import annotations

import html
import os
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from sensor_state.metrics.render import number
from sensor_state.report.shape import KIND_WORDS, RATIOS, score_words
from sensor_state.report.style import CSS

DASH = "–"
MINUS = "−"
THIN = "\u202f"  # a narrow space that does not break
RATIO_TITLES = {"recall": "Recall", "precision": "Precision", "f1": "F1", "fp": "False boxes"}
SOURCES = {"asked": "asked for", "assigned": "assigned to this run", "config_name": "from the config name", "default": "default", "as_built": "as built"}


# ---------------------------------------------------------------------------------------------------------------------- values
def esc(v: Any) -> str:
    return html.escape(str(v), quote=True)


def count(n: int | None) -> str:
    return DASH if n is None else f"{n:,}".replace(",", THIN)


def ratio(v: float | None) -> str:
    return DASH if v is None else number(float(v))


def share(v: float | None) -> str:
    return DASH if v is None else f"{100 * v:.0f} %"


def signed(v: float | None, ratio_: bool) -> str:
    """A difference with its sign; what is shown as nothing has no sign."""
    if v is None:
        return DASH
    text = number(abs(float(v))) if ratio_ else count(round(abs(v)))
    return text if not text.strip("0.") else ("+" if v > 0 else MINUS) + text


def plural(n: int | None, one: str, many: str) -> str:
    return f"{count(n)} {one if n == 1 else many}"


def kind_words(kind: str | None) -> str:
    return "labels of unknown kind" if kind is None else KIND_WORDS.get(kind, f"{kind} labels")


def block_words(b: Mapping[str, Any]) -> str:
    """The label kind of a block; labels of several kinds (one of them unknown) are counted one by one."""
    kinds = b["label_kinds"]
    if len(kinds) < 2:
        return kind_words(b["label_kind"]) if kinds else "labels"
    names = {None: "of unknown kind", "auto": "automatic"}
    return "labels (" + ", ".join(f"{count(k['labels'])} {names.get(k['kind'], k['kind'])}" for k in kinds) + ")"


def used_words(kind: str | None, kinds: Sequence[Mapping[str, Any]]) -> str:
    """The labels of the sections 3 and 4: one kind, or all of them when known and unknown kinds are counted together."""
    return kind_words(kind) if kind is not None else block_words({"label_kind": None, "label_kinds": kinds})


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


# ------------------------------------------------------------------------------------------------------------------------ parts
def _cls(name: str) -> str:
    return f' class="{name}"' if name else ""


def _p(text: str, cls: str = "") -> str:
    return f"<p{_cls(cls)}>{esc(text)}</p>"


def _table(head: Sequence[str], rows: Iterable[str], text_columns: Sequence[int] = ()) -> str:
    """``rows``: table rows; a caller that groups them closes and opens the ``tbody`` itself."""
    cells = "".join(f'<th scope="col"{_cls("t" if i in text_columns else "")}>{esc(h)}</th>' for i, h in enumerate(head))
    return f'<div class="wide"><table><thead><tr>{cells}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def _cell(key: str, text: str, small: str = "") -> str:
    return f'<td><span data-k="{esc(key)}">{esc(text)}</span>{f"<small>{esc(small)}</small>" if small else ""}</td>'


def _section(no: int, title: str, *body: str) -> str:
    return f"<section><h2><span>{no}</span>{esc(title)}</h2>{''.join(body)}</section>"


def _missing(part: Any) -> str | None:
    return _p(f"Not available: {part['missing']}", "banner") if isinstance(part, Mapping) and "missing" in part else None


# ------------------------------------------------------------------------------------------------------------ 1 what was evaluated
def _names(v: Any) -> str:
    return v if isinstance(v, str) else ", ".join(str(x) for x in v) or "none"


def checkpoint(m: Mapping[str, Any]) -> str:
    """``training run r1, last.ckpt (3f9a12c04b7e)`` when that is noted, else ``checkpoint x.ckpt (3f9a12c04b7e)``: the note of the import (a night writes
    the file name there) and the start of the hash."""
    note, sha = m["change_note"], m["checkpoint"]
    if m["training_run"]:
        note = f"training run {m['training_run']}, {m['checkpoint_name']}"
    if note:
        return f"{note} ({sha})" if sha else str(note)
    return f"checkpoint {sha}" if sha else "checkpoint not known"


def _about(d: Mapping[str, Any]) -> str:
    m, c, r, ds, s = d["model"], d["coverage"], d["rules"], d["dataset"], d["sensor_set"]
    rows = [("Model", " · ".join(x for x in (m["run_name"], f"config {m['config_name']}" if m["config_name"] else "config not known", checkpoint(m)) if x))]
    if m["tags"]:
        rows.append(("Tags", ", ".join(m["tags"])))
    if m["remark"]:
        rows.append(("Remark", m["remark"]))
    if s:
        text = f"{s['name']} ({SOURCES.get(s['source'], s['source'])}): cameras {_names(s['cameras'])}; radars {_names(s['radars'])}; {'lidar' if s['lidar'] else 'no lidar'}"
        rows.append(("Sensor set", "; ".join([text, *s["notes"]])))
    rows.append(("Dataset", " · ".join(x for x in (ds["catalog"] or ds["name"] or "name not known", f"version {ds['catalog_version']}" if ds["catalog_version"] is not None else "",
                                                   f"split {ds['split']}" if ds["split"] else "") if x)))
    rows.append(("Sequences", f"{count(c['recordings_evaluated'])} evaluated of {count(c['recordings_dataset'])} in the dataset"))
    rows.append(("Frames", f"{count(c['frames_evaluated'])} evaluated of {count(c['frames_labelled'])} labelled"))
    if isinstance(d["metrics"], list):
        rows.append(("Objects", " · ".join(f"{count(b['all']['labels'])} with {block_words(b)}" for b in d["metrics"]) or "none"))
    if c["labels_not_supported"]:
        rows.append(("Not counted", f"{plural(c['labels_not_supported'], 'object', 'objects')} outside the range or the classes of the model"))
    rows.append(("Evaluation range", f"within {r['evaluation_range']} of the car; {plural(c['labels_outside_range'], 'object', 'objects')} and "
                                     f"{plural(c['boxes_outside_range'], 'box', 'boxes')} outside are not counted" if r["evaluation_range"] else
                 "not known: objects far away count as missed"))
    rows.append(("Boxes", f"{count(c['boxes'])} predicted boxes, stored from score {r['lowest_stored_score']:g}"))
    rows.append(("Counting", f"A box finds an object{' of the same class' if r['same_class'] else ''} when their centres are at most {r['distance_m']:g} m apart (top view) and its "
                             f"score is at least {score_words(r['score_limit'], r['score_by_class'])}."))
    return _section(1, "What was evaluated", "<dl>" + "".join(f"<dt>{esc(k)}</dt><dd>{esc(v)}</dd>" for k, v in rows) + "</dl>")


# ------------------------------------------------------------------------------------------------------------------- 2 the numbers
def _counts(key: str, r: Mapping[str, Any]) -> str:
    return "".join(_cell(f"{key}|{f}", count(r[f])) for f in ("labels", "tp", "fn", "fp"))


def _interval(v: Mapping[str, Any]) -> str:
    if v["value"] is None:
        return ""
    return "(no interval)" if v["low"] is None else f"({ratio(v['low'])} to {ratio(v['high'])})"


def _no_interval(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Which rows have no interval and why, one line per reason."""
    few = [r for r in rows if all(r[k]["low"] is None for k in RATIOS) and any(r[k]["value"] is not None for k in RATIOS)]
    seen: dict[str, list[str]] = {}
    for r in few:
        if r["interval_recordings"] is None:
            seen.setdefault("the calculation gave none", []).append(r["title"])
        elif r["interval_recordings"] < r["interval_needed"]:
            seen.setdefault(f"{plural(r['interval_recordings'], 'sequence has', 'sequences have')} this, {r['interval_needed']} are needed", []).append(r["title"])
        else:
            seen.setdefault("too few of the drawn sets define it", []).append(r["title"])
    return [f"No interval for {', '.join(titles)}: {why}." for why, titles in seen.items()]


def _left_out(b: Mapping[str, Any]) -> str:
    return f", without {', '.join(b['ap_without'])} (fewer than {b['ap_min_labels']} objects)" if b["ap_without"] else ""


def _numbers(d: Mapping[str, Any]) -> str:
    title = "Precision, recall, F1"
    if (gone := _missing(d["metrics"])) is not None:
        return _section(2, title, gone)
    out = []
    for b in d["metrics"]:
        kind = str(b["label_kind"])
        out.append(f"<h3>{esc(_cap(block_words(b)))}<small>{esc(plural(b['recordings'], 'sequence', 'sequences'))} · {esc(plural(b['frames'], 'frame', 'frames'))}</small></h3>")
        rows = [b["all"], *b["classes"]]
        head = ("Class", "Objects", "Found", "Missed", "False boxes", *(f"{RATIO_TITLES[k]} (95 % interval)" for k in RATIOS))
        body = []
        for r in rows:
            key = f"{kind}|all" if r is b["all"] else f"{kind}|class|{r['name']}"
            body.append(f"<tr{_cls('all' if r is b['all'] else '')}><td>{esc(r['title'])}</td>{_counts(key, r)}"
                        + "".join(_cell(f"{key}|{k}", ratio(r[k]["value"]), _interval(r[k])) for k in RATIOS) + "</tr>")
        out.append(_table(head, body))
        out += [_p(x, "note") for x in _no_interval(rows)]
        if b["distance"]:
            out.append(_table(("By distance", "Objects", "Found", "Missed", "False boxes", *(RATIO_TITLES[k] for k in RATIOS)),
                              [f"<tr><td>{esc(r['title'])}</td>{_counts(kind + '|distance|' + r['name'], r)}"
                               + "".join(_cell(f"{kind}|distance|{r['name']}|{k}", ratio(r[k]["value"])) for k in RATIOS) + "</tr>" for r in b["distance"]]))
            out.append(_p("Distance bands have no interval: the module gives intervals per class only.", "note"))
        if seen := b.get("detection"):
            out.append(_p(f"Object found, whatever the class: {ratio(seen['found_share'])} ({seen['found']} of {seen['labels']}). Right class: {ratio(seen['right_class_share'])} of the "
                          f"found ones ({seen['wrong_class']} found as another class). Recall counts only the ones with the right class."))
        per = b["false_boxes_per_100_frames"]
        ap = (f"Mean AP over {' / '.join(f'{x:g}' for x in b['ap_distances'])} m: {ratio(b['ap_map'])}{_left_out(b)}." if b["ap_map"] is not None
              else f"Mean AP is not available{': ' + b['ap_reason'] if b['ap_reason'] else ''}.")
        out.append(_p(f"False boxes: {DASH if per is None else f'{per:.1f}'} per 100 frames. {ap}"))
    iv = d["rules"]["interval"]
    if any(r[k]["low"] is not None for b in d["metrics"] for r in (b["all"], *b["classes"]) for k in RATIOS):
        out.append(_p(f"How to read the interval: the sequences were drawn again {iv['draws']} times (whole sequences, not single objects). It says how far the number would move with "
                      "other sequences of the same kind. It says nothing about other roads, weather or sensors.", "note"))
    return _section(2, title, *out)


# ------------------------------------------------------------------------------------------------------------------- 3 weak spots
MARKS = {"confirmed": "confirmed on the second half", "not_confirmed": "not confirmed: treat it as a guess", "hint": "only a hint"}


def _spot(r: Mapping[str, Any], miss: bool) -> str:
    iv = f" (95 % interval {r['cost_low']:g} to {r['cost_high']:g})".replace("-", MINUS) if r["cost_low"] is not None else ""
    first = f"{r['cost']:g} more {'misses than similar objects' if miss else 'than similar boxes'}{iv} · {MARKS[r['mark']]}"
    where = f"{plural(r['n'], 'object', 'objects') if miss else plural(r['n'], 'box', 'boxes')} in {plural(r['recordings'], 'sequence', 'sequences')}"
    if miss:
        rate = f"recall {number(r['rate'], 2)} against {number(r['rate_similar'], 2)} for similar objects" if r["rate"] is not None and r["rate_similar"] is not None else "recall not defined"
        second = f"{rate} · {where}"
    else:
        per = f" · {r['per_100_frames']:g} per 100 frames" if r["per_100_frames"] is not None else ""
        rate = f" of {count(r['of'])} boxes ({share(r['rate'])}, similar boxes {share(r['rate_similar'])})" if r["rate"] is not None and r["rate_similar"] is not None else ""
        second = f"{plural(r['events'], 'false box', 'false boxes')}{rate}{per} · {where}"
    return f'<li><b>{esc(r["title"])}</b><span class="l">{esc(first)}</span><span class="l">{esc(second)}</span></li>'


def _weak(d: Mapping[str, Any]) -> str:
    w, title = d["weak"], "Weak spots"
    if (gone := _missing(w)) is not None:
        return _section(3, title, gone)
    source = f"From the {used_words(w['label_kind'], d['label_kinds'])}."
    how = ("" if w["hint_only"] else " Found on one half of the sequences and checked on the other half: cost, rates and false boxes are from the second half, the last numbers of a row "
           "(objects or boxes, sequences) from both.")
    out = [_p("Situations where the model misses more objects, or makes more false boxes, than it does for similar objects (same class, same distance band). "
              "A situation that names a distance is compared with the same class at other distances where too few objects of its own band are left. Cost = how many more."
              f"{how} {source}")]
    if w["hint_only"]:
        out.append(_p(f"Only {plural(w['recordings'], 'sequence', 'sequences')} ({w['min_recordings']} are needed to split them in two halves): this list is only a hint. Nothing is confirmed.", "banner"))
    for key, head in (("misses", "Missed objects"), ("false", "False boxes")):
        rows = w[key]
        out.append(f"<h3>{head}</h3>" + (f'<ol class="spots">{"".join(_spot(r, key == "misses") for r in rows)}</ol>' if rows else _p("Nothing to list.", "dim")))
    return _section(3, title, *out)


# ------------------------------------------------------------------------------------------------------------------------ 4 causes
def _why(d: Mapping[str, Any]) -> str:
    y, title = d["why"], "Why objects are missed and why boxes are false"
    if (gone := _missing(y)) is not None:
        return _section(4, title, gone)
    out = [_p(f"Every missed object and every false box is counted once, in the first step where it was lost. From the {used_words(y['label_kind'], d['label_kinds'])}.")]
    for key, head in (("misses", "Missed objects"), ("false", "False boxes")):
        p = y[key]
        if p is None:
            continue
        out.append(f'<h3>{head}: <span data-k="why|{key}|total">{esc(count(p["total"]))}</span></h3>')
        if not p["causes"]:
            out.append(_p("Nothing to explain.", "dim"))
            continue
        out.append(_table(("Cause", "Area", "Count", "Share", "Sequences"),
                          [f'<tr><td>{esc(c["title"])}</td><td class="t">{esc(c["area"])}</td><td>{esc(count(c["n"]))}</td><td>{esc(share(c["share"]))}</td>'
                           f'<td>{esc(count(c["recordings"]))}</td></tr>' for c in p["causes"]], (1,)))
        out.append(_p("By area: " + " · ".join(f"{a['title']} {share(a['share'])}" for a in p["areas"])))
    return _section(4, title, *out)


# ------------------------------------------------------------------------------------------------------------------ 5 two models
def _cmp_cells(key: str, x: Mapping[str, Any], ratio_: bool) -> str:
    show = ratio if ratio_ else count
    iv = DASH if x["low"] is None else f"{signed(x['low'], ratio_)} to {signed(x['high'], ratio_)}"
    word = x["reading"]
    if word == "no interval":
        word = (f"no interval: {plural(x['recordings'], 'sequence', 'sequences')}, {x['needed']} are needed" if x["recordings"] < x["needed"]
                else "no interval: too few of the drawn sets define it")
    return (_cell(f"{key}|other", show(x["other"])) + _cell(f"{key}|this", show(x["this"])) + _cell(f"{key}|difference", signed(x["difference"], ratio_))
            + _cell(f"{key}|interval", iv) + f'<td class="t"><span data-k="{esc(key)}|reading">{esc(word)}</span></td>')


def _compare(d: Mapping[str, Any]) -> str:
    c = d["compare"]
    if c is None:
        return _section(5, "Compared with another model", _p("No other model is compared on this page.", "dim"))
    if c["skipped"]:
        text = (f"{c['skipped']}. Pick two models in the Scorecard and press Report, or give --baseline NAME." if "none was chosen" in c["skipped"] else f"Not compared: {c['skipped']}.")
        return _section(5, "Compared with another model", _p(text))
    this, o = d["model"]["run_name"], c["other"]
    config = f"config {o['config_name']}" if o["config_name"] else ""
    out = [_p(f"The other model: {' · '.join(x for x in (o['run_name'], config, checkpoint(o)) if x)}.")]
    both, lim = plural(c["recordings"], "sequence", "sequences"), c["limits"]
    out.append(_p(f"Both are counted only on what both evaluated: {both}. Difference = {c['difference_is']}. The interval is of the difference; the same sequences were drawn for both models."))
    used = f"Score limit for both: at least {score_words(lim['score_limit'], lim['score_by_class'])}, the limit of {o['run_name']}."
    if not lim["same_as_page"]:
        r = d["rules"]
        used += f" Sections 1 to 4 use the limit of {this}: {score_words(r['score_limit'], r['score_by_class'])}. So the numbers of {this} here are not those of section 2."
    out.append(_p(used))
    for b in c["kinds"]:
        kind, n = str(b["label_kind"]), b["common"]
        out.append(f"<h3>{esc(_cap(kind_words(b['label_kind']) if b['label_kind'] else 'labels'))}<small>{esc(count(n['labels']))} objects · {esc(plural(n['frames'], 'frame', 'frames'))}</small></h3>")
        body = []
        for r in (b["all"], *b["classes"]):
            whole = r is b["all"]
            body.append("" if whole else "</tbody><tbody>")  # one group per class: print keeps it together
            body.append(f'<tr class="all"><td colspan="6">{esc(r["title"])}</td></tr>')
            for k in (*RATIOS, *(("fp",) if whole else ())):
                cells = _cmp_cells(f"cmp|{kind}|{r['name']}|{k}", r[k], k != "fp")
                body.append(f'<tr class="sub"><td>{RATIO_TITLES[k]}</td>{cells}</tr>')
        out.append(_table(("", o["run_name"], this, "Difference", "95 % interval", "Reading"), body, (5,)))
        e = b["equal_false_boxes"]["recall"]
        word = f"({signed(e['low'], True)} to {signed(e['high'], True)}): {e['reading']}" if e["low"] is not None else "(no interval)"
        out.append(_p(f"At equal false boxes (score limit of {this} moved until both make the same number): recall {ratio(e['other'])} for {o['run_name']} and {ratio(e['this'])} for {this}, "
                      f"difference {signed(e['difference'], True)} {word}."
                      + (f" {b['equal_false_boxes']['note']}." if b["equal_false_boxes"]["note"] else "")))
    return _section(5, f"Compared with {o['run_name']}", *out)


# ------------------------------------------------------------------------------------------------------------------------ the page
def render(data: Mapping[str, Any]) -> str:
    """The complete HTML document of :func:`sensor_state.report.collect` data."""
    n, need = data["coverage"]["recordings_evaluated"], data["rules"]["interval"]["min_recordings"]
    name = data["model"]["run_name"]
    few = "" if n >= need else _p(f"Only {plural(n, 'sequence', 'sequences')}. These numbers show that the pipeline ran. They are not a result about the model.", "banner")
    items = [f"<li>{esc(x)}</li>" for x in data["limits"]] + [f"<li>Note of the calculation: {esc(x['text'])}</li>" for x in data["notes"]]
    made = data["made_utc"].replace("+00:00", "").replace("T", " ")
    return "".join((
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">',
        "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'\">",
        f'<meta name="viewport" content="width=device-width, initial-scale=1"><title>Evaluation report: {esc(name)}</title><style>{CSS}</style></head><body><main>',
        f"<header><span>Evaluation report</span><span>made {esc(made)} UTC · sensor_state {esc(data['tool_version'])}</span></header>",
        f"<h1>{esc(name)}</h1>", _p("This page states what was measured. It gives no verdict and sets no limits.", "dim"), few,
        _about(data), _numbers(data), _weak(data), _why(data), _compare(data), _section(6, "What this page cannot tell", f"<ul>{''.join(items)}</ul>"),
        "<footer>The same numbers as tables: metrics.csv, weakspots.txt, why.csv in the export folder. With a click to the objects: workbench, Weak spots &amp; queries.</footer>",
        "</main></body></html>\n"))


def write(text: str, target: Path) -> None:
    """Write under a temporary name and rename: a stopped report never leaves a half page."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8", newline="\n")
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
