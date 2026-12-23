"""Answers of the module to page data: which fields may be on the page (a whitelist: no key, no id, no path, no condition), how a difference is read, and
the sentences about what the page cannot tell. Pure: no store, no file. Unknown stays None, never 0; no number is rounded here."""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from sensor_state.core.redact import scrub
from sensor_state.metrics.weakspots_config import CLASS_WORDS
from sensor_state.questions import stats

SCHEMA_VERSION = "1"
RATIOS = ("recall", "precision", "f1")
KIND_WORDS = {"auto": "automatic labels", "manual": "manual labels"}
_NO_NAME = ("None", "", "unknown", "(unknown)")
# from the start of a path to its last separator on the line: a folder name can hold a space, so rather too much text goes than half a name stays
_FOLDERS = re.compile(r'(?:\\\\\?\\)?(?:(?<!\w)[A-Za-z]:[\\/]|\\\\(?=\w)|(?<![\w.:/\\~-])/(?=[^\s/"<>|][^/"<>|\n]*/))[^"<>|\n]*[\\/]')
_HEX = re.compile(r"\b[0-9a-fA-F]{12,}\b")
_SHORT_ID = re.compile(r"\b(?=[0-9a-f]*[a-f])(?=[0-9a-f]*[0-9])[0-9a-f]{8,}\b")
# said by the page in its own words, or a list of recordings: never copied from the messages of an answer
_SAID_ELSEWHERE = re.compile(r"recordings failed|recordings of the dataset version are not in this run|labels are of two kinds|manual and automatic labels|"
                             r"this list is only a hint|did not evaluate the same frames|^two runs:|^--by ")


# ------------------------------------------------------------------------------------------------------------------------ texts
def clean(text: Any) -> str:
    """Free text that may leave the program: no path, no user info of an address, no long id."""
    return _HEX.sub("(id)", scrub(_FOLDERS.sub("", str(text or "")))).strip()


def clean_message(text: Any, keys: Collection[str] = (), roots: Collection[str] = ()) -> str:
    """A message of an answer: like :func:`clean`, also without recording keys (whole or shortened) and without the store folder (``roots``), and with the
    word of the page for a recording."""
    out = str(text or "")
    for r in {form for root in roots if len(root) > 2 for form in (root, root.replace("\\", "/"), root.replace("/", "\\"))}:
        out = re.sub(re.escape(r), "(store)", out, flags=re.IGNORECASE)
    for k in keys:
        if k and k in out:
            out = out.replace(k, "(id)")
    out = _SHORT_ID.sub("(id)", clean(out))
    return re.sub(r"\b([Rr])ecording(s?)\b", lambda m: ("S" if m[1] == "R" else "s") + "equence" + m[2], out)


def notes_of(messages: Sequence[Mapping[str, Any]], keys: Collection[str] = (), names: tuple[str, str] | None = None,
             roots: Collection[str] = ()) -> list[dict[str, str]]:
    """The messages of an answer for the page. ``names``: of a comparison, the run names that stand for A and B in its messages."""
    out = []
    for m in messages:
        if _SAID_ELSEWHERE.search(str(m["text"])):
            continue
        text = clean_message(m["text"], keys, roots)
        if names is not None:
            text = letters(text, names)
        out.append({"level": str(m["level"]), "text": text})
    return out


def letters(text: str, names: tuple[str, str]) -> str:
    """'A' and 'B' of a comparison message written as the names of the runs."""
    return re.sub(r"\b(?:run )?([AB])\b", lambda m: names["AB".index(m[1])], text)


def class_title(name: str) -> str:
    return "Class not known" if name in _NO_NAME else CLASS_WORDS.get(name, name)


def band_title(name: str) -> str:
    low, _, high = name.partition("-")
    if not low.isdigit() or not high:
        return "Distance not known"
    return f"{low} m and more" if high == "inf" else f"{low} to {high} m"


def _band_order(row: Mapping[str, Any]) -> float:
    low = str(row["group"]).partition("-")[0]
    return float(low) if low.isdigit() else float("inf")


# ---------------------------------------------------------------------------------------------------------------------- metrics
def _value(value: float | None, interval: Any) -> dict[str, float | None]:
    low, high = interval if interval else (None, None)
    return {"value": value, "low": low, "high": high}


def _row(name: str, title: str, counts: Mapping[str, Any], values: Mapping[str, float | None], interval: Mapping[str, Any] | None) -> dict[str, Any]:
    iv = (interval or {}).get("interval") or {}
    return {"name": name, "title": title, "labels": counts["labels"], "tp": counts["tp"], "fn": counts["fn"], "fp": counts["fp"],
            **{k: _value(values[k], iv.get(k)) for k in RATIOS}, "interval_recordings": (interval or {}).get("recordings"),
            "interval_needed": (interval or {}).get("needed")}


def one_kind(kinds: Sequence[Mapping[str, Any]]) -> str | None:
    """The kind of the counted labels when all of them have the same one; an unknown kind is never guessed."""
    return kinds[0]["kind"] if len(kinds) == 1 else None


def metric_blocks(answer: Mapping[str, Any]) -> list[dict[str, Any]]:
    """One block per label kind, the kind with most objects first. ``answer``: of ``metrics`` by class with ``detail``."""
    kinds, out = answer["label_kinds"], []
    for a in answer["answers"]:
        kind, ap = a["label_kind"], a["ap"]
        out.append({
            "label_kind": kind or one_kind(kinds), "label_kinds": [k for k in kinds if kind in (None, k["kind"])],
            "recordings": a["counts"]["recordings"], "frames": a["false_boxes"]["frames"],
            "all": _row("all", "All classes", a["counts"], {k: a[k]["value"] for k in RATIOS}, a["interval"]),
            "classes": [_row(g["group"], class_title(g["group"]), g, g, g["interval"]) for g in a["by"]],
            "distance": [_row(g["group"], band_title(g["group"]), g, g, None) for g in sorted(a["by_distance"], key=_band_order)],
            "false_boxes_per_100_frames": a["false_boxes"]["per_100_frames"], "ap_map": ap.get("map") if ap.get("available") else None,
            "ap_distances": [float(d) for d in ap.get("distances", [])], "ap_reason": clean_message(ap.get("reason", "")),
            "ap_without": [class_title(c) for c in ap.get("hidden_classes", [])], "ap_min_labels": ap.get("min_labels"),
            "unknown": {"labels": a["unknown"]["labels"], "false_boxes": a["unknown"]["false_boxes"]}})
    return sorted(out, key=lambda b: -b["all"]["labels"])


# ------------------------------------------------------------------------------------------------------------- weak spots and why
def weak_part(res: Mapping[str, Any], top: int) -> dict[str, Any]:
    d = res["data"]

    def rows(kind: str) -> list[dict[str, Any]]:
        out = []
        for r in (res.get(kind) or {}).get("rows", [])[:top]:
            low, high = r["cost_interval"] or (None, None)
            miss = kind == "misses"
            out.append({"title": clean_message(r["title"]), "cost": r["cost"], "cost_low": low, "cost_high": high,
                        "of": r.get("shown_n"), "mark": {True: "confirmed", False: "not_confirmed", None: "hint"}[r["confirmed"]], "n": r["n"], "recordings": r["recordings"],
                        "events": r["misses"] if miss else r["false_boxes"], "rate": r["recall"] if miss else r["false_share"],
                        "rate_similar": r["recall_similar"] if miss else r["false_share_similar"], "per_100_frames": None if miss else r["per_100_frames"]})
        return out

    return {"label_kind": res["settings"]["label_kind"], "hint_only": d["hint_only"], "recordings": d["recordings"], "find_recordings": d["find_recordings"],
            "confirm_recordings": d["confirm_recordings"], "min_recordings": res["settings"]["min_recordings"], "misses": rows("misses"), "false": rows("false")}


def why_part(res: Mapping[str, Any]) -> dict[str, Any]:
    a, areas = res["answers"][0], res["areas"]

    def part(p: Mapping[str, Any] | None) -> dict[str, Any] | None:
        if p is None:
            return None
        return {"total": p["total"], "unknown": p["unknown"],
                "causes": [{"title": c["title"], "area": areas[c["area"]]["title"], "n": c["n"], "share": c["share"], "recordings": c["recordings"]} for c in p["causes"]],
                "areas": [{"title": x["title"], "n": x["n"], "share": x["share"]} for x in p["areas"]],
                "unexplained": sum(x["n"] for x in p["areas"] if x["area"] == "unknown")}

    return {"label_kind": a["label_kind"], "misses": part(a["misses"]), "false": part(a["false"])}


def usable(res: Mapping[str, Any] | None, kind: str, match_set_id: str, *, label_kinds: Sequence[Mapping[str, Any]] | None, sensor_set: str | None,
           top: int) -> bool:
    """May an answer made earlier be used on the page? Only when it is about this match set alone, with the rules of the page, all objects the same
    sensor set, and the label kind these commands choose themselves (the one with most labels). ``label_kinds`` None: not known, so not checked."""
    if not res or res.get("kind") != kind or [r.get("match_set_id") for r in res.get("runs", [])] != [match_set_id]:
        return False
    s = res.get("settings", {})
    if s.get("score") is not None or s.get("distance_m") != 2.0 or s.get("kind") != "both":
        return False
    if label_kinds is not None and s.get("label_kind") != (label_kinds[0]["kind"] if label_kinds else None):
        return False
    if ((res.get("sensor_set") or {}).get("name")) != sensor_set:
        return False
    return int(s.get("top", 0)) >= top if kind == "weakspots" else not res.get("selection", {}).get("parts")


# --------------------------------------------------------------------------------------------------------------------- two models
def reading(low: float | None, high: float | None) -> str:
    """How a difference is read, from its interval alone. A bound that is exactly 0 is no clear difference."""
    if low is None or high is None:
        return "no interval"
    return "higher" if low > 0 else "lower" if high < 0 else "no clear difference"


def _difference(row: Mapping[str, Any], key: str) -> dict[str, Any]:
    d, iv = row["difference"][key], row["interval"]
    low, high = ((iv.get("interval") or {}).get(key)) or (None, None)
    return {"this": d["b"], "other": d["a"], "difference": d["difference"], "low": low, "high": high, "recordings": iv["recordings"], "needed": iv["needed"],
            "reading": reading(low, high)}


def _named(cmp: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    return next(r for r in cmp["rows"] if r["name"] == name)


def compare_limits(used: Mapping[str, Any], page: Mapping[str, Any]) -> dict[str, Any]:
    """The score limits a comparison counts both models with (those of the other model), and whether they are those of the page (sections 1 to 4)."""

    def rule(p: Mapping[str, Any]) -> tuple[float, dict[str, float]]:
        return p["score_limit"], {k: v for k, v in p["score_by_class"].items() if v != p["score_limit"]}

    return {"score_limit": used["score_limit"], "score_by_class": dict(used["score_by_class"]), "same_as_page": rule(used) == rule(page)}


def compare_blocks(whole: Mapping[str, Any], names: tuple[str, str]) -> list[dict[str, Any]]:
    """One block per label kind from the comparisons "B minus A" (A: the other model, B: the model of the page). ``names``: (other, this)."""

    def cmp_row(name: str, title: str, row: Mapping[str, Any]) -> dict[str, Any]:
        return {"name": name, "title": title, **{k: _difference(row, k) for k in (*RATIOS, "fp")}}

    out = []
    for c in whole["comparisons"]:
        kind = c["label_kind"]
        order = sorted(c["by"], key=lambda g: (-g["b"]["counts"]["labels"], g["group"]))
        classes = [cmp_row(g["group"], class_title(g["group"]), g) for g in order]
        equal = _named(c, "equal_false_boxes")
        out.append({"label_kind": kind or one_kind(whole["label_kinds"]), "common": {k: c["common"][k] for k in ("frames", "labels")},
                    "all": cmp_row("all", "All classes", _named(c, "same_limit")),
                    "classes": [r for r in classes if any(r[k][who] is not None for k in RATIOS for who in ("this", "other"))],  # a class this label kind has
                    "equal_false_boxes": {"recall": _difference(equal, "recall"), "note": letters(clean_message(equal["note"]), names)}})
    return sorted(out, key=lambda b: -b["common"]["labels"])


# ----------------------------------------------------------------------------------------------------------- what it cannot tell
def _count(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def score_words(limit: float, by_class: Mapping[str, float]) -> str:
    """``0.5 (Cars 0.4)``"""
    by = ", ".join(f"{class_title(k)} {v:g}" for k, v in sorted(by_class.items()))
    return f"{limit:g}{f' ({by})' if by else ''}"


def limits(data: Mapping[str, Any]) -> list[str]:
    """The sentences of the last section, from what the page data says itself."""
    c, r, out = data["coverage"], data["rules"], []
    n = c["labelled_frames_not_evaluated"]
    if n:
        out.append(f"{_count(n, 'labelled frame was', 'labelled frames were')} not evaluated. Objects in them are in no number.")
    lost = c["recordings_dataset"] - c["recordings_evaluated"]
    if lost > 0:
        out.append(f"{_count(lost, 'sequence of the dataset is', 'sequences of the dataset are')} not in this evaluation and in no number.")
    if c["recordings_no_facts"]:
        out.append(f"The model also ran on {_count(c['recordings_no_facts'], 'sequence', 'sequences')} without scene facts in this store. There was no label to compare with: "
                   "they are in no number.")
    if c["recordings_failed"]:
        out.append(f"{_count(c['recordings_failed'], 'sequence', 'sequences')} could not be read or matched and are in no number.")
    if c["frames_not_linked"]:
        out.append(f"{_count(c['frames_not_linked'], 'frame of the model has', 'frames of the model have')} no labelled frame at the same moment. Their boxes are not counted.")
    if c["labels_not_supported"]:
        out.append(f"{_count(c['labels_not_supported'], 'labelled object is', 'labelled objects are')} outside the range or the classes of the model and in no number: recall is not over "
                   "all labelled objects.")
    if c["labels_ignored"]:
        out.append(f"{_count(c['labels_ignored'], 'labelled object is', 'labelled objects are')} in regions that are ignored and in no number.")
    if not isinstance(data["metrics"], Mapping):
        unknown = sum(b["unknown"]["labels"] or 0 for b in data["metrics"])
        if unknown:
            out.append(f"For {_count(unknown, 'object', 'objects')} it is unknown whether it belongs to the numbers. They are not counted.")
    why = data["why"]
    for key, what in (("misses", "missed objects"), ("false", "false boxes")):
        part = why.get(key)
        if part and part["total"] and part["unexplained"]:
            out.append(f"{100 * part['unexplained'] / part['total']:.0f} % of the {what} cannot be explained: facts that are needed are unknown. Unknown is never counted as \"no\".")
    if any(x.startswith("range") for x in data["model"]["unknown_limits"]):
        out.append("The range of the model is not known. Objects outside what it can see count as missed.")
    kinds = [] if isinstance(data["metrics"], Mapping) else [b["label_kind"] for b in data["metrics"]]
    unknown_kind = next((k["labels"] for k in data["label_kinds"] if k["kind"] is None), 0)
    if unknown_kind:
        out.append(f"For {_count(unknown_kind, 'object', 'objects')} it is not known whether the label is manual or automatic."
                   + (" They are in no precision, recall or F1." if len(kinds) > 1 else ""))
    if len(kinds) == 1 and len(data["label_kinds"]) > 1:
        largest = data["label_kinds"][0]["kind"]  # what weakspots and why choose
        out.append(f"Missed objects in section 3 and all causes in section 4 use only the {KIND_WORDS.get(str(largest), 'labels of unknown kind')}.")
    if len(kinds) > 1:
        used = KIND_WORDS.get(str(why.get("label_kind") or data["weak"].get("label_kind") or kinds[0]), "labels of one kind")
        out.append(f"Automatic and manual labels are never mixed in one precision, recall or F1. Missed objects in section 3 and all causes in section 4 use the {used} only (the kind with more "
                   "objects). The false boxes in section 3 are from all evaluated frames.")
    if kinds == ["auto"]:
        out.append("All labels are automatic. A wrong label counts as a mistake of the model, or hides one.")
    out.append(f"An interval covers the choice of sequences only. In sections 2 and 5 there is none with fewer than {stats.MIN_RECORDINGS} sequences. The intervals of the weak "
               "spots start at 5 sequences and are rough when there are few.")
    out.append("Each interval stands for its own row. With many rows, some miss zero by chance.")
    if data["compare"] and data["compare"]["kinds"]:
        lim = data["compare"]["limits"]
        other = "" if lim["same_as_page"] else (f", and both with the score limit of {data['compare']['other']['run_name']}: {score_words(lim['score_limit'], lim['score_by_class'])} instead "
                                                f"of {score_words(r['score_limit'], r['score_by_class'])}")
        out.append(f"Section 5 counts only what both models evaluated{other}. So its numbers can differ from section 2.")
    out.append(f"Rules used: match distance {r['distance_m']:g} m, {'same class' if r['same_class'] else 'any class'}, score at least {score_words(r['score_limit'], r['score_by_class'])}"
               f" (rule \"{r['rule']}\"), boxes stored from score {r['lowest_stored_score']:g}, a model frame and a labelled frame are the "
               f"same moment within {r['link_max_offset_ms']:g} ms, matcher {r['matcher']}. Other rules give other numbers.")
    return out
