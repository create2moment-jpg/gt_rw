"""Merge of the per-sequence units into the report: recall table with paired intervals, new misses / hits, first detection per
GT track, false positives, and the verdict. Pure Python except the bootstrap (stats.py)."""
from __future__ import annotations

from typing import Any

from . import scan as SC
from . import stats as ST

LABEL = "negative-effect report: recall, new misses, first detection and false positives of variant B against baseline A"
PRIORITY_PED, PRIORITY_VEH, OTHER = SC.PRIORITY_PED, SC.PRIORITY_VEH, SC.OTHER
S_WORSE, S_BETTER, S_OK, S_FEW, S_NOCI, S_REVIEW = "worse", "better", "ok", "too_few", "no_interval", "review"
JUDGED = (S_WORSE, S_BETTER, S_OK, S_REVIEW)
FAILING_LEVELS = ("class", "overall", "group")      # these rows fail with their plain interval; a single cell only with its Bonferroni-adjusted one, else "review"


def _cname(classes: list[str], c: int) -> str:
    return classes[c] if 0 <= c < len(classes) else f"class {c}"


def _r(x: float | None, nd: int = 4) -> float | None:
    return None if x is None else round(float(x), nd)


def _recall_rows(good: list[dict], classes: list[str], s: dict, edges: list[float]) -> tuple[list[dict], bool]:
    """Rows of the recall table (cells, per-class / overall roll-ups, priority groups) with their intervals. Second value: intervals
    are available (enough common sequences)."""
    n_seq = len(good)
    cells: dict[tuple, list[list[int]]] = {}
    groups: dict[str, list[list[int]]] = {}
    for si, u in enumerate(good):
        for key, v in u["cells"].items():
            if key.startswith("g:"):
                groups.setdefault(key[2:], [[0, 0, 0, 0] for _ in range(n_seq)])[si] = list(v)
                continue
            c, b, m, sec = key.split("|", 3)
            cells.setdefault((int(c), int(b), m, sec), [[0, 0, 0, 0] for _ in range(n_seq)])[si] = list(v)
    rows: list[dict] = []
    for (c, b, m, sec), per in sorted(cells.items()):
        rows.append({"level": "cell", "cls": c, "class": _cname(classes, c), "range": SC.range_label(edges, b), "motion": m,
                     "sector": sec, "per_seq": per})
    for c in sorted({k[0] for k in cells}):
        per = [[sum(cells[k][si][j] for k in cells if k[0] == c) for j in range(4)] for si in range(n_seq)]
        rows.append({"level": "class", "cls": c, "class": _cname(classes, c), "range": "all", "motion": "all", "sector": "all", "per_seq": per})
    for name in (PRIORITY_PED, PRIORITY_VEH):
        if name in groups:
            rows.append({"level": "group", "cls": -2, "class": name, "range": "all", "motion": "all", "sector": "all", "per_seq": groups[name]})
    if cells:
        per = [[sum(cells[k][si][j] for k in cells) for j in range(4)] for si in range(n_seq)]
        rows.append({"level": "overall", "cls": -1, "class": "all", "range": "all", "motion": "all", "sector": "all", "per_seq": per})
    have_ci = n_seq >= int(s["min_sequences"]) and bool(rows)
    min_n, min_seq, margin = int(s["min_n"]), int(s["min_sequences"]), float(s["margin"])
    for r in rows:
        tot = [sum(p[j] for p in r["per_seq"]) for j in range(4)]
        r["n"], r["tp_a"], r["tp_b"], r["n_miss"] = tot
        r["n_sequences"] = sum(1 for p in r["per_seq"] if p[0] > 0)
        r["eligible"] = have_ci and r["n"] >= min_n and r["n_sequences"] >= min_seq     # a row gets an interval only then
    idx = [i for i, r in enumerate(rows) if r["eligible"]]
    cis = ST.paired_intervals([rows[i]["per_seq"] for i in idx], n_seq, int(s["bootstrap_n"]), int(s["bootstrap_seed"]),
                              float(s["ci_level"])) if idx else []
    ci_of = dict(zip(idx, cis, strict=True))
    # Bonferroni over the judged cells: a cell fails the verdict only when its adjusted interval is entirely below -margin
    cell_idx = [i for i in idx if rows[i]["level"] == "cell"]
    adj_of: dict[int, Any] = {}
    if len(cell_idx) > 1:
        lvl = 1.0 - (1.0 - float(s["ci_level"])) / len(cell_idx)
        adj_of = dict(zip(cell_idx, ST.paired_intervals([rows[i]["per_seq"] for i in cell_idx], n_seq, int(s["bootstrap_n"]),
                                                       int(s["bootstrap_seed"]), lvl), strict=True))
    elif cell_idx:
        adj_of = {cell_idx[0]: ci_of[cell_idx[0]]}
    for i, r in enumerate(rows):
        r.pop("per_seq")
        n, a, b = r["n"], r["tp_a"], r["tp_b"]
        ci, adj = ci_of.get(i), adj_of.get(i)
        r.update({"recall_a": _r(a / n), "recall_b": _r(b / n), "delta": _r((b - a) / n), "ci": [_r(ci[0]), _r(ci[1])] if ci else None,
                  **({"ci_adj": [_r(adj[0]), _r(adj[1])]} if adj else {})})
        eligible = r.pop("eligible")
        if not have_ci:
            r["status"] = S_FEW if n < min_n else S_NOCI
        elif not eligible or ci is None:
            r["status"] = S_FEW
        elif ci[1] < -margin:
            r["status"] = S_WORSE if r["level"] in FAILING_LEVELS or (adj is not None and adj[1] < -margin) else S_REVIEW
        elif ci[0] > margin:
            r["status"] = S_BETTER
        else:
            r["status"] = S_OK
        r.pop("eligible", None)
    order = {"cell": 0, "class": 1, "group": 2, "overall": 3}
    rows.sort(key=lambda r: (order[r["level"]], r["cls"] if r["level"] == "cell" else 0, r["class"] if r["level"] == "group" else ""))
    return rows, have_ci


def _event_rows(good: list[dict], kind: str, classes: list[str], control: set[str], cap: int) -> list[dict]:
    out = []
    for u in good:
        for frame, cls, rng, tid, gid, _ts in u[kind]:
            out.append({"seq": u["seq"], "frame": frame, "cls": cls, "class": _cname(classes, cls), "range": rng, "track": tid,
                        "gt_id": gid, "control": u["seq"] in control})
    out.sort(key=lambda e: (not e["control"], e["seq"], e["frame"], e["gt_id"]))     # control set first: it decides
    return out[:cap]


def _delay(t: dict, side: str) -> dict | None:
    d = t[side]
    if d is None:
        return None
    sec = (d["ts"] - t["first_ts"]) / 1e9 if d["ts"] is not None and t["first_ts"] is not None else None
    return {"frame": d["frame"], "delay_frames": d["pos"] - t["first_pos"], "delay_s": _r(sec, 3), "range": d["range"]}


def _first_detection(good: list[dict], classes: list[str], s: dict) -> dict:
    tracks: list[dict[str, Any]] = []
    for u in good:
        for t in u["tracks"]:
            cname = _cname(classes, t["cls"])
            a, b = _delay(t, "a"), _delay(t, "b")
            later = (a is not None and b is None) or (a is not None and b is not None and b["delay_frames"] > a["delay_frames"])
            tracks.append({"seq": u["seq"], "track": t["track"], "cls": t["cls"], "class": cname, "group": t["group"],
                           "first_frame": t["first_frame"], "range": t["range"], "n_frames": t["n"], "a": a, "b": b, "later": later,
                           "delta_frames": b["delay_frames"] - a["delay_frames"] if a and b else None,
                           "delta_s": _r(b["delay_s"] - a["delay_s"], 3) if a and b and a["delay_s"] is not None and b["delay_s"] is not None else None,
                           "delta_range": _r(b["range"] - a["range"], 2) if a and b else None})

    def summary(scope: str, name: str, rows: list[dict]) -> dict:
        both = [t for t in rows if t["a"] and t["b"]]
        secs = [t["delta_s"] for t in both if t["delta_s"] is not None]
        return {"scope": scope, "name": name, "tracks": len(rows), "detected_a": sum(1 for t in rows if t["a"]),
                "detected_b": sum(1 for t in rows if t["b"]), "lost": sum(1 for t in rows if t["a"] and not t["b"]),
                "gained": sum(1 for t in rows if t["b"] and not t["a"]), "later": sum(1 for t in rows if t["later"]),
                "median_delay_a": ST.median([t["a"]["delay_frames"] for t in rows if t["a"]]),
                "median_delay_b": ST.median([t["b"]["delay_frames"] for t in rows if t["b"]]),
                "median_delta_frames": ST.median([t["delta_frames"] for t in both]), "median_delta_s": ST.median(secs),
                "median_range_a": ST.median([t["a"]["range"] for t in rows if t["a"]]),
                "median_range_b": ST.median([t["b"]["range"] for t in rows if t["b"]])}
    summ = [summary("group", g, [t for t in tracks if t["group"] == g]) for g in (PRIORITY_PED, PRIORITY_VEH)]
    for c in sorted({t["cls"] for t in tracks}):
        summ.append(summary("class", _cname(classes, c), [t for t in tracks if t["cls"] == c]))
    prio = {PRIORITY_PED: 0, PRIORITY_VEH: 1, OTHER: 2}
    late = sorted((t for t in tracks if t["later"]), key=lambda t: (prio[t["group"]], -(t["delta_frames"] if t["delta_frames"] is not None else 10**9), t["seq"], t["track"]))
    return {"has_tracks": bool(tracks), "summary": summ, "later": late[:int(s["max_list"])], "n_later": len(late), "n_tracks": len(tracks)}


def _false_positives(good: list[dict], classes: list[str], s: dict) -> dict:
    frames = sum(u["frames"] for u in good)
    acc: dict[int, list[int]] = {}
    for u in good:
        for c, (a, b) in u["fp"].items():
            v = acc.setdefault(int(c), [0, 0])
            v[0] += a
            v[1] += b
    rows = []
    for c, (a, b) in sorted(acc.items()):
        rows.append(_fp_row(_cname(classes, c), a, b, frames, s))
    if acc:
        rows.append(_fp_row("all", sum(v[0] for v in acc.values()), sum(v[1] for v in acc.values()), frames, s))
    return {"frames": frames, "rows": rows}


def _fp_row(name: str, a: int, b: int, frames: int, s: dict) -> dict:
    more = b - a >= int(s["fp_min_delta"]) and b > a * (1.0 + float(s["fp_rel_tol"]))
    return {"class": name, "fp_a": a, "fp_b": b, "per_frame_a": _r(a / frames if frames else 0.0, 5),
            "per_frame_b": _r(b / frames if frames else 0.0, 5), "delta": b - a, "delta_per_frame": _r((b - a) / frames if frames else 0.0, 5),
            "flag": "more FP" if more else ("fewer FP" if a - b >= int(s["fp_min_delta"]) and a > b * (1.0 + float(s["fp_rel_tol"])) else "")}


def row_name(r: dict) -> str:
    rec = f"recall {r['recall_a']:.3f} -> {r['recall_b']:.3f}"
    if r["level"] == "overall":
        return f"overall ({rec})"
    if r["level"] == "group":
        return f"group {r['class']} ({rec})"
    parts = [r["class"], r["range"], r["motion"], r["sector"]] if r["level"] == "cell" else [r["class"], "all ranges"]
    return f"{' / '.join(parts)} ({rec})"


def _names(rows: list[dict], limit: int = 6) -> str:
    return "; ".join(row_name(r) for r in rows[:limit]) + (" ..." if len(rows) > limit else "")


def track_kind(c: dict, k: int, later: int, keep: float) -> str | None:
    """lost / degraded / late of one GT track (``cap`` counts of the unit), or None."""
    if c["a_n"] >= k and c["b_n"] == 0:
        return "lost"
    if c["a_n"] >= k and 0 < c["b_n"] < keep * c["a_n"]:
        return "degraded"
    if c["a_pos"] is not None and c["b_pos"] is not None and c["b_pos"] - c["a_pos"] > later:
        return "late"
    return None


def _control(good: list[dict], ctrl: set[str], errored: set[str], s: dict, classes: list[str]) -> dict:
    """The control rule on GT tracks (not object-frames): lost in B (A detects it in >= control_min_frames frames within the range cap,
    B never) or detected more than ``later_frames`` frames later than in A."""
    k, later, keep = int(s["control_min_frames"]), int(s["later_frames"]), float(s["control_keep_share"])
    found = sorted(ctrl & {u["seq"] for u in good})
    tracks, n_tracks = [], 0
    for u in good:
        if u["seq"] not in ctrl:
            continue
        for t in u["tracks"]:
            n_tracks += 1
            c = t["cap"]
            kind = track_kind(c, k, later, keep)
            if kind:
                tracks.append({"seq": u["seq"], "track": t["track"], "cls": t["cls"], "class": _cname(classes, t["cls"]), "kind": kind, "frame": t["first_frame"],
                               "a_frames": c["a_n"], "b_frames": c["b_n"],
                               "delay_frames": c["b_pos"] - c["a_pos"] if kind == "late" else None})
    return {"given": bool(ctrl), "sequences": sorted(ctrl), "sequences_found": len(found), "missing": sorted(ctrl - set(found) - errored),
            "errored": sorted(ctrl & errored), "tracks": tracks, "new_misses": len(tracks), "n_tracks": n_tracks,
            "frame_misses": sum(u["n_miss"] for u in good if u["seq"] in ctrl), "new_hits": sum(u["n_hit"] for u in good if u["seq"] in ctrl),
            "min_frames": k, "later_frames": later, "keep_share": keep, "max_range_m": float(s["control_max_range_m"])}


def verdict(rows: list[dict], have_ci: bool, n_seq: int, ctl: dict, s: dict, errors: list[dict], dropped_share: float,
            lost_cls: set[int] | None = None) -> dict:
    """pass / fail / inconclusive; never a pass when something could not be checked (feature doc, "Verdict")."""
    margin = float(s["margin"])
    failing = [r for r in rows if r["status"] == S_WORSE]
    review = [r for r in rows if r["status"] == S_REVIEW]
    err_seqs = [e["seq"] for e in errors]
    fail: list[str] = []
    if ctl["errored"]:
        fail.append("control sequence(s) could not be scanned: " + ", ".join(ctl["errored"]))
    if failing:
        fail.append(f"{len(failing)} row(s) are worse (the whole interval is below -{margin * 100:g} pp; single cells: Bonferroni-adjusted interval): "
                    + _names(failing))
    if ctl["given"] and ctl["new_misses"] > 0:
        n = {q: sum(1 for t in ctl["tracks"] if t["kind"] == q) for q in ("lost", "degraded", "late")}
        fail.append(f"{ctl['new_misses']} control-set GT track(s) lost, degraded or detected too late in B ({n['lost']} lost, {n['degraded']} degraded, "
                    f"{n['late']} late; the rule is zero)")
    if fail:
        if review:
            fail.append(f"{len(review)} single cell(s) are also under review: " + _names(review, 3))
        return {"status": "fail", "reasons": fail, "worse_rows": len(failing), "review_cells": len(review)}
    inc: list[str] = []
    other_err = [q for q in err_seqs if q not in ctl["errored"]]
    if other_err:
        inc.append(f"{len(other_err)} sequence(s) could not be scanned and are not part of the result ({', '.join(other_err[:5])}): "
                   "fix them and press Recompute")
    if ctl["missing"]:
        inc.append("control sequence(s) not among the compared sequences: " + ", ".join(ctl["missing"]))
    if ctl["given"] and ctl["sequences_found"] and ctl["n_tracks"] == 0:
        inc.append("the control sequences have no GT tracks (no track ids): the control rule could not run")
    if not have_ci:
        inc.append(f"{n_seq} common sequence(s), fewer than {int(s['min_sequences'])}: no intervals, recall rows cannot be judged")
    elif not any(r["status"] in JUDGED for r in rows):
        inc.append("no recall row has enough GT objects and sequences to be judged")
    k_min = int(s["control_min_frames"])

    def hides(r: dict) -> bool:
        """An unjudged row hides a loss: a roll-up with a drop and a new miss; a single cell only with a real loss (net misses of at least
        ``control_min_frames`` object-frames, or a lost / degraded GT track of its class)."""
        if r["status"] not in (S_FEW, S_NOCI) or r["delta"] is None or r["n_miss"] < 1:
            return False
        if r["level"] != "cell":
            return r["delta"] <= -margin
        return (r["delta"] <= -margin and r["tp_a"] - r["tp_b"] >= k_min) or (r["delta"] < 0 and r["cls"] in (lost_cls or set()))
    hidden = [r for r in rows if hides(r)]
    if hidden:
        inc.append(f"{len(hidden)} row(s) are too small to be judged but hide a loss (roll-ups: drop of at least {margin * 100:g} pp with new misses; "
                   f"cells: at least {k_min} net missed object-frames or a lost / degraded track of the class): " + _names(hidden))
    if dropped_share > float(s["max_dropped_share"]):
        inc.append(f"{dropped_share * 100:.0f} % of the frames are not in both runs (limit {float(s['max_dropped_share']) * 100:.0f} %)")
    if inc:
        return {"status": "inconclusive", "reasons": inc, "worse_rows": 0, "review_cells": len(review)}
    unjudged = [r for r in rows if r["status"] not in JUDGED]
    drops = [r["delta"] for r in unjudged if r["delta"] is not None]
    largest = f"{min(drops) * 100:.1f} pp" if drops and min(drops) < 0 else "none"
    ok = [f"pass on {len(rows) - len(unjudged)} of {len(rows)} rows; {len(unjudged)} not judged (largest drop {largest})"]
    if review:
        ok.append(f"{len(review)} single cell(s) under review (screening, not a failure): " + _names(review, 3))
    ok.append("zero lost, degraded or late GT tracks in the control set" if ctl["given"] else "no control set given: the control rule was not checked")
    return {"status": "pass", "reasons": ok, "worse_rows": 0, "review_cells": len(review)}


def merge_units(info: dict, s: dict, units_all: list[dict], control: list[str]) -> dict:
    """``info``: run_a, run_b, classes, params, comparability pieces known before the scan (see job.py)."""
    errors = [{"seq": u["seq"], "error": u["error"]} for u in units_all if "error" in u]
    good = [u for u in units_all if "error" not in u]
    bad = next((u for u in good if u["gt_mismatch"]), None)
    base = {"version": 2, "run_a": info["run_a"], "run_b": info["run_b"], "label": LABEL, "params": info["params"]}
    if errors:
        base["comparability"] = {"errors": errors}        # kept in a refused document too: it is then not persisted (job.persist_result)
    if bad is not None:
        mm = bad["gt_mismatch"]
        return {**base, "refused": f"the two runs have different ground truth ({bad['seq']} frame {mm['frame']}: {mm['why']}): "
                                   "recall of the same objects cannot be compared"}
    if not good:
        return {**base, "refused": "no sequence could be compared" + (f" ({errors[0]['seq']}: {errors[0]['error']})" if errors else "")}
    classes = info["classes"]
    ctrl = set(control)
    rows, have_ci = _recall_rows(good, classes, s, info["params"]["range_bins"])
    cap = int(s["max_list"])
    ctl = _control(good, ctrl, {e["seq"] for e in errors}, s, classes)
    lost_cls = {t["cls"] for u in good for t in u["tracks"]
                if track_kind(t["cap"], int(s["control_min_frames"]), int(s["later_frames"]), float(s["control_keep_share"])) in ("lost", "degraded")}
    changes = {"new_misses": _event_rows(good, "miss", classes, ctrl, cap), "new_hits": _event_rows(good, "hit", classes, ctrl, cap),
               "n_new_misses": sum(u["n_miss"] for u in good), "n_new_hits": sum(u["n_hit"] for u in good), "listed": cap, "control": ctl}
    frames = sum(u["frames"] for u in good)
    a_drop = sum(u["a_only"] for u in good) + info["dropped_seq_frames"]["a_only"]
    b_drop = sum(u["b_only"] for u in good) + info["dropped_seq_frames"]["b_only"]
    share = (a_drop + b_drop) / (frames + a_drop + b_drop) if frames + a_drop + b_drop else 0.0
    comp = {"sequences": [u["seq"] for u in good], "frames_common": frames, "frames_dropped": {"a_only": a_drop, "b_only": b_drop},
            "dropped_share": _r(share), "sequences_dropped": info["dropped_sequences"], "errors": errors}
    vel = {k: sum(u["velocity"][k] for u in good) for k in ("stored", "derived", "unknown")}
    notes: list[str] = []
    if errors:
        notes.append(f"{len(errors)} sequence(s) could not be scanned and are left out: " + "; ".join(f"{e['seq']}: {e['error']}" for e in errors[:3]))
    if ctl["missing"]:
        notes.append("control sequences not among the common sequences: " + ", ".join(ctl["missing"]))
    tot = sum(vel.values()) or 1
    notes.append(f"speed of GT objects: {vel['stored']} object-frames from the label's velocity, {vel['derived']} derived from track positions "
                 f"and timestamps (world frame, finite differences), {vel['unknown']} unknown ({vel['unknown'] * 100 // tot} %)")
    notes.append("Single cells are screened, not tested: many rows are judged at once, so a lone 'review' cell can be chance. Class, group "
                 "and overall rows fail on their interval; a single cell fails only on its Bonferroni-adjusted interval.")
    return {**base, "comparability": comp, "velocity": vel,
            "recall": {"rows": rows, "intervals": have_ci, "level": float(s["ci_level"]), "resamples": int(s["bootstrap_n"]),
                       "min_n": int(s["min_n"]), "min_sequences": int(s["min_sequences"]), "margin": float(s["margin"])},
            "changes": changes, "first_detection": _first_detection(good, classes, s), "fp": _false_positives(good, classes, s),
            "verdict": verdict(rows, have_ci, len(good), ctl, s, errors, share, lost_cls), "notes": notes}
