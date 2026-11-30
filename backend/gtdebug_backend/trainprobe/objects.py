"""Per-object evolution across probe steps, classifications and events (stdlib).

GT objects: the probe set is the same at every step, so a GT track (``<seq>/t<track_id>``, or ``<seq>/g<id>``
without a track id) is aligned across steps by id. Per step: frames visible, frames matched, recall over its frames,
mean score and centre error of its matches.

  learned_step   first probe step from which the track's recall stays >= ``thr`` (0.5) to the last step
  crossings      how often the recall crosses ``thr`` between consecutive steps
  category       flicker (>= 3 crossings) | never (never >= thr) | forgotten (>= thr once, < thr at the end) |
                 early (learned at the first probe) | late (learned after the middle of the probed span) | mid

FPs are aligned by match: an FP detection is put into an *FP site* = same sequence, same class, world position
(``ego_pose``) within ``radius`` (2.5 m) of the site centroid, across frames and steps. Site categories:
persistent (all steps), resolved (from the first step, gone before the last), appeared_mid (appears after the first
step and disappears before the last), new (appears after the first step, still there at the end).

Events: ``learned`` (late flag), ``never_learned``, ``forgotten``, ``fp_appeared``, ``fp_disappeared`` (FP events
only for *notable* sites: present at >= 3 steps, or at 2 steps on >= 4 frames; chance coincidences of background FPs
are counted, not listed).
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any

MAX_SITES = 4000


def _r(x: float | None, nd: int = 4) -> float | None:
    return None if x is None else round(float(x), nd)


def track_series(steps: list[tuple[int, dict]]) -> dict[str, dict]:
    """{track: {seq, cls, gt_ids, by_step: {step: {n, tp, score_sum, err_sum, frames: [...] }}}}"""
    out: dict[str, dict] = {}
    for step, res in steps:
        for fr in res["frames"].values():
            for g in fr["gt"]:
                t = out.setdefault(g["track"], {"seq": fr["seq"], "cls": Counter(), "gt_ids": set(), "by_step": {}})
                t["cls"][g["cls"]] += 1
                t["gt_ids"].add(g["id"])
                b = t["by_step"].setdefault(step, {"n": 0, "tp": 0, "score_sum": 0.0, "err_sum": 0.0, "frames": []})
                b["n"] += 1
                tp = g["status"] == "TP"
                if tp:
                    b["tp"] += 1
                    b["score_sum"] += g.get("score") or 0.0
                    b["err_sum"] += g.get("err") or 0.0
                b["frames"].append([fr["index"], g["id"], g.get("det") if tp else None, g.get("score") if tp else None])
    return out


def classify(steps: list[int], recalls: list[float | None], thr: float = 0.5) -> dict:
    vals = [(s, v) for s, v in zip(steps, recalls, strict=True) if v is not None]
    if not vals:
        return {"learned_step": None, "first_detected_step": None, "crossings": 0, "category": "unseen",
                "final_recall": None, "max_recall": None}
    ok = [v >= thr for _, v in vals]
    learned = None
    for i in range(len(vals)):
        if all(ok[i:]):
            learned = vals[i][0]
            break
    crossings = sum(1 for i in range(1, len(ok)) if ok[i] != ok[i - 1])
    first_det = next((s for s, v in vals if v > 0), None)
    mx = max(v for _, v in vals)
    s0, s1 = steps[0], steps[-1]
    if crossings >= 3:
        cat = "flicker"
    elif learned is None:
        cat = "forgotten" if mx >= thr else "never"
    elif learned == vals[0][0]:
        cat = "early"
    elif learned > s0 + 0.5 * (s1 - s0):
        cat = "late"
    else:
        cat = "mid"
    return {"learned_step": learned, "first_detected_step": first_det, "crossings": crossings, "category": cat,
            "final_recall": _r(vals[-1][1]), "max_recall": _r(mx)}


def tracks(steps: list[tuple[int, dict]], run_keys: dict[int, str], classes: list[str], thr: float = 0.5) -> list[dict]:
    st = [s for s, _ in steps]
    rows: list[dict[str, Any]] = []
    for key, t in track_series(steps).items():
        series: list[dict[str, Any]] = []
        recalls: list[float | None] = []
        for s in st:
            b = t["by_step"].get(s)
            if not b or not b["n"]:
                recalls.append(None)
                series.append({"step": s, "n": 0, "tp": 0, "recall": None, "score": None, "err": None})
                continue
            rc = b["tp"] / b["n"]
            recalls.append(rc)
            series.append({"step": s, "n": b["n"], "tp": b["tp"], "recall": _r(rc),
                           "score": _r(b["score_sum"] / b["tp"]) if b["tp"] else None,
                           "err": _r(b["err_sum"] / b["tp"], 3) if b["tp"] else None})
        c = classify(st, recalls, thr)
        cls = t["cls"].most_common(1)[0][0]
        # link: the latest step where it is matched (else the last step), its first frame there
        link_step = next((s for s in reversed(st) if (t["by_step"].get(s) or {}).get("tp")), st[-1])
        b = t["by_step"].get(link_step) or {"frames": []}
        fr = next((f for f in b["frames"] if f[2] is not None), b["frames"][0] if b["frames"] else None)
        rows.append({"key": key, "seq": t["seq"], "cls": cls, "cls_name": classes[cls] if 0 <= cls < len(classes) else str(cls),
                     "gt_ids": sorted(t["gt_ids"]), "frames": max((x["n"] for x in series), default=0), **c,
                     "series": series,
                     "link": ({"step": link_step, "run": run_keys.get(link_step), "seq": t["seq"], "frame": fr[0],
                               "gt": fr[1], "det": fr[2]} if fr else None)})
    rows.sort(key=lambda x: x["key"])
    return rows


def fp_sites(steps: list[tuple[int, dict]], run_keys: dict[int, str], classes: list[str],
             radius: float = 2.5) -> tuple[list[dict], dict]:
    sites: list[dict[str, Any]] = []
    by_key: dict[tuple[str, int], list[dict[str, Any]]] = {}
    dropped = 0
    st = [s for s, _ in steps]
    for step, res in steps:
        for fr in res["frames"].values():
            for f in fr["fp"]:
                cand = by_key.setdefault((fr["seq"], f["cls"]), [])
                best: dict[str, Any] | None = None
                bd = radius
                for s in cand:
                    d = math.hypot(s["sx"] / s["n"] - f["x"], s["sy"] / s["n"] - f["y"])
                    if d < bd:
                        best, bd = s, d
                if best is None:
                    if len(sites) >= MAX_SITES:
                        dropped += 1
                        continue
                    best = {"id": len(sites), "seq": fr["seq"], "cls": f["cls"], "sx": 0.0, "sy": 0.0, "n": 0,
                            "steps": {}, "confusion": 0}
                    sites.append(best)
                    cand.append(best)
                best["sx"] += f["x"]
                best["sy"] += f["y"]
                best["n"] += 1
                best["confusion"] += bool(f.get("class_confusion"))
                ps = best["steps"].setdefault(step, {"frames": [], "max_score": 0.0, "example": None})
                ps["frames"].append(fr["index"])
                if f["score"] >= ps["max_score"]:
                    ps["max_score"] = f["score"]
                    ps["example"] = {"step": step, "run": run_keys.get(step), "seq": fr["seq"], "frame": fr["index"],
                                     "det": f["det"], "slot": f["slot"], "slot_kind": f["slot_kind"]}
    out: list[dict[str, Any]] = []
    for s in sites:
        present = sorted(s["steps"])
        first, last = present[0], present[-1]
        appeared, gone = first > st[0], last < st[-1]
        cat = ("appeared_mid" if appeared and gone else "new" if appeared else "resolved" if gone else "persistent")
        frames = sorted({i for v in s["steps"].values() for i in v["frames"]})
        mx = max(v["max_score"] for v in s["steps"].values())
        best_step = max(present, key=lambda k: s["steps"][k]["max_score"])
        out.append({"id": s["id"], "seq": s["seq"], "cls": s["cls"],
                    "cls_name": classes[s["cls"]] if 0 <= s["cls"] < len(classes) else str(s["cls"]),
                    "x": _r(s["sx"] / s["n"], 2), "y": _r(s["sy"] / s["n"], 2), "n_dets": s["n"],
                    "first_step": first, "last_step": last, "n_steps": len(present), "present": present,
                    "frames": frames, "max_score": _r(mx), "category": cat,
                    "class_confusion": s["confusion"] > s["n"] / 2,
                    "series": [{"step": k, "n": len(s["steps"][k]["frames"]) if k in s["steps"] else 0,
                                "max_score": _r(s["steps"][k]["max_score"]) if k in s["steps"] else None} for k in st],
                    "link": s["steps"][best_step]["example"],
                    "examples": {str(k): {"frame": v["example"]["frame"], "det": v["example"]["det"]}
                                 for k, v in s["steps"].items() if v["example"]},
                    "notable": len(present) >= 3 or (len(present) >= 2 and len(frames) >= 4)})
    out.sort(key=lambda x: (not x["notable"], -x["n_steps"], x["first_step"], x["id"]))
    return out, {"sites": len(out), "dropped": dropped, "notable": sum(1 for x in out if x["notable"])}


def events(track_rows: list[dict], site_rows: list[dict], steps: list[int]) -> list[dict]:
    ev = []
    s0 = steps[0] if steps else None
    for t in track_rows:
        cat = t["category"]
        if t["learned_step"] is not None and t["learned_step"] != s0:
            ev.append({"step": t["learned_step"], "kind": "learned", "late": cat == "late", "flicker": cat == "flicker",
                       "object": t["key"], "cls_name": t["cls_name"], "link": t["link"],
                       "text": f"{t['cls_name']} {t['key']} learned at step {t['learned_step']}"
                               + (" (late)" if cat == "late" else " (after flickering)" if cat == "flicker" else "")})
        elif cat == "never":
            ev.append({"step": steps[-1], "kind": "never_learned", "object": t["key"], "cls_name": t["cls_name"],
                       "link": t["link"], "text": f"{t['cls_name']} {t['key']} never learned "
                                                  f"(max recall {t['max_recall']})"})
        elif cat == "forgotten":
            lost = next((x["step"] for x in reversed(t["series"]) if x["recall"] is not None and x["recall"] >= 0.5), None)
            nxt = next((x["step"] for x in t["series"] if lost is not None and x["step"] > lost), None)
            ev.append({"step": nxt or steps[-1], "kind": "forgotten", "object": t["key"], "cls_name": t["cls_name"],
                       "link": t["link"], "text": f"{t['cls_name']} {t['key']} lost after step {lost}"})
    for s in site_rows:
        if not s["notable"]:
            continue
        name = f"FP {s['cls_name']} site #{s['id']} ({s['seq']}, {len(s['frames'])} frames)"
        if s["first_step"] != s0:
            ev.append({"step": s["first_step"], "kind": "fp_appeared", "site": s["id"], "cls_name": s["cls_name"],
                       "link": s["link"], "text": f"{name} appeared at step {s['first_step']}"})
        if s["last_step"] != steps[-1]:
            nxt = next((k for k in steps if k > s["last_step"]), s["last_step"])
            ev.append({"step": nxt, "kind": "fp_disappeared", "site": s["id"], "cls_name": s["cls_name"],
                       "link": s["link"], "text": f"{name} gone from step {nxt}"})
    order = {"learned": 0, "fp_appeared": 1, "fp_disappeared": 2, "forgotten": 3, "never_learned": 4}
    ev.sort(key=lambda e: (e["step"], order.get(e["kind"], 9), e.get("object") or "", e.get("site") or 0))
    return ev
