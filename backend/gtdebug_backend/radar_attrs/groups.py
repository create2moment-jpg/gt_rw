"""Context groups of the radar boxes of one frame: which boxes are real, which are suspected false, which are background.

With ground truth (matching.match_frame, the workbench's own TP / FP): ``TP:<class>`` (detections matched to a GT box),
``FP:<class>`` (unmatched detections above the score threshold), ``FN:<class>`` (GT boxes nobody found; the GT box is used)
and ``bg`` (points outside every box near the road). Without ground truth: ``selection`` (the detections of the chosen
items: sequence, frame range, optional track id), ``other`` (the remaining detections above the threshold) and ``bg``.
A group selector is a full id (``FP:pedestrian``) or a status prefix (``FP`` = every FP class).
"""
from __future__ import annotations

from typing import Any

BG = "bg"
STATUS_ORDER = ("TP", "FP", "FN", "selection", "other", BG)


def class_name(classes: list[str], cls: int) -> str:
    return classes[cls] if 0 <= cls < len(classes) else f"class{cls}"


def group_matches(selector: str, gid: str) -> bool:
    """``FP`` matches ``FP:pedestrian``; a full id matches itself only."""
    return gid == selector or gid.startswith(selector + ":")


def group_sort_key(gid: str) -> tuple[int, str]:
    head = gid.split(":", 1)[0]
    return (STATUS_ORDER.index(head) if head in STATUS_ORDER else len(STATUS_ORDER), gid)


def normalize_selection(items: Any) -> list[dict]:
    """Selection items {seq, start_index, end_index, track_id?} from a request body; bad entries are dropped."""
    out = []
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict) or not isinstance(it.get("seq"), str):
            continue
        try:
            a = int(it.get("start_index", 0))
            b = int(it.get("end_index", a))
            t = it.get("track_id")
            out.append({"seq": it["seq"], "start_index": a, "end_index": b, "track_id": None if t in (None, "") else int(t)})
        except (TypeError, ValueError, OverflowError):   # OverflowError: int(inf)
            continue
    return out[:500]


def _selected(sel: list[dict], seq: str, index: int, det: dict) -> bool:
    return any(s["seq"] == seq and s["start_index"] <= index <= s["end_index"]
               and (s["track_id"] is None or det.get("track_id") == s["track_id"]) for s in sel)


def frame_boxes(run: Any, seq: str, index: int, dist_thr: float, score_thr: float, selection: list[dict]) -> list[dict]:
    """[{group, kind det|gt, box, id, track_id, cls_name}] of one frame (boxes below the score threshold are dropped)."""
    from ..analysis import match_cached
    fr = run.frame(seq, index)
    gts, dets = fr.get("gt") or [], fr.get("detections") or []
    classes = run.classes
    out: list[dict] = []

    def add(group: str, kind: str, b: dict) -> None:
        out.append({"group": group, "kind": kind, "box": b, "id": b.get("id"), "track_id": b.get("track_id"),
                    "cls_name": class_name(classes, int(b.get("cls", -1)))})

    if gts:
        m = match_cached(run, seq, index, dist_thr, score_thr)
        for di, d in enumerate(dets):
            st = m.det_status[di]
            if st in ("TP", "FP"):
                add(f"{st}:{class_name(classes, int(d['cls']))}", "det", d)
        for gi, g in enumerate(gts):
            if m.gt_status[gi] == "FN":
                add(f"FN:{class_name(classes, int(g['cls']))}", "gt", g)
        return out
    for d in dets:
        if d.get("score", 0.0) >= score_thr:
            add("selection" if _selected(selection, seq, index, d) else "other", "det", d)
    return out
