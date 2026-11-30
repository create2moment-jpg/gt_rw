"""Two probe steps compared (stdlib): metric deltas, newly learned / lost GT tracks, FP sites gained / removed, and
the W21 trace diff of one object between the two probe bundles (``explain.diff.trace_diff``, reused by import).

The probe set is identical at every step, so both bundles contain the same frames and GT: the trace diff's
``gt_match`` alignment is exact for GT objects; FPs align geometrically (``nearest_detection`` / ``nearest_slot``).
"""
from __future__ import annotations

from typing import Any

from ..explain.diff import trace_diff
from ..hypotheses import Params
from ..store import Run


def _get(d: dict | None, path: str) -> Any:
    cur: Any = d
    for k in path.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(k)
    return cur


METRICS = ("recall", "precision", "tp", "fp", "fn", "fp_per_frame", "box.err_mean", "box.score_mean",
           "slots.memory_tp_share", "slots.distinct_per_frame")


def _delta(a: Any, b: Any) -> float | None:
    return round(b - a, 4) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else None


def step_diff(a: int, b: int, sum_a: dict, sum_b: dict, track_rows: list[dict], site_rows: list[dict],
              run_a: str, run_b: str, thr: float = 0.5, limit: int = 200) -> dict:
    metrics = [{"key": k, "a": _get(sum_a, k), "b": _get(sum_b, k), "delta": _delta(_get(sum_a, k), _get(sum_b, k))}
               for k in METRICS]
    classes = sorted(set(sum_a.get("per_class") or {}) | set(sum_b.get("per_class") or {}))
    per_class = [{"cls": c, "a": _get(sum_a, f"per_class.{c}.recall"), "b": _get(sum_b, f"per_class.{c}.recall"),
                  "delta": _delta(_get(sum_a, f"per_class.{c}.recall"), _get(sum_b, f"per_class.{c}.recall"))}
                 for c in classes]
    ca, cb = (sum_a.get("contrib") or {}).get("shares") or {}, (sum_b.get("contrib") or {}).get("shares") or {}
    contrib = [{"group": g, "a": ca.get(g), "b": cb.get(g), "delta": _delta(ca.get(g), cb.get(g))}
               for g in sorted(set(ca) | set(cb))]
    learned, lost = [], []
    for t in track_rows:
        sa = next((x for x in t["series"] if x["step"] == a), None)
        sb = next((x for x in t["series"] if x["step"] == b), None)
        if not sa or not sb or sa["recall"] is None or sb["recall"] is None:
            continue
        ra, rb = sa["recall"], sb["recall"]
        row = {"key": t["key"], "cls_name": t["cls_name"], "recall_a": ra, "recall_b": rb, "score_a": sa["score"],
               "score_b": sb["score"], "category": t["category"], "trace": _gt_target(t, a, b, ra, rb, run_a, run_b)}
        if ra < thr <= rb:
            learned.append(row)
        elif rb < thr <= ra:
            lost.append(row)
    gained, removed = [], []
    for s in site_rows:
        if not s["notable"]:
            continue
        ia, ib = a in s["present"], b in s["present"]
        if ia == ib:
            continue
        row = {"site": s["id"], "cls_name": s["cls_name"], "seq": s["seq"], "frames": len(s["frames"]),
               "max_score": s["max_score"], "category": s["category"],
               "trace": _fp_target(s, b if ib else a, run_b if ib else run_a, run_a if ib else run_b)}
        (gained if ib else removed).append(row)
    return {"a": a, "b": b, "run_a": run_a, "run_b": run_b, "metrics": metrics, "per_class": per_class,
            "contrib": contrib, "learned": learned[:limit], "lost": lost[:limit], "fp_gained": gained[:limit],
            "fp_removed": removed[:limit],
            "counts": {"learned": len(learned), "lost": len(lost), "fp_gained": len(gained), "fp_removed": len(removed)}}


def _gt_target(t: dict, a: int, b: int, ra: float, rb: float, run_a: str, run_b: str) -> dict | None:
    """Trace-diff target for a GT track: run A = the step where it is detected (the explained side), B = the other."""
    link = t.get("link")
    if not link:
        return None
    gt = link["gt"]
    first_a = rb <= ra
    return {"run_a": run_a if first_a else run_b, "run_b": run_b if first_a else run_a, "seq": link["seq"],
            "frame": link["frame"], "gt": gt}


def _fp_target(s: dict, step: int, run_with: str, run_without: str) -> dict | None:
    """Trace-diff target for an FP site: run A = the step where the FP exists (its detection), B = the other."""
    ex = (s.get("examples") or {}).get(str(step))
    if not ex:
        return None
    return {"run_a": run_with, "run_b": run_without, "seq": s["seq"], "frame": ex["frame"], "det": ex["det"]}


def trace(run_a: Run, run_b: Run, seq: str, index: int, p: Params, *, det: int | None = None, gt: int | None = None,
          slot: int | None = None, b_det: int | None = None, radius: float | None = None,
          workspace_root: str | None = None) -> dict:
    return trace_diff(run_a, run_b, seq, index, p, det=det, slot=slot, gt=gt, b_det=b_det, radius=radius,
                      workspace_root=workspace_root)
