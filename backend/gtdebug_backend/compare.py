"""Compare two runs on the same frame.

Only detections with score >= score_thr take part. A-B pairs are formed greedily by ascending
BEV centre distance (same class, distance < dist_thr). change:
- improved: A FP -> B TP;  regressed: A TP -> B FP;  same_fp: both FP;
- same_tp: both TP on the same GT;  moved: both TP but on different GTs.
GT boxes of A and B are paired by `id` when both frames have identical GT id lists, otherwise
by `track_id` (ignore boxes skipped); gt_changes lists only GTs whose status differs.
"""
from __future__ import annotations

import math

from .analysis import analyze_frame
from .hypotheses import Params
from .matching import FP, TP
from .store import NotFound, Run


def _r(x):
    return None if x is None else round(float(x), 4)


def compare_frame(ra: Run, rb: Run, seq: str, index: int, p: Params) -> dict:
    fa, fb = ra.frame(seq, index), rb.frame(seq, index)
    aa, ab = analyze_frame(ra, seq, index, p), analyze_frame(rb, seq, index, p)
    da = [(d, s) for d, s in zip(fa["detections"], aa["det"]) if s["status"] in (TP, FP)]
    db = [(d, s) for d, s in zip(fb["detections"], ab["det"]) if s["status"] in (TP, FP)]
    cand = []
    for i, (d1, _) in enumerate(da):
        for j, (d2, _) in enumerate(db):
            if d1["cls"] != d2["cls"]:
                continue
            dist = math.hypot(d1["center"][0] - d2["center"][0], d1["center"][1] - d2["center"][1])
            if dist < p.dist_thr:
                cand.append((dist, i, j))
    cand.sort()
    used_a, used_b = set(), set()
    pairs = []
    for dist, i, j in cand:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        (d1, s1), (d2, s2) = da[i], db[j]
        if s1["status"] == FP and s2["status"] == TP:
            change = "improved"
        elif s1["status"] == TP and s2["status"] == FP:
            change = "regressed"
        elif s1["status"] == FP:
            change = "same_fp"
        else:
            change = "same_tp" if _gt_key(fa, s1["gt_id"]) == _gt_key(fb, s2["gt_id"]) else "moved"
        pairs.append({"a": d1["id"], "b": d2["id"], "change": change, "dist": _r(dist),
                      "a_status": s1["status"], "b_status": s2["status"],
                      "a_score": _r(d1["score"]), "b_score": _r(d2["score"]),
                      "a_gt_id": s1["gt_id"] if s1["matched"] else None,
                      "b_gt_id": s2["gt_id"] if s2["matched"] else None, "cls": d1["cls"]})
    pairs.sort(key=lambda x: (x["a"], x["b"]))

    def lone(lst, used):
        return [{"id": d["id"], "status": s["status"], "cls": d["cls"], "score": _r(d["score"]),
                 "center": d["center"], "gt_id": s["gt_id"] if s["matched"] else None,
                 "hypotheses": [h["code"] for h in s["hypotheses"]]}
                for k, (d, s) in enumerate(lst) if k not in used]

    ga = {g["id"]: (g, s) for g, s in zip(fa["gt"], aa["gt"])}
    gb = {g["id"]: (g, s) for g, s in zip(fb["gt"], ab["gt"])}
    by_id = [g["id"] for g in fa["gt"]] == [g["id"] for g in fb["gt"]]
    if not by_id:
        tb = {g["track_id"]: g["id"] for g in fb["gt"] if g.get("track_id", -1) >= 0 and not g.get("ignore")}
    gt_changes = []
    for gid, (g, s) in ga.items():
        if g.get("ignore"):
            continue
        if by_id:
            other = gb.get(gid)
        else:
            other = gb.get(tb.get(g.get("track_id", -1), None)) if g.get("track_id", -1) >= 0 else None
        b_status = other[1]["status"] if other else None
        if b_status != s["status"]:
            gt_changes.append({"gt_id": gid, "track_id": g.get("track_id", -1), "cls": g["cls"],
                               "a_status": s["status"], "b_status": b_status,
                               "a_det_id": s["det_id"], "b_det_id": other[1]["det_id"] if other else None})
    counts = {}
    for pr in pairs:
        counts[pr["change"]] = counts.get(pr["change"], 0) + 1
    return {"run_a": ra.key, "run_b": rb.key, "seq_id": seq, "index": index,
            "params": aa["params"], "gt_paired_by": "id" if by_id else "track_id",
            "pairs": pairs, "only_a": lone(da, used_a), "only_b": lone(db, used_b),
            "gt_changes": gt_changes, "counts": counts,
            "a_counts": aa["counts"], "b_counts": ab["counts"]}


def _gt_key(frame: dict, gt_id):
    for g in frame["gt"]:
        if g["id"] == gt_id:
            return g.get("track_id", -1) if g.get("track_id", -1) >= 0 else ("id", gt_id)
    return None


def comparable_runs(store, run: Run) -> list[dict]:
    """The runs that share frames (sequence id + frame index) with ``run``: same task first, then most shared frames."""
    mine = {seq: set(frames) for seq, frames in run.seq_frames.items()}
    out = []
    for row in store.list_runs():
        if row.get("error") or row["run_id"] == run.key:
            continue
        theirs = store.get(row["run_id"]).seq_frames
        shared = {seq: len(mine[seq].intersection(theirs[seq])) for seq in mine if seq in theirs}
        shared = {seq: n for seq, n in shared.items() if n}
        if shared:
            out.append({"run_id": row["run_id"], "config_name": row["config_name"], "sequences": sorted(shared),
                        "frames": sum(shared.values()), "same_task": row["task_id"] == run.profile["task_id"]})
    return sorted(out, key=lambda r: (not r["same_task"], -r["frames"], r["run_id"]))


def check_same_frames(ra: Run, rb: Run, seq: str, index: int) -> None:
    for r in (ra, rb):
        if seq not in r.seq_frames or index not in r.seq_frames[seq]:
            raise NotFound(f"run {r.key!r} has no frame {seq}/{index}")
