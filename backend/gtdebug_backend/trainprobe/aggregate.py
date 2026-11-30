"""Per-step summary of one probe bundle: one pass over its frames (stdlib; cached by the extension).

Matching is the workbench's own (``analysis.match_cached``: greedy centre distance per class, ``dist_thr`` /
``score_thr``), so the numbers equal what the Overview tab shows for that bundle.

Per step:
  counts      gt (non-ignored), tp, fp, fn, below; precision, recall
  per_class   gt / tp / fn / fp / recall / precision per class name
  box         TP centre error (mean, median, p90) and mean TP score
  slots       detections above threshold per slot group kind (learned / memory / radar) as TP / FP, distinct slots,
              share of TPs coming from memory slots
  contrib     per-sensor-group share of the TP slots' last-layer cross-attention update: exact ``q.layer.contrib``
              (explain frames; "measured") or normalised ``q.layer.sensor_norm`` (detailed level; "hypothesis");
              ``None`` when the probe level has neither
and per frame the records the object evolution needs (GT statuses; FPs in world coordinates via ``ego_pose``).

W30: ``step_summary`` reads through the derived disk tier (producer ``trainprobe.step_summary``,
resources/persist.py; key = the bundle's file signature (studies.runner.run_signature) + parameters + code version);
the extension's RAM cache (``trainprobe.steps``) sits in front of it.
"""
from __future__ import annotations

import math
from typing import Any

from ..analysis import match_cached
from ..explain.common import map_groups
from ..hypotheses import Params
from ..matching import FN, FP, TP
from ..resources import persist as PS
from ..store import NotFound, Run, SchemaError

AGG_VERSION = "trainprobe-agg-1.0.0"
P_STEPS = PS.producer("trainprobe.step_summary", AGG_VERSION,
                      ("gtdebug_backend.trainprobe.aggregate", "gtdebug_backend.analysis", "gtdebug_backend.matching",
                       "gtdebug_backend.explain.common", "gtdebug_backend.hypotheses"),
                      ram_caches=("trainprobe.steps",), description="per-step summary of a training-probe bundle")


def r(x: float | None, nd: int = 4) -> float | None:
    return None if x is None or not math.isfinite(x) else round(float(x), nd)


def track_key(seq: str, g: dict) -> str:
    t = g.get("track_id")
    return f"{seq}/t{int(t)}" if isinstance(t, int) and t >= 0 else f"{seq}/g{int(g['id'])}"


def to_world(pose: Any, x: float, y: float) -> tuple[float, float]:
    """``ego_pose`` is world_from_ego (4x4); identity / missing -> ego coordinates."""
    try:
        return (pose[0][0] * x + pose[0][1] * y + pose[0][3], pose[1][0] * x + pose[1][1] * y + pose[1][3])
    except (TypeError, IndexError):
        return (x, y)


def _quantile(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * (len(s) - 1) + 0.5))]


def _contrib_vec(run: Run, seq: str, index: int, names: set[str]) -> tuple[Any, str] | tuple[None, None]:
    if "q.layer.contrib" in names:
        t = run.tensor(seq, index, "q.layer.contrib")
        if t is not None and len(t.shape) == 3:
            return t, "q.layer.contrib"
    if "q.layer.sensor_norm" in names:
        t, P = run.point_tensor(seq, index, "q.layer.sensor_norm")
        if t is not None and P == 1:
            return t, "q.layer.sensor_norm"
    return None, None


def step_summary(run: Run, p: Params, *, max_norm_frames: int = 8) -> dict:
    """Summary + per-frame records of one probe bundle (disk tier -> compute)."""
    if PS.tier() is None:
        return _step_summary(run, p, max_norm_frames=max_norm_frames)
    from ..studies.runner import run_signature
    key = PS.content_key(P_STEPS, run_signature(run), [list(p.key()), max_norm_frames])
    val, _tier = PS.through_json(P_STEPS, key, lambda: _step_summary(run, p, max_norm_frames=max_norm_frames),
                                 runs=[run.key], desc="trainprobe step summary")
    return val


def _step_summary(run: Run, p: Params, *, max_norm_frames: int = 8) -> dict:
    classes = run.classes
    per_cls = {c: {"gt": 0, "tp": 0, "fn": 0, "fp": 0} for c in classes}
    tot = {"gt": 0, "tp": 0, "fp": 0, "fn": 0, "below": 0, "frames": 0}
    errs: list[float] = []
    tp_scores: list[float] = []
    slots: dict[str, dict[str, int]] = {}
    used_slots: set[tuple[str, int, int]] = set()
    groups = map_groups(run)
    gkeys = sorted(set(groups))
    c_sum = {g: 0.0 for g in gkeys}
    c_n, c_frames, c_src = 0, 0, None
    norm_frames = 0
    frames: dict[str, dict] = {}
    from ..guard import pace
    for seq, idxs in run.seq_frames.items():
        for index in idxs:
            pace(frames=f"{seq}#{index}")   # W31: deadline / cancel / pause between frames
            try:
                fr = run.frame(seq, index)
            except (NotFound, SchemaError):
                continue
            tot["frames"] += 1
            m = match_cached(run, seq, index, p.dist_thr, p.score_thr)
            gts, dets = fr.get("gt") or [], fr.get("detections") or []
            pose = fr.get("ego_pose")
            grec, fprec = [], []
            for gi, g in enumerate(gts):
                st = m.gt_status[gi]
                if st not in (TP, FN):
                    continue
                cname = classes[g["cls"]] if 0 <= g["cls"] < len(classes) else str(g["cls"])
                per_cls[cname]["gt"] += 1
                tot["gt"] += 1
                rec = {"id": int(g["id"]), "track": track_key(seq, g), "cls": int(g["cls"]), "status": st,
                       "dist_ego": r(math.hypot(g["center"][0], g["center"][1]), 1)}
                if st == TP:
                    di = m.gt_det[gi]
                    d = dets[di]
                    per_cls[cname]["tp"] += 1
                    tot["tp"] += 1
                    err = m.det_dist[di]
                    if err is not None:
                        errs.append(err)
                    tp_scores.append(float(d["score"]))
                    rec.update(det=int(d["id"]), score=r(d["score"]), err=r(err, 3), slot=int(d["query"]),
                               slot_kind=run.slot_kind(int(d["query"])))
                else:
                    per_cls[cname]["fn"] += 1
                    tot["fn"] += 1
                grec.append(rec)
            for di, d in enumerate(dets):
                st = m.det_status[di]
                if st not in (TP, FP):
                    if st == "BELOW":
                        tot["below"] += 1
                    continue
                kind = run.slot_kind(int(d["query"]))
                slots.setdefault(kind, {"tp": 0, "fp": 0})["tp" if st == TP else "fp"] += 1
                used_slots.add((seq, index, int(d["query"])))
                if st == FP:
                    cname = classes[d["cls"]] if 0 <= d["cls"] < len(classes) else str(d["cls"])
                    per_cls[cname]["fp"] += 1
                    tot["fp"] += 1
                    wx, wy = to_world(pose, d["center"][0], d["center"][1])
                    near_other = any(g["cls"] != d["cls"] and math.hypot(g["center"][0] - d["center"][0],
                                                                         g["center"][1] - d["center"][1]) < p.dist_thr
                                     for g in gts)
                    fprec.append({"det": int(d["id"]), "cls": int(d["cls"]), "score": r(d["score"]),
                                  "x": r(wx, 2), "y": r(wy, 2), "ex": r(d["center"][0], 2), "ey": r(d["center"][1], 2),
                                  "slot": int(d["query"]), "slot_kind": kind, "class_confusion": near_other})
            frames[f"{seq}/{index}"] = {"seq": seq, "index": index, "gt": grec, "fp": fprec}
            # contributions of the TP slots (exact on explain frames; norm shares on a few detailed frames)
            if groups and any(x["status"] == TP for x in grec):
                try:
                    names = set(run.idx(seq, index)["tensors"])
                except (NotFound, SchemaError):
                    names = set()
                if "q.layer.contrib" not in names and norm_frames >= max_norm_frames:
                    names.discard("q.layer.sensor_norm")
                t, src = _contrib_vec(run, seq, index, names)
                if t is not None and src is not None and t.shape[-1] == len(groups):
                    if src == "q.layer.sensor_norm":
                        norm_frames += 1
                    if c_src is None or src == "q.layer.contrib":
                        if c_src != src:  # exact contributions win over norm shares
                            c_sum, c_n, c_frames = {g: 0.0 for g in gkeys}, 0, 0
                        c_src = src
                        L = t.shape[0]
                        for x in grec:
                            if x["status"] != TP or x["slot"] >= t.shape[1]:
                                continue
                            row = t.block(L - 1, x["slot"])
                            gs = {g: 0.0 for g in gkeys}
                            for v, g in zip(row, groups, strict=False):
                                gs[g] += max(0.0, float(v))
                            s = sum(gs.values())
                            if s <= 0:
                                continue
                            for g in gkeys:
                                c_sum[g] += gs[g] / s
                            c_n += 1
                        c_frames += 1
    gt, tp, fp = tot["gt"], tot["tp"], tot["fp"]
    pc = {}
    for c, v in per_cls.items():
        if v["gt"] or v["fp"]:
            pc[c] = {**v, "recall": r(v["tp"] / v["gt"]) if v["gt"] else None,
                     "precision": r(v["tp"] / (v["tp"] + v["fp"])) if v["tp"] + v["fp"] else None}
    mem_tp = (slots.get("memory") or {}).get("tp", 0)
    summary = {
        **tot, "recall": r(tp / gt) if gt else None, "precision": r(tp / (tp + fp)) if tp + fp else None,
        "fp_per_frame": r(fp / tot["frames"]) if tot["frames"] else None,
        "per_class": pc,
        "box": {"err_mean": r(sum(errs) / len(errs), 3) if errs else None, "err_median": r(_quantile(errs, 0.5), 3),
                "err_p90": r(_quantile(errs, 0.9), 3),
                "score_mean": r(sum(tp_scores) / len(tp_scores)) if tp_scores else None},
        "slots": {"by_kind": slots, "distinct_per_frame": r(len(used_slots) / tot["frames"], 2) if tot["frames"] else None,
                  "memory_tp_share": r(mem_tp / tp) if tp else None},
        "contrib": ({"source": c_src, "kind": "measured" if c_src == "q.layer.contrib" else "hypothesis",
                     "frames": c_frames, "n": c_n, "shares": {g: r(c_sum[g] / c_n) for g in gkeys}}
                    if c_n else None),
    }
    return {"version": AGG_VERSION, "run": run.key, "summary": summary, "frames": frames}
