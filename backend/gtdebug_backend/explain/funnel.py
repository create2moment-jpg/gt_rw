"""Scoring and the output funnel: N slots -> score threshold -> top-k -> output, plus memory keep (design 2.1)."""
from __future__ import annotations

from .common import XF, logit, r


def _ranks(scores: list) -> list[int]:
    order = sorted(range(len(scores)), key=lambda n: (-scores[n], n))
    rank = [0] * len(scores)
    for i, n in enumerate(order):
        rank[n] = i
    return rank


def slot_scores(xf: XF) -> tuple[list | None, str]:
    """Final score per slot and its source ('q.layer.score' or 'detections')."""
    s = xf.final_scores()
    if s is not None:
        return s, "q.layer.score"
    if xf.fr["detections"]:
        out = [None] * xf.N
        for d in xf.fr["detections"]:
            out[d["query"]] = d["score"]
        return out, "detections"
    return None, "none"


def output_stage(xf: XF, slot: int) -> dict:
    """Rank, top-k keep, margins to the cuts and the class margin for one slot."""
    thr = xf.score_thr()
    K = len(xf.fr["detections"]) or None
    mk = xf.meta.get("max_detections")
    det = xf.det_by_slot.get(slot)
    out = {"slot": slot, "detection_id": det["id"] if det else None, "score_threshold": thr,
           "model_score_threshold": xf.meta.get("score_threshold"), "k": mk or K}
    scores, src = slot_scores(xf)
    score = det["score"] if det else (scores[slot] if scores and scores[slot] is not None else None)
    out["score"] = r(score)
    out["score_source"] = src
    if xf.has("post.rank"):
        out["rank"] = int(xf.at("post.rank", slot))
        out["rank_source"] = "post.rank"
        out["topk_keep"] = bool(xf.at("post.topk_keep", slot)) if xf.has("post.topk_keep") else None
        oi = xf.at("post.out_index", slot)
        out["out_index"] = int(oi) if oi is not None else None
        stk = xf.at("post.score_thr_keep", slot)
        out["score_thr_keep"] = bool(stk) if stk is not None else None
    elif scores is not None and src == "q.layer.score":
        out["rank"] = _ranks(scores)[slot]
        out["rank_source"] = "computed from q.layer.score"
        out["topk_keep"] = det is not None
    else:
        out["rank"] = det["id"] if det else None
        out["rank_source"] = "detection order (no tensors)"
        out["topk_keep"] = det is not None
    k = out["k"]
    if out.get("rank") is not None and k:
        out["rank_margin_to_k"] = int(k) - 1 - int(out["rank"])  # >= 0 inside the top-k
    if score is not None:
        out["logit"] = r(logit(score))
        out["logit_margin_to_thr"] = r(logit(score) - logit(thr))
        if scores is not None and k and src == "q.layer.score":
            srt = sorted((s for s in scores if s is not None), reverse=True)
            if len(srt) > int(k):
                cut = srt[int(k) - 1]
                nxt = srt[int(k)]
                out["topk_cut_score"] = r(cut)
                out["first_cut_score"] = r(nxt)
                out["logit_margin_to_topk_cut"] = r(logit(score) - logit(nxt))
    lg = xf.block("q.layer.logits", xf.L - 1, slot) if xf.has("q.layer.logits") else None
    if lg:
        srt = sorted(((v, k_) for k_, v in enumerate(lg)), reverse=True)
        out["logits"] = [r(v) for v in lg]
        out["top_class"] = srt[0][1]
        out["second_class"] = srt[1][1] if len(srt) > 1 else None
        out["class_margin"] = r(srt[0][0] - srt[1][0]) if len(srt) > 1 else None
        out["logit_source"] = "q.layer.logits"
    return out


def frame_funnel(xf: XF) -> dict:
    """Frame-level funnel and memory keep, by slot group."""
    thr = xf.score_thr()
    scores, src = slot_scores(xf)
    dets = xf.fr["detections"]
    gid = [None] * xf.N
    for g in xf.run.profile["slot_groups"]:
        for n in range(g["start"], g["start"] + g["count"]):
            if n < xf.N:
                gid[n] = g["id"]

    def by_group(pred):
        c: dict = {}
        for n in range(xf.N):
            if pred(n):
                c[gid[n]] = c.get(gid[n], 0) + 1
        return c

    above = (lambda n: scores[n] is not None and scores[n] >= thr) if scores else (lambda n: False)
    if xf.has("post.topk_keep"):
        tk = xf.t("post.topk_keep").data
        topk = lambda n: bool(tk[n])  # noqa: E731
        topk_src = "post.topk_keep"
    else:
        slots = {d["query"] for d in dets}
        topk = lambda n: n in slots  # noqa: E731
        topk_src = "decoded detections"
    out_slots = {d["query"] for d in dets}
    stages = [
        {"stage": "slots", "label": f"all {xf.N} decoder slots", "n": xf.N, "by_group": by_group(lambda n: True)},
        {"stage": "topk", "label": "top-k (decoded)", "n": sum(1 for n in range(xf.N) if topk(n)),
         "by_group": by_group(topk), "source": topk_src},
        {"stage": "output", "label": "output detections", "n": len(dets), "by_group": by_group(lambda n: n in out_slots)},
        {"stage": "above_thr", "label": f"output with score >= {thr}", "n": sum(1 for d in dets if d["score"] >= thr),
         "by_group": by_group(lambda n: n in out_slots and above(n))},
    ]
    counts = xf.ana["counts"]
    st = {"tp": counts.get("tp"), "fp": counts.get("fp"), "fn": counts.get("fn")} if xf.has_gt else None
    mem = {"available": False}
    mss = xf.fr.get("memory_selected_slots")
    if xf.run.temporal and mss is not None:
        kept = set(mss)
        mem = {"available": True, "kept": len(kept), "memory_size": xf.run.num_memory,
               "kept_by_group": by_group(lambda n: n in kept), "source": "memory_selected_slots"}
        if xf.has("mem.kept_by_boost"):
            kb = xf.t("mem.kept_by_boost").data
            boosted = [n for n in range(xf.N) if kb[n]]
            mem["kept_by_boost"] = len(boosted)
            mem["kept_by_boost_slots"] = boosted[:200]
            fp_kept = [n for n in boosted if xf.status_of_slot(n) == "FP"]
            mem["kept_by_boost_fp_now"] = len(fp_kept)
            mem["boost_source"] = "mem.kept_by_boost"
        if xf.has("mem.boosted_score"):
            bs = xf.t("mem.boosted_score").data
            cut = sorted((bs[n] for n in kept), reverse=False)[0] if kept else None
            mem["boosted_cut"] = r(cut)
        if xf.has("trk.decision"):
            dec = xf.t("trk.decision").data
            names = ["none", "birth", "continue", "miss", "kill"]
            mem["track_decisions"] = {names[k] if k < len(names) else str(k): sum(1 for v in dec if v == k)
                                      for k in sorted(set(int(v) for v in dec))}
    # detections nearest the cuts
    near_thr = sorted((d for d in dets), key=lambda d: abs(logit(d["score"]) - logit(thr)))[:8]
    edge = [{"det_id": d["id"], "slot": d["query"], "score": r(d["score"]), "status": xf.ana_by_det[d["id"]]["status"],
             "logit_margin_to_thr": r(logit(d["score"]) - logit(thr))} for d in near_thr]
    hist = None
    if scores is not None and src == "q.layer.score":
        hist = {}
        for g in xf.run.profile["slot_groups"]:
            vals = [scores[n] for n in range(g["start"], min(xf.N, g["start"] + g["count"]))]
            bins = [0] * 20
            for v in vals:
                bins[min(19, max(0, int(v * 20)))] += 1
            hist[g["id"]] = bins
    return {"seq_id": xf.seq, "index": xf.index, "score_threshold": thr, "score_source": src,
            "model_score_threshold": xf.meta.get("score_threshold"), "k": xf.meta.get("max_detections") or len(dets),
            "stages": stages, "status_counts": st, "memory": mem, "near_threshold": edge,
            "score_hist_by_group": hist, "hist_edges": [i / 20 for i in range(21)],
            "measured": xf.has("post.rank"), "needs": None if xf.has("post.rank") else "explain_topk"}
