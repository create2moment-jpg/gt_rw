"""Ranked contributing factors for one detection (design section 3, link 11).

Each factor has a weight in [0, 1] and a ``basis``:
  ablation      measured: the score change when the factor's input is removed (x.ablate_score)
  contribution  measured: exact contribution shares / update deltas (q.layer.contrib, *_delta)
  matching      measured: Hungarian assignment and cost terms (m.assign, m.cost)
  tensor        measured: other captured tensors (scores per layer, ranks, memory keep)
  rule          hypothesis: a rule on observations (metric matching, norms, lineage); weights capped at RULE_CAP
Weights are comparable within one trace only. Measured bases come first at equal weight.
"""
from __future__ import annotations

import math

RULE_CAP = 0.5
BASIS_ORDER = {"ablation": 0, "contribution": 1, "matching": 2, "tensor": 3, "rule": 4}
SENSOR_CODES = {"camera": "camera_driven", "lidar": "lidar_driven", "radar": "radar_driven"}
RULE_WEIGHTS = {"class_confusion": 0.42, "ignore_region": 0.45, "background": 0.3, "fov_border": 0.35}


def _f(code, label, weight, basis, summary, evidence=None):
    return {"code": code, "label": label, "weight": round(max(0.0, min(1.0, weight)), 4), "basis": basis,
            "kind": "hypothesis" if basis == "rule" else "measured", "summary": summary, "evidence": evidence or {}}


def _sensor_factors(ev, out):
    base = ev.get("score") or 0.0
    drops = ev.get("drops") or {}
    if drops and base > 0:
        tot = sum(drops.values()) or 1e-9
        for g, d in drops.items():
            if g not in SENSOR_CODES:
                continue
            rel, dom = d / base, d / tot
            w = rel * dom
            out.append(_f(SENSOR_CODES[g], f"{g}-driven", w, "ablation",
                          f"removing {g} drops the score by {d:.3f} ({100 * rel:.0f}% of {base:.3f}); "
                          f"{100 * dom:.0f}% of all sensor-ablation drops",
                          {"drop": round(d, 4), "rel_drop": round(rel, 4), "dominance": round(dom, 4)}))
        return
    gs = ((ev.get("contrib") or {}).get("group_shares") or {}).get("mean")
    if gs:
        pos = {g: max(0.0, v or 0.0) for g, v in gs.items() if g in SENSOR_CODES}
        for g, v in pos.items():
            other = max([x for k, x in pos.items() if k != g] or [0.0])
            out.append(_f(SENSOR_CODES[g], f"{g}-driven", 0.9 * max(0.0, v - other), "contribution",
                          f"{g} maps carry {100 * v:.0f}% of the cross-attention update (next sensor {100 * other:.0f}%)",
                          {"share": round(v, 4), "next_share": round(other, 4)}))
        return
    ne = ev.get("norm_excess")
    if ne:
        for g, v in ne.items():
            if g not in SENSOR_CODES:
                continue
            other = max([x for k, x in ne.items() if k != g and k in SENSOR_CODES] or [0.0])
            out.append(_f(SENSOR_CODES[g], f"{g}-driven", min(RULE_CAP, 0.45 * max(0.0, v - other)), "rule",
                          f"{g} maps hold {100 * v:.0f}% of the sampled-norm excess over the frame median "
                          "(norms are inputs of the fixed sum, not an attribution)",
                          {"norm_excess_share": v}))


def _memory_factor(ev, out):
    org = ev.get("origin") or {}
    if not org.get("is_memory"):
        return
    lin = org.get("lineage") or {}
    boosted = bool(lin.get("boost_recent"))
    lost = bool(lin.get("gt_lost"))
    ab = ev.get("ablation") or {}
    base = ev.get("score") or 0.0
    by = {a["name"]: a for a in ab.get("ablations", []) if a.get("score") is not None} if ab.get("available") else {}
    if "no_prev_query" in by and base > 0:
        rel = max(0.0, (base - by["no_prev_query"]["score"]) / base)
        w = rel * (0.75 + 0.15 * lost + 0.1 * boosted)
        out.append(_f("memory_carryover", "memory carry-over", w, "ablation",
                      f"resetting the slot's previous-frame query drops the score by {100 * rel:.0f}%"
                      + ("; its GT was lost along the lineage" if lost else "")
                      + ("; an ancestor was kept in memory only by the active-track boost" if boosted else ""),
                      {"rel_drop": round(rel, 4), "gt_lost": lost, "kept_by_boost_recent": boosted}))
    elif lost or boosted:
        out.append(_f("memory_carryover", "memory carry-over", min(RULE_CAP, 0.38 + 0.06 * lost + 0.06 * boosted), "rule",
                      "memory slot" + (" whose lineage lost its GT" if lost else "")
                      + (", kept by the active-track boost" if boosted else ""),
                      {"gt_lost": lost, "kept_by_boost_recent": boosted}))


def _near_gt_factors(ev, out, p):
    """duplicate (same-class GT within dist_thr taken by another slot) and localization ((dist_thr, loc_max])."""
    ns = ev.get("nearest_same")
    if not ns or ev.get("status") not in ("FP", "BELOW"):
        return
    d = ns["dist"]
    mt = ev.get("matching") or {}
    mg = mt.get("margin") if mt.get("available") else None
    winner = mt.get("winner_slot") if mt.get("available") else None
    if d is not None and d < p.dist_thr:
        if mt.get("available") and winner is not None and not mt.get("self_won"):
            m = (mg or {}).get("total")
            m = 0.0 if m is None else max(0.0, m)
            w = 0.7 + 0.15 * math.exp(-m)
            aw = ev.get("attn_to_winner")
            out.append(_f("duplicate", "duplicate", w, "matching",
                          f"{d:.2f} m from GT {ns['id']}; Hungarian gave that GT to slot {winner} "
                          f"(cost margin {m:.2f})" + (f"; attention to the winner only {aw:.3f}" if aw is not None else ""),
                          {"gt_id": ns["id"], "dist": d, "winner_slot": winner, "margin": mg, "attn_to_winner": aw}))
        else:
            out.append(_f("duplicate", "duplicate", RULE_CAP * 0.96, "rule",
                          f"{d:.2f} m from same-class GT {ns['id']}, which another detection took in the metric matching",
                          {"gt_id": ns["id"], "dist": d}))
    elif d is not None and d <= p.loc_max:
        if mt.get("available") and winner is not None and not mt.get("self_won") and mg:
            sh = (mg.get("shares") or {}).get("box", 0.0) or 0.0
            out.append(_f("localization", "localisation", 0.5 + 0.35 * sh, "matching",
                          f"{d:.2f} m from GT {ns['id']}; Hungarian preferred slot {winner}: box terms "
                          f"{mg.get('box'):+.2f}, label {mg.get('label'):+.2f}, bias {mg.get('bias'):+.2f}",
                          {"gt_id": ns["id"], "dist": d, "winner_slot": winner, "margin": mg, "box_share": sh}))
        elif mt.get("available") and mt.get("self_won"):
            out.append(_f("localization", "localisation", 0.6, "matching",
                          f"Hungarian assigns GT {ns['id']} to this slot, but the box is {d:.2f} m off (> {p.dist_thr} m)",
                          {"gt_id": ns["id"], "dist": d, "self_won": True}))
        else:
            out.append(_f("localization", "localisation", 0.45, "rule",
                          f"nearest same-class GT {ns['id']} at {d:.2f} m, outside the {p.dist_thr} m match distance",
                          {"gt_id": ns["id"], "dist": d}))


def _late_factor(ev, out):
    ly = ev.get("layers") or {}
    c = ly.get("cross_layer")
    if c is None or c == 0:
        return
    rise = ly.get("rise") or 0.0
    share = ly.get("sattn_share")
    ab = ev.get("ablation") or {}
    by = {a["name"]: a for a in ab.get("ablations", []) if a.get("score") is not None} if ab.get("available") else {}
    base = ev.get("score") or 0.0
    if share is None:
        out.append(_f("late_layer_rise", "late-layer rise", min(RULE_CAP, 0.4 * min(1.0, rise / 0.2)), "tensor",
                      f"crossed the threshold only at layer {c} (+{rise:.2f}); which update drove it is not captured",
                      {"cross_layer": c, "rise": rise}))
        return
    code = "late_selfattn" if share >= 0.5 else "late_crossattn"
    if "no_self_attn" in by and base > 0 and code == "late_selfattn":
        rel = max(0.0, (base - by["no_self_attn"]["score"]) / base)
        out.append(_f(code, "late rise via self-attention", rel * (0.5 + 0.5 * share), "ablation",
                      f"crossed the threshold at layer {c} (+{rise:.2f}); self-attention carries {100 * share:.0f}% of "
                      f"the update there and removing it drops the score by {100 * rel:.0f}%",
                      {"cross_layer": c, "rise": rise, "sattn_share": share, "rel_drop": round(rel, 4)}))
    else:
        s = share if code == "late_selfattn" else 1 - share
        out.append(_f(code, "late rise via " + ("self" if code == "late_selfattn" else "cross") + "-attention",
                      0.75 * s * min(1.0, rise / 0.2), "contribution",
                      f"crossed the threshold at layer {c} (+{rise:.2f}); "
                      f"{'self' if code == 'late_selfattn' else 'cross'}-attention carries {100 * s:.0f}% of that update",
                      {"cross_layer": c, "rise": rise, "sattn_share": share}))


def _edge_factor(ev, out):
    o = ev.get("output") or {}
    m = o.get("logit_margin_to_thr")
    if m is None or m < 0:
        return
    w = 0.85 * math.exp(-m / 0.12)
    rm = o.get("rank_margin_to_k")
    wr = 0.85 * math.exp(-max(0, rm) / 4.0) if rm is not None and rm >= 0 else 0.0
    basis = "tensor" if (o.get("rank_source") == "post.rank" or o.get("score_source") == "q.layer.score") else "rule"
    if max(w, wr) < 0.02:
        return
    if wr > w:
        out.append(_f("topk_edge", "near the output cut", wr, basis,
                      f"rank {o.get('rank')} of k = {o.get('k')}: {rm} places inside the top-k cut",
                      {"rank": o.get("rank"), "k": o.get("k"), "rank_margin": rm}))
    else:
        out.append(_f("topk_edge", "near the output cut", w, basis,
                      f"logit margin {m:+.3f} to the score threshold {o.get('score_threshold')}: a tiny change drops it",
                      {"logit_margin_to_thr": m, "score": o.get("score")}))


def _rule_factors(ev, out, present):
    for h in ev.get("hyps") or []:
        code = h["code"]
        if code in present or code in ("duplicate", "localization", "temporal_carryover", "late_layer_rise"):
            # measured counterparts (or their rule versions) are computed above
            if code == "temporal_carryover" and "memory_carryover" not in present:
                out.append(_f("memory_carryover", "memory carry-over", 0.4, "rule", h.get("label") or code, h.get("evidence")))
            if code == "late_layer_rise" and not any(f["code"].startswith("late") for f in out):
                out.append(_f("late_layer_rise", "late-layer rise", 0.35, "rule", h.get("label") or code, h.get("evidence")))
            continue
        w = RULE_WEIGHTS.get(code, 0.3)
        out.append(_f(code, h.get("label") or code, w, "rule", h.get("label") or code, h.get("evidence")))


def compute_factors(ev: dict, p) -> list[dict]:
    out: list[dict] = []
    _sensor_factors(ev, out)
    _memory_factor(ev, out)
    _near_gt_factors(ev, out, p)
    _late_factor(ev, out)
    _edge_factor(ev, out)
    present = {f["code"] for f in out}
    _rule_factors(ev, out, present)
    # keep the strongest entry per code
    best: dict = {}
    for f in out:
        b = best.get(f["code"])
        if b is None or (f["weight"], -BASIS_ORDER[f["basis"]]) > (b["weight"], -BASIS_ORDER[b["basis"]]):
            best[f["code"]] = f
    ranked = sorted(best.values(), key=lambda f: (-f["weight"], BASIS_ORDER[f["basis"]], f["code"]))
    for i, f in enumerate(ranked):
        f["rank"] = i + 1
    return ranked
