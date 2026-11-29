"""Self-attention studies (q.layer.attn_topk_idx / attn_topk_w, head-averaged top-K)."""
from __future__ import annotations

import math

from ..matching import FP, TP
from .core import Skip, finding, sev_from, study
from .stats import describe, entropy, mean, ratio, rnd

C = "attention"
REQ = ("self_attention",)


def _att(ctx):
    a = ctx.attention()
    if not a:
        raise Skip("no self-attention captured for kept detections")
    return a


@study("sa.dup_mutual_attention", "Do duplicate pairs attend to each other?", C, requires=REQ,
       how="For each duplicate pair (same class within the duplicate distance), whether each slot has the other in "
           "its last-layer top-K. Duplicates that do NOT attend to each other cannot suppress each other (no NMS, "
           "FM-D02); missing memory type embedding makes learned/memory copies look alike (FM-Q05, F-46).",
       next="Self-attention tab on the examples; see du.slot_pairs.", refs=("FM-Q05", "F-46", "FM-D02", "FM-T05"))
def dup_mutual(ctx, p):
    """Mutual attention within duplicate pairs."""
    a = _att(ctx)
    by = {(r["seq"], r["index"], r["id"]): r for r in ctx.above()}
    pairs = []
    seen = set()
    for r in ctx.above():
        for o in r["dup_with"]:
            key = (r["seq"], r["index"], min(r["id"], o), max(r["id"], o))
            if key in seen:
                continue
            seen.add(key)
            ro = by.get((r["seq"], r["index"], o))
            if ro is None:
                continue
            ta, tb = a.get((r["seq"], r["index"], r["id"])), a.get((r["seq"], r["index"], o))
            if not ta or not tb:
                continue
            ab = any(s == ro["slot"] for s, _ in ta["topk"])
            ba = any(s == r["slot"] for s, _ in tb["topk"])
            pairs.append((r, ro, ab, ba))
    if not pairs:
        return [finding("info", "No duplicate pairs with attention data")]
    none = [x for x in pairs if not x[2] and not x[3]]
    share = len(none) / len(pairs)
    return [finding(sev_from(share, 0.6, 0.3, 0.1), f"{len(none)} of {len(pairs)} duplicate pairs "
                    f"({100 * share:.0f}%) do not attend to each other at the last layer", "correlation",
                    metrics={"pairs": len(pairs), "no_mutual": len(none), "share": rnd(share),
                             "mutual": sum(1 for x in pairs if x[2] and x[3])},
                    examples=[ctx.det_example(r, "attention") for r, *_ in none[:5]], score=share)]


@study("sa.self_weight", "Weight on the own slot", C, requires=REQ,
       how="Head-averaged weight each kept detection puts on itself (when its own slot is in its top-K). Very high "
           "self weight = little exchange with other queries.", next="Compare by slot kind.", refs=("DC-F-09",))
def self_weight(ctx, p):
    """Self-attention weight."""
    a = _att(ctx)
    ws = []
    for r in ctx.above():
        t = a.get((r["seq"], r["index"], r["id"]))
        if t:
            ws.append(sum(w for s, w in t["topk"] if s == r["slot"]))
    return [finding("info", f"Median self weight {describe(ws)['median']:.3f}", evidence={"self_weight": describe(ws)})]


@study("sa.locality", "Spatial locality of attention by layer", C, requires=REQ + ("layer_tensors",),
       how="Mean BEV distance between a kept detection and its top-K partners (weighted), per layer. Local "
           "attention (a few metres) is what duplicate suppression needs.", next="See sa.dup_mutual_attention.",
       refs=("FM-Q05",))
def locality(ctx, p):
    """Weighted partner distance per layer."""
    a = _att(ctx)
    L = None
    acc = None
    for r in ctx.above():
        t = a.get((r["seq"], r["index"], r["id"]))
        if not t:
            continue
        cen = ctx.slot_centers(r["seq"], r["index"])
        if cen is None:
            continue
        if L is None:
            L = len(t["layers"])
            acc = [[] for _ in range(L)]
        for l, layer in enumerate(t["layers"][:L]):
            sw = 0.0
            sd = 0.0
            for s, w in layer:
                if s == r["slot"] or not 0 <= s < len(cen):
                    continue
                sd += w * math.hypot(cen[s][0] - r["x"], cen[s][1] - r["y"])
                sw += w
            if sw > 0:
                acc[l].append(sd / sw)
    if not acc or not acc[0]:
        raise Skip("no attention partners")
    curve = [rnd(mean(x)) for x in acc]
    return [finding("info", "Weighted partner distance per layer: " + " -> ".join(f"{c:.1f}" for c in curve) + " m",
                    metrics={"curve": curve})]


@study("sa.kind_mix", "Attention between slot kinds", C, requires=REQ,
       how="Share of the top-K weight that kept detections of each slot kind give to learned, memory and radar "
           "slots.", next="Learned queries that ignore memory cannot defer to tracks (duplicates, FM-T05).",
       refs=("FM-T05", "F-46"))
def kind_mix(ctx, p):
    """Weight shares by partner kind."""
    a = _att(ctx)
    mix = {}
    for r in ctx.above():
        t = a.get((r["seq"], r["index"], r["id"]))
        if not t:
            continue
        m = mix.setdefault(r["kind"], {})
        for s, w in t["topk"]:
            k = ctx.run.slots.kind(s)
            m[k] = m.get(k, 0.0) + w
    out = {}
    for k, m in mix.items():
        tot = sum(m.values()) or 1
        out[k] = {kk: rnd(v / tot) for kk, v in m.items()}
    return [finding("info", "Attention weight share by partner kind: " +
                    "; ".join(f"{k} -> " + ", ".join(f"{kk} {100 * (v or 0):.0f}%" for kk, v in m.items())
                              for k, m in out.items()), evidence={"mix": out})]


@study("sa.entropy_by_status", "Attention concentration TP vs FP", C, requires=REQ + ("gt",),
       how="Entropy of the last-layer top-K weights for TPs and FPs. A systematic difference is a possible FP "
           "feature (correlation).", next="Combine with score in an FP-rejection experiment.", refs=())
def entropy_status(ctx, p):
    """Top-K weight entropy per status."""
    a = _att(ctx)
    e = {TP: [], FP: []}
    for r in ctx.above():
        t = a.get((r["seq"], r["index"], r["id"]))
        if t and r["status"] in e:
            v = entropy([w for _, w in t["topk"]])
            if v is not None:
                e[r["status"]].append(v)
    if len(e[TP]) < 5 or len(e[FP]) < 5:
        raise Skip("too few TPs/FPs with attention")
    mt, mf = mean(e[TP]), mean(e[FP])
    return [finding("info", f"Top-K weight entropy TP {mt:.2f} vs FP {mf:.2f} nats", "correlation",
                    metrics={"tp": rnd(mt), "fp": rnd(mf)})]


@study("sa.fp_attends_tp", "FPs whose strongest partner is a nearby TP", C, requires=REQ + ("gt",),
       params={"radius_m": 3.0},
       how="FPs whose top-1 partner (excluding self) is a TP detection within radius_m. The FP sees the TP but is "
           "not suppressed — typical for duplicates.", next="Duplicate gating at birth (OPP-17).",
       refs=("FM-T05", "OPP-17", "FM-D02"))
def fp_attends_tp(ctx, p):
    """FP -> TP top-1 attention."""
    a = _att(ctx)
    slot_row = {}
    for r in ctx.above():
        slot_row[(r["seq"], r["index"], r["slot"])] = r
    hits = []
    nfp = 0
    for r in ctx.above():
        if r["status"] != FP:
            continue
        t = a.get((r["seq"], r["index"], r["id"]))
        if not t:
            continue
        nfp += 1
        part = [(s, w) for s, w in t["topk"] if s != r["slot"]]
        if not part:
            continue
        s, w = max(part, key=lambda x: x[1])
        o = slot_row.get((r["seq"], r["index"], s))
        if o is not None and o["status"] == TP and math.hypot(o["x"] - r["x"], o["y"] - r["y"]) <= p["radius_m"]:
            hits.append(r)
    share = ratio(len(hits), nfp) or 0
    return [finding(sev_from(share, 0.3, 0.15, 0.05), f"{len(hits)} of {nfp} FPs attend most to a TP within "
                    f"{p['radius_m']} m", "correlation", metrics={"share": rnd(share)},
                    examples=[ctx.det_example(r, "attention") for r in hits[:5]], score=share)]
