"""Query / slot statistics studies."""
from __future__ import annotations

import math

from ..matching import FN, FP, TP
from .core import Skip, finding, sev_from, study
from .stats import describe, gini, pearson, ratio, rnd

C = "query_slots"


@study("qs.slot_kind_share", "Detections and TPs per slot kind", C,
       how="Share of above-threshold detections (and TPs when GT exists) per slot group kind. In the GT model most "
           "confirmed objects should come from memory once tracks exist.",
       next="If learned slots dominate late in sequences, tracks are not carried (check tt.end_reasons).",
       refs=("F-46", "DC-Q-05"))
def slot_kind_share(ctx, p):
    """Which slot kinds produce the detections."""
    rows = ctx.above()
    if not rows:
        raise Skip("no detection above the score threshold")
    kinds = {}
    for r in rows:
        k = kinds.setdefault(r["kind"], {"det": 0, "tp": 0, "fp": 0})
        k["det"] += 1
        if r["status"] == TP:
            k["tp"] += 1
        elif r["status"] == FP:
            k["fp"] += 1
    n = len(rows)
    table = {k: {"det": v["det"], "share": ratio(v["det"], n),
                 "precision": ratio(v["tp"], v["tp"] + v["fp"]) if ctx.has_gt() else None} for k, v in kinds.items()}
    out = [finding("info", "Detections per slot kind: " + ", ".join(f"{k} {100 * (t['share'] or 0):.0f}%"
                                                                     for k, t in sorted(table.items())),
                   metrics={"n": n}, evidence={"kinds": table})]
    if ctx.has_gt() and len(table) > 1:
        precs = {k: t["precision"] for k, t in table.items() if t["precision"] is not None and kinds[k]["det"] >= 10}
        if len(precs) >= 2:
            lo_k = min(precs, key=precs.get)
            hi_k = max(precs, key=precs.get)
            gap = precs[hi_k] - precs[lo_k]
            if gap >= 0.1:
                out.append(finding(sev_from(gap, 0.3, 0.15, 0.1), f"Precision of {lo_k} slots ({100 * precs[lo_k]:.0f}%) "
                                   f"is {100 * gap:.0f} points below {hi_k} slots ({100 * precs[hi_k]:.0f}%)",
                                   "correlation", metrics={"gap": rnd(gap)}, evidence={"precision": precs}, score=gap))
    return out


@study("qs.productive_slots", "Productive slots per group", C,
       how="Fraction of slots in each group that produce at least one above-threshold detection somewhere in the "
           "run. Very low fractions for learned slots mean most anchors never fire (expected with 896 anchors).",
       next="Cross-check with qs.learned_coverage_holes: unproductive anchors in GT-dense regions are suspicious.",
       refs=("DC-Q-01", "F-14"))
def productive_slots(ctx, p):
    """Slots that ever fire, per slot group."""
    used = {}
    for r in ctx.above():
        used.setdefault(r["kind"], set()).add(r["slot"])
    out = {}
    for g in ctx.run.profile["slot_groups"]:
        u = used.get(g["kind"], set())
        n = sum(1 for s in u if g["start"] <= s < g["start"] + g["count"])
        out[g["id"]] = {"count": g["count"], "productive": n, "share": ratio(n, g["count"])}
    return [finding("info", "Productive slots: " + ", ".join(f"{k} {v['productive']}/{v['count']}" for k, v in out.items()),
                    evidence={"groups": out})]


@study("qs.persistent_fp_slots", "Slots that are FP in many frames", C, requires=("gt",),
       params={"min_frames": 5, "min_share": 0.5},
       how="Slots (mostly learned anchors) that produce an FP in many frames. A fixed anchor that keeps firing on "
           "background is a stuck query (inference) or a static structure in the data.",
       next="Open the examples in Queries; check whether the FPs are at the same world position (static structure) "
            "or the same ego position (anchor artefact).", refs=("FM-Q02", "FM-S04"))
def persistent_fp_slots(ctx, p):
    """Slots with repeated FPs."""
    per = {}
    for r in ctx.above():
        k = per.setdefault((r["seq"], r["slot"]), {"fp": 0, "n": 0, "rows": []})
        k["n"] += 1
        if r["status"] == FP:
            k["fp"] += 1
            k["rows"].append(r)
    nframes = {s: len(v) for s, v in ctx.run.seq_frames.items()}
    bad = []
    for (s, slot), v in per.items():
        if v["fp"] >= p["min_frames"] and v["fp"] / max(1, nframes[s]) >= p["min_share"] * 0.2 and v["fp"] / v["n"] >= p["min_share"]:
            bad.append((v["fp"], s, slot, v))
    bad.sort(key=lambda x: -x[0])
    if not bad:
        return [finding("info", f"No slot is FP in >= {p['min_frames']} frames with FP share >= {p['min_share']:.0%}")]
    ex = [ctx.det_example(v["rows"][0], "queries") for _, s, slot, v in bad[:6]]
    return [finding(sev_from(len(bad), 10, 3, 1), f"{len(bad)} slots produce FPs repeatedly (worst: slot {bad[0][2]} "
                    f"in {bad[0][1]}, {bad[0][0]} FPs)", "observation",
                    metrics={"slots": len(bad)},
                    evidence={"slots": [{"seq": s, "slot": slot, "fp": v["fp"], "det": v["n"],
                                         "kind": v["rows"][0]["kind"]} for _, s, slot, v in bad[:20]]},
                    examples=ex, score=len(bad))]


@study("qs.learned_coverage_holes", "Missed objects without a learned anchor in reach", C,
       requires=("gt", "tensors"), params={"reach_m": 10.0},
       how="For every FN, is there a learned reference point within the reach (±10 m clip of the delta, F-13)? "
           "FNs without any anchor in reach cannot be found by a learned query; only memory or radar can help.",
       next="If many FNs lack an anchor, consider denser or data-dependent queries (OPP-11) or clamped anchors "
            "(F-14).", refs=("FM-Q02", "F-13", "F-14", "OPP-11", "DC-Q-01"))
def learned_coverage_holes(ctx, p):
    """FN boxes outside the reach of every learned reference point."""
    refs = ctx.learned_refs()
    if not refs:
        raise Skip("no learned reference points (q.ref_point) captured")
    fns = [g for g in ctx.real_gt() if g["status"] == FN]
    if not fns:
        return [finding("info", "No FN in this run")]
    reach = float(p["reach_m"])
    cell = reach
    grid = {}
    for x, y in refs:
        grid.setdefault((math.floor(x / cell), math.floor(y / cell)), []).append((x, y))
    holes = []
    for g in fns:
        cx, cy = math.floor(g["x"] / cell), math.floor(g["y"] / cell)
        ok = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for x, y in grid.get((cx + dx, cy + dy), ()):
                    if abs(x - g["x"]) <= reach and abs(y - g["y"]) <= reach:
                        ok = True
                        break
                if ok:
                    break
            if ok:
                break
        if not ok:
            holes.append(g)
    share = len(holes) / len(fns)
    return [finding(sev_from(share, 0.3, 0.1, 0.02), f"{len(holes)} of {len(fns)} FNs ({100 * share:.0f}%) have no "
                    f"learned anchor within ±{reach:.0f} m", "observation",
                    metrics={"fn": len(fns), "no_anchor": len(holes), "share": rnd(share)},
                    evidence={"ranges": describe([g["range"] for g in holes])},
                    examples=[ctx.gt_example(g) for g in holes[:6]], score=share)]


@study("qs.ref_points_outside_bev", "Reference points outside the BEV range", C, requires=("tensors",),
       how="Slots whose reference point lies outside the BEV range. Learned anchors are unconstrained (F-14) and "
           "memory positions are not clamped (FM-Q06), so they can drift outside.",
       next="Clamp memory positions like the radar path does (FM-Q06); constrain learned anchors (F-14).",
       refs=("FM-Q06", "F-14", "F-113"))
def ref_points_outside(ctx, p):
    """Count reference points outside the BEV per slot group."""
    sf = ctx.slot_frames()
    if not sf:
        raise Skip("no slot tensors")
    tot = {}
    for row in sf:
        for gid, st in row["groups"].items():
            t = tot.setdefault(gid, {"kind": st["kind"], "outside": 0, "slot_frames": 0})
            t["outside"] += st["outside_bev"]
            t["slot_frames"] += st["count"]
    worst = max(tot.values(), key=lambda t: t["outside"] / max(1, t["slot_frames"]))
    share = worst["outside"] / max(1, worst["slot_frames"])
    return [finding(sev_from(share, 0.05, 0.01, 0.001) if any(t["outside"] for t in tot.values()) else "info",
                    "Reference points outside the BEV: " + ", ".join(f"{k} {t['outside']}" for k, t in tot.items()),
                    metrics={"worst_share": rnd(share)}, evidence={"groups": tot}, score=share)]


@study("qs.memory_occupancy", "Memory occupancy by active tracks", C, requires=("temporal", "tensors"),
       how="Per frame, how many memory slots hold an active track (track id >= 0) relative to the memory size. "
           "Near-full memory means the top-K memory selection starts evicting live tracks (F-32).",
       next="If occupancy approaches 100%, sweep the memory size or prioritise tracks (OPP-04).",
       refs=("F-32", "OPP-04", "F-61"))
def memory_occupancy(ctx, p):
    """Active tracks in memory per frame."""
    mem = ctx.run.profile.get("memory_group")
    if not mem:
        raise Skip("no memory group")
    occ = []
    for row in ctx.slot_frames():
        st = row["groups"].get(mem["id"])
        if st:
            occ.append((st["active_tracks"] / max(1, st["count"]), row))
    if not occ:
        raise Skip("no q.track_id tensor")
    mx, row = max(occ, key=lambda x: x[0])
    d = describe([o for o, _ in occ])
    return [finding(sev_from(mx, 0.95, 0.8, 0.6), f"Memory occupancy: median {100 * (d['median'] or 0):.0f}%, "
                    f"max {100 * mx:.0f}% of {mem['count']} slots", metrics={"max": rnd(mx), "median": d["median"]},
                    evidence={"occupancy": d}, examples=[ctx.frame_example(row["seq"], row["index"], tab="tracking")],
                    score=mx)]


@study("qs.memory_score_floor", "Score distribution of memory slots", C, requires=("temporal", "tensors"),
       how="Last-layer scores of all memory slots (not only decoded ones). Many memory slots below the tracking "
           "threshold carry background; a large coasting band [0.25, 0.35) means ghosts that never accumulate misses "
           "(FM-T03).", next="Compare with tt.coasting and the carry-over hypothesis share.",
       refs=("FM-T03", "F-102"))
def memory_score_floor(ctx, p):
    """Memory slot scores across the run."""
    mem = ctx.run.profile.get("memory_group")
    if not mem:
        raise Skip("no memory group")
    scores = []
    for row in ctx.slot_frames():
        st = row["groups"].get(mem["id"])
        if st:
            scores.extend(st["scores"])
    if not scores:
        raise Skip("no scores")
    band = sum(1 for s in scores if 0.25 <= s < 0.35) / len(scores)
    above = sum(1 for s in scores if s >= ctx.p.score_thr) / len(scores)
    return [finding(sev_from(band, 0.2, 0.1, 0.05), f"Memory slots: {100 * above:.0f}% above threshold, "
                    f"{100 * band:.1f}% in the coasting band [0.25, 0.35)",
                    metrics={"above": rnd(above), "band": rnd(band)}, evidence={"scores": describe(scores)}, score=band)]


@study("qs.emitted_once", "Detections emitted once and never propagated", C, requires=("temporal",),
       how="Above-threshold detections whose slot is NOT in the frame's memory selection (memory_selected_slots): they "
           "cannot be carried to the next frame. 1v5r decodes the top-256 but keeps 192 memory tokens (F-61), so up to "
           "64 boxes per frame can be output once; the study counts them, the share whose track id is not seen in the "
           "next frame (an ID that lived one frame), and how many rank beyond the memory size among the "
           "above-threshold detections of the frame (not the decoder's top-k rank; the decoder top-k and the memory "
           "top-k are two selections that can differ even when the sizes match, so equal sizes do not make the count "
           "0 by construction).",
       next="Compare with qs.memory_coasting_band and the tracking tab: one-frame IDs inflate ID switches (F-61).",
       refs=("F-61", "F-98", "F-32"))
def emitted_once(ctx, p):
    """Detections outside the memory selection and their one-frame IDs."""
    mem = ctx.run.profile.get("memory_group") or {}
    mem_size = int(mem.get("count") or 0)
    above_by_frame: dict = {}
    for r in ctx.above():
        above_by_frame.setdefault((r["seq"], r["index"]), []).append(r)
    n_det = n_out = n_once = n_ranked = n_frames = 0
    examples = []
    per_frame = []
    for seq, idxs in ctx.run.seq_frames.items():
        for k, i in enumerate(idxs):
            sel = ctx.run.frame(seq, i).get("memory_selected_slots")
            rows = above_by_frame.get((seq, i), [])
            if not sel or not rows:
                continue
            n_frames += 1
            selected = set(sel)
            nxt = above_by_frame.get((seq, idxs[k + 1]), []) if k + 1 < len(idxs) else None
            nxt_tracks = {r["track_id"] for r in nxt if r["track_id"] >= 0} if nxt is not None else None
            order = sorted(rows, key=lambda r: -r["score"])
            out_f = 0
            for rank, r in enumerate(order):
                n_det += 1
                if r["slot"] in selected:
                    continue
                n_out += 1
                out_f += 1
                if mem_size and rank >= mem_size:
                    n_ranked += 1
                if nxt_tracks is not None and r["track_id"] >= 0 and r["track_id"] not in nxt_tracks:
                    n_once += 1
                    if len(examples) < 5:
                        examples.append(ctx.det_example(r, "tracking"))
            per_frame.append(out_f)
    if not n_det:
        raise Skip("no frame with a memory selection and above-threshold detections")
    share = n_out / n_det
    return [finding(sev_from(share, 0.2, 0.1, 0.02),
                    f"{n_out} of {n_det} above-threshold detections ({100 * share:.1f}%) are outside the memory selection; "
                    f"{n_once} of them carry a track id that is gone in the next frame",
                    "observation", metrics={"outside": n_out, "detections": n_det, "share": rnd(share),
                                            "one_frame_ids": n_once, "rank_beyond_memory": n_ranked,
                                            "memory_size": mem_size, "frames": n_frames},
                    evidence={"outside_per_frame": describe(per_frame)}, examples=examples, score=share)]


@study("qs.radar_proposals", "Radar slots parked and proposal score vs final score", C,
       requires=("radar_slots", "radar_proposals"),
       how="The 32 radar query slots start from the radar head's heatmap peaks. A peak below 0.01 is parked at the "
           "ego origin with zero content (F-112 / 1V-C1, 04_query_lifecycle 3.3). Per radar slot: the proposal score "
           "before parking (r.prop.score), whether it was parked (r.prop.parked) and the final score of the slot "
           "(last decoder layer). Reports the parked share, how many parked slots still end up as detections, how many "
           "unparked proposals become detections, the correlation of proposal and final score, the proposal scores of "
           "TP vs FP radar detections (with GT) and the capture's own check (r.prop.ref_err: the captured reference "
           "point equals the origin / the proposal centre, expected 0).",
       next="A radar FP with a high proposal score is created by the radar head (look at the radar features); one with "
            "a parked proposal was built by attention only. Compare with qs.radar_slot_yield and head replay radar_off.",
       refs=("F-112", "F-74", "F-33"))
def radar_proposals(ctx, p):
    """Parked radar slots and how the proposal score relates to the final score."""
    run = ctx.run
    grp = next((g for g in run.profile["slot_groups"] if g["kind"] == "radar" and g["count"] > 0), None)
    if grp is None:
        raise Skip("no radar slot group")
    thr = ctx.p.score_thr
    props: dict[tuple, float] = {}
    n_slots = n_parked = n_parked_det = n_live = n_live_det = frames = 0
    pairs: list[tuple[float, float]] = []
    err_max, err_n = 0.0, 0
    for s, i in ctx.frames:
        ps, pk = run.tensor(s, i, "r.prop.score"), run.tensor(s, i, "r.prop.parked")
        sc = run.tensor(s, i, "q.layer.score")
        if ps is None or pk is None or sc is None:
            continue
        frames += 1
        N = sc.shape[1]
        base = (sc.shape[0] - 1) * N
        er = run.tensor(s, i, "r.prop.ref_err")
        for r in range(min(grp["count"], ps.shape[0])):
            slot = grp["start"] + r
            final = float(sc.data[base + slot]) if slot < N else 0.0
            prop = float(ps.data[r])
            props[(s, i, slot)] = prop
            n_slots += 1
            if pk.data[r]:
                n_parked += 1
                n_parked_det += final >= thr
            else:
                n_live += 1
                n_live_det += final >= thr
                pairs.append((prop, final))
            if er is not None and r < er.shape[0] and math.isfinite(er.data[r]):
                err_max, err_n = max(err_max, float(er.data[r])), err_n + 1
    if not n_slots:
        raise Skip("no frame with r.prop.* and q.layer.score")
    rows = [r for r in ctx.above() if r["kind"] == "radar"]
    by_status: dict = {TP: [], FP: []}
    if ctx.has_gt():
        for r in rows:
            v = props.get((r["seq"], r["index"], r["slot"]))
            if v is not None and r["status"] in by_status:
                by_status[r["status"]].append(v)
    parked_share = n_parked / n_slots
    det_total = n_parked_det + n_live_det
    corr = pearson([a for a, _ in pairs], [b for _, b in pairs]) if len(pairs) > 2 else None
    out = [finding(sev_from(ratio(n_parked_det, det_total) if det_total else 0.0, 0.2, 0.1, 0.02),
                   f"{100 * parked_share:.0f}% of radar slots are parked ({n_parked} of {n_slots} slot-frames); "
                   f"{n_parked_det} parked slots still give a detection, {n_live_det} of {n_live} unparked ones do",
                   "observation",
                   metrics={"parked_share": rnd(parked_share), "parked": n_parked, "slot_frames": n_slots,
                            "frames": frames, "parked_with_detection": n_parked_det, "unparked_with_detection": n_live_det,
                            "unparked": n_live, "corr_proposal_final": rnd(corr)},
                   evidence={"proposal_score_unparked": describe([a for a, _ in pairs]),
                             "proposal_score_tp": describe(by_status[TP]), "proposal_score_fp": describe(by_status[FP])},
                   examples=[ctx.det_example(r, "queries") for r in rows[:4]], score=parked_share)]
    if err_n:
        out.append(finding("high" if err_max > 0.05 else "info",
                           f"Capture check: the radar proposal selection reproduces the model's reference points "
                           f"(max difference {err_max:.4f} m over {err_n} slots)" if err_max <= 0.05 else
                           f"Capture check FAILED: radar proposals differ from the model's reference points by up to "
                           f"{err_max:.3f} m; do not trust r.prop.* until the selection is checked (torch.topk ties?)",
                           "observation", metrics={"max_ref_err_m": rnd(err_max, 5), "slots": err_n}, score=err_max))
    return out


@study("qs.radar_slot_yield", "Radar query yield", C, requires=("radar_slots",),
       how="How many detections and TPs come from radar slots. Radar proposals that rarely survive suggest the "
           "proposal head or the expander contributes little (fusion C-3).",
       next="Compare radar yield by range: radar should matter at long range and in camera-poor regions.",
       refs=("F-159", "F-140", "FM-Q10"))
def radar_slot_yield(ctx, p):
    """Detections from radar slots."""
    rows = [r for r in ctx.above() if r["kind"] == "radar"]
    n = len(ctx.above())
    tp = sum(1 for r in rows if r["status"] == TP)
    prec = ratio(tp, sum(1 for r in rows if r["status"] in (TP, FP))) if ctx.has_gt() else None
    return [finding("info", f"Radar slots produce {len(rows)} of {n} detections"
                            + (f", precision {100 * prec:.0f}%" if prec is not None else ""),
                    metrics={"radar_det": len(rows), "precision": prec},
                    evidence={"ranges": describe([r["range"] for r in rows])},
                    examples=[ctx.det_example(r, "queries") for r in rows[:4]])]


@study("qs.slot_usage_concentration", "Concentration of detections over learned slots", C,
       how="Gini coefficient of how often each learned slot fires. A very high Gini means a few anchors do all the "
           "work; combined with coverage holes this suggests anchor collapse (inference).",
       next="Look at the Queries tab coverage view.", refs=("DC-Q-01", "F-14"))
def slot_usage(ctx, p):
    """Gini of learned-slot usage."""
    learned = [g for g in ctx.run.profile["slot_groups"] if g["kind"] == "learned"]
    if not learned:
        raise Skip("no learned slot group")
    cnt = {}
    for r in ctx.above():
        if r["kind"] == "learned":
            cnt[r["slot"]] = cnt.get(r["slot"], 0) + 1
    total_slots = sum(g["count"] for g in learned)
    vals = [cnt.get(s, 0) for g in learned for s in range(g["start"], g["start"] + g["count"])]
    gi = gini(vals)
    if gi is None:
        raise Skip("no detection from learned slots")
    top = sorted(cnt.items(), key=lambda kv: -kv[1])[:10]
    return [finding("info", f"Learned-slot usage Gini {gi:.2f} ({len(cnt)} of {total_slots} slots ever fire)",
                    metrics={"gini": rnd(gi), "used": len(cnt)}, evidence={"top_slots": top})]


@study("qs.frame0_memory_near_ego", "Frame-0 memory detections near the ego", C, requires=("temporal",),
       params={"radius_m": 10.0},
       how="On the first frame all memory tokens are identical zeros at the ego origin (FM-T04). Detections from "
           "memory slots near the ego at frame 0 are that artefact.",
       next="DC-Q-12 option 1 (learned initial memory content) removes the stack.", refs=("FM-T04", "DC-Q-12", "F-112"))
def frame0_memory(ctx, p):
    """Memory-slot detections at frame 0 near the ego."""
    rows = [r for r in ctx.above() if r["pos"] == 0 and r["kind"] == "memory" and r["range"] < p["radius_m"]]
    later = [r for r in ctx.above() if r["pos"] >= 1 and r["kind"] == "memory" and r["range"] < p["radius_m"]]
    nseq = len(ctx.run.seq_frames)
    nlater = max(1, ctx.run.num_frames() - nseq)
    rate0 = len(rows) / max(1, nseq)
    rate1 = len(later) / nlater
    sev = "info"
    if rows and rate0 > 2 * rate1 + 0.5:
        sev = sev_from(rate0, 5, 2, 0.5)
    return [finding(sev, f"{len(rows)} memory-slot detections within {p['radius_m']:.0f} m at frame 0 "
                         f"({rate0:.1f} per sequence vs {rate1:.2f} per later frame)",
                    metrics={"frame0": len(rows), "per_seq": rnd(rate0), "per_later_frame": rnd(rate1)},
                    examples=[ctx.det_example(r) for r in rows[:5]], score=rate0)]


@study("qs.decoded_capacity", "Decoded top-K saturation (F-01)", C, requires=(),
       how="The head decodes a fixed top-K (256 in GT) without a score threshold. A frame where even the K-th "
           "decoded box is above the score threshold is saturated: more objects could be lost (recall ceiling).",
       next="If frames saturate, decode 300 (P0-2) or raise K; compare with the GT count per frame.",
       refs=("F-01", "FM-D01", "F-67"))
def decoded_capacity(ctx, p):
    """Frames whose whole decoded set is above the threshold."""
    rows = ctx.frame_rows()
    sat = [r for r in rows if r["n_det"] and r["min_score"] is not None and r["min_score"] >= ctx.p.score_thr]
    ratio_above = [r["n_above"] / r["n_det"] for r in rows if r["n_det"]]
    mx = max(ratio_above) if ratio_above else 0
    gt_over = [r for r in rows if r["n_det"] and r["n_gt"] > r["n_det"]]
    sev = "high" if sat else ("medium" if gt_over else sev_from(mx, 0.9, 0.7, 0.5))
    return [finding(sev, f"{len(sat)} frames saturate the decoded set; max {100 * mx:.0f}% of the decoded boxes are "
                         f"above threshold; {len(gt_over)} frames have more GT than decoded boxes",
                    metrics={"saturated": len(sat), "max_above_share": rnd(mx), "gt_over_k": len(gt_over),
                             "k": rows[0]["n_det"] if rows else None},
                    examples=[ctx.frame_example(r["seq"], r["index"]) for r in (sat or gt_over)[:5]], score=mx)]


@study("qs.ref_point_density", "Learned anchors vs GT density", C, requires=("gt", "tensors"), params={"cell_m": 20.0},
       how="Learned anchors per BEV cell compared with where GT objects actually are. Cells with many GT boxes and "
           "few anchors are coverage risks (FM-Q02).",
       next="Plot in the Queries tab coverage view; consider data-dependent queries (OPP-11).",
       refs=("FM-Q02", "DC-Q-01", "OPP-11"))
def ref_point_density(ctx, p):
    """Anchor density vs GT density per cell."""
    refs = ctx.learned_refs()
    if not refs:
        raise Skip("no learned reference points")
    cell = float(p["cell_m"])
    an = {}
    for x, y in refs:
        k = (math.floor(x / cell), math.floor(y / cell))
        an[k] = an.get(k, 0) + 1
    gt = {}
    fn = {}
    for g in ctx.real_gt():
        k = (math.floor(g["x"] / cell), math.floor(g["y"] / cell))
        gt[k] = gt.get(k, 0) + 1
        if g["status"] == FN:
            fn[k] = fn.get(k, 0) + 1
    cells = []
    for k, n in gt.items():
        cells.append({"cell": [k[0] * cell, k[1] * cell], "gt": n, "fn": fn.get(k, 0), "anchors": an.get(k, 0),
                      "fn_rate": ratio(fn.get(k, 0), n)})
    risky = [c for c in cells if c["anchors"] <= 2 and c["gt"] >= 10 and (c["fn_rate"] or 0) > 0.3]
    risky.sort(key=lambda c: -c["fn"])
    return [finding("medium" if risky else "info", f"{len(risky)} BEV cells ({cell:.0f} m) with >= 10 GT boxes, "
                    f"<= 2 anchors and FN rate > 30%", "correlation" if risky else "observation",
                    metrics={"risky_cells": len(risky)}, evidence={"cells": risky[:20] or cells[:10]})]
