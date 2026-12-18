"""FP backtrace (design section 3): the ordered evidence chain (links 1-11) for one detection or slot.

Every link is ``measured`` (captured tensors, ablations, metric matching), ``hypothesis`` (a rule) or ``missing``
(with the capture flag that would provide it). The verdict ranks contributing factors (factors.py).
"""
from __future__ import annotations

import math

from ..geometry import iou_bev
from ..hypotheses import Params
from ..lineage import back_lineage, forward_lineage
from ..store import BadRequest, NotFound, Run
from . import findings as FND
from .common import XF, deep, link, map_groups, r
from .contrib import ablation, group_drops, norm_excess_shares, slot_contrib
from .factors import compute_factors
from .funnel import output_stage
from .matching import nearest_gt, slot_matching

DECISIONS = ["none", "birth", "continue", "miss", "kill"]
COMPETE_M = 8.0   # a GT farther than this is not "competed for" (no margin / competitor shown)


def pick_detection(xf: XF) -> dict | None:
    """Default: the highest-score FP (with GT), else the highest-score detection."""
    dets = sorted(xf.fr["detections"], key=lambda d: (-d["score"], d["id"]))
    if xf.has_gt:
        for d in dets:
            if xf.ana_by_det[d["id"]]["status"] == "FP":
                return d
    return dets[0] if dets else None


def _ancestors(run: Run, seq: str, index: int, slot: int, p: Params, limit: int) -> list[dict]:
    out = []
    for a in back_lineage(run, seq, index, slot)[:limit]:
        axf = XF(run, seq, a["index"], p)
        s = a["slot"]
        st = axf.status_of_slot(s)
        ls = axf.layer_scores(s)
        kb = axf.at("mem.kept_by_boost", s)
        dec = axf.at("trk.decision", s)
        out.append({"index": a["index"], "slot": s, "kind": axf.slot_kind(s), "status": st,
                    "score": r(ls[-1]) if ls else (r(axf.det_by_slot[s]["score"]) if s in axf.det_by_slot else None),
                    "kept_by_boost": None if kb is None else bool(kb),
                    "decision": None if dec is None else DECISIONS[int(dec)] if int(dec) < len(DECISIONS) else str(dec),
                    "track_id": axf.at("q.track_id", s)})
    return out


def _sensor_evidence(xf: XF, box: dict, workspace_root: str) -> dict | None:
    try:
        from ..sensors import hints as H
        from ..sensors.derived import frame_context
        from ..sensors.stats import box_context, box_stats
        fc = frame_context(xf.run, xf.seq, xf.index)
        if not fc.clouds:
            return None
        st = box_stats(fc, box, "det")
        ctx = box_context(st)
        kb = H.load(workspace_root)
        hints = H.evaluate(kb["kb"], ctx, "box", None)
    except Exception as e:  # sensor data broken: report, do not fail the trace
        return {"error": f"{type(e).__name__}: {e}"}
    sensors = {}
    for sid, s in st["sensors"].items():
        row = {"kind": s["kind"], "points": s["points"]}
        if s["kind"] == "radar":
            row.update({"rcs_max": r(s["rcs"]["max"]), "doppler_consistent_frac": r(s["doppler"]["consistent_frac"]),
                        "doppler_residual_median_abs": r(s["doppler"]["residual_median_abs_mps"]),
                        "static_frac": r(s["static_frac"])})
        else:
            row.update({"expected_upper_bound": r(s.get("expected_upper_bound"), 1), "observed_ratio": r(s.get("observed_ratio"))})
        sensors[sid] = row
    return {"sensors": sensors, "radar_points": st["radar_points"], "lidar_points": st["lidar_points"],
            "radar_no_lidar": st["radar_no_lidar"], "radar_only": st["radar_no_lidar"],   # radar_only: old name "range_m": r(st["range_m"], 1),
            "hints": [{"id": h.get("id"), "title": h.get("title"), "text": h.get("hint"),
                       "confidence": h.get("confidence"), "evidence": h.get("evidence")} for h in hints[:6]],
            "hint_label": hints[0]["label"] if hints else None}


def build_trace(run: Run, seq: str, index: int, p: Params, det_id: int | None = None, slot: int | None = None,
                workspace_root: str | None = None, light: bool = False, sensors: bool | None = None) -> dict:
    """light: short lineage, no sensor evidence, no findings (run aggregates); sensors overrides the sensor-evidence
    choice (signatures use light traces with sensor evidence)."""
    xf = XF(run, seq, index, p)
    with_sensors = (not light) if sensors is None else bool(sensors)
    det = None
    if det_id is not None:
        det = xf.det_by_id.get(det_id)
        if det is None:
            raise NotFound(f"no detection {det_id} in {seq}/{index}")
        slot = det["query"]
    elif slot is not None:
        if not 0 <= slot < xf.N:
            raise BadRequest(f"slot {slot} out of range [0, {xf.N})")
        det = xf.det_by_slot.get(slot)
    else:
        det = pick_detection(xf)
        if det is None:
            raise NotFound(f"frame {seq}/{index} has no detections to explain")
        slot = det["query"]
    ana = xf.ana_by_det.get(det["id"]) if det else None
    status = (ana["status"] if ana else "NOT_DECODED") if xf.has_gt else ("UNLABELLED" if det else "NOT_DECODED")
    L = xf.L
    thr = p.score_thr
    groups = map_groups(run)
    maps = list(run.feature_map_ids)
    lsc = xf.layer_scores(slot)
    c_last = xf.block("q.layer.center", L - 1, slot)
    box = det if det else ({"id": -1, "center": c_last, "size": xf.block("q.layer.size", L - 1, slot) or [1, 1, 1],
                            "yaw": xf.at("q.layer.yaw", L - 1, slot) or 0.0, "cls": int(xf.at("q.layer.cls", L - 1, slot) or 0),
                            "score": lsc[-1] if lsc else None} if c_last else None)
    if box is None:
        raise NotFound(f"slot {slot} is not decoded and the frame has no per-layer tensors")
    score = box.get("score")
    links = []
    ev: dict = {"status": status, "score": score, "thr": thr, "has_gt": xf.has_gt,
                "hyps": ((ana or {}).get("hypotheses") or []) if xf.has_gt else []}  # GT-based rules are void without GT
    dl_det = {"selectedDet": det["id"]} if det else {"selectedQuery": slot}

    # 1 outcome
    if xf.has_gt:
        near = []
        for g in sorted(xf.fr["gt"], key=lambda g: math.hypot(g["center"][0] - box["center"][0], g["center"][1] - box["center"][1]))[:4]:
            near.append({"id": g["id"], "cls": g["cls"], "class_name": run.classes[g["cls"]], "ignore": g.get("ignore", False),
                         "dist": r(math.hypot(g["center"][0] - box["center"][0], g["center"][1] - box["center"][1]), 3),
                         "iou_bev": r(iou_bev(box, g), 3), "same_class": g["cls"] == box.get("cls")})
        gs, ds = nearest_gt(xf, box["center"], box.get("cls"))
        ga, da = nearest_gt(xf, box["center"], None)
        ev["nearest_same"] = {"id": gs["id"], "dist": r(ds, 3), "cls": gs["cls"]} if gs else None
        ev["nearest_any"] = {"id": ga["id"], "dist": r(da, 3), "cls": ga["cls"]} if ga else None
        in_ign = any(g.get("ignore") and iou_bev(box, g) > 0 for g in xf.fr["gt"])
        summ = (f"{status}: score {score:.3f}, class {run.classes[box['cls']]}"
                + (f"; nearest same-class GT {gs['id']} at {ds:.2f} m" if gs else "; no same-class GT in the frame")
                + ("; overlaps an ignore region" if in_ign else ""))
        links.append(link("outcome", "Outcome", "measured", summ,
                          {"status": status, "score": r(score), "cls": box.get("cls"), "nearest_gts": near,
                           "in_ignore_region": in_ign, "dist_thr": p.dist_thr, "score_thr": thr,
                           "matched_gt": ana.get("gt_id") if ana and ana.get("matched") else None},
                          [deep("investigation", "FP / FN Investigation", **dl_det), deep("detections", "Detections", **dl_det)]))
    else:
        links.append(link("outcome", "Outcome", "missing",
                          f"no GT labels in this run: score {score:.3f}, class {run.classes[box['cls']]}; TP/FP unknown",
                          {"status": status, "score": r(score), "cls": box.get("cls")}, [deep("detections", "Detections", **dl_det)],
                          ["gt"]))

    # 2 output stage
    o = output_stage(xf, slot)
    ev["output"] = o
    parts = [f"rank {o.get('rank')}" + (f" of k={o['k']}" if o.get("k") else "")]
    if o.get("logit_margin_to_thr") is not None:
        parts.append(f"logit margin to the {thr} threshold {o['logit_margin_to_thr']:+.3f}")
    if o.get("class_margin") is not None:
        parts.append(f"class margin {o['class_margin']:.2f} ({run.classes[o['top_class']]} vs {run.classes[o['second_class']]})")
    miss2 = [f for f, n in (("explain_topk", "post.rank"), ("explain_logits", "q.layer.logits")) if n not in xf.names]
    links.append(link("output", "Output stage", "measured", "; ".join(parts), o,
                      [deep("internals", "Sparse Internals (funnel)")], miss2 or None))

    # 3 query origin
    kind = xf.slot_kind(slot)
    grp = run.slots.group(slot)
    ref = xf.block("q.ref_point", slot)
    origin = {"slot": slot, "kind": kind, "group": grp["id"] if grp else None, "ref_point": [r(v, 2) for v in ref] if ref else None,
              "is_memory": run.slots.is_memory(slot) and run.temporal, "track_id": xf.at("q.track_id", slot),
              "num_misses": xf.at("q.num_misses", slot)}
    if origin["is_memory"]:
        anc = _ancestors(run, seq, index, slot, p, 4 if light else 30)
        tp_along = [a for a in anc if a["status"] == "TP"]
        boost = [a for a in anc[:3] if a.get("kept_by_boost")]
        birth = anc[-1] if anc else None
        lost = bool(tp_along) and status != "TP"
        origin["lineage"] = {"ancestors": anc, "born": birth, "gt_matched_along": bool(tp_along),
                             "last_tp_frame": tp_along[0]["index"] if tp_along else None, "gt_lost": lost,
                             "boost_recent": bool(boost), "kept_by_boost_frames": [a["index"] for a in anc if a.get("kept_by_boost")]}
        s3 = (f"memory slot carried for {len(anc)} frame(s)" + (f", born from {birth['kind']} slot {birth['slot']} at frame {birth['index']}" if birth else "")
              + (f"; last matched a GT at frame {tp_along[0]['index']}" if tp_along else "; never matched a GT along the lineage")
              + ("; kept in memory only by the active-track boost at frame(s) " + ", ".join(str(a["index"]) for a in boost) if boost else ""))
        miss3 = None if any(a.get("kept_by_boost") is not None for a in anc) or not anc else ["explain_topk"]
    else:
        s3 = f"{kind} slot{(' (group ' + grp['id'] + ')') if grp and grp['id'] != kind else ''} with reference point {origin['ref_point']} (not carried from the previous frame)"
        miss3 = None
    ev["origin"] = origin
    links.append(link("origin", "Query origin", "measured", s3, origin,
                      [deep("tracking", "Tracking", selectedTrack=origin["track_id"]) if origin.get("track_id") not in (None, -1) else
                       deep("queries", "Queries", selectedQuery=slot)], miss3))

    # 4 layer evolution
    con = slot_contrib(xf, slot)
    ev["contrib"] = con if con.get("source") == "q.layer.contrib" else None
    if lsc:
        cross = None
        if lsc[-1] >= thr:
            cross = L - 1
            while cross > 0 and lsc[cross - 1] >= thr:
                cross -= 1
        rise = r(lsc[cross] - lsc[cross - 1]) if cross else None
        xd, sd = con.get("xattn_delta"), con.get("sattn_delta")
        share = None
        driver = None
        if cross is not None and xd and sd:
            tot = (xd[cross] or 0) + (sd[cross] or 0)
            share = r((sd[cross] or 0) / tot) if tot > 0 else None
            driver = "self-attention" if share is not None and share >= 0.5 else "cross-attention"
        layers = []
        for l in range(L):
            c = xf.block("q.layer.center", l, slot)
            layers.append({"layer": l, "score": r(lsc[l]), "cls": xf.at("q.layer.cls", l, slot),
                           "center": [r(v, 2) for v in c] if c else None,
                           "xattn_delta": xd[l] if xd else None, "sattn_delta": sd[l] if sd else None})
        ev["layers"] = {"scores": lsc, "cross_layer": cross, "rise": rise, "sattn_share": share}
        s4 = ("score " + " → ".join(f"{v:.2f}" for v in lsc)
              + (f"; crosses {thr} at layer {cross}" if cross is not None else f"; never reaches {thr}")
              + (f" (+{rise:.2f}, driven by {driver}: self-attn share {share:.2f})" if driver and cross else ""))
        links.append(link("layers", "Layer evolution", "measured", s4,
                          {"layers": layers, "cross_layer": cross, "rise": rise, "sattn_share_at_cross": share, "driver": driver},
                          [deep("microscope", "Sampling Microscope", selectedQuery=slot, layer=cross if cross is not None else L - 1)],
                          None if xd else ["explain_contrib"]))
    else:
        links.append(link("layers", "Layer evolution", "missing", "per-layer scores were not captured", {}, [], ["standard"]))

    # 5 where it looked
    sp = xf.t("q.layer.sample_point")
    if sp is not None:
        pts = []
        cv = xf.t("q.layer.cam_valid")
        for l in range(L):
            b = sp.block(l, slot)
            nv = None
            if cv is not None:
                vb = cv.block(l, slot)
                nv = sum(1 for v in vb if v)
            pts.append({"layer": l, "point": [r(v, 2) for v in b[:3]], "valid_cameras": nv,
                        "oob": con["sample_oob"][l] if con.get("sample_oob") else None})
        oob_maps = []
        if con.get("sample_oob"):
            for m, mid in enumerate(maps):
                if con["sample_oob"][L - 1][m]:
                    oob_maps.append(mid)
        dref = math.hypot(pts[-1]["point"][0] - ref[0], pts[-1]["point"][1] - ref[1]) if ref else None
        s5 = (f"last-layer sample at {pts[-1]['point']}" + (f", {dref:.1f} m from the reference point" if dref is not None else "")
              + (f"; valid in {pts[-1]['valid_cameras']} camera(s)" if pts[-1]["valid_cameras"] is not None else "")
              + (f"; outside {len(oob_maps)} map(s): {', '.join(oob_maps[:6])}" if oob_maps else ""))
        links.append(link("looked", "Where it looked", "measured", s5, {"points": pts, "oob_last_layer": oob_maps},
                          [deep("microscope", "Sampling Microscope", selectedQuery=slot)], None if con.get("sample_oob") else ["explain_contrib"]))
    else:
        links.append(link("looked", "Where it looked", "missing", "sample points were not captured", {}, [], ["detailed"]))

    # 6 what it saw
    ab = ablation(xf, slot)
    ev["ablation"] = ab
    drops = group_drops(ab, groups, maps)
    ev["drops"] = drops
    ev["norm_excess"] = None if ev["contrib"] or drops else norm_excess_shares(xf, slot)
    data6 = {"maps": maps, "map_groups": groups, "contrib": con, "ablation": ab, "group_drops": {k: r(v) for k, v in drops.items()},
             "norm_excess_shares": ev["norm_excess"]}
    if ab.get("available"):
        top = sorted(drops.items(), key=lambda kv: -kv[1])
        s6 = "ablation drops: " + ", ".join(f"{g} −{v:.3f}" for g, v in top)
        if ev["contrib"]:
            gm = con["group_shares"]["mean"]
            s6 += "; contribution shares " + ", ".join(f"{g} {100 * (v or 0):.0f}%" for g, v in sorted(gm.items(), key=lambda kv: -(kv[1] or 0)))
        k6, miss6 = "measured", None
    elif ev["contrib"]:
        gm = con["group_shares"]["mean"]
        s6 = "contribution shares (mean over layers): " + ", ".join(f"{g} {100 * (v or 0):.0f}%" for g, v in sorted(gm.items(), key=lambda kv: -(kv[1] or 0)))
        k6, miss6 = "measured", ["explain_attrib"]
    elif con.get("sensor_norm"):
        ne = ev["norm_excess"] or {}
        s6 = ("sampled-norm excess over the frame median: " + ", ".join(f"{g} {100 * v:.0f}%" for g, v in sorted(ne.items(), key=lambda kv: -kv[1]))
              + " (norms are inputs of the fixed sum, not an attribution)")
        k6, miss6 = "hypothesis", ["explain_contrib", "explain_attrib"]
    else:
        s6, k6, miss6 = "no per-map data captured", "missing", ["detailed", "explain_contrib"]
    links.append(link("saw", "What it saw", k6, s6, data6, [deep("microscope", "Sampling Microscope", selectedQuery=slot)], miss6))

    # 7 who it talked to
    ai, aw = xf.t("q.layer.attn_topk_idx"), xf.t("q.layer.attn_topk_w")
    mt = slot_matching(xf, slot, box["center"], box.get("cls")) if xf.has_gt else {"available": False}
    ev["matching"] = mt
    dups = [x for x in xf.ana["duplicates"] if det and det["id"] in (x[0], x[1])]
    if ai is not None and aw is not None:
        idx, ws = ai.block(L - 1, slot), aw.block(L - 1, slot)
        partners = []
        for s_, w_ in zip(idx, ws):
            d_ = xf.det_by_slot.get(int(s_))
            partners.append({"slot": int(s_), "w": r(w_), "self": int(s_) == slot, "det_id": d_["id"] if d_ else None,
                             "status": xf.status_of_slot(int(s_)), "score": r(d_["score"]) if d_ else None})
        win = mt.get("winner_slot") if mt.get("available") and (mt.get("gt") or {}).get("dist", 1e9) <= COMPETE_M else None
        if win is None and dups:
            other = dups[0][0] if dups[0][1] == det["id"] else dups[0][1]
            win = xf.det_by_id[other]["query"] if other in xf.det_by_id else None
        aw_win = None
        if win is not None and win != slot:
            aw_win = next((p_["w"] for p_ in partners if p_["slot"] == win), 0.0)
        ev["attn_to_winner"] = aw_win
        no_sa = next((a for a in ab.get("ablations", []) if a["name"] == "no_self_attn"), None) if ab.get("available") else None
        top = [p_ for p_ in partners if not p_["self"]][:3]
        s7 = ("top partners at the last layer: " + ", ".join(f"slot {p_['slot']} ({p_['w']:.3f}{', det ' + str(p_['det_id']) + ' ' + str(p_['status']) if p_['det_id'] is not None else ''})" for p_ in top)
              + (f"; weight to the competing slot {win}: {aw_win:.3f}" if aw_win is not None else "")
              + (f"; removing self-attention changes the score by {no_sa['delta']:+.3f}" if no_sa else ""))
        links.append(link("talked", "Who it talked to", "measured", s7,
                          {"partners": partners, "competitor_slot": win, "attn_to_competitor": aw_win, "duplicates": dups,
                           "rollout": ab.get("rollout") if ab.get("available") else None, "no_self_attn": no_sa},
                          [deep("attention", "Self-attention", selectedQuery=slot)]))
    else:
        links.append(link("talked", "Who it talked to", "missing", "self-attention top-K was not captured",
                          {"duplicates": dups}, [], ["detailed"]))

    # 8 matching view
    if mt.get("available"):
        g = mt.get("gt")
        if g is None:
            s8 = "no GT row near this slot in the matcher; " + ("assigned at some layer" if mt["assigned_any"] else "never assigned: trained as background")
        else:
            far = g["dist"] is not None and g["dist"] > COMPETE_M
            s8 = (f"nearest GT {g['id']} ({run.classes[g['cls']]}, {g['dist']:.2f} m): "
                  + (f"too far to compete (> {COMPETE_M:g} m)" if far else "this slot wins it" if mt.get("self_won") else
                     f"won by slot {mt['winner_slot']}" if mt.get("winner_slot") is not None else "nobody is assigned to it")
                  + (f"; margin {mt['margin']['total']:+.2f} (box {mt['margin']['box']:+.2f}, label {mt['margin']['label']:+.2f}, bias {mt['margin']['bias']:+.2f})"
                     if mt.get("margin") and not far else "")
                  + ("; this slot is never assigned: trained as background" if not mt["assigned_any"] else ""))
        links.append(link("matching", "Matching (Hungarian)", "measured", s8, mt, [deep("internals", "Sparse Internals (matching)")]))
    else:
        links.append(link("matching", "Matching (Hungarian)", "missing",
                          "no Hungarian capture" + ("" if xf.has_gt else " (and no GT labels)"), {}, [],
                          ["explain_matching"] if xf.has_gt else ["gt", "explain_matching"]))

    # 9 memory consequence
    if run.temporal and xf.fr.get("memory_selected_slots") is not None:
        inv = run.selected_inverse(seq, index) or {}
        kept = slot in inv
        kb = xf.at("mem.kept_by_boost", slot)
        bs = xf.at("mem.boosted_score", slot)
        fw = forward_lineage(run, seq, index, slot, max_steps=6)
        nxt = []
        for f_ in fw[:6]:
            nxf = XF(run, seq, f_["index"], p)
            st_ = nxf.status_of_slot(f_["slot"])
            ls_ = nxf.layer_scores(f_["slot"])
            nxt.append({"index": f_["index"], "slot": f_["slot"], "status": st_,
                        "score": r(ls_[-1]) if ls_ else (r(nxf.det_by_slot[f_["slot"]]["score"]) if f_["slot"] in nxf.det_by_slot else None)})
        fp_next = sum(1 for x in nxt if x["status"] == "FP")
        s9 = ((f"kept in memory (position {inv[slot]})" + (" only because of the active-track boost" if kb else "") if kept else "not kept in memory")
              + (f"; continues {len(nxt)} frame(s), FP in {fp_next} of them" if nxt else ""))
        links.append(link("memory", "Memory consequence", "measured", s9,
                          {"kept": kept, "memory_position": inv.get(slot), "kept_by_boost": None if kb is None else bool(kb),
                           "boosted_score": r(bs), "next": nxt},
                          [deep("tracking", "Tracking", selectedTrack=origin["track_id"])] if origin.get("track_id") not in (None, -1) else [],
                          None if kb is not None else ["explain_topk"]))
    else:
        links.append(link("memory", "Memory consequence", "missing", "this model has no temporal memory", {}, [], ["temporal"]))

    # 10 sensor evidence
    sev = _sensor_evidence(xf, box, workspace_root or "") if with_sensors else None
    if sev and "error" not in sev:
        ev["sensors"] = sev
        bits = [f"{sid}: {v['points']} pts" + (f" (expect ≤ {v['expected_upper_bound']})" if v.get("expected_upper_bound") is not None else "")
                for sid, v in sev["sensors"].items()]
        s10 = "points in the box: " + ", ".join(bits) + (f"; {len(sev['hints'])} hint(s)" if sev["hints"] else "")
        links.append(link("sensors", "Sensor evidence", "measured", s10, sev,
                          [deep("player", "Sensor Player", selectedDet=det["id"] if det else None)]))
    elif sev and "error" in sev:
        links.append(link("sensors", "Sensor evidence", "missing", f"sensor data could not be read: {sev['error']}", {}, [], ["sensors"]))
    else:
        links.append(link("sensors", "Sensor evidence", "missing",
                          "skipped (run aggregation)" if not with_sensors else "no sensor points in this run", {}, [], ["sensors"]))

    # 11 verdict
    factors = compute_factors(ev, p)
    top = factors[0] if factors else None
    codes = [f["code"] for f in factors[:3]]
    checks = []
    if not light and workspace_root:
        for c in codes[:2]:
            for x in FND.next_checks(workspace_root, c):
                if x not in checks:
                    checks.append(x)
    cap_missing = []
    for lk in links:
        for n in lk.get("needs", []):
            if n["flag"].startswith("explain_") and n["flag"] not in cap_missing:
                cap_missing.append(n["flag"])
    if cap_missing:
        checks.append("Capture " + ", ".join(cap_missing) + " (capture level 'explain') to turn the hypotheses into measurements")
    rel = FND.related(workspace_root, codes) if (workspace_root and not light) else []
    v_kind = top["kind"] if top else "hypothesis"
    s11 = (f"top factor: {top['label']} ({top['basis']}, weight {top['weight']:.2f}) — {top['summary']}" if top
           else "no factor could be computed")
    links.append(link("verdict", "Verdict", v_kind, s11, {"factors": factors[:8]}, []))
    out = {"run": run.key, "seq_id": seq, "index": index, "slot": slot, "status": status,
           "detection": ({k: det[k] for k in ("id", "query", "cls", "score", "center", "size", "yaw", "track_id")} if det else None),
           "box": {"center": box["center"], "size": box["size"], "yaw": box["yaw"], "cls": box.get("cls")},
           "params": {"dist_thr": p.dist_thr, "score_thr": p.score_thr},
           "capabilities": xf.caps(), "has_gt": xf.has_gt, "links": links, "factors": factors, "next_checks": checks,
           "findings": rel, "note": "measured = captured tensors / ablations / metric matching; hypothesis = rule; weights compare within this trace"}
    planted = (run.manifest.get("synthetic") or {}).get("planted_causes") or []
    pl = next((x for x in planted if x["seq_id"] == seq and x["index"] == index and x["slot"] == slot), None)
    if pl:
        out["planted"] = {**pl, "recovered": bool(top and top["code"] == pl.get("expected_factor")),
                          "recovered_top2": pl.get("expected_factor") in codes[:2]}
    return out
