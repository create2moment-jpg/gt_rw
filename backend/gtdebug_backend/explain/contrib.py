"""What a query saw: exact per-map contribution shares, update deltas, OOB, ablations (design 2.3, 2.5).

Fallback without ``explain_contrib``: the per-map sampled-vector norms (``q.layer.sensor_norm``, capture level
'detailed'). Norm shares are an observation about the inputs of the fixed sum, never an attribution, so anything derived
from them is labelled a hypothesis.
"""
from __future__ import annotations

import math

from .common import XF, map_groups, r

GROUP_ABLATIONS = {"camera": "drop:camera_all", "lidar": "drop:lidar", "radar": "drop:radar"}


def _maps(xf: XF) -> list[str]:
    return list(xf.run.feature_map_ids)


def slot_contrib(xf: XF, slot: int) -> dict:
    """Per layer x map shares (signed), norms, OOB, feature stats, cross/self-attention deltas for one slot."""
    maps = _maps(xf)
    groups = map_groups(xf.run)
    out: dict = {"slot": slot, "maps": maps, "map_groups": groups, "num_layers": xf.L}
    c = xf.t("q.layer.contrib")
    if c is not None and len(c.shape) == 3 and slot < c.shape[1]:
        L, _, M = c.shape
        out["contrib"] = [[r(v) for v in c.block(l, slot)] for l in range(L)]
        cb = xf.t("q.layer.contrib_bias")
        out["contrib_bias"] = [r(cb.at(l, slot)) for l in range(L)] if cb is not None else None
        cn = xf.t("q.layer.contrib_norm")
        out["contrib_norm"] = [[r(v) for v in cn.block(l, slot)] for l in range(L)] if cn is not None else None
        xd, sd = xf.t("q.layer.xattn_delta"), xf.t("q.layer.sattn_delta")
        out["xattn_delta"] = [r(xd.at(l, slot)) for l in range(L)] if xd is not None else None
        out["sattn_delta"] = [r(sd.at(l, slot)) for l in range(L)] if sd is not None else None
        oob = xf.t("q.layer.sample_oob")
        out["sample_oob"] = [[int(v) for v in oob.block(l, slot)] for l in range(L)] if oob is not None else None
        fs = xf.t("q.layer.sample_feat_stats")
        if fs is not None:
            out["sample_feat_stats"] = [[[r(v) for v in fs.block(l, slot, m)] for m in range(M)] for l in range(L)]
        out["source"] = "q.layer.contrib"
        out["kind"] = "measured"
        out["group_shares"] = group_shares([out["contrib"][l] for l in range(L)], groups)
    else:
        out["source"] = None
    nrm, P = xf.run.point_tensor(xf.seq, xf.index, "q.layer.sensor_norm") if "q.layer.sensor_norm" in xf.names else (None, None)
    if nrm is not None and slot < nrm.shape[1]:
        L = nrm.shape[0]
        M = nrm.shape[-1]
        vals = []
        for l in range(L):
            b = nrm.block(l, slot)
            if len(nrm.shape) == 4:  # [L,N,P,M] -> mean over points
                b = [sum(b[p * M + m] for p in range(P)) / P for m in range(M)]
            vals.append([r(v) for v in b])
        out["sensor_norm"] = vals
        if out["source"] is None:
            out["source"] = "q.layer.sensor_norm"
            out["kind"] = "hypothesis"
    if out["source"] is None:
        out["kind"] = "missing"
    return out


def group_shares(per_layer: list[list], groups: list[str]) -> dict:
    """Sum of shares per sensor group per layer plus the mean over layers."""
    keys = sorted(set(groups))
    pl = []
    for row in per_layer:
        d = {k: 0.0 for k in keys}
        for v, g in zip(row, groups):
            d[g] += v or 0.0
        pl.append({k: r(v) for k, v in d.items()})
    mean = {k: r(sum(x[k] for x in pl) / len(pl)) for k in keys} if pl else {}
    return {"per_layer": pl, "mean": mean, "last": pl[-1] if pl else {}}


def norm_excess_shares(xf: XF, slot: int) -> dict | None:
    """Fallback: per-group share of the slot's last-layer norm excess over the frame median of each map."""
    nrm = xf.t("q.layer.sensor_norm")
    if nrm is None or len(nrm.shape) != 3:
        return None
    L, N, M = nrm.shape
    base = (L - 1) * N * M
    data = nrm.data
    groups = map_groups(xf.run)
    if len(groups) != M:
        return None
    # camera maps: compare with slots that see the camera (out-of-view samples carry a constant, F-10)
    cv = xf.t("q.layer.cam_valid")
    fms = xf.run.model.get("feature_maps", [])
    cam_of = [xf.run.camera_ids.index(f.get("sensor")) if f.get("sensor") in xf.run.camera_ids else -1 for f in fms]
    C = cv.shape[2] if cv is not None and len(cv.shape) == 3 else 0

    def valid(n, m):
        c = cam_of[m] if m < len(cam_of) else -1
        if groups[m] != "camera" or c < 0 or not C:
            return True
        return bool(cv.data[((L - 1) * N + n) * C + c])
    meds = []
    for m in range(M):
        col = sorted(data[base + n * M + m] for n in range(0, N, max(1, N // 400)) if valid(n, m))
        meds.append(col[len(col) // 2] if col else 0.0)
    ex = {}
    for m in range(M):
        e = max(0.0, data[base + slot * M + m] - meds[m]) if valid(slot, m) else 0.0
        ex[groups[m]] = ex.get(groups[m], 0.0) + e
    tot = sum(ex.values())
    return {k: r(v / tot) for k, v in ex.items()} if tot > 0 else {k: 0.0 for k in ex}


def ablation(xf: XF, slot: int) -> dict:
    """Ablation scores of a slot if it is among x.slots: per ablation score, delta, centre shift."""
    xs = xf.t("x.slots")
    if xs is None:
        return {"available": False, "reason": "no attribution capture in this frame", "needs": "explain_attrib"}
    sl = [int(v) for v in xs.data]
    if slot not in sl:
        return {"available": False, "reason": f"slot {slot} is not among the {len(sl)} attributed slots of this frame (x.slots)",
                "needs": "explain_attrib", "selected": sl[:80]}
    s = sl.index(slot)
    names = xf.meta["ablate_names"]
    sc = xf.t("x.ablate_score")
    A = sc.shape[1] if sc is not None else 0
    if len(names) != A:
        names = [f"ablation{i}" for i in range(A)]
    bs = xf.t("x.base_score")
    base = float(bs.at(s)) if bs is not None else None
    if base is None:
        d = xf.det_by_slot.get(slot)
        base = d["score"] if d else None
    ac = xf.t("x.ablate_center")
    rows = []
    c0 = xf.block("q.layer.center", xf.L - 1, slot)
    bc = xf.t("x.base_center")
    if bc is not None:
        c0 = bc.block(s)
    for a in range(A):
        v = float(sc.at(s, a))
        if not math.isfinite(v):   # NaN = ablation not applicable to this slot
            rows.append({"name": names[a], "score": None, "delta": None, "rel_drop": None, "applicable": False})
            continue
        row = {"name": names[a], "score": r(v), "delta": r(v - base) if base is not None else None,
               "rel_drop": r((base - v) / base) if base else None, "applicable": True}
        if ac is not None and c0:
            cc = ac.block(s, a)
            row["center_shift_m"] = r(((cc[0] - c0[0]) ** 2 + (cc[1] - c0[1]) ** 2) ** 0.5, 3)
        rows.append(row)
    out = {"available": True, "base_score": r(base), "ablations": rows, "index": s}
    gc = xf.t("x.grad_contrib")
    if gc is not None:
        L, M = gc.shape[1], gc.shape[2]
        out["grad_contrib"] = [[r(v) for v in gc.block(s, l)] for l in range(L)]
    gq = xf.t("x.grad_query_init")
    if gq is not None:
        out["grad_query_init"] = [r(v) for v in gq.block(s)]
    ri, rw = xf.t("x.rollout_idx"), xf.t("x.rollout_w")
    if ri is not None and rw is not None:
        out["rollout"] = [[int(i), r(w)] for i, w in zip(ri.block(s), rw.block(s)) if int(i) >= 0]
    return out


def group_drops(ab: dict, groups: list[str], maps: list[str]) -> dict:
    """Score drop per sensor group from an ablation payload (group ablation, else the sum of per-map drops)."""
    if not ab.get("available"):
        return {}
    by = {a["name"]: a for a in ab["ablations"] if a.get("score") is not None}
    base = ab["base_score"] or 0.0
    out = {}
    for g in sorted(set(groups) - {"other"}):
        nm = GROUP_ABLATIONS.get(g)
        if nm in by:
            out[g] = max(0.0, base - by[nm]["score"])
        else:
            ds = [max(0.0, base - by[f"drop:{m}"]["score"]) for m, gg in zip(maps, groups) if gg == g and f"drop:{m}" in by]
            if ds:
                out[g] = min(base, sum(ds))
    return out


def frame_contrib(xf: XF) -> dict:
    """Mean last-layer shares per map for output detections above threshold, split TP / FP (or all without GT)."""
    c = xf.t("q.layer.contrib")
    maps, groups = _maps(xf), map_groups(xf.run)
    if c is None:
        return {"available": False, "needs": "explain_contrib", "maps": maps}
    L, N, M = c.shape
    acc: dict = {}
    for d in xf.fr["detections"]:
        if d["score"] < xf.score_thr():
            continue
        st = xf.ana_by_det[d["id"]]["status"] if xf.has_gt else "ALL"
        a = acc.setdefault(st, {"n": 0, "sum": [[0.0] * M for _ in range(L)]})
        a["n"] += 1
        for l in range(L):
            b = c.block(l, d["query"])
            for m in range(M):
                a["sum"][l][m] += b[m]
    out = {}
    for st, a in acc.items():
        mean = [[r(v / a["n"]) for v in row] for row in a["sum"]]
        out[st] = {"n": a["n"], "mean": mean, "groups": group_shares(mean, groups)}
    return {"available": True, "maps": maps, "map_groups": groups, "by_status": out}
