"""DN replay (design 2.4): noisy GT copies and the decoder's predictions per layer; error vs noise per class."""
from __future__ import annotations

import math

from .common import XF, r

NOISE_BINS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, math.inf]


def noise_bin(d: float) -> int:
    for i in range(len(NOISE_BINS) - 1):
        if NOISE_BINS[i] <= d < NOISE_BINS[i + 1]:
            return i
    return len(NOISE_BINS) - 2


def bin_labels() -> list[str]:
    out = []
    for a, b in zip(NOISE_BINS[:-1], NOISE_BINS[1:]):
        out.append(f"{a:g}-{b:g} m" if math.isfinite(b) else f">= {a:g} m")
    return out


def dn_records(xf: XF) -> list[dict] | None:
    """One record per DN query: gt id/class, group, negative flag, noise (m), per-layer centre error (m), score, cls."""
    gr = xf.t("dn.gt_row")
    if gr is None:
        return None
    D = gr.shape[0]
    rows_t = xf.t("m.gt_rows")
    rows = [int(v) for v in rows_t.data] if rows_t is not None else [g["id"] for g in xf.fr["gt"] if not g.get("ignore")]
    grp, neg = xf.t("dn.group"), xf.t("dn.is_negative")
    nc, nl = xf.t("dn.noisy_center"), xf.t("dn.noisy_label")
    pc, ps, pcl = xf.t("dn.layer.center"), xf.t("dn.layer.score"), xf.t("dn.layer.cls")
    L = pc.shape[0] if pc is not None else 0
    out = []
    for i in range(D):
        row = int(gr.at(i))
        gid = rows[row] if 0 <= row < len(rows) else None
        g = xf.gt_by_id.get(gid)
        if g is None:
            continue
        c = nc.block(i) if nc is not None else None
        noise = math.hypot(c[0] - g["center"][0], c[1] - g["center"][1]) if c else None
        errs, scores, clss = [], [], []
        for l in range(L):
            p = pc.block(l, i)
            errs.append(math.hypot(p[0] - g["center"][0], p[1] - g["center"][1]))
            scores.append(float(ps.at(l, i)) if ps is not None else None)
            clss.append(int(pcl.at(l, i)) if pcl is not None else None)
        out.append({"i": i, "gt_id": gid, "cls": g["cls"], "group": int(grp.at(i)) if grp is not None else 0,
                    "negative": bool(neg.at(i)) if neg is not None else False, "noise_m": noise,
                    "noisy_center": c, "noisy_label": int(nl.at(i)) if nl is not None else None,
                    "err_m": errs, "score": scores, "cls_pred": clss,
                    "center_last": pc.block(L - 1, i) if L else None})
    return out


def summarize(recs: list[dict], classes: list[str], L: int) -> dict:
    """Mean last-layer error (positives) per class x noise bin and per layer; negatives' score."""
    nb = len(NOISE_BINS) - 1
    cells: dict = {}
    per_layer: dict = {}
    neg = {"n": 0, "score_last": 0.0}
    for x in recs:
        if x["negative"]:
            neg["n"] += 1
            neg["score_last"] += (x["score"][-1] or 0.0) if x["score"] else 0.0
            continue
        if x["noise_m"] is None or not x["err_m"]:
            continue
        b = noise_bin(x["noise_m"])
        c = cells.setdefault(x["cls"], [[0, 0.0, 0.0] for _ in range(nb)])
        c[b][0] += 1
        c[b][1] += x["err_m"][-1]
        c[b][2] += x["noise_m"]
        pl = per_layer.setdefault(x["cls"], [[0, 0.0] for _ in range(len(x["err_m"]))])
        for l, e in enumerate(x["err_m"]):
            pl[l][0] += 1
            pl[l][1] += e
    by_class = []
    for k in sorted(cells):
        by_class.append({"cls": k, "class_name": classes[k] if 0 <= k < len(classes) else str(k),
                         "bins": [{"n": n, "err_m": r(s / n) if n else None, "noise_m": r(z / n) if n else None,
                                   "ratio": r(s / z) if z else None} for n, s, z in cells[k]],
                         "per_layer_err_m": [r(s / n) if n else None for n, s in per_layer.get(k, [])]})
    return {"bins": bin_labels(), "by_class": by_class,
            "negatives": {"n": neg["n"], "mean_score_last": r(neg["score_last"] / neg["n"]) if neg["n"] else None}}


def frame_dn(xf: XF, max_queries: int = 600) -> dict:
    recs = dn_records(xf)
    if recs is None:
        return {"available": False, "has_gt": xf.has_gt, "needs": "explain_dn" if xf.has_gt else "gt",
                "reason": "no DN replay captured for this frame" if xf.has_gt else "DN needs GT labels"}
    L = len(recs[0]["err_m"]) if recs else xf.L
    q = [{"i": x["i"], "gt_id": x["gt_id"], "cls": x["cls"], "group": x["group"], "negative": x["negative"],
          "noise_m": r(x["noise_m"], 3), "noisy_center": [r(v, 3) for v in x["noisy_center"]] if x["noisy_center"] else None,
          "pred_center": [r(v, 3) for v in x["center_last"]] if x["center_last"] else None,
          "err_m": [r(e, 3) for e in x["err_m"]], "score_last": r(x["score"][-1]) if x["score"] else None,
          "noisy_label": x["noisy_label"], "cls_last": x["cls_pred"][-1] if x["cls_pred"] else None}
         for x in recs[:max_queries]]
    return {"available": True, "num_queries": len(recs), "num_layers": L, "meta": xf.fr.get("dn"),
            "queries": q, "summary": summarize(recs, xf.run.classes, L),
            "note": "error = BEV centre distance of the DN prediction to its source GT; noise = noisy input to GT"}
