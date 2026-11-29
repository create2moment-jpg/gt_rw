"""Hungarian matching view (design 2.2): assignment per layer, per-term costs, winners, margins, layer switches.

``m.cost`` is [L, T+1, N, R] with ``m.cost_sparse_idx`` [N, R] (the R GT rows stored per slot, -1 = padding), or
dense [L, T+1, N, G] without the index. Term t < T is a weighted cost term (names in manifest.model.explain.cost_terms),
t = T the total (terms + memory bias).
"""
from __future__ import annotations

import math

from .common import XF, r

BOX_HINTS = ("box", "center", "centre", "size", "yaw", "l1", "giou", "iou", "image")


class Matching:
    def __init__(self, xf: XF):
        self.xf = xf
        self.ok = xf.has("m.assign")
        self.assign = xf.t("m.assign")
        self.cost = xf.t("m.cost")
        self.sidx = xf.t("m.cost_sparse_idx")
        self.bias = xf.t("m.bias")
        rows = xf.t("m.gt_rows")
        if rows is not None:
            self.gt_rows = [int(v) for v in rows.data]
        else:
            self.gt_rows = [g["id"] for g in xf.fr["gt"] if not g.get("ignore")]
        self.row_of_gt = {g: i for i, g in enumerate(self.gt_rows)}
        self.L = self.assign.shape[0] if self.assign is not None else 0
        self.N = self.assign.shape[1] if self.assign is not None else 0
        T1 = self.cost.shape[1] if self.cost is not None else 0
        names = [t.get("name", f"term{i}") for i, t in enumerate(xf.meta["cost_terms"])]
        if len(names) != max(0, T1 - 1):
            names = [f"term{i}" for i in range(max(0, T1 - 1))]
        self.term_names = names
        kinds = [t.get("kind") for t in xf.meta["cost_terms"]] if len(xf.meta["cost_terms"]) == len(names) else [None] * len(names)
        self.term_is_box = [(k == "box") if k in ("box", "label") else
                            (any(h in n.lower() for h in BOX_HINTS) and "cls" not in n.lower() and "focal" not in n.lower()
                             and not n.lower().startswith("label"))
                            for n, k in zip(names, kinds)]
        self.R = self.cost.shape[3] if self.cost is not None else 0
        self.dense = self.cost is not None and self.sidx is None

    def assigned(self, layer: int, slot: int) -> int:
        if not self.ok or not (0 <= slot < self.N):
            return -1
        return int(self.assign.at(layer, slot))

    def assignment_path(self, slot: int) -> list[int]:
        return [self.assigned(l, slot) for l in range(self.L)]

    def winner(self, layer: int, row: int) -> int:
        if not self.ok:
            return -1
        base = layer * self.N
        data = self.assign.data
        for n in range(self.N):
            if data[base + n] == row:
                return n
        return -1

    def _pos(self, slot: int, row: int) -> int:
        if self.cost is None:
            return -1
        if self.dense:
            return row if 0 <= row < self.R else -1
        for k in range(self.R):
            if int(self.sidx.at(slot, k)) == row:
                return k
        return -1

    def terms(self, layer: int, slot: int, row: int) -> dict | None:
        """{terms: {name: v}, total, bias, box, label} or None when the pair is not stored."""
        k = self._pos(slot, row)
        if k < 0:
            return None
        T = len(self.term_names)
        vals = {self.term_names[t]: float(self.cost.at(layer, t, slot, k)) for t in range(T)}
        total = float(self.cost.at(layer, T, slot, k))
        bias = float(self.bias.at(slot)) if self.bias is not None else total - sum(vals.values())
        box = sum(v for n, v in vals.items() if self.term_is_box[self.term_names.index(n)])
        return {"terms": {n: r(v) for n, v in vals.items()}, "total": r(total), "bias": r(bias), "box": r(box),
                "label": r(sum(vals.values()) - box)}

    def stored_rows(self, slot: int) -> list[int]:
        if self.cost is None:
            return []
        if self.dense:
            return list(range(self.R))
        return [int(self.sidx.at(slot, k)) for k in range(self.R) if int(self.sidx.at(slot, k)) >= 0]

    def margin(self, layer: int, slot: int, winner: int, row: int) -> dict | None:
        """Cost of `slot` minus cost of `winner` for GT `row`, per term (positive = the winner was cheaper)."""
        a, b = self.terms(layer, slot, row), self.terms(layer, winner, row)
        if a is None or b is None:
            return None
        d = {n: r(a["terms"][n] - b["terms"][n]) for n in self.term_names}
        out = {"terms": d, "total": r(a["total"] - b["total"]), "bias": r(a["bias"] - b["bias"]),
               "box": r(a["box"] - b["box"]), "label": r(a["label"] - b["label"]), "slot": a, "winner": b}
        pos = {k: max(0.0, v) for k, v in (("box", out["box"]), ("label", out["label"]), ("bias", out["bias"]))}
        tot = sum(pos.values())
        out["decided_by"] = max(pos, key=pos.get) if tot > 0 else None
        out["shares"] = {k: r(v / tot) for k, v in pos.items()} if tot > 0 else None
        return out

    def switches(self) -> dict:
        """Assignment changes across consecutive layers."""
        if not self.ok:
            return {}
        per_pair = []
        changed_slots = set()
        for l in range(1, self.L):
            c = 0
            for n in range(self.N):
                a, b = self.assigned(l - 1, n), self.assigned(l, n)
                if a != b and (a >= 0 or b >= 0):
                    c += 1
                    changed_slots.add(n)
            per_pair.append({"from": l - 1, "to": l, "changed": c})
        gt_switch = 0
        for row in range(len(self.gt_rows)):
            ws = [self.winner(l, row) for l in range(self.L)]
            if len({w for w in ws if w >= 0}) > 1:
                gt_switch += 1
        return {"per_layer_pair": per_pair, "slots_changed": len(changed_slots), "gts_with_winner_change": gt_switch,
                "num_gts": len(self.gt_rows)}


def nearest_gt(xf: XF, center, same_cls: int | None = None, exclude_ignore: bool = True):
    best, bd = None, math.inf
    for g in xf.fr["gt"]:
        if exclude_ignore and g.get("ignore"):
            continue
        if same_cls is not None and g["cls"] != same_cls:
            continue
        d = math.hypot(g["center"][0] - center[0], g["center"][1] - center[1])
        if d < bd:
            best, bd = g, d
    return best, (bd if best is not None else None)


def slot_matching(xf: XF, slot: int, center, cls: int) -> dict:
    """Matching evidence for one slot: its assignment per layer, the nearest same-class GT's winner and the margin."""
    M = Matching(xf)
    if not M.ok:
        return {"available": False}
    L = M.L
    path = M.assignment_path(slot)
    out = {"available": True, "assignment_per_layer": [M.gt_rows[a] if 0 <= a < len(M.gt_rows) else None for a in path],
           "assigned_last": path[-1] >= 0, "assigned_any": any(a >= 0 for a in path), "term_names": M.term_names}
    g, dist = nearest_gt(xf, center, cls)
    if g is None:
        g, dist = nearest_gt(xf, center, None)
    if g is None or g["id"] not in M.row_of_gt:
        out["gt"] = None
        return out
    row = M.row_of_gt[g["id"]]
    w = M.winner(L - 1, row)
    out["gt"] = {"id": g["id"], "cls": g["cls"], "dist": r(dist), "row": row}
    out["winner_slot"] = w if w >= 0 else None
    out["winner_per_layer"] = [M.winner(l, row) for l in range(L)]
    wd = xf.det_by_slot.get(w) if w >= 0 else None
    out["winner_detection"] = ({"id": wd["id"], "score": r(wd["score"]), "status": xf.ana_by_det[wd["id"]]["status"]}
                               if wd else None)
    out["slot_cost"] = M.terms(L - 1, slot, row)
    if w >= 0 and w != slot:
        out["winner_cost"] = M.terms(L - 1, w, row)
        out["margin"] = M.margin(L - 1, slot, w, row)
    out["self_won"] = w == slot
    return out


def frame_matching(xf: XF, slots: list[int] | None = None, gt_ids: list[int] | None = None, max_n: int = 40) -> dict:
    M = Matching(xf)
    if not M.ok:
        return {"available": False, "has_gt": xf.has_gt, "needs": "explain_matching" if xf.has_gt else "gt",
                "reason": "no Hungarian capture in this frame" if xf.has_gt else "the run has no GT labels"}
    L = M.L
    per_layer = []
    for l in range(L):
        pairs = []
        for n in range(M.N):
            a = M.assigned(l, n)
            if a >= 0:
                t = M.terms(l, n, a)
                pairs.append({"slot": n, "row": a, "gt_id": M.gt_rows[a] if a < len(M.gt_rows) else None,
                              "total": t["total"] if t else None})
        per_layer.append(pairs)
    if slots is None:
        sl = [p["slot"] for p in per_layer[-1]]
        for d in xf.fr["detections"]:
            if d["score"] >= xf.score_thr() and d["query"] not in sl:
                sl.append(d["query"])
        slots = sl[:max_n]
    rows = [M.row_of_gt[g] for g in (gt_ids or M.gt_rows) if g in M.row_of_gt][:max_n]
    matrix = []
    for n in slots:
        row_vals = []
        for gi in rows:
            t = M.terms(L - 1, n, gi)
            row_vals.append(None if t is None else {"total": t["total"], "terms": t["terms"], "bias": t["bias"]})
        d = xf.det_by_slot.get(n)
        matrix.append({"slot": n, "kind": xf.slot_kind(n), "assigned": M.gt_rows[M.assigned(L - 1, n)] if M.assigned(L - 1, n) >= 0 else None,
                       "det_id": d["id"] if d else None, "status": xf.status_of_slot(n),
                       "score": r(d["score"]) if d else None, "costs": row_vals})
    gts = []
    for gi in rows:
        g = xf.gt_by_id.get(M.gt_rows[gi])
        gts.append({"row": gi, "id": M.gt_rows[gi], "cls": g["cls"] if g else None,
                    "winner_per_layer": [M.winner(l, gi) for l in range(L)]})
    return {"available": True, "num_layers": L, "term_names": M.term_names, "terms": xf.meta["cost_terms"],
            "cost_bias": xf.meta["cost_bias"], "sparse_r": None if M.dense else M.R,
            "assignments": per_layer, "switches": M.switches(), "matrix": {"slots": matrix, "gts": gts, "layer": L - 1},
            "note": "costs exist only for the R nearest GT rows per slot (m.cost_sparse_idx); missing cells are not stored"}
