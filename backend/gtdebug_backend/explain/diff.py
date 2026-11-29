"""Trace diff between two runs (W21): "why does checkpoint B produce this FP and A not?" (or the other way round).

1. Alignment of the same object in run A and run B on one frame (both runs must contain the frame):
   - explicit B detection (``b_det``, e.g. the pair of a Compare row) -> method ``given``;
   - the A target's GT (TP match, or the GT asked for) -> the B detection matched to the same GT (GT paired by id when
     both frames have identical GT id lists, else by track id) -> ``gt_match``;
   - else the nearest same-class B detection within ``radius`` (default dist_thr) of the A box -> ``nearest_detection``;
   - else the nearest B query slot whose last-layer box (q.layer.center / cls) is within the radius -> ``nearest_slot``
     (explains why B did not decode / output it);
   - else no B counterpart: the diff carries only the A side (``aligned`` false).
   A GT target without an A detection is aligned the same way on the A side.
2. Both traces are built with the same parameters and diffed link by link (links 1-11 of EXPLAIN_DESIGN.md §3):
   status, score / rank / margins, contributions per map and layer, ablation deltas, matching margins and the deciding
   term, funnel, memory / lineage, the layer at which the score crossed the threshold, sensor points, verdict.
3. Every change gets a magnitude in [0, 1] (categorical flips have fixed magnitudes, numbers are |delta| / scale,
   clipped; see SCALES / FLIPS). A link's magnitude is its largest change; links and changes are ranked by magnitude
   and each link gets a one-line summary. Magnitudes are a reading order, not a statistic.
"""
from __future__ import annotations

import math

from ..analysis import analyze_frame
from ..hypotheses import Params
from ..store import BadRequest, NotFound, Run
from .common import XF, r
from .trace import COMPETE_M, build_trace

DIFF_VERSION = "trace-diff-1.0.0"
LINK_TITLES = {"outcome": "Outcome", "output": "Output stage", "origin": "Query origin", "layers": "Layer evolution",
               "looked": "Where it looked", "saw": "What it saw", "talked": "Who it talked to",
               "matching": "Matching (Hungarian)", "memory": "Memory consequence", "sensors": "Sensor evidence",
               "verdict": "Verdict"}
# numeric change scales: magnitude = min(1, |delta| / scale)
SCALES = {"score": 0.3, "logit_margin": 2.0, "rank": 50.0, "class_margin": 3.0, "layer_score": 0.3, "share": 1.0,
          "drop": 0.3, "margin": 2.0, "shift_m": 3.0, "attn": 0.2, "weight": 1.0, "delta": 1.0, "count": 5.0}
# categorical flips: fixed magnitude
FLIPS = {"status": 1.0, "decoded": 0.9, "top_factor": 0.8, "crosses": 0.6, "self_won": 0.7, "assigned_any": 0.6,
         "kept": 0.5, "kept_by_boost": 0.6, "slot_group": 0.5, "winner": 0.4, "decided_by": 0.4, "topk_keep": 0.6,
         "gt_lost": 0.5, "dominant_sensor": 0.6, "cls": 0.7}


# ---------------------------------------------------------------- alignment

def _dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _gt_map(fa: dict, fb: dict):
    """A GT id -> B GT id (identical id lists: by id; else by track id)."""
    ida, idb = [g["id"] for g in fa["gt"]], [g["id"] for g in fb["gt"]]
    if ida == idb:
        return (lambda g: g), "id"
    tb = {g["track_id"]: g["id"] for g in fb["gt"] if g.get("track_id", -1) >= 0 and not g.get("ignore")}
    ta = {g["id"]: g.get("track_id", -1) for g in fa["gt"]}
    return (lambda g: tb.get(ta.get(g, -1))), "track_id"


def _nearest_slot(xf: XF, center, cls, radius: float):
    ct, cl = xf.t("q.layer.center"), xf.t("q.layer.cls")
    if ct is None or len(ct.shape) != 3:
        return None, None
    L, N, _ = ct.shape
    best, bd = None, radius
    base = (L - 1) * N * 3
    for n in range(N):
        if cls is not None and cl is not None and int(cl.at(L - 1, n)) != cls:
            continue
        d = math.hypot(ct.data[base + 3 * n] - center[0], ct.data[base + 3 * n + 1] - center[1])
        if d <= bd:
            best, bd = n, d
    return best, (bd if best is not None else None)


def _find(xf: XF, ana: dict, center, cls, gt_id, radius: float):
    """(target {det, slot}, method, dist) on one side for an object at center (class cls, optional GT id)."""
    if gt_id is not None:
        g = next((x for x in ana["gt"] if x["id"] == gt_id), None)
        if g and g.get("status") == "TP" and g.get("det_id") is not None:
            d = xf.det_by_id.get(g["det_id"])
            return {"det": g["det_id"], "slot": d["query"] if d else None}, "gt_match", r(_dist(d["center"], center), 3) if d else None
    best, bd = None, radius
    for d in xf.fr["detections"]:
        if cls is not None and d["cls"] != cls:
            continue
        dd = _dist(d["center"], center)
        if dd <= bd:
            best, bd = d, dd
    if best is not None:
        return {"det": best["id"], "slot": best["query"]}, "nearest_detection", r(bd, 3)
    n, dn = _nearest_slot(xf, center, cls, radius)
    if n is not None:
        d = xf.det_by_slot.get(n)
        return {"det": d["id"] if d else None, "slot": n}, "nearest_slot", r(dn, 3)
    return None, "none", None


def align(run_a: Run, run_b: Run, seq: str, index: int, p: Params, det: int | None = None, slot: int | None = None,
          gt: int | None = None, b_det: int | None = None, radius: float | None = None) -> dict:
    run_b.check_frame(seq, index)
    radius = p.dist_thr if radius is None else float(radius)
    xa, xb = XF(run_a, seq, index, p), XF(run_b, seq, index, p)
    aa, ab = analyze_frame(run_a, seq, index, p), analyze_frame(run_b, seq, index, p)
    gmap, paired_by = _gt_map(xa.fr, xb.fr)
    a_t, a_method, gt_a = None, "given", None
    if det is not None:
        d = xa.det_by_id.get(det)
        if d is None:
            raise NotFound(f"no detection {det} in run {run_a.key} {seq}/{index}")
        a_t = {"det": det, "slot": d["query"]}
    elif slot is not None:
        if not 0 <= slot < xa.N:
            raise BadRequest(f"slot {slot} out of range [0, {xa.N})")
        d = xa.det_by_slot.get(slot)
        a_t = {"det": d["id"] if d else None, "slot": slot}
    elif gt is not None:
        g = xa.gt_by_id.get(gt)
        if g is None:
            raise NotFound(f"no GT {gt} in run {run_a.key} {seq}/{index}")
        gt_a = gt
        a_t, a_method, _ = _find(xa, aa, g["center"], g["cls"], gt, radius)
        if a_t is None:
            raise NotFound(f"run {run_a.key} has no detection or slot within {radius:g} m of GT {gt}")
    else:
        raise BadRequest("give det, slot or gt")
    # the A object's box and GT anchor
    if a_t["det"] is not None:
        da = xa.det_by_id[a_t["det"]]
        center, cls = da["center"], da["cls"]
        an = xa.ana_by_det.get(a_t["det"])
        if gt_a is None and an and an.get("matched"):
            gt_a = an["gt_id"]
    else:
        c = xa.block("q.layer.center", xa.L - 1, a_t["slot"])
        if not c:
            raise NotFound(f"slot {a_t['slot']} is not decoded and the frame has no per-layer tensors")
        center = c
        cl = xa.at("q.layer.cls", xa.L - 1, a_t["slot"])
        cls = int(cl) if cl is not None else None
        if gt is not None:
            cls = xa.gt_by_id[gt]["cls"]
    gt_b = gmap(gt_a) if gt_a is not None else None
    if b_det is not None:
        d = xb.det_by_id.get(b_det)
        if d is None:
            raise NotFound(f"no detection {b_det} in run {run_b.key} {seq}/{index}")
        b_t, b_method, b_dist = {"det": b_det, "slot": d["query"]}, "given", r(_dist(d["center"], center), 3)
    else:
        b_t, b_method, b_dist = _find(xb, ab, center, cls, gt_b, radius)
    return {"radius_m": radius, "gt_paired_by": paired_by, "a": {**a_t, "method": a_method}, "gt_a": gt_a, "gt_b": gt_b,
            "b": ({**b_t, "method": b_method} if b_t else None), "method": b_method, "dist_m": b_dist,
            "aligned": b_t is not None, "center": [r(v, 2) for v in center[:2]], "cls": cls}


# ---------------------------------------------------------------- change records

def _chg(key, label, a, b, mag, delta=None, unit="") -> dict:
    return {"key": key, "label": label, "a": a, "b": b, "delta": r(delta) if delta is not None else None,
            "magnitude": r(max(0.0, min(1.0, mag))), "unit": unit}


def _num(out, key, label, a, b, scale, unit=""):
    if a is None and b is None:
        return
    if a is None or b is None:
        out.append(_chg(key, label, r(a), r(b), 0.5))
        return
    d = float(b) - float(a)
    if abs(d) < 1e-9:
        return
    out.append(_chg(key, label, r(a), r(b), abs(d) / SCALES[scale], d, unit))


def _flip(out, key, label, a, b, flip):
    if a == b or (a is None and b is None):
        return
    out.append(_chg(key, label, a, b, FLIPS[flip]))


def _links(tr):
    return {lk["id"]: lk for lk in (tr or {}).get("links", [])}


def _data(L, lid):
    return (L.get(lid) or {}).get("data") or {}


def _fmt(v):
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.3g}"
    return str(v)


def diff_traces(ta: dict, tb: dict) -> list[dict]:
    """Link-by-link diff of two traces: [{id, title, kind_a, kind_b, summary_a, summary_b, changes, magnitude, summary}]."""
    A, B = _links(ta), _links(tb)
    out = []
    for lid, title in LINK_TITLES.items():
        a, b = _data(A, lid), _data(B, lid)
        ch: list = []
        if lid == "outcome":
            _flip(ch, "status", "status", ta.get("status"), tb.get("status"), "status")
            _num(ch, "score", "score", a.get("score"), b.get("score"), "score")
            _flip(ch, "cls", "class", a.get("cls"), b.get("cls"), "cls")
            ga = next((g for g in a.get("nearest_gts") or [] if g.get("same_class")), None)
            gb = next((g for g in b.get("nearest_gts") or [] if g.get("same_class")), None)
            _num(ch, "gt_dist", "distance to the nearest same-class GT", ga and ga.get("dist"), gb and gb.get("dist"), "shift_m", "m")
            _flip(ch, "decoded", "decoded as a detection", ta.get("detection") is not None, tb.get("detection") is not None, "decoded")
        elif lid == "output":
            _num(ch, "logit_margin", "logit margin to the score threshold", a.get("logit_margin_to_thr"), b.get("logit_margin_to_thr"), "logit_margin")
            _num(ch, "rank", "rank", a.get("rank"), b.get("rank"), "rank")
            _num(ch, "class_margin", "class margin (top-2 logits)", a.get("class_margin"), b.get("class_margin"), "class_margin")
            _flip(ch, "topk_keep", "in the top-k", a.get("topk_keep"), b.get("topk_keep"), "topk_keep")
            _flip(ch, "score_thr_keep", "above the score threshold", a.get("score_thr_keep"), b.get("score_thr_keep"), "topk_keep")
        elif lid == "origin":
            _flip(ch, "slot_group", "slot group", a.get("group") or a.get("kind"), b.get("group") or b.get("kind"), "slot_group")
            la, lb = a.get("lineage") or {}, b.get("lineage") or {}
            if la or lb:
                _num(ch, "lineage_len", "frames carried in memory", len(la.get("ancestors") or []), len(lb.get("ancestors") or []), "count")
                _flip(ch, "gt_lost", "lineage lost its GT", la.get("gt_lost"), lb.get("gt_lost"), "gt_lost")
                _flip(ch, "boost_recent", "an ancestor kept only by the boost", la.get("boost_recent"), lb.get("boost_recent"), "kept_by_boost")
        elif lid == "layers":
            sa = [x.get("score") for x in a.get("layers") or []]
            sb = [x.get("score") for x in b.get("layers") or []]
            ca, cb = a.get("cross_layer"), b.get("cross_layer")
            if (ca is None) != (cb is None):
                ch.append(_chg("crosses", "crosses the threshold", ca is not None, cb is not None, FLIPS["crosses"]))
            elif ca != cb:
                L = max(2, len(sa), len(sb))
                ch.append(_chg("cross_layer", "layer where it crossed the threshold", ca, cb, abs(cb - ca) / (L - 1), cb - ca))
            for l, (x, y) in enumerate(zip(sa, sb)):
                if x is not None and y is not None and abs(y - x) > 1e-6:
                    ch.append(_chg(f"layer_score:{l}", f"score at layer {l}", r(x), r(y), abs(y - x) / SCALES["layer_score"], y - x))
            _num(ch, "sattn_share", "self-attention share at the crossing", a.get("sattn_share_at_cross"), b.get("sattn_share_at_cross"), "share")
            _flip(ch, "driver", "update that drove the crossing", a.get("driver"), b.get("driver"), "decided_by")
        elif lid == "looked":
            pa, pb = (a.get("points") or [None])[-1], (b.get("points") or [None])[-1]
            if pa and pb and pa.get("point") and pb.get("point"):
                d = _dist(pa["point"], pb["point"])
                if d > 1e-3:
                    ch.append(_chg("sample_shift", "last-layer sample point shift", pa["point"], pb["point"], d / SCALES["shift_m"], d, "m"))
            _num(ch, "oob_maps", "maps sampled out of bounds (last layer)", len(a.get("oob_last_layer") or []) if a else None,
                 len(b.get("oob_last_layer") or []) if b else None, "count")
        elif lid == "saw":
            gda, gdb = a.get("group_drops") or {}, b.get("group_drops") or {}
            for g in sorted(set(gda) | set(gdb)):
                _num(ch, f"drop:{g}", f"{g} ablation drop", gda.get(g), gdb.get(g), "drop")
            ma = ((a.get("contrib") or {}).get("group_shares") or {}).get("mean") or {}
            mb = ((b.get("contrib") or {}).get("group_shares") or {}).get("mean") or {}
            for g in sorted(set(ma) | set(mb)):
                _num(ch, f"share:{g}", f"{g} contribution share (mean over layers)", ma.get(g), mb.get(g), "share")
            cpa, cpb = (a.get("contrib") or {}).get("contrib"), (b.get("contrib") or {}).get("contrib")
            maps = a.get("maps") or b.get("maps") or []
            if cpa and cpb:
                best = None
                for l, (ra_, rb_) in enumerate(zip(cpa, cpb)):
                    for m, (x, y) in enumerate(zip(ra_, rb_)):
                        if x is None or y is None:
                            continue
                        if best is None or abs(y - x) > best[0]:
                            best = (abs(y - x), l, m, x, y)
                if best and best[0] > 1e-4:
                    _, l, m, x, y = best
                    ch.append(_chg("contrib_max", f"largest per-map change: {maps[m] if m < len(maps) else m} at layer {l}",
                                   r(x), r(y), abs(y - x) / SCALES["share"], y - x))
            aba = {x["name"]: x for x in ((a.get("ablation") or {}).get("ablations") or []) if x.get("delta") is not None}
            abb = {x["name"]: x for x in ((b.get("ablation") or {}).get("ablations") or []) if x.get("delta") is not None}
            for nm in sorted(set(aba) & set(abb)):
                if nm.startswith("drop:") and nm[5:] in ("camera_all", "lidar", "radar"):
                    continue  # already in the group drops
                _num(ch, f"ablation:{nm}", f"Δscore under {nm}", aba[nm]["delta"], abb[nm]["delta"], "drop")
            if bool(aba) != bool(abb):
                ch.append(_chg("ablation_available", "ablations captured for the slot", bool(aba), bool(abb), 0.2))
        elif lid == "talked":
            _num(ch, "attn_competitor", "attention to the competing slot", a.get("attn_to_competitor"), b.get("attn_to_competitor"), "attn")
            na, nb = (a.get("no_self_attn") or {}).get("delta"), (b.get("no_self_attn") or {}).get("delta")
            _num(ch, "no_self_attn", "Δscore without self-attention", na, nb, "drop")
            _num(ch, "duplicates", "metric duplicates", len(a.get("duplicates") or []), len(b.get("duplicates") or []), "count")
        elif lid == "matching":
            if a.get("available") or b.get("available"):
                _flip(ch, "assigned_any", "assigned a GT at some layer", a.get("assigned_any"), b.get("assigned_any"), "assigned_any")
                _flip(ch, "self_won", "wins the nearest GT", a.get("self_won"), b.get("self_won"), "self_won")
                far = lambda x: ((x.get("gt") or {}).get("dist") or 0.0) > COMPETE_M  # noqa: E731  (not competed for)
                ma, mb = ({}, {}) if far(a) and far(b) else (a.get("margin") or {}, b.get("margin") or {})
                _num(ch, "margin_total", "Hungarian margin to the winner (total)", ma.get("total"), mb.get("total"), "margin")
                for part in ("box", "label", "bias"):
                    _num(ch, f"margin_{part}", f"margin, {part} terms", ma.get(part), mb.get(part), "margin")
                _flip(ch, "decided_by", "deciding cost term", ma.get("decided_by"), mb.get("decided_by"), "decided_by")
                ta_, tb_ = ma.get("terms") or {}, mb.get("terms") or {}
                for t in sorted(set(ta_) & set(tb_)):
                    _num(ch, f"term:{t}", f"margin term {t}", ta_[t], tb_[t], "margin")
        elif lid == "memory":
            _flip(ch, "kept", "kept in memory", a.get("kept"), b.get("kept"), "kept")
            _flip(ch, "kept_by_boost", "kept only by the active-track boost", a.get("kept_by_boost"), b.get("kept_by_boost"), "kept_by_boost")
            _num(ch, "boosted_score", "memory selection score", a.get("boosted_score"), b.get("boosted_score"), "score")
            fa = sum(1 for x in a.get("next") or [] if x.get("status") == "FP") if a else None
            fb = sum(1 for x in b.get("next") or [] if x.get("status") == "FP") if b else None
            _num(ch, "next_fp", "FP frames of its continuation", fa, fb, "count")
        elif lid == "sensors":
            sa, sb = a.get("sensors") or {}, b.get("sensors") or {}
            for sid in sorted(set(sa) & set(sb)):
                x, y = sa[sid].get("points"), sb[sid].get("points")
                if x is not None and y is not None and x != y:
                    ch.append(_chg(f"points:{sid}", f"{sid} points in the box", x, y,
                                   abs(math.log1p(y) - math.log1p(x)) / math.log1p(50), y - x))
        elif lid == "verdict":
            fa = {f["code"]: f for f in ta.get("factors") or []}
            fb = {f["code"]: f for f in tb.get("factors") or []}
            top_a = (ta.get("factors") or [{}])[0].get("code") if ta.get("factors") else None
            top_b = (tb.get("factors") or [{}])[0].get("code") if tb.get("factors") else None
            _flip(ch, "top_factor", "top factor", top_a, top_b, "top_factor")
            for c in sorted(set(fa) | set(fb)):
                _num(ch, f"factor:{c}", f"factor {c} weight", (fa.get(c) or {}).get("weight", 0.0), (fb.get(c) or {}).get("weight", 0.0), "weight")
        ch.sort(key=lambda x: (-x["magnitude"], x["key"]))
        mag = ch[0]["magnitude"] if ch else 0.0
        la, lb = A.get(lid) or {}, B.get(lid) or {}
        summ = (f"{title}: " + "; ".join(f"{c['label']} {_fmt(c['a'])} → {_fmt(c['b'])}" for c in ch[:3])) if ch else f"{title}: no change"
        out.append({"id": lid, "title": title, "kind_a": la.get("kind"), "kind_b": lb.get("kind"),
                    "summary_a": la.get("summary"), "summary_b": lb.get("summary"), "changes": ch, "magnitude": r(mag),
                    "summary": summ})
    return out


def trace_diff(run_a: Run, run_b: Run, seq: str, index: int, p: Params, det: int | None = None, slot: int | None = None,
               gt: int | None = None, b_det: int | None = None, radius: float | None = None,
               workspace_root: str | None = None) -> dict:
    al = align(run_a, run_b, seq, index, p, det, slot, gt, b_det, radius)
    ta = build_trace(run_a, seq, index, p, det_id=al["a"]["det"], slot=al["a"]["slot"] if al["a"]["det"] is None else None,
                     workspace_root=workspace_root)
    out = {"version": DIFF_VERSION, "run_a": run_a.key, "run_b": run_b.key, "seq_id": seq, "index": index,
           "params": {"dist_thr": p.dist_thr, "score_thr": p.score_thr}, "alignment": al,
           "a": _side(ta), "b": None, "links": [], "ranked": [], "what_changed": []}
    if not al["aligned"]:
        out["headline"] = (f"run {run_b.key} has nothing within {al['radius_m']:g} m of this object "
                           f"(no detection, no query slot of the same class): it does not see it at all")
        return out
    tb = build_trace(run_b, seq, index, p, det_id=al["b"]["det"], slot=al["b"]["slot"] if al["b"]["det"] is None else None,
                     workspace_root=workspace_root)
    out["b"] = _side(tb)
    links = diff_traces(ta, tb)
    out["links"] = links
    out["ranked"] = [{"id": x["id"], "title": x["title"], "magnitude": x["magnitude"], "summary": x["summary"]}
                     for x in sorted(links, key=lambda x: (-x["magnitude"], list(LINK_TITLES).index(x["id"]))) if x["changes"]]
    allc = [{**c, "link": x["id"], "link_title": x["title"]} for x in links for c in x["changes"]]
    allc.sort(key=lambda c: (-c["magnitude"], list(LINK_TITLES).index(c["link"]), c["key"]))
    out["what_changed"] = allc[:15]
    sa, sb = out["a"], out["b"]
    lead = out["ranked"][0]["summary"] if out["ranked"] else "no difference in the evidence chain"
    out["headline"] = (f"A {sa['status']} (score {_fmt(sa['score'])}, top factor {sa['top_factor'] or '—'}) → "
                       f"B {sb['status']} (score {_fmt(sb['score'])}, top factor {sb['top_factor'] or '—'}). Largest change: {lead}")
    return out


def _side(tr: dict) -> dict:
    det = tr.get("detection")
    top = (tr.get("factors") or [None])[0]
    out_score = _data(_links(tr), "output").get("score")
    return {"run": tr.get("run"), "status": tr.get("status"), "slot": tr.get("slot"), "det_id": det["id"] if det else None,
            "score": r(det["score"] if det else out_score), "box": tr.get("box"),
            "top_factor": top["code"] if top else None, "top_kind": top["kind"] if top else None,
            "factors": (tr.get("factors") or [])[:6], "planted": tr.get("planted"),
            "links": [{"id": lk["id"], "kind": lk["kind"], "summary": lk["summary"]} for lk in tr.get("links", [])]}
