"""Run-level aggregates of the sparse head internals (design section 3, Sparse Internals tab).

Cached by content key (run signature + parameters), like the studies runner. Each section says whether its
capability was captured; a section without data carries ``needs`` with the capture flag.

W30: RAM (``explain.internals``) -> disk tier (producer ``explain.internals``, resources/persist.py; key = content
key + explain knowledge files + code version of the explain package) -> compute; one computation per key at a time
with bounded waits (guard.singleflight).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
from collections import OrderedDict

from ..hypotheses import Params
from ..resources import persist as PS
from ..resources.registry import MappingCache
from ..store import Run
from ..studies.runner import run_signature
from .common import XF, map_groups, r, run_has_gt
from .contrib import group_shares
from .dn import NOISE_BINS, bin_labels, dn_records, noise_bin
from .funnel import frame_funnel
from .matching import Matching
from .trace import build_trace

VERSION = "explain-internals-1.0.0"
EXPLAIN_CODE = ("gtdebug_backend.explain.*", "gtdebug_backend.analysis", "gtdebug_backend.hypotheses",
                "gtdebug_backend.matching", "gtdebug_backend.lineage", "gtdebug_backend.profile",
                "gtdebug_backend.studies.runner", "gtdebug_backend.det3d_common")
P_INTERNALS = PS.producer("explain.internals", VERSION, EXPLAIN_CODE, ram_caches=("explain.internals",),
                          description="run-level aggregates of the sparse head internals (Sparse Internals tab)")
DIST_BINS = [0, 30, 60, 100, 1e9]
MAX_FRAMES = 400
MAX_TRACES = 800
WAIT_S = 300.0              # a request waits at most this long for another request's computation (then 503 busy)
_lock = threading.Lock()


def _hist(vals, lo, hi, bins):
    out = [0] * bins
    if hi <= lo:
        return out
    for v in vals:
        if v is None or not math.isfinite(v):
            continue
        k = int((v - lo) / (hi - lo) * bins)
        out[min(bins - 1, max(0, k))] += 1
    return out


def _dist_bin(c) -> int:
    d = math.hypot(c[0], c[1])
    for i in range(len(DIST_BINS) - 1):
        if DIST_BINS[i] <= d < DIST_BINS[i + 1]:
            return i
    return len(DIST_BINS) - 2


def content_key(run: Run, p: Params) -> str:
    sig = {"v": VERSION, "run": run_signature(run), "params": list(p.key())}
    return hashlib.sha256(json.dumps(sig, sort_keys=True).encode()).hexdigest()[:24]


def frames_of(run: Run, max_frames: int = MAX_FRAMES) -> list[tuple[str, int]]:
    allf = [(s, i) for s, idxs in run.seq_frames.items() for i in idxs]
    step = max(1, math.ceil(len(allf) / max_frames))
    return allf[::step]


def compute(run: Run, p: Params, workspace_root: str | None = None) -> dict:
    t0 = time.perf_counter()
    frames = frames_of(run)
    has_gt = run_has_gt(run)
    maps, groups = list(run.feature_map_ids), map_groups(run)
    M, L = len(maps), run.num_layers
    gkeys = sorted(set(groups))
    sg = [g["id"] for g in run.profile["slot_groups"]]
    seen_caps = {k: 0 for k in ("explain_logits", "explain_topk", "explain_matching", "explain_dn", "explain_contrib", "explain_attrib")}
    # accumulators
    fun = {"frames": 0, "slots": 0, "topk": 0, "output": 0, "above_thr": 0, "tp": 0, "fp": 0, "fn": 0,
           "memory_kept": 0, "kept_by_boost": 0}
    score_hist = {g: [0] * 20 for g in sg}
    logit_hist = {g: [0] * 32 for g in sg}
    LOG_LO, LOG_HI = -10.0, 6.0
    c_sum = {}        # status -> [L][M] sums, n
    c_cls, c_dist = {}, {}
    oob = {"n": 0, "sum": [[0] * M for _ in range(L)]}
    sw = {"pairs": [0] * max(0, L - 1), "slots_changed": 0, "gts_changed": 0, "gts": 0, "frames": 0}
    cost_vals: dict = {}
    term_names: list = []
    dn_cells: dict = {}
    dn_layers: dict = {}
    dn_neg = [0, 0.0]
    mem = {"fp_total": 0, "fp_memory": 0, "fp_parent_boost": 0, "boosted": 0, "boosted_next_fp": 0}
    traces = 0
    fac_count: dict = {}
    fac_by_group: dict = {}
    planted = (run.manifest.get("synthetic") or {}).get("planted_causes") or []
    pl_key = {(x["seq_id"], x["index"], x["det_id"]): x for x in planted}
    pl_res: dict = {}
    prev_boost: dict = {}
    from ..guard import pace
    for seq, i in frames:
        pace(frames=f"{seq}#{i}")   # W31: deadline / cancel / pause between frames
        xf = XF(run, seq, i, p)
        for k in seen_caps:
            if xf.caps()[k]:
                seen_caps[k] += 1
        ff = frame_funnel(xf)
        fun["frames"] += 1
        st = {s["stage"]: s["n"] for s in ff["stages"]}
        fun["slots"] += st["slots"]
        fun["topk"] += st["topk"]
        fun["output"] += st["output"]
        fun["above_thr"] += st["above_thr"]
        if ff["status_counts"]:
            for k in ("tp", "fp", "fn"):
                fun[k] += ff["status_counts"][k] or 0
        if ff["memory"].get("available"):
            fun["memory_kept"] += ff["memory"]["kept"]
            fun["kept_by_boost"] += ff["memory"].get("kept_by_boost", 0)
        scores = xf.final_scores()
        lg = xf.t("q.layer.logits")
        for g in run.profile["slot_groups"]:
            rng_ = range(g["start"], min(xf.N, g["start"] + g["count"]))
            if scores is not None:
                score_hist[g["id"]] = [a + b for a, b in zip(score_hist[g["id"]], _hist((scores[n] for n in rng_), 0, 1, 20))]
            if lg is not None:
                Ln, Nn, K = lg.shape
                base = (Ln - 1) * Nn * K
                mx = (max(lg.data[base + n * K: base + n * K + K]) for n in rng_)
                logit_hist[g["id"]] = [a + b for a, b in zip(logit_hist[g["id"]], _hist(mx, LOG_LO, LOG_HI, 32))]
        # contributions and OOB over above-threshold detections
        ct, ob = xf.t("q.layer.contrib"), xf.t("q.layer.sample_oob")
        for d in xf.fr["detections"]:
            if d["score"] < p.score_thr:
                continue
            stt = xf.ana_by_det[d["id"]]["status"] if has_gt else "ALL"
            n = d["query"]
            if ct is not None:
                a = c_sum.setdefault(stt, {"n": 0, "sum": [[0.0] * M for _ in range(L)]})
                a["n"] += 1
                for l in range(L):
                    b = ct.block(l, n)
                    for m in range(M):
                        a["sum"][l][m] += b[m]
                last = ct.block(L - 1, n)
                gsh = {k: 0.0 for k in gkeys}
                for v, g in zip(last, groups):
                    gsh[g] += v
                for key, dct in ((run.classes[d["cls"]], c_cls), (_dist_bin(d["center"]), c_dist)):
                    e = dct.setdefault((stt, key), {"n": 0, **{k: 0.0 for k in gkeys}})
                    e["n"] += 1
                    for k in gkeys:
                        e[k] += gsh[k]
            if ob is not None:
                oob["n"] += 1
                for l in range(L):
                    b = ob.block(l, n)
                    for m in range(M):
                        oob["sum"][l][m] += b[m]
        # matching
        mt = Matching(xf)
        if mt.ok:
            term_names = mt.term_names
            s_ = mt.switches()
            sw["frames"] += 1
            for k, pp in enumerate(s_["per_layer_pair"]):
                sw["pairs"][k] += pp["changed"]
            sw["slots_changed"] += s_["slots_changed"]
            sw["gts_changed"] += s_["gts_with_winner_change"]
            sw["gts"] += s_["num_gts"]
            for n in range(mt.N):
                a = mt.assigned(mt.L - 1, n)
                if a < 0:
                    continue
                t = mt.terms(mt.L - 1, n, a)
                if t is None:
                    continue
                for nm, v in t["terms"].items():
                    lst = cost_vals.setdefault(nm, [])
                    if len(lst) < 20000:
                        lst.append(v)
        # DN
        recs = dn_records(xf)
        if recs:
            for x in recs:
                if x["negative"]:
                    dn_neg[0] += 1
                    dn_neg[1] += x["score"][-1] or 0.0
                    continue
                if x["noise_m"] is None:
                    continue
                cell = dn_cells.setdefault((x["cls"], noise_bin(x["noise_m"])), [0, 0.0, 0.0])
                cell[0] += 1
                cell[1] += x["err_m"][-1]
                cell[2] += x["noise_m"]
                pl = dn_layers.setdefault(x["cls"], [[0, 0.0] for _ in x["err_m"]])
                for l, e in enumerate(x["err_m"]):
                    pl[l][0] += 1
                    pl[l][1] += e
        # memory boost -> FP
        kb = xf.t("mem.kept_by_boost")
        pb = prev_boost.get(seq)
        inv_prev = pb[1] if pb and pb[0] == run.prev_index(seq, i) else None
        if has_gt:
            for d in xf.fr["detections"]:
                if xf.ana_by_det[d["id"]]["status"] != "FP":
                    continue
                mem["fp_total"] += 1
                n = d["query"]
                if run.slots.is_memory(n) and run.temporal:
                    mem["fp_memory"] += 1
                    if inv_prev is not None and (n - run.memory_start) in inv_prev:
                        mem["fp_parent_boost"] += 1
        if kb is not None and run.temporal:
            mss = xf.fr.get("memory_selected_slots") or []
            boosted_pos = {j for j, s in enumerate(mss) if kb.data[s]}
            mem["boosted"] += len(boosted_pos)
            ni = run.next_index(seq, i)
            if ni is not None and has_gt and boosted_pos:
                nxf = XF(run, seq, ni, p)
                for j in boosted_pos:
                    if nxf.status_of_slot(run.slots.memory_slot(j)) == "FP":
                        mem["boosted_next_fp"] += 1
            prev_boost[seq] = (i, boosted_pos)
        else:
            prev_boost[seq] = None
        # top factor per FP (light traces)
        if has_gt and traces < MAX_TRACES:
            for d in xf.fr["detections"]:
                if xf.ana_by_det[d["id"]]["status"] != "FP" or traces >= MAX_TRACES:
                    continue
                traces += 1
                try:
                    tr = build_trace(run, seq, i, p, det_id=d["id"], workspace_root=workspace_root, light=True)
                except Exception:  # one broken frame must not kill the aggregate
                    continue
                top = tr["factors"][0] if tr["factors"] else None
                code = top["code"] if top else "none"
                kind = top["kind"] if top else "hypothesis"
                fac_count.setdefault(code, {"n": 0, "measured": 0})
                fac_count[code]["n"] += 1
                fac_count[code]["measured"] += kind == "measured"
                g = run.slots.group(d["query"])
                fac_by_group.setdefault(g["id"] if g else "other", {}).setdefault(code, 0)
                fac_by_group[g["id"] if g else "other"][code] += 1
                x = pl_key.get((seq, i, d["id"]))
                if x:
                    e = pl_res.setdefault(x["cause"], {"cause": x["cause"], "expected_factor": x["expected_factor"],
                                                       "n": 0, "top1": 0, "top2": 0, "confused_with": {}})
                    e["n"] += 1
                    codes = [f["code"] for f in tr["factors"][:2]]
                    if codes and codes[0] == x["expected_factor"]:
                        e["top1"] += 1
                    else:
                        e["confused_with"][code] = e["confused_with"].get(code, 0) + 1
                    if x["expected_factor"] in codes:
                        e["top2"] += 1
    nf = max(1, fun["frames"])
    out = {"run": run.key, "params": {"dist_thr": p.dist_thr, "score_thr": p.score_thr}, "has_gt": has_gt,
           "frames_used": fun["frames"], "frames_total": run.num_frames(), "maps": maps, "map_groups": groups,
           "classes": run.classes, "slot_groups": sg, "capability_frames": seen_caps}
    out["funnel"] = {**fun, "per_frame": {k: r(v / nf, 2) for k, v in fun.items() if k != "frames"},
                     "measured": seen_caps["explain_topk"] > 0, "needs": None if seen_caps["explain_topk"] else "explain_topk"}
    out["scores"] = {"edges": [i / 20 for i in range(21)], "by_group": score_hist,
                     "logit_edges": [LOG_LO + k * (LOG_HI - LOG_LO) / 32 for k in range(33)],
                     "logits_by_group": logit_hist if seen_caps["explain_logits"] else None,
                     "needs_logits": None if seen_caps["explain_logits"] else "explain_logits"}
    if c_sum:
        by_status = {}
        for stt, a in c_sum.items():
            mean = [[r(v / a["n"]) for v in row] for row in a["sum"]]
            by_status[stt] = {"n": a["n"], "mean": mean, "groups": group_shares(mean, groups)}

        def fold(dct, labels):
            rows = []
            for (stt, key), e in sorted(dct.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
                rows.append({"status": stt, "key": labels(key), "n": e["n"], **{k: r(e[k] / e["n"]) for k in gkeys}})
            return rows
        dl = [f"{DIST_BINS[k]}-{DIST_BINS[k + 1]:g} m" if DIST_BINS[k + 1] < 1e8 else f">= {DIST_BINS[k]} m" for k in range(len(DIST_BINS) - 1)]
        out["contrib"] = {"available": True, "by_status": by_status, "by_class": fold(c_cls, lambda k: k),
                          "by_distance": fold(c_dist, lambda k: dl[k]), "groups": gkeys}
    else:
        out["contrib"] = {"available": False, "needs": "explain_contrib"}
    out["oob"] = ({"available": True, "n": oob["n"], "rate": [[r(v / oob["n"]) for v in row] for row in oob["sum"]]}
                  if oob["n"] else {"available": False, "needs": "explain_contrib"})
    if sw["frames"]:
        hists = {}
        for nm, vals in cost_vals.items():
            lo, hi = (min(vals), max(vals)) if vals else (0, 1)
            if hi <= lo:
                hi = lo + 1
            hists[nm] = {"lo": r(lo), "hi": r(hi), "counts": _hist(vals, lo, hi, 24), "n": len(vals),
                         "mean": r(sum(vals) / len(vals)) if vals else None}
        out["matching"] = {"available": True, "frames": sw["frames"], "switches_per_layer_pair": sw["pairs"],
                           "slots_changed_per_frame": r(sw["slots_changed"] / sw["frames"], 2),
                           "gts_with_winner_change_share": r(sw["gts_changed"] / sw["gts"]) if sw["gts"] else None,
                           "term_names": term_names, "cost_hist_assigned_last_layer": hists}
    else:
        out["matching"] = {"available": False, "needs": "explain_matching" if has_gt else "gt"}
    if dn_cells:
        by_class = []
        for k in sorted({c for c, _ in dn_cells}):
            bins = []
            for b in range(len(NOISE_BINS) - 1):
                n, s, z = dn_cells.get((k, b), [0, 0.0, 0.0])
                bins.append({"n": n, "err_m": r(s / n) if n else None, "noise_m": r(z / n) if n else None})
            by_class.append({"cls": k, "class_name": run.classes[k] if 0 <= k < len(run.classes) else str(k), "bins": bins,
                             "per_layer_err_m": [r(s / n) if n else None for n, s in dn_layers.get(k, [])]})
        out["dn"] = {"available": True, "bins": bin_labels(), "by_class": by_class,
                     "negatives": {"n": dn_neg[0], "mean_score_last": r(dn_neg[1] / dn_neg[0]) if dn_neg[0] else None}}
    else:
        out["dn"] = {"available": False, "needs": "explain_dn" if has_gt else "gt"}
    out["memory"] = {"available": run.temporal, "measured": seen_caps["explain_topk"] > 0,
                     "kept": fun["memory_kept"], "kept_by_boost": fun["kept_by_boost"],
                     "kept_by_boost_rate": r(fun["kept_by_boost"] / fun["memory_kept"]) if fun["memory_kept"] else None,
                     "fp_total": mem["fp_total"], "fp_memory": mem["fp_memory"], "fp_parent_kept_by_boost": mem["fp_parent_boost"],
                     "kept_by_boost_fp_share": r(mem["fp_parent_boost"] / mem["fp_total"]) if mem["fp_total"] else None,
                     "boosted_next_frame_fp": mem["boosted_next_fp"],
                     "boosted_next_frame_fp_rate": r(mem["boosted_next_fp"] / mem["boosted"]) if mem["boosted"] else None,
                     "needs": None if seen_caps["explain_topk"] else "explain_topk"}
    out["fp_factors"] = {"available": has_gt, "traced": traces,
                         "top_factor": sorted(({"code": k, **v} for k, v in fac_count.items()), key=lambda x: -x["n"]),
                         "by_slot_group": fac_by_group, "needs": None if has_gt else "gt",
                         "note": "top factor of a light trace (no sensor evidence) per FP; measured vs rule-based counted"}
    if planted:
        rows = sorted(pl_res.values(), key=lambda e: e["cause"])
        n = sum(e["n"] for e in rows)
        out["planted"] = {"available": True, "n": n, "listed": len(planted), "top1": sum(e["top1"] for e in rows),
                          "top2": sum(e["top2"] for e in rows),
                          "top1_rate": r(sum(e["top1"] for e in rows) / n) if n else None, "by_cause": rows}
    else:
        out["planted"] = {"available": False}
    out["compute_s"] = r(time.perf_counter() - t0, 2)
    return out


def workspace_inputs(workspace_root: str | None) -> list:
    """Identity of the knowledge files traces read (explain/findings.py)."""
    if not workspace_root:
        return []
    from .findings import FINDINGS_REL, KB_REL
    return PS.file_identity([os.path.join(workspace_root, FINDINGS_REL), os.path.join(workspace_root, KB_REL)])


class InternalsCache:
    """content key -> internals: RAM LRU -> disk tier -> compute (``cache.tier`` says which one served it); one
    computation per key at a time, waits bounded (guard.singleflight)."""

    def __init__(self, max_keys: int = 8):
        self.d: OrderedDict = OrderedDict()
        self.max = max_keys
        self.lock = threading.Lock()
        self.reg = MappingCache("explain.internals", self.d, max_items=max_keys, lock=self.lock)
        from ..guard.singleflight import SingleFlight
        self.sf = SingleFlight(timeout_s=WAIT_S)

    def get(self, run: Run, p: Params, workspace_root: str | None):
        key = content_key(run, p)
        with self.lock:
            if key in self.d:
                self.d.move_to_end(key)
                val = self.d[key]
            else:
                val = None
        if val is not None:
            self.reg.touch(True)
            PS.ram_hit("explain internals")
            return {**val, "cache": {"key": key, "hit": True, "tier": "ram"}}

        def load() -> tuple:
            with self.lock:
                if key in self.d:
                    return self.d[key], "ram"
            self.reg.touch(False)
            pkey = PS.content_key(P_INTERNALS, [key, workspace_inputs(workspace_root)])
            v, tier = PS.through_json(P_INTERNALS, pkey, lambda: compute(run, p, workspace_root), runs=[run.key],
                                      desc="explain internals")
            with self.lock:
                self.d[key] = v
                while len(self.d) > self.max:
                    self.d.popitem(last=False)
            self.reg.added(key)
            return v, tier

        val, tier = self.sf.do(key, load)
        return {**val, "cache": {"key": key, "hit": tier == "ram", "tier": tier}}
