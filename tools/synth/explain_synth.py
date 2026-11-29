"""Schema-1.3 explain tensors for the synthetic generator (``make_synthetic_run.py --explain``).

docs/architecture/EXPLAIN_DESIGN.md section 2. The synthetic "model" gets a small additive logit model per slot so
every explain tensor is consistent with the simulated scene and with the other tensors:

    z = logit(final score),  z0 = logit(SCORE_FLOOR),  E = max(0, z - z0)
    E is split into signed components: one per feature map (camera maps, lidar maps, radar map), "memory"
    (the slot's previous-frame query), "sattn" (self-attention) and "init" (initial content/positional embedding).

Ablations remove components (``drop:<map>`` removes that map's part, ``no_prev_query`` the memory part, ...), so the
ablation scores, the contribution shares and the gradient x input values all tell the same story. FPs with KNOWN causes
are planted on top of the generic simulation and listed in ``manifest.synthetic.planted_causes``:

    radar_ghost       radar map dominant (ablating radar kills it), placed on radar ghost returns when --sensors
    camera_only       camera maps dominant, no lidar points in the box
    memory_carryover  memory slot whose GT left; the frame before it was kept in memory only by the active-track boost
    duplicate         near a GT that a neighbouring slot won in Hungarian by a small margin; weak self-attn suppression
    late_selfattn     score below threshold until the last layer, the rise comes from self-attention
    localization      2.6-3.4 m from a GT; Hungarian gave the GT to a weaker slot because of the box cost terms
    topk_edge         score just above the output score threshold (tiny logit margin to the cut), diffuse evidence

Everything here uses its own RNG stream (``explain:<seed>:<seq>``); runs without --explain are unchanged.
"""
from __future__ import annotations

import math
import random

SCORE_FLOOR = 0.004
SCORE_THR = 0.3
MEMORY_BOOST = 1.0          # active-track boost added to the memory-selection score (prioritise_tracks)
COST_SPARSE_R = 8           # GT rows stored per slot when m.cost is sparse (the R lowest totals, incl. the assigned one)
DENSE_BUDGET = 4_000_000    # max elements of a dense m.cost (as the capture)
CAND_PER_GT = 12            # Hungarian candidates per GT (lowest total cost among slots that store the GT)
MEMORY_COST_BIAS = -1.25    # TC/task_config.py:500
COST_TERMS = [   # names as the capture writes them (manifest.model.explain.matching.cost_terms)
    {"name": "label:focal_loss_cost", "weight": 2.0, "kind": "label", "detail": "focal_loss_cost(alpha=0.25, gamma=2) on the GT class"},
    {"name": "box:BoxCost.pos", "weight": 0.5, "kind": "box", "split_of": "box:BoxCost", "detail": "L1 over centre x,y,z (m)"},
    {"name": "box:BoxCost.size", "weight": 0.25, "kind": "box", "split_of": "box:BoxCost", "detail": "L1 over size l,w,h (m)"},
    {"name": "box:BoxCost.yaw", "weight": 0.25, "kind": "box", "split_of": "box:BoxCost", "detail": "L1 over (sin, cos) of yaw"},
]
DN_GROUPS = 3
DN_NOISE = [0.25, 0.5, 1.0]                       # noise level per group (fraction of the class scale)
DN_CLASS_SCALE = {0: 1.6, 1: 2.2, 2: 0.6, 3: 0.9}   # centre noise scale (m) per class at level 1.0
DN_CLASS_RESID = {0: 0.8, 1: 1.0, 2: 1.9, 3: 1.4}   # how badly the decoder denoises per class (synthetic truth)
DN_LAYER_RESID = [0.62, 0.38, 0.24, 0.16]
CAUSE_FACTOR = {"radar_ghost": "radar_driven", "camera_only": "camera_driven", "memory_carryover": "memory_carryover",
                "duplicate": "duplicate", "late_selfattn": "late_selfattn", "localization": "localization",
                "topk_edge": "topk_edge"}
PLANT_P = 0.42


def logit(p):
    p = min(max(float(p), 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def sigmoid(z):
    if z < -30:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def focal_cost(p, alpha=0.25, gamma=2.0):
    p = min(max(p, 1e-6), 1 - 1e-6)
    pos = alpha * (1 - p) ** gamma * -math.log(p)
    neg = (1 - alpha) * p ** gamma * -math.log(1 - p)
    return pos - neg


def hungarian(cost):
    """Dense rectangular assignment (rows <= cols), O(n^2 m). Returns row -> col."""
    n = len(cost)
    if n == 0:
        return []
    m = len(cost[0])
    INF = float("inf")
    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta, j1 = INF, 0
            row = cost[i0 - 1]
            ui0 = u[i0]
            for j in range(1, m + 1):
                if not used[j]:
                    cur = row[j - 1] - ui0 - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    out = [-1] * n
    for j in range(1, m + 1):
        if p[j]:
            out[p[j] - 1] = j - 1
    return out


def _in_obb(px, py, pz, b, margin=0.0):
    c, s, yw = b["center"], b["size"], b["yaw"]
    dx, dy = px - c[0], py - c[1]
    ca, sa = math.cos(yw), math.sin(yw)
    lx, ly = ca * dx + sa * dy, -sa * dx + ca * dy
    return abs(lx) <= s[0] / 2 + margin and abs(ly) <= s[1] / 2 + margin and abs(pz - c[2]) <= s[2] / 2 + margin


class ExplainSim:
    """Per-sequence state of the explain extension of the synthetic simulation."""

    def __init__(self, seed, seq_idx, seq_id, prof, map_kinds, no_gt=False):
        self.rng = random.Random(f"explain:{seed}:{seq_idx}")
        self.seq_id = seq_id
        self.prof = prof
        self.map_kinds = map_kinds          # [(map_id, group)] group: camera | lidar | radar
        self.has_radar_map = any(g == "radar" for _, g in map_kinds)
        self.no_gt = no_gt
        self.planted: list[dict] = []
        self.cur: dict[int, dict] = {}
        self.dipped: set = set()            # track ids whose carry-over slot was dipped (kept by boost)
        self.lost_seen: set = set()
        self.mem: dict = {}

    # ------------------------------------------------------------------ planting (before the track update)
    def plant(self, V):
        rng = self.rng
        self.cur = {}
        t, N, LS, MS = V["t"], V["N"], V["LS"], V["MS"]
        NR = V["NR"]
        score, kind, target, cen, size, yaw, cls = (V[k] for k in ("score", "kind", "target", "cen", "size", "yaw", "cls"))
        ref, lrefs, late, used = V["ref"], V["lrefs"], V["late"], V["used"]
        gts, all_gt = V["gts"], V["all_gt"]
        nearest_learned, far_from_gt = V["nearest_learned"], V["far_from_gt"]
        inherited_tid, carry_step = V["inherited_tid"], V["carry_step"]
        cls_size = V["CLS_SIZE"]
        projs = V["projs"]
        sens = V.get("sens")
        bev = V["BEV"]
        # memory carry-over: dip at the first carry step (kept only by the boost), fire one frame later
        for n in range(MS, N):
            if kind[n] == "lost" and inherited_tid[n] >= 0 and inherited_tid[n] not in self.lost_seen:
                # GT just left a tracked slot: more carry-overs than the generic simulation (which picks per object)
                self.lost_seen.add(inherited_tid[n])
                if rng.random() < 0.6:
                    kind[n], carry_step[n] = "carry", 0
            if kind[n] != "carry":
                continue
            tidp = inherited_tid[n]
            if carry_step[n] == 0:
                score[n] = rng.uniform(0.004, 0.009)
                self.dipped.add(tidp)
            elif carry_step[n] == 1 and tidp in self.dipped:
                score[n] = rng.uniform(0.42, 0.58)
                self.cur[n] = {"cause": "memory_carryover", "track_id": tidp, "obj_track_id": target[n],
                               "note": "memory slot whose GT left; kept in memory last frame only by the active-track boost"}

        def free_far_slot(dmin=7.0):
            for _ in range(60):
                n = LS + rng.randrange(V["NL"])
                if n in used or n in self.cur or not far_from_gt(lrefs[n][0], lrefs[n][1], dmin):
                    continue
                if not (bev["x"][0] + 5 < lrefs[n][0] < 140 and abs(lrefs[n][1]) < 40):
                    continue
                return n
            return -1

        def take(n, cause, rec):
            used.add(n)
            rec["cause"] = cause
            self.cur[n] = rec

        # radar ghost
        if self.has_radar_map and rng.random() < PLANT_P:
            spot, npts = None, 0
            if sens is not None:
                rp = next((x for x in sens[0] if x[0] == "s0.radar.points"), None)
                tg = next((x for x in sens[0] if x[0] == "synthetic.s0.radar.points.tag"), None)
                if rp and tg:
                    F = rp[2][1]
                    pts = [(rp[3][i * F], rp[3][i * F + 1]) for i in range(rp[2][0]) if tg[3][i] in (3, 4)]
                    pts = [p for p in pts if 6.0 < p[0] < 150 and abs(p[1]) < 45 and far_from_gt(p[0], p[1], 7.0)]
                    best = -1
                    for p in pts:
                        k = sum(1 for q in pts if math.hypot(q[0] - p[0], q[1] - p[1]) < 2.5)
                        if k > best:
                            best, spot = k, p
                    if spot is not None:
                        cl = [q for q in pts if math.hypot(q[0] - spot[0], q[1] - spot[1]) < 2.5]
                        spot = (sum(q[0] for q in cl) / len(cl), sum(q[1] for q in cl) / len(cl))
                        npts = len(cl)
            if spot is None:
                for _ in range(30):
                    x_, y_ = rng.uniform(15, 90), rng.uniform(-26, -20)
                    if far_from_gt(x_, y_, 7.0):
                        spot = (x_, y_)
                        break
            if spot is not None:
                n = -1
                if NR:
                    free = [k for k in range(NR) if k not in used and k not in self.cur and kind[k] == "bg"]
                    if free:
                        n = free[-1]
                        ref[n] = [spot[0] + rng.gauss(0, 0.3), spot[1] + rng.gauss(0, 0.3), 0.8]
                        lrefs[n] = tuple(ref[n])
                if n < 0:
                    n = nearest_learned(spot[0], spot[1])
                if n >= 0:
                    cen[n] = [spot[0] + rng.gauss(0, 0.25), spot[1] + rng.gauss(0, 0.25), 0.8]
                    cls[n] = 0
                    size[n] = [v * rng.uniform(0.9, 1.1) for v in cls_size[0]]
                    yaw[n] = rng.uniform(-0.2, 0.2)
                    score[n] = rng.uniform(0.42, 0.62)
                    kind[n] = "fp"
                    take(n, "radar_ghost", {"ghost_points": npts,
                                            "note": f"radar-driven FP on {npts} radar ghost return(s)" if npts else
                                                    "radar-driven FP behind the guard rail (no ghost cluster this frame)"})
        # camera-only hallucination
        if rng.random() < PLANT_P:
            lidar = None
            if sens is not None:
                lp = next((x for x in sens[0] if x[0] == "s0.lidar.points"), None)
                if lp:
                    F = lp[2][1]
                    lidar = [(lp[3][i * F], lp[3][i * F + 1], lp[3][i * F + 2]) for i in range(lp[2][0])]
            for _ in range(40):
                x_, y_ = rng.uniform(16, 65), rng.uniform(-9, 9)
                c_ = rng.choice([0, 2, 3])
                sz = [v * rng.uniform(0.95, 1.05) for v in cls_size[c_]]
                z_ = sz[2] / 2 + 0.35
                if not far_from_gt(x_, y_, 7.0):
                    continue
                if sum(1 for pr in projs if pr(x_, y_, z_)[2]) == 0:
                    continue
                box = {"center": [x_, y_, z_], "size": sz, "yaw": 0.0}
                if lidar is not None and any(_in_obb(px, py, pz, box, 0.2) for px, py, pz in lidar
                                             if abs(px - x_) < 6 and abs(py - y_) < 6):
                    continue
                n = nearest_learned(x_, y_)
                if n < 0 or n in self.cur:
                    continue
                cen[n], size[n], cls[n], yaw[n] = [x_, y_, z_], sz, c_, rng.uniform(-0.1, 0.1)
                score[n] = rng.uniform(0.42, 0.6)
                kind[n] = "fp"
                take(n, "camera_only", {"note": "camera-driven hallucination: camera maps dominate, no lidar points in the box"})
                break
        # late rise through self-attention
        if rng.random() < PLANT_P:
            n = free_far_slot()
            if n >= 0:
                cen[n] = [lrefs[n][0] + rng.gauss(0, 0.4), lrefs[n][1] + rng.gauss(0, 0.4), 0.8]
                c_ = rng.choice([0, 0, 1, 3])
                cls[n], size[n], yaw[n] = c_, [v * rng.uniform(0.9, 1.1) for v in cls_size[c_]], rng.uniform(-math.pi, math.pi)
                score[n] = rng.uniform(0.42, 0.6)
                kind[n] = "fp"
                late[n] = True
                best, partner = -1.0, -1
                for m in range(N):
                    if m == n or ref[m] is None:
                        continue
                    if math.hypot(ref[m][0] - ref[n][0], ref[m][1] - ref[n][1]) < 30 and score[m] > best:
                        best, partner = score[m], m
                take(n, "late_selfattn", {"partner_slot": partner,
                                          "note": "score below threshold until the last layer; the rise comes from self-attention"})
        # top-k / threshold edge
        if rng.random() < PLANT_P:
            n = free_far_slot()
            if n >= 0:
                cen[n] = [lrefs[n][0] + rng.gauss(0, 0.5), lrefs[n][1] + rng.gauss(0, 0.5), 0.8]
                c_ = rng.choice([0, 2, 3])
                cls[n], size[n], yaw[n] = c_, [v * rng.uniform(0.9, 1.1) for v in cls_size[c_]], rng.uniform(-math.pi, math.pi)
                score[n] = SCORE_THR + rng.uniform(0.002, 0.012)
                kind[n] = "fp"
                take(n, "topk_edge", {"note": "score just above the output threshold; diffuse, weak evidence"})
        # duplicate and localization need a GT with a strong primary slot
        prim = {}
        for n in range(N):
            if kind[n] == "obj" and target[n] is not None and n not in self.cur:
                if target[n] not in prim or score[n] > score[prim[target[n]]]:
                    prim[target[n]] = n
        cand = [g for g in gts if g["track_id"] in prim and math.hypot(*g["center"][:2]) < 120]
        rng.shuffle(cand)
        if cand and rng.random() < PLANT_P:
            g = cand.pop()
            p_ = prim[g["track_id"]]
            if score[p_] < 0.6:
                score[p_] = rng.uniform(0.62, 0.8)
            n = nearest_learned(g["center"][0], g["center"][1])
            if n >= 0 and n not in self.cur:
                a = rng.uniform(-math.pi, math.pi)
                dd = rng.uniform(0.35, 0.7)
                cen[n] = [g["center"][0] + dd * math.cos(a), g["center"][1] + dd * math.sin(a), g["center"][2]]
                size[n] = [v * (1 + rng.gauss(0, 0.04)) for v in g["size"]]
                yaw[n], cls[n] = g["yaw"] + rng.gauss(0, 0.05), g["cls"]
                score[n] = min(score[p_] - 0.08, rng.uniform(0.42, 0.6))
                kind[n], target[n] = "dup", g["track_id"]
                take(n, "duplicate", {"primary_slot": p_, "obj_track_id": g["track_id"],
                                      "note": "duplicate of a matched object; lost Hungarian to the primary by a small margin, weak self-attention suppression"})
        if cand and rng.random() < PLANT_P:
            g = cand.pop()
            p_ = prim[g["track_id"]]
            for _ in range(10):
                a = rng.uniform(-math.pi, math.pi)
                dd = rng.uniform(2.6, 3.4)
                x_, y_ = g["center"][0] + dd * math.cos(a), g["center"][1] + dd * math.sin(a)
                if all(math.hypot(o["center"][0] - x_, o["center"][1] - y_) > 2.2 for o in all_gt if o is not g):
                    break
            else:
                x_ = None
            n = nearest_learned(x_, y_) if x_ is not None else -1
            if n >= 0 and n not in self.cur:
                score[p_] = rng.uniform(0.12, 0.24)
                cen[p_] = [g["center"][0] + rng.gauss(0, 0.1), g["center"][1] + rng.gauss(0, 0.1), g["center"][2]]
                cen[n] = [x_, y_, g["center"][2]]
                size[n] = [v * (1 + rng.gauss(0, 0.04)) for v in g["size"]]
                yaw[n], cls[n] = g["yaw"] + rng.gauss(0, 0.05), g["cls"]
                score[n] = rng.uniform(0.45, 0.65)
                kind[n], target[n] = "loc", g["track_id"]
                take(n, "localization", {"winner_slot": p_, "obj_track_id": g["track_id"],
                                         "note": "near a GT but 2.6-3.4 m off; Hungarian gave the GT to a weaker, well-placed slot (box terms)"})

    # ------------------------------------------------------------------ memory selection with the active-track boost
    def select_memory(self, order, score, tid, NM, N):
        raw_rank = [0] * N
        for r, n in enumerate(order):
            raw_rank[n] = r
        boosted = [score[n] + (MEMORY_BOOST if tid[n] >= 0 else 0.0) for n in range(N)]
        border = sorted(range(N), key=lambda n: (-boosted[n], n))
        sel = border[:NM]
        keep = set(sel)
        self.mem = {"boosted": boosted, "keep": keep,
                    "kept_by_boost": {n for n in keep if raw_rank[n] >= NM}, "raw_rank": raw_rank}
        return sel

    # ------------------------------------------------------------------ explain tensors (at write time)
    def frame_tensors(self, V):
        rng = self.rng
        t, N, L, NP, MS, NM, K = V["t"], V["N"], V["L"], V["NP"], V["MS"], V["NM"], V["K"]
        C, M = V["C"], V["M"]
        score, kind, ref, cen = V["score"], V["kind"], V["ref"], V["cen"]
        lay_scores, layer_centers = V["lay_scores"], V["layer_centers"]
        L_cls, L_size, L_yaw, L_valid, L_norm = V["L_cls"], V["L_size"], V["L_yaw"], V["L_valid"], V["L_norm"]
        L_aidx, L_aw, L_sp = V["L_aidx"], V["L_aw"], V["L_sp"]
        order, slot_det, dets = V["order"], V["slot_det"], V["dets"]
        tid, mis, inherited_tid = V["tid"], V["mis"], V["inherited_tid"]
        NDET = V["NDET"]
        bev = V["BEV"]
        all_gt = V["all_gt"]
        embed = self.prof["embed"]
        map_ids = [m for m, _ in self.map_kinds]
        groups = [g for _, g in self.map_kinds]
        cam_maps = [i for i, g in enumerate(groups) if g == "camera"]
        lidar_maps = [i for i, g in enumerate(groups) if g == "lidar"]
        radar_maps = [i for i, g in enumerate(groups) if g == "radar"]
        LL = L - 1

        def valid(li, n, ci):
            return L_valid[((li * N + n) * NP) * C + ci]

        def norm_at(li, n, m):
            return L_norm[((li * N + n) * NP) * M + m]

        # -------- component weights per slot
        W = [None] * N
        for n in range(N):
            rec = self.cur.get(n)
            cause = rec["cause"] if rec else None
            mem = n >= MS
            jit = lambda w: max(0.0, w * rng.uniform(0.85, 1.15))  # noqa: E731
            if cause == "radar_ghost":
                w = {"radar": 0.84, "camera": 0.05, "lidar": 0.04, "sattn": 0.02, "init": 0.05}
            elif cause == "camera_only":
                w = {"camera": 0.84, "lidar": 0.03, "radar": 0.04, "sattn": 0.03, "init": 0.06}
            elif cause == "memory_carryover" or (mem and kind[n] == "carry"):
                w = {"memory": 0.80, "camera": 0.06, "lidar": 0.05, "radar": 0.03, "sattn": 0.02, "init": 0.04}
            elif cause == "late_selfattn":
                w = {"sattn": 0.78, "camera": 0.07, "lidar": 0.06, "radar": 0.03, "init": 0.06}
            elif cause == "topk_edge":
                w = {"camera": 0.24, "lidar": 0.24, "radar": 0.16, "sattn": 0.12, "init": 0.24}
            elif cause == "duplicate":
                w = {"camera": 0.34, "lidar": 0.42, "radar": 0.14, "sattn": -0.06, "init": 0.16}
            elif cause == "localization" or kind[n] in ("obj", "dup", "weak", "loc"):
                w = {"camera": 0.34, "lidar": 0.38, "radar": 0.12, "sattn": 0.04, "init": 0.12}
                if mem:
                    w = {k: v * 0.72 for k, v in w.items()}
                    w["memory"] = 0.28
            else:
                w = {k: rng.random() for k in ("camera", "lidar", "radar", "sattn", "init")}
            w = {k: (jit(v) if v >= 0 else v * rng.uniform(0.8, 1.2)) for k, v in w.items()}
            if not radar_maps:
                w["init"] = w.get("init", 0.0) + w.pop("radar", 0.0)
            tot = sum(abs(v) for v in w.values()) or 1.0
            w = {k: v / tot for k, v in w.items()}
            # split sensor groups over maps
            per_map = [0.0] * M
            vc = [ci for ci in range(C) if valid(LL, n, ci)]
            leak = 0.01
            cw = w.get("camera", 0.0)
            if cam_maps:
                for ci in range(C):
                    if ci not in vc:
                        per_map[cam_maps[ci]] = leak * cw    # F-10: out-of-view cameras still add ReLU6(calib)
                rest = cw * (1 - leak * (C - len(vc)))
                if vc:
                    nv = [max(0.1, norm_at(LL, n, cam_maps[ci])) for ci in vc]
                    s_ = sum(nv)
                    for ci, v_ in zip(vc, nv):
                        per_map[cam_maps[ci]] += rest * v_ / s_
                else:
                    w["init"] = w.get("init", 0.0) + rest
            lw = w.get("lidar", 0.0)
            if lidar_maps:
                fr = [0.6, 0.4] + [0.0] * (len(lidar_maps) - 2)
                fr = fr[:len(lidar_maps)]
                fs = sum(fr) or 1.0
                for k, mi in enumerate(lidar_maps):
                    per_map[mi] = lw * fr[k] / fs
            if radar_maps:
                per_map[radar_maps[0]] = w.get("radar", 0.0)
            W[n] = {"map": per_map, "memory": w.get("memory", 0.0) if n >= MS else 0.0,
                    "sattn": w.get("sattn", 0.0), "init": w.get("init", 0.0) + (w.get("memory", 0.0) if n < MS else 0.0)}

        z = [logit(max(score[n], 1e-4)) for n in range(N)]
        z0 = logit(SCORE_FLOOR)
        E = [max(0.0, z[n] - z0) for n in range(N)]

        # -------- sensor-norm patch for planted slots (consistent with their dominant sensor)
        for n, rec in self.cur.items():
            for li in range(L):
                for p in range(NP):
                    base = ((li * N + n) * NP + p) * M
                    if rec["cause"] == "radar_ghost":
                        for mi in radar_maps:
                            L_norm[base + mi] = 7.5 + rng.gauss(0, 0.4)
                        for mi in lidar_maps:
                            L_norm[base + mi] = max(0.0, 1.6 + rng.gauss(0, 0.2))
                    elif rec["cause"] == "camera_only":
                        for ci, mi in enumerate(cam_maps):
                            if valid(li, n, ci):
                                L_norm[base + mi] = 9.0 + rng.gauss(0, 0.5)
                        for mi in lidar_maps:
                            L_norm[base + mi] = max(0.0, 1.5 + rng.gauss(0, 0.2))
                        for mi in radar_maps:
                            L_norm[base + mi] = max(0.0, 1.2 + rng.gauss(0, 0.2))

        # -------- attention patch: late rise partner, weak duplicate suppression
        def patch_attn(li, n, partner, wgt):
            o = (li * N + n) * K
            ids = list(L_aidx[o:o + K])
            ws = list(L_aw[o:o + K])
            if partner in ids:
                ws[ids.index(partner)] = wgt
            else:
                ids[-1], ws[-1] = partner, wgt
            pr = sorted(zip(ws, ids), key=lambda x: -x[0])
            L_aw[o:o + K] = [x[0] for x in pr]
            L_aidx[o:o + K] = [x[1] for x in pr]

        for n, rec in self.cur.items():
            if rec["cause"] == "late_selfattn" and rec.get("partner_slot", -1) >= 0:
                patch_attn(LL, n, rec["partner_slot"], 0.42)
            if rec["cause"] == "duplicate":
                for li in range(L):
                    patch_attn(li, n, rec["primary_slot"], 0.025)

        # -------- scoring / funnel / memory / tracking
        Kc = len(V["CLASSES"])
        logits = []
        for li in range(L):
            for n in range(N):
                zl = logit(max(lay_scores[li][n], 1e-4))
                c_ = L_cls[li * N + n]
                for k in range(Kc):
                    logits.append(zl if k == c_ else zl - rng.uniform(1.0, 4.0))
        rank = [0] * N
        for r, n in enumerate(order):
            rank[n] = r
        topk = set(order[:NDET])
        out_index = [slot_det.get(n, -1) for n in range(N)]
        mem = self.mem
        deaths = {inj["slot"] for inj in V["injections"] if inj["kind"] == "explicit_death"}
        decision = []
        for n in range(N):
            if n >= MS and inherited_tid[n] >= 0:
                decision.append(4 if n in deaths else 3 if mis[n] > 0 else 2)
            elif tid[n] >= 0:
                decision.append(1)
            else:
                decision.append(0)
        ts = [
            ("q.layer.logits", "f16", [L, N, Kc], logits),
            ("post.rank", "i32", [N], rank),
            ("post.topk_keep", "u8", [N], [1 if n in topk else 0 for n in range(N)]),
            ("post.out_index", "i32", [N], out_index),
            ("post.score_thr_keep", "u8", [N], [1 if score[n] >= SCORE_THR else 0 for n in range(N)]),
        ]
        if mem:
            ts += [("mem.boosted_score", "f32", [N], mem["boosted"]),
                   ("mem.keep", "u8", [N], [1 if n in mem["keep"] else 0 for n in range(N)]),
                   ("mem.kept_by_boost", "u8", [N], [1 if n in mem["kept_by_boost"] else 0 for n in range(N)]),
                   ("trk.decision", "u8", [N], decision)]

        # -------- contributions
        contrib, cnorm, xd, sd, oob, fstats, cbias = [], [], [], [], [], [], []
        for li in range(L):
            for n in range(N):
                Wn = W[n]
                pm = Wn["map"]
                tot_map = sum(pm) or 1e-6
                bias_share = 0.04
                shares = [(v / tot_map) * (1 - bias_share) + rng.gauss(0, 0.008) for v in pm]
                cbias.append(1.0 - sum(shares))      # shares + bias share = 1 exactly
                xdel = max(0.01, tot_map * E[n] / L * 0.16 + abs(rng.gauss(0, 0.02)))
                sdel = abs(Wn["sattn"]) * E[n] / L * 0.16 + abs(rng.gauss(0, 0.015))
                rec = self.cur.get(n)
                if rec and rec["cause"] == "late_selfattn":
                    sdel = (0.9 + rng.uniform(0, 0.3)) if li == LL else 0.03 + abs(rng.gauss(0, 0.01))
                    xdel = 0.05 + abs(rng.gauss(0, 0.01))
                xd.append(xdel)
                sd.append(sdel)
                for mi in range(M):
                    contrib.append(shares[mi])
                    cnorm.append(abs(shares[mi]) * xdel * 10.0)
                    if mi in cam_maps:
                        o_ = 0 if valid(li, n, cam_maps.index(mi)) else 1
                    else:
                        sp = L_sp[((li * N + n) * NP) * 3:((li * N + n) * NP) * 3 + 3]
                        o_ = 0 if (bev["x"][0] <= sp[0] < bev["x"][1] and bev["y"][0] <= sp[1] < bev["y"][1]) else 1
                    oob.append(o_)
                    nv = norm_at(li, n, mi)
                    sdv = nv / math.sqrt(embed)
                    fstats.extend([rng.gauss(0, 0.02), sdv, sdv * rng.uniform(2.5, 4.0)])
        ts += [("q.layer.contrib", "f32", [L, N, M], contrib), ("q.layer.contrib_bias", "f32", [L, N], cbias),
               ("q.layer.contrib_norm", "f32", [L, N, M], cnorm),
               ("q.layer.xattn_delta", "f32", [L, N], xd), ("q.layer.sattn_delta", "f32", [L, N], sd),
               ("q.layer.sample_oob", "u8", [L, N, M], oob), ("q.layer.sample_feat_stats", "f16", [L, N, M, 3], fstats)]

        # -------- Hungarian matching (needs GT); dense m.cost up to DENSE_BUDGET elements, else the R cheapest GTs
        rows = [] if self.no_gt else [g for g in all_gt if not g["ignore"]]
        G = len(rows)
        if G:
            T = len(COST_TERMS)
            bias = [MEMORY_COST_BIAS if (n >= MS and t > 0) else 0.0 for n in range(N)]
            full = [[None] * N for _ in range(L)]       # [l][n] -> list over gi of (terms..., total)
            assign = [-1] * (L * N)
            gsz = [g["size"] for g in rows]
            for li in range(L):
                per_gt = [[] for _ in range(G)]
                for n in range(N):
                    c = layer_centers[li][n]
                    sz = L_size[(li * N + n) * 3:(li * N + n) * 3 + 3]
                    yw = L_yaw[li * N + n]
                    sy, cy = math.sin(yw), math.cos(yw)
                    lg = logits[(li * N + n) * Kc:(li * N + n) * Kc + Kc]
                    fc = [focal_cost(sigmoid(v)) for v in lg]
                    vals = []
                    for gi, g in enumerate(rows):
                        gc = g["center"]
                        terms = (COST_TERMS[0]["weight"] * fc[g["cls"]],
                                 COST_TERMS[1]["weight"] * (abs(c[0] - gc[0]) + abs(c[1] - gc[1]) + abs(c[2] - gc[2])),
                                 COST_TERMS[2]["weight"] * (abs(sz[0] - gsz[gi][0]) + abs(sz[1] - gsz[gi][1]) + abs(sz[2] - gsz[gi][2])),
                                 COST_TERMS[3]["weight"] * (abs(sy - math.sin(g["yaw"])) + abs(cy - math.cos(g["yaw"]))))
                        tot = terms[0] + terms[1] + terms[2] + terms[3] + bias[n]
                        vals.append(terms + (tot,))
                        per_gt[gi].append((tot, n))
                    full[li][n] = vals
                cols, colpos = [], {}
                for gi in range(G):
                    per_gt[gi].sort()
                    for _, n in per_gt[gi][:CAND_PER_GT]:
                        if n not in colpos:
                            colpos[n] = len(cols)
                            cols.append(n)
                BIG = 1e4
                mat = [[BIG] * len(cols) for _ in range(G)]
                for gi in range(G):
                    for tot, n in per_gt[gi][:CAND_PER_GT]:
                        mat[gi][colpos[n]] = tot
                res = hungarian(mat) if len(cols) >= G else []
                for gi, cj in enumerate(res):
                    if cj >= 0 and mat[gi][cj] < BIG:
                        assign[li * N + cols[cj]] = gi
            dense = L * (T + 1) * N * G <= DENSE_BUDGET
            if dense:
                cost = [full[li][n][gi][ti] for li in range(L) for ti in range(T + 1) for n in range(N) for gi in range(G)]
                ts += [("m.cost", "f16", [L, T + 1, N, G], cost)]
            else:
                R = COST_SPARSE_R
                sidx = []
                for n in range(N):
                    order_g = sorted(range(G), key=lambda gi: (full[LL][n][gi][T], gi))[:R]
                    a_ = assign[LL * N + n]
                    if a_ >= 0 and a_ not in order_g:
                        order_g[-1] = a_
                    sidx.append(order_g + [-1] * (R - len(order_g)))
                cost = [(full[li][n][sidx[n][r]][ti] if sidx[n][r] >= 0 else 0.0)
                        for li in range(L) for ti in range(T + 1) for n in range(N) for r in range(R)]
                ts += [("m.cost", "f16", [L, T + 1, N, R], cost), ("m.cost_sparse_idx", "i32", [N, R], [v for row in sidx for v in row])]
            ts += [("m.assign", "i32", [L, N], assign), ("m.bias", "f32", [N], bias), ("m.gt_rows", "i32", [G], [g["id"] for g in rows])]

        # -------- attribution (selected slots)
        names = self.ablate_names()
        fp_slots, tp_slots = self._status_slots(V)
        planted = [n for n in self.cur if n in slot_det]
        S = []
        for n in planted + fp_slots:
            if n not in S and len(S) < 64:
                S.append(n)
        for n in tp_slots[:16]:
            if n not in S:
                S.append(n)
        abl, ablc, gcon, gq, rid, rw, base, bcen = [], [], [], [], [], [], [], []
        for n in S:
            Wn, En, zn = W[n], E[n], z[n]
            pm = Wn["map"]
            c_final = layer_centers[LL][n]
            base.append(score[n])
            bcen.extend(c_final)
            for a in names:
                if a.startswith("drop:") and a[5:] in map_ids:
                    rm = En * pm[map_ids.index(a[5:])]
                    wv = pm[map_ids.index(a[5:])]
                elif a == "drop:camera_all":
                    rm = En * sum(pm[i] for i in cam_maps)
                    wv = sum(pm[i] for i in cam_maps)
                elif a == "drop:lidar":
                    rm = En * sum(pm[i] for i in lidar_maps)
                    wv = sum(pm[i] for i in lidar_maps)
                elif a == "drop:radar":
                    rm = En * sum(pm[i] for i in radar_maps)
                    wv = sum(pm[i] for i in radar_maps)
                elif a == "no_self_attn":
                    rm, wv = En * Wn["sattn"], Wn["sattn"]
                elif a == "no_memory_input":
                    rm, wv = En * Wn["sattn"] * 0.5, Wn["sattn"] * 0.5
                elif a == "no_prev_query":
                    rm, wv = En * Wn["memory"], Wn["memory"]
                else:
                    rm, wv = 0.0, 0.0
                if a == "no_prev_query" and n < MS:
                    abl.append(float("nan"))     # memory slots only (NaN = not applicable)
                    ablc.extend([float("nan")] * 3)
                    continue
                abl.append(sigmoid(zn - rm + rng.gauss(0, 0.02)))
                f = min(1.0, abs(wv) * 1.2)
                ablc.extend([c_final[i] + (ref[n][i] - c_final[i]) * f + rng.gauss(0, 0.05) for i in range(3)])
            for li in range(L):
                for mi in range(M):
                    gcon.append(En * pm[mi] / L * (1 + rng.gauss(0, 0.08)))
            gq.extend([En * Wn["init"] * 0.6, En * Wn["init"] * 0.4])
            o = (LL * N + n) * K
            ids, ws = list(L_aidx[o:o + K]), list(L_aw[o:o + K])
            ids += [-1] * (16 - len(ids))
            ws += [0.0] * (16 - len(ws))
            rid.extend(ids[:16])
            rw.extend(ws[:16])
        A = len(names)
        Sn = len(S)
        ts += [("x.slots", "i32", [Sn], S), ("x.base_score", "f32", [Sn], base), ("x.base_center", "f32", [Sn, 3], bcen),
               ("x.ablate_score", "f32", [Sn, A], abl), ("x.ablate_center", "f32", [Sn, A, 3], ablc),
               ("x.grad_contrib", "f32", [Sn, L, M], gcon), ("x.grad_query_init", "f32", [Sn, 2], gq),
               ("x.rollout_idx", "i32", [Sn, 16], rid), ("x.rollout_w", "f32", [Sn, 16], rw)]

        # -------- DN replay (needs GT)
        dn_meta = None
        if G:
            dn_ts, dn_meta = self._dn(rows, L, V["CLASSES"])
            ts += dn_ts

        # -------- planted records
        for n, rec in sorted(self.cur.items()):
            if n not in slot_det:
                continue
            r = {"seq_id": self.seq_id, "index": t, "slot": n, "det_id": slot_det[n], "cause": rec["cause"],
                 "expected_factor": CAUSE_FACTOR[rec["cause"]],
                 "score": round(score[n], 4), "note": rec.get("note", "")}
            for k in ("partner_slot", "primary_slot", "winner_slot", "ghost_points", "track_id"):
                if k in rec:
                    r[k] = rec[k]
            self.planted.append(r)
        return ts, dn_meta

    def ablate_names(self):
        names = [f"drop:{m}" for m, _ in self.map_kinds]
        for grp, gname in (("camera", "drop:camera_all"), ("lidar", "drop:lidar"), ("radar", "drop:radar")):
            k = sum(1 for _, g in self.map_kinds if g == grp)
            if k > 1:   # a group ablation identical to its single per-map entry is skipped (as the capture)
                names.append(gname)
        return names + ["no_self_attn", "no_memory_input", "no_prev_query"]

    def _status_slots(self, V):
        """(FP slots by score, TP slots by score) with the metric matcher (2 m, score 0.3); no GT: all above thr."""
        dets = V["dets"]
        if self.no_gt:
            return [d["query"] for d in dets if d["score"] >= SCORE_THR], []
        from gtdebug_backend.matching import match_frame
        gtj = [g for g in V["all_gt"]]
        m = match_frame(gtj, dets, 2.0, SCORE_THR)
        fp = [d["query"] for d, s in zip(dets, m.det_status) if s == "FP"]
        tp = [d["query"] for d, s in zip(dets, m.det_status) if s == "TP"]
        return fp, tp

    def _dn(self, rows, L, classes):
        rng = self.rng
        gt_row, group, neg, nc, ns, ny, nl = [], [], [], [], [], [], []
        pc, psz, pyw, psc, pcl = [[] for _ in range(L)], [[] for _ in range(L)], [[] for _ in range(L)], [[] for _ in range(L)], [[] for _ in range(L)]
        for gr in range(DN_GROUPS):
            lev = DN_NOISE[gr]
            for gi, g in enumerate(rows):
                for is_neg in (0, 1):
                    sc = DN_CLASS_SCALE[g["cls"]] * lev * (2.2 if is_neg else 1.0)
                    a = rng.uniform(-math.pi, math.pi)
                    d = abs(rng.gauss(0, sc)) + (0.6 * sc if is_neg else 0.0)
                    c = [g["center"][0] + d * math.cos(a), g["center"][1] + d * math.sin(a), g["center"][2] + rng.gauss(0, 0.1 * lev)]
                    s = [v * (1 + rng.gauss(0, 0.12 * lev)) for v in g["size"]]
                    y = g["yaw"] + rng.gauss(0, 0.3 * lev)
                    lab = g["cls"] if rng.random() > 0.12 * lev else rng.randrange(len(classes))
                    gt_row.append(gi)
                    group.append(gr)
                    neg.append(is_neg)
                    nc.extend(c)
                    ns.extend(s)
                    ny.append(y)
                    nl.append(-1 if is_neg else g["cls"])
                    for li in range(L):
                        if is_neg:
                            r = 0.92
                            scv = max(0.01, 0.22 - 0.04 * li + rng.gauss(0, 0.04))
                            cl = lab
                        else:
                            r = DN_LAYER_RESID[min(li, len(DN_LAYER_RESID) - 1)] * DN_CLASS_RESID[g["cls"]] * (1 + 0.4 * gr) / 1.6
                            r = min(r, 1.0)
                            scv = min(0.99, max(0.05, 0.9 - 0.12 * gr - 0.05 * (L - 1 - li) + rng.gauss(0, 0.04)))
                            cl = g["cls"] if (li > 0 or lab == g["cls"]) else lab
                        pc[li].extend([g["center"][i] + (c[i] - g["center"][i]) * r + rng.gauss(0, 0.04) for i in range(3)])
                        psz[li].extend([g["size"][i] + (s[i] - g["size"][i]) * r for i in range(3)])
                        pyw[li].append(g["yaw"] + (y - g["yaw"]) * r)
                        psc[li].append(scv)
                        pcl[li].append(cl)
        D = len(gt_row)
        flat = lambda xs: [v for row in xs for v in row]  # noqa: E731
        ts = [("dn.gt_row", "i32", [D], gt_row), ("dn.group", "i32", [D], group), ("dn.is_negative", "u8", [D], neg),
              ("dn.noisy_center", "f32", [D, 3], nc),
              ("dn.noisy_label", "i32", [D], nl),
              ("dn.layer.center", "f32", [L, D, 3], flat(pc)), ("dn.layer.size", "f32", [L, D, 3], flat(psz)),
              ("dn.layer.yaw", "f32", [L, D], flat(pyw)), ("dn.layer.score", "f32", [L, D], flat(psc)),
              ("dn.layer.cls", "i32", [L, D], flat(pcl))]
        meta = {"num_queries": D, "num_groups": DN_GROUPS, "noise_levels": DN_NOISE, "negatives": True,
                "tensors": "dn.*", "source": "synthetic DN replay (training-mode head pass, no grad)"}
        return ts, meta


def manifest_additions(prof, ablate_names, no_gt=False):
    """manifest.model fields for schema 1.3 (capabilities + model.explain, the layout the capture writes)."""
    caps = {"explain_logits": True, "explain_topk": True, "explain_matching": not no_gt, "explain_dn": not no_gt,
            "explain_contrib": True, "explain_attrib": True}
    terms = [dict(c) for c in COST_TERMS] + [{"name": "memory_query_cost_bias", "kind": "bias", "value": MEMORY_COST_BIAS,
                                              "applies_to": "memory slots, not on the first frame"}]
    block = {"flags": {k[len("explain_"):]: v for k, v in caps.items()} | {"sparse_r": COST_SPARSE_R, "cost_budget": DENSE_BUDGET,
                                                                          "dist_thr": 2.0, "score_thr": SCORE_THR},
             "matching": {"cost_terms": terms, "sparse_r": COST_SPARSE_R, "dense_budget": DENSE_BUDGET},
             "attrib": {"ablate_names": list(ablate_names),
                        "ablations": [{"name": a, "global": False} for a in ablate_names],
                        "selection": "all FPs (<= 64) + 16 TPs per frame"},
             "tracker": {"high": 0.4, "low": 0.3, "miss_tolerance": 4}, "prioritise_tracks": True,
             "memory_boost": MEMORY_BOOST,
             "decision_codes": {"none": 0, "birth": 1, "continue": 2, "miss": 3, "kill": 4},
             "synthetic": {"score_floor": SCORE_FLOOR, "note": "explain tensors simulated by tools/synth/explain_synth.py"}}
    return caps, block
