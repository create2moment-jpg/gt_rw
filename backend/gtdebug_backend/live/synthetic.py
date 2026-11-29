"""Synthetic what-if engine (``gtdebug.live/1``) on a run bundle: the additive logit model of the synthetic explain
generator (``tools/synth/explain_synth.py``), reconstructed per slot from the bundle's own tensors, so every
intervention changes scores and boxes consistently with the captured evidence.

Per slot n:  z = logit(final score), z0 = logit(SCORE_FLOOR), E = max(0, z - z0), split into signed components
    maps[m]   one per feature map      (sensor evidence)
    memory    previous-frame query     (memory slots only)
    sattn     self-attention
    init      initial content / positional embedding (rest)
Sources, best first: the slot's ablations (``x.ablate_score``: drop:<map>, no_self_attn, no_prev_query give the
components exactly), else the exact contribution shares (``q.layer.contrib``) scaled by the cross-/self-attention
update sizes (``q.layer.xattn_delta`` / ``sattn_delta``), else a nominal split. Interventions edit components and
the score is re-composed ``sigmoid(z0 + ΣE')``.

Location model (move / inject / ego / calibration): evidence at a BEV location is the strongest of
  - every above-threshold slot's sensor evidence × falloff(distance to its box centre),
  - every GT object's prior evidence E_PRIOR × falloff (objects are visible to the sensors),
  - background E_BG;
falloff = exp(-d²/2σ²), σ = 1.5 m. A query that ends up close to a source regresses its box onto it (snap).
A moved / injected query below a same-class above-threshold neighbour within 1.5 m is half-suppressed (self-attention
duplicate suppression of a trained decoder).

Temporal (range sessions): memory slot MS+j of frame t+1 continues the slot ``memory_selected_slots[t][j]`` of frame t
(verified on the synthetic runs); when that slot is no longer kept (memory size / boost / score changes) the memory
component and the track boost are lost, otherwise the memory component scales with the source's evidence ratio.
Stride k > 1: memory components decay by 1 / (1 + 0.35 (k − 1)) and memory boxes lag by v·Δt·(k − 1)·0.25
(imperfect motion compensation over a longer gap), sensor evidence falls off with that lag.

All numbers are synthetic and labelled so in the response notes; real measurements come from the model server.
"""
from __future__ import annotations

import math
import threading
from collections import OrderedDict
from typing import Any

from . import protocol as P
from .. import store as S
from ..explain.common import map_groups

SCORE_FLOOR = 0.004          # explain_synth.SCORE_FLOOR
MEMORY_BOOST = 1.0           # explain_synth.MEMORY_BOOST
SIGMA = 1.5
SNAP_F = 0.3
DUP_DIST = 1.5
DUP_FACTOR = 0.5
STRIDE_DECAY = 0.35
STRIDE_LAG = 0.25
NOMINAL = {"camera": 0.34, "lidar": 0.38, "radar": 0.12, "other": 0.05}
MAX_PREROLL = 8             # replayed frames before the focus frame (memory effects of older frames are ignored)
INIT_INJECT = 0.4            # a fresh learned query's own (init) evidence, logit units


def logit(p: float) -> float:
    p = min(max(float(p), 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def sigmoid(z: float) -> float:
    if z < -40:
        return 0.0
    if z > 40:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


Z0 = logit(SCORE_FLOOR)
E_PRIOR = logit(0.72) - Z0
E_BG = 0.6


def falloff(d: float, sigma: float = SIGMA) -> float:
    return math.exp(-(d * d) / (2 * sigma * sigma))


def run_info(run: S.Run) -> dict:
    groups = map_groups(run)
    caps = run.resolved_profile()["capabilities"]
    return P.model_info(
        num_slots=run.num_slots, num_layers=run.num_layers, classes=run.classes,
        feature_maps=[{"id": fid, "group": g} for fid, g in zip(run.feature_map_ids, groups)],
        slot_groups=run.profile["slot_groups"], memory_start=run.memory_start, memory_size=run.num_memory,
        temporal=run.temporal, self_attention=bool(caps.get("self_attention")),
        score_threshold=float(run.model.get("score_threshold") or 0.3),
        top_k=int(run.model.get("max_detections") or run.num_slots), bev_range=run.model.get("bev_range"))


# ------------------------------------------------------------------------------------------------ per-frame model
class FrameModel:
    """Baseline arrays and the per-slot additive components of one frame."""

    def __init__(self, run: S.Run, seq: str, index: int, info: dict):
        self.run, self.seq, self.index, self.info = run, seq, index, info
        fr = run.frame(seq, index)
        self.fr = fr
        N, L = info["num_slots"], info["num_layers"]
        self.N, self.L = N, L
        M = len(info["feature_maps"])
        self.M = M

        def t(name):
            try:
                return run.tensor(seq, index, name)
            except (S.NotFound, S.SchemaError):
                return None

        sc = t("q.layer.score")
        cen = t("q.layer.center")
        if sc is None or cen is None or sc.shape != [L, N]:
            raise S.BadRequest(f"frame {seq}/{index} has no per-layer scores/boxes (q.layer.score, q.layer.center): "
                               "the synthetic engine needs capture level 'standard' or higher")
        self.layer_scores = [list(sc.data[li * N:(li + 1) * N]) for li in range(L)]
        cd = cen.data
        self.layer_centers = [[[cd[(li * N + n) * 3], cd[(li * N + n) * 3 + 1], cd[(li * N + n) * 3 + 2]]
                               for n in range(N)] for li in range(L)]
        self.scores = self.layer_scores[-1]
        self.centers = self.layer_centers[-1]
        sz, yw, cl = t("q.layer.size"), t("q.layer.yaw"), t("q.layer.cls")
        self.sizes = [list(sz.block(L - 1, n)) for n in range(N)] if sz is not None else [[4.0, 2.0, 1.5]] * N
        self.yaws = list(yw.data[(L - 1) * N:L * N]) if yw is not None else [0.0] * N
        self.cls = [int(v) for v in cl.data[(L - 1) * N:L * N]] if cl is not None else [0] * N
        rp = t("q.ref_point")
        self.ref = [list(rp.block(n)) for n in range(N)] if rp is not None else [list(c) for c in self.layer_centers[0]]
        tid = t("q.track_id")
        self.active = [int(v) >= 0 for v in tid.data] if tid is not None else [False] * N
        self.det_ids, self.vel = {}, {}
        for d in fr["detections"]:
            self.det_ids.setdefault(d["query"], d["id"])
            self.vel.setdefault(d["query"], d.get("velocity") or [0.0, 0.0])
            if d["query"] < N:
                self.cls[d["query"]] = int(d["cls"])
        self.gt = [{"id": g["id"], "cls": int(g["cls"]), "center": g["center"], "size": g["size"], "yaw": g["yaw"],
                    "ignore": bool(g.get("ignore")), "velocity": g.get("velocity") or [0.0, 0.0]} for g in fr["gt"]]
        self.mss = fr.get("memory_selected_slots") or []
        self.dt_s = None
        # self-attention per-layer weights (for distributing self-attention deltas) and last-layer partners
        sd = t("q.layer.sattn_delta")
        xd = t("q.layer.xattn_delta")
        self._sd = sd
        self._xd = xd
        self.attn_idx = t("q.layer.attn_topk_idx")
        self.attn_w = t("q.layer.attn_topk_w")
        self.groups = [f["group"] for f in info["feature_maps"]]
        self.comps = self._components(t)
        self.synthetic = bool(run.manifest.get("synthetic"))

    # ---- components
    def _components(self, t) -> list[dict]:
        N, L, M = self.N, self.L, self.M
        names = [str(a) for a in ((self.run.model.get("explain") or {}).get("attrib") or {}).get("ablate_names") or []]
        xs, xa = t("x.slots"), t("x.ablate_score")
        abl: dict[int, list] = {}
        if xs is not None and xa is not None and names and xa.shape == [xs.shape[0], len(names)]:
            for i, s in enumerate(xs.data):
                abl[int(s)] = list(xa.data[i * len(names):(i + 1) * len(names)])
        ctr = t("q.layer.contrib")
        ids = [f["id"] for f in self.info["feature_maps"]]
        synth = bool(self.run.manifest.get("synthetic"))
        out = []
        for n in range(N):
            z = logit(self.scores[n])
            E = max(0.0, z - Z0)
            mem = P.is_memory(self.info, n)
            c = {"z": z, "E": E, "maps": [0.0] * M, "memory": 0.0, "sattn": 0.0, "init": 0.0, "src": "none"}
            if E <= 1e-9:
                out.append(c)
                continue
            if n in abl:
                row = abl[n]

                def rm(name):
                    if name not in names:
                        return None
                    v = row[names.index(name)]
                    return None if v is None or not math.isfinite(v) else z - logit(v)

                ok = True
                for m, fid in enumerate(ids):
                    v = rm(f"drop:{fid}")
                    if v is None:
                        ok = False
                        break
                    c["maps"][m] = v
                if ok:
                    c["sattn"] = rm("no_self_attn") or 0.0
                    c["memory"] = (rm("no_prev_query") or 0.0) if mem else 0.0
                    c["init"] = E - sum(c["maps"]) - c["sattn"] - c["memory"]
                    c["src"] = "ablation"
                    out.append(c)
                    continue
            shares = None
            if ctr is not None and ctr.shape == [L, N, M]:
                sh = list(ctr.block(L - 1, n))
                tot = sum(sh)
                if tot > 0.05:
                    shares = [v / tot for v in sh]
            if shares is None:
                w = [NOMINAL.get(g, 0.05) for g in self.groups]
                tw = sum(w) or 1.0
                shares = [v / tw for v in w]
            if synth and self._xd is not None and self._sd is not None:
                mxd = sum(self._xd.at(li, n) for li in range(L)) / L
                msd = sum(self._sd.at(li, n) for li in range(L)) / L
                tot_map = min(0.95, max(0.05, (mxd - 0.016) * L / (0.16 * E)))
                sat = min(0.9, max(0.0, (msd - 0.012) * L / (0.16 * E)))
                src = "contrib+deltas"
            else:
                tot_map, sat, src = 0.75, 0.08, "contrib" if ctr is not None else "nominal"
            memf = 0.28 if mem else 0.0
            if tot_map + sat + memf > 1.0:
                k = 1.0 / (tot_map + sat + memf)
                tot_map, sat, memf = tot_map * k, sat * k, memf * k
            c["maps"] = [E * tot_map * s for s in shares]
            c["sattn"] = E * sat
            c["memory"] = E * memf
            c["init"] = E - sum(c["maps"]) - c["sattn"] - c["memory"]
            c["src"] = src
            out.append(c)
        return out

    def sensor(self, n: int) -> float:
        return sum(self.comps[n]["maps"])

    def sattn_weights(self, n: int) -> list[float]:
        """Cumulative per-layer share of the self-attention update (late rise → mass on the last layer)."""
        cache = self.__dict__.setdefault("_sw", {})
        if n not in cache:
            cache[n] = self._sattn_weights(n)
        return cache[n]

    def _sattn_weights(self, n: int) -> list[float]:
        L = self.L
        if self._sd is None:
            return [(li + 1) / L for li in range(L)]
        v = [max(0.0, self._sd.at(li, n)) for li in range(L)]
        s = sum(v)
        if s <= 0:
            return [(li + 1) / L for li in range(L)]
        acc, out = 0.0, []
        for x in v:
            acc += x / s
            out.append(acc)
        return out

    def partner_frac(self, a: int, b: int) -> float | None:
        """Share of slot b among a's last-layer self-attention partners (None if not in its top-K)."""
        if self.attn_idx is None or self.attn_w is None:
            return None
        L, K = self.L, self.attn_idx.shape[-1]
        ids = list(self.attn_idx.block(L - 1, a))
        ws = list(self.attn_w.block(L - 1, a))
        tot = sum(w for i, w in zip(ids, ws) if i != a and i >= 0 and w > 0)
        if b not in ids or tot <= 0:
            return None
        return max(0.0, ws[ids.index(b)]) / tot if K else None

    # ---- location model
    def sources(self) -> list[dict]:
        if not hasattr(self, "_src"):
            thr = self.info["score_threshold"]
            src = []
            for n in range(self.N):
                if self.scores[n] >= thr and self.sensor(n) > 0:
                    src.append({"kind": "slot", "slot": n, "center": self.centers[n], "cls": self.cls[n],
                                "size": self.sizes[n], "yaw": self.yaws[n], "E": self.sensor(n),
                                "maps": list(self.comps[n]["maps"])})
            nom = self.nominal_maps()
            for g in self.gt:
                if not g["ignore"]:
                    src.append({"kind": "gt", "gt": g["id"], "center": g["center"], "cls": g["cls"], "size": g["size"],
                                "yaw": g["yaw"], "E": E_PRIOR, "maps": [E_PRIOR * w for w in nom]})
            self._src = src
        return self._src

    def nominal_maps(self) -> list[float]:
        w = [NOMINAL.get(g, 0.05) for g in self.groups]
        cnt: dict[str, int] = {}
        for g in self.groups:
            cnt[g] = cnt.get(g, 0) + 1
        w = [v / cnt[g] for v, g in zip(w, self.groups)]
        tw = sum(w) or 1.0
        return [v / tw for v in w]

    def field(self, loc, cls: int | None = None, exclude: set | None = None) -> dict:
        best, bf, bE = None, 0.0, E_BG
        for s in self.sources():
            if exclude and s.get("slot") in exclude:
                continue
            if cls is not None and s["cls"] != cls:
                continue
            f = falloff(math.hypot(loc[0] - s["center"][0], loc[1] - s["center"][1]))
            if s["E"] * f > bE:
                best, bf, bE = s, f, s["E"] * f
        if best is None:
            return {"src": None, "f": 0.0, "E": E_BG, "maps": [E_BG * w for w in self.nominal_maps()]}
        k = bE / best["E"] if best["E"] else 0.0
        return {"src": best, "f": bf, "E": bE, "maps": [v * k for v in best["maps"]]}


# ------------------------------------------------------------------------------------------------ engine
class _Ctx:
    def __init__(self, run: S.Run, spec: dict, info: dict):
        self.run, self.spec, self.info = run, spec, info
        self.unsupported: dict[str, str] = {}
        self.notes = ["synthetic engine: additive logit model reconstructed from the bundle tensors "
                      "(backend/gtdebug_backend/live/synthetic.py); effects are plausible, not measured"]


class SyntheticEngine:
    name = "synthetic"

    def __init__(self, store: S.Store):
        self.store = store
        self._models: "OrderedDict[tuple, FrameModel]" = OrderedDict()
        self._lock = threading.Lock()

    def describe(self) -> dict:
        return {"engine": self.name, "model": "additive logit model per slot (explain_synth.py), reconstructed "
                "from x.ablate_score / q.layer.contrib / update deltas", "unsupported": {},
                "notes": ["works on any run with per-layer scores; calibrated on synthetic explain runs"]}

    def frames_of(self, run_key, seq) -> list[int]:
        if not isinstance(run_key, str) or not isinstance(seq, str):
            raise P.InterventionError("run and seq (strings) are required")
        run = self.store.get(run_key)
        if seq not in run.seq_frames:
            raise S.NotFound(f"run {run_key!r}: unknown sequence {seq!r}")
        return run.seq_frames[seq]

    def open(self, spec: dict) -> _Ctx:
        run = self.store.get(spec["run"])
        info = run_info(run)
        ctx = _Ctx(run, spec, info)
        if len(spec["frames"]) > 1 and run.temporal:
            ctx.notes.append("range session: memory effects propagate frame to frame (memory slot j continues "
                             "memory_selected_slots[j] of the previous replayed frame)")
        self.model(ctx, spec["focus"])  # validates the frame
        return ctx

    def model(self, ctx: _Ctx, index: int) -> FrameModel:
        key = (ctx.run.key, ctx.run.mtime, ctx.spec["seq"], index)
        with self._lock:
            m = self._models.get(key)
            if m is not None:
                self._models.move_to_end(key)
                return m
        m = FrameModel(ctx.run, ctx.spec["seq"], index, ctx.info)
        with self._lock:
            self._models[key] = m
            while len(self._models) > 48:
                self._models.popitem(last=False)
        return m

    # ---- evaluation
    def evaluate(self, ctx: _Ctx, frame: int, norm: list, params: dict) -> dict:
        from gtdebug_live.model_engine import replay_frames

        stride = int(params.get("stride", 1))
        need_seq = any(n["scope"] == "all" and n["op"] in ("scale_input", "calib_perturb", "memory") for n in norm)
        frames = replay_frames(ctx.spec["frames"], frame, stride, need_seq or stride > 1)
        if not norm:
            frames = [frame]
        cut = len(frames) > MAX_PREROLL + 1
        frames = frames[-(MAX_PREROLL + 1):]
        carry = None
        seq_rows = []
        state = None
        for k, f in enumerate(frames):
            fm = self.model(ctx, f)
            state = self._frame(ctx, fm, norm, params, is_focus=(f == frame), carry=carry, stride=stride)
            if f != frame:
                bs = P.summarize(self._base_state(fm), ctx.info, P.post_params([], ctx.info, dist_thr=params["dist_thr"]))
                ns = P.summarize(state, ctx.info, params)
                seq_rows.append({"index": f, "counts_base": bs["counts"], "counts_new": ns["counts"],
                                 "memory_lost": state["_lost"]})
            carry = self._carry(ctx, fm, state, params) if k + 1 < len(frames) else None
        state["sequence"] = seq_rows
        if len(frames) > 1:
            dt = self._dt(ctx, frames)
            state["notes"].append(f"replayed frames {frames} (stride {stride}"
                                  + (f", {1.0 / dt:.1f} Hz equivalent" if dt else "") + ")"
                                  + (f"; pre-roll capped at {MAX_PREROLL} frames" if cut else ""))
        state.pop("_lost", None)
        return state

    def _dt(self, ctx: _Ctx, frames: list[int]) -> float | None:
        if len(frames) < 2:
            return None
        a = ctx.run.frame(ctx.spec["seq"], frames[-2])["timestamp_ns"]
        b = ctx.run.frame(ctx.spec["seq"], frames[-1])["timestamp_ns"]
        return (b - a) / 1e9 if b > a else None

    def _base_state(self, fm: FrameModel) -> dict:
        return {"scores": fm.scores, "layer_scores": fm.layer_scores, "centers": fm.centers,
                "layer_centers": fm.layer_centers, "sizes": fm.sizes, "yaws": fm.yaws, "cls": fm.cls,
                "active": fm.active, "gt": fm.gt, "det_ids": fm.det_ids, "records": [], "notes": [], "_lost": 0}

    def _carry(self, ctx: _Ctx, fm: FrameModel, state: dict, params: dict) -> dict:
        """Per memory position j of the next frame: ratio of the source slot's evidence (0 = not kept)."""
        info = ctx.info
        base_keep, _ = P.memory_keep(fm.scores, fm.active, info["memory_size"], True, MEMORY_BOOST)
        new_keep, _ = P.memory_keep(state["scores"], state["active"], params["memory_size"], params["memory_boost"],
                                    MEMORY_BOOST)
        ratio = {}
        for j, src in enumerate(fm.mss):
            if src >= fm.N:
                continue
            if src in base_keep and src not in new_keep:
                ratio[j] = 0.0
                continue
            eb = fm.comps[src]["E"]
            en = max(0.0, logit(state["scores"][src]) - Z0)
            ratio[j] = 1.0 if eb < 0.05 else min(1.5, max(0.0, en / eb))
        return ratio

    def _frame(self, ctx: _Ctx, fm: FrameModel, norm: list, params: dict, *, is_focus: bool, carry: dict | None,
               stride: int) -> dict:
        info = ctx.info
        N, L = fm.N, fm.L
        if not norm:
            return self._base_state(fm)
        dz_o = [0.0] * N        # logit change spread over layers
        dz_s = [0.0] * N        # self-attention part (distributed by the slot's self-attention profile)
        shift = {}              # slot -> [dx, dy, dz]
        active = list(fm.active)
        records, notes = [], list(ctx.notes)
        lost = 0
        ms, nm = info["memory_start"], info["memory_size"]

        def add_shift(n, v):
            s = shift.setdefault(n, [0.0, 0.0, 0.0])
            for i in range(3):
                s[i] += v[i]

        # memory continuation from the previous replayed frame
        if carry is not None:
            for j, r in carry.items():
                n = ms + j
                if n >= N:
                    continue
                c = fm.comps[n]
                if r != 1.0:
                    dz_o[n] -= (1.0 - r) * c["memory"]
                if r == 0.0:
                    active[n] = False
                    lost += 1
        if stride > 1 and nm:
            decay = 1.0 / (1.0 + STRIDE_DECAY * (stride - 1))
            dt = 0.1
            if fm.index > 0:
                prev = ctx.run.prev_index(ctx.spec["seq"], fm.index)
                if prev is not None:
                    dt = max(0.01, (fm.fr["timestamp_ns"] - ctx.run.frame(ctx.spec["seq"], prev)["timestamp_ns"]) / 1e9)
            for n in range(ms, ms + nm):
                c = fm.comps[n]
                if c["E"] <= 0:
                    continue
                v = fm.vel.get(n, [0.0, 0.0])
                lag = [-v[0] * dt * (stride - 1) * STRIDE_LAG, -v[1] * dt * (stride - 1) * STRIDE_LAG, 0.0]
                f = falloff(math.hypot(lag[0], lag[1]))
                dz_o[n] -= (1.0 - decay) * c["memory"] + (1.0 - f) * sum(c["maps"])
                add_shift(n, lag)
            notes.append(f"stride {stride}: memory decay ×{decay:.2f}, memory boxes lag v·Δt·{(stride - 1) * STRIDE_LAG:.2f}")

        moved: dict[int, dict] = {}
        for nv in norm:
            if nv["scope"] == "focus" and not is_focus:
                continue
            op = nv["op"]
            if op == "scale_input":
                targets = nv["slots"] if nv["slots"] is not None else range(N)
                for n in targets:
                    c = fm.comps[n]
                    if c["E"] < 0.05:
                        continue
                    rem = (1.0 - nv["scale"]) * sum(c["maps"][m] for m in nv["maps"])
                    if rem == 0:
                        continue
                    dz_o[n] -= rem
                    if nv["scale"] < 1 and abs(rem) > 0.05:
                        f = min(1.0, abs(rem / c["E"]) * 1.2)
                        add_shift(n, [(fm.ref[n][i] - fm.centers[n][i]) * f for i in range(3)])
            elif op in ("clear_memory", "reset_memory_slot"):
                slots = range(ms, ms + nm) if op == "clear_memory" else nv["slots"]
                for n in slots:
                    dz_o[n] -= fm.comps[n]["memory"]
                    active[n] = False
                if op == "clear_memory":
                    notes.append("memory input cleared: memory slots restart from zero content (no previous query), "
                                 "no active-track boost")
            elif op == "calib_perturb":
                t = nv["translation"]
                rot = math.radians(math.sqrt(sum(r * r for r in nv["rotation_deg"])))
                yaw = math.radians(nv["rotation_deg"][2])
                tn = math.sqrt(sum(v * v for v in t))
                for n in range(N):
                    c = fm.comps[n]
                    part = sum(c["maps"][m] for m in nv["maps"])
                    if part == 0:
                        continue
                    cx, cy = fm.centers[n][0], fm.centers[n][1]
                    d = tn + math.hypot(cx, cy) * rot
                    f = falloff(d)
                    dz_o[n] -= (1.0 - f) * part
                    share = part / c["E"] if c["E"] > 0 else 0.0
                    add_shift(n, [0.5 * share * (t[0] - cy * yaw), 0.5 * share * (t[1] + cx * yaw), 0.0])
            elif op == "ego_perturb":
                c_, s_ = math.cos(math.radians(nv["yaw_deg"])), math.sin(math.radians(nv["yaw_deg"]))
                t = nv["translation"]
                for n in range(ms, ms + nm):
                    if fm.comps[n]["E"] <= 0 or n in moved:
                        continue
                    x, y, zc = fm.centers[n]
                    loc = [c_ * x - s_ * y + t[0], s_ * x + c_ * y + t[1], zc + t[2]]
                    moved[n] = {"loc": loc, "keep_own": True, "cls": None, "why": "ego_perturb"}
            elif op == "move_ref":
                moved[nv["slot"]] = {"loc": list(nv["xyz"]), "keep_own": True, "cls": None, "why": "move_ref"}
            elif op == "inject_query":
                cands = sorted((s for s in P.learned_slots(info) if s not in moved),
                               key=lambda s: (fm.scores[s], s))
                if not cands:
                    raise P.UnsupportedIntervention("inject_query", "no free learned slot left to replace")
                r = cands[0]
                moved[r] = {"loc": list(nv["xyz"]), "keep_own": False, "cls": nv["cls"], "why": "inject_query",
                            "replaced_score": fm.scores[r]}
            elif op == "block_attention":
                for a, b in nv["pairs"]:
                    for x, y in ([(a, b), (b, a)] if nv["symmetric"] else [(a, b)]):
                        fr_ = fm.partner_frac(x, y)
                        if fr_ is None:
                            notes.append(f"block {x}→{y}: slot {y} is not among slot {x}'s last-layer attention "
                                         f"partners; no effect")
                            continue
                        dz_s[x] -= fm.comps[x]["sattn"] * fr_
                        records.append({"op": "block_attention", "slot": x, "partner": y, "share": round(fr_, 4),
                                        "removed_logit": round(fm.comps[x]["sattn"] * fr_, 4)})

        # ---- compose
        scores = list(fm.scores)
        layer_scores = [list(r) for r in fm.layer_scores]
        centers = [list(c) for c in fm.centers]
        layer_centers = None
        sizes, yaws, cls = list(fm.sizes), list(fm.yaws), list(fm.cls)
        changed = set(n for n in range(N) if abs(dz_o[n]) + abs(dz_s[n]) > 1e-4) | set(shift)
        for n in changed:
            if n in moved:
                continue
            z = fm.comps[n]["z"]
            scores[n] = sigmoid(z + dz_o[n] + dz_s[n])
            sw = fm.sattn_weights(n)
            for li in range(L):
                layer_scores[li][n] = sigmoid(logit(fm.layer_scores[li][n]) + dz_o[n] * (li + 1) / L + dz_s[n] * sw[li])
            if n in shift:
                centers[n] = [fm.centers[n][i] + shift[n][i] for i in range(3)]
        # moved / injected queries
        mv_out = {}
        for n, m in moved.items():
            c = fm.comps[n]
            own_c = fm.centers[n]
            d = math.hypot(m["loc"][0] - own_c[0], m["loc"][1] - own_c[1])
            fo = falloff(d)
            fld = fm.field(m["loc"], m["cls"], exclude={n})
            carry_e = sum(c["maps"]) * fo if m["keep_own"] else 0.0
            if fld["E"] >= carry_e:
                sensor, maps, src = fld["E"], fld["maps"], fld["src"]
            else:
                sensor, maps, src = carry_e, [v * fo for v in c["maps"]], None
            memory = c["memory"] * fo if m["keep_own"] else 0.0
            sat = c["sattn"] * fo if m["keep_own"] else 0.0
            init = c["init"] if m["keep_own"] else INIT_INJECT
            if src is not None and fld["f"] >= SNAP_F:
                sc = src["center"]
                cen = [sc[i] + (m["loc"][i] - sc[i]) * (1.0 - fld["f"]) for i in range(2)] + [sc[2]]
                size, yaw_, cl = list(src["size"]), src["yaw"], int(src["cls"])
            else:
                off = [own_c[i] - fm.ref[n][i] for i in range(3)] if m["keep_own"] else [0.0, 0.0, 0.0]
                cen = [m["loc"][i] + off[i] for i in range(3)]
                if not m["keep_own"]:
                    cen[2] = m["loc"][2]
                size, yaw_ = list(fm.sizes[n]), fm.yaws[n]
                cl = m["cls"] if m["cls"] is not None else fm.cls[n]
            mv_out[n] = {"sensor": sensor, "maps": maps, "memory": memory, "sattn": sat, "init": init, "center": cen,
                         "size": size, "yaw": yaw_, "cls": cl, "src": src, "f": fld["f"], "move_m": d, "m": m}
        thr = info["score_threshold"]
        for n, o in mv_out.items():
            E = o["sensor"] + o["memory"] + o["sattn"] + o["init"]
            sup = None
            for s in range(N):
                if s == n or s in mv_out or scores[s] < thr or cls[s] != o["cls"]:
                    continue
                if math.hypot(centers[s][0] - o["center"][0], centers[s][1] - o["center"][1]) < DUP_DIST and \
                        scores[s] >= sigmoid(Z0 + E):
                    sup = s
                    break
            if sup is not None:
                E -= (1.0 - DUP_FACTOR) * o["sensor"]
            z_new = Z0 + max(0.0, E)
            scores[n] = sigmoid(z_new)
            Eb = fm.comps[n]["E"]
            for li in range(L):
                frac = (logit(fm.layer_scores[li][n]) - Z0) / Eb if Eb > 0.5 else (li + 1) / L
                frac = min(1.2, max(0.0, frac)) if Eb > 0.5 else frac
                layer_scores[li][n] = sigmoid(Z0 + max(0.0, E) * frac)
            centers[n] = o["center"]
            sizes[n], yaws[n], cls[n] = o["size"], o["yaw"], o["cls"]
            if o["m"]["why"] == "inject_query":
                active[n] = False
            src = o["src"]
            rec = {"op": o["m"]["why"], "slot": n, "xyz": [round(v, 3) for v in o["m"]["loc"]],
                   "kind": P.slot_kind(info, n), "evidence": "slot" if src and src["kind"] == "slot" else
                   ("gt prior" if src else ("own (carried)" if o["m"]["keep_own"] and o["sensor"] > E_BG else "background")),
                   "evidence_slot": src.get("slot") if src else None, "snap": bool(src is not None and o["f"] >= SNAP_F),
                   "moved_m": round(o["move_m"], 3) if o["m"]["keep_own"] else None, "suppressed_by": sup}
            if o["m"]["why"] == "inject_query":
                rec["replaced_score"] = round(o["m"]["replaced_score"], 5)
                rec["note"] = "replaced the lowest-score learned slot"
            if o["m"]["why"] != "ego_perturb":
                records.append(rec)
        n_ego = sum(1 for o in mv_out.values() if o["m"]["why"] == "ego_perturb")
        if n_ego:
            notes.append(f"ego perturbation moved {n_ego} memory slot(s) (propagated positions)")
        if mv_out or shift:
            layer_centers = [[list(c) for c in lay] for lay in fm.layer_centers]
            for n in set(shift) - set(mv_out):
                for li in range(L):
                    layer_centers[li][n] = [fm.layer_centers[li][n][i] + shift[n][i] * (li + 1) / L for i in range(3)]
            for n, o in mv_out.items():
                for li in range(L):
                    a = (li + 1) / L
                    layer_centers[li][n] = [o["m"]["loc"][i] + (o["center"][i] - o["m"]["loc"][i]) * a for i in range(3)]
        else:
            layer_centers = fm.layer_centers
        return {"scores": scores, "layer_scores": layer_scores, "centers": centers, "layer_centers": layer_centers,
                "sizes": sizes, "yaws": yaws, "cls": cls, "active": active, "gt": fm.gt,
                "det_ids": {k: v for k, v in fm.det_ids.items() if k not in mv_out},
                "records": records, "notes": notes, "_lost": lost}
