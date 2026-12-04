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

Ego motion (``gtdebug_live/ego.py``): the recorded relative motion curr<-prev of a frame is ``inv(T_curr)·T_prev``
from the frames' ``ego_pose`` (what a captured model received: the bundle's poses are chained from its rel_odometry),
else integrated from ``frame.ego_motion`` (velocity, yaw rate) over Δt, else identity (the run has no ego motion).
``ego_motion`` / ``dt_override`` replace (rel, Δt); every memory slot's propagated reference point moves by
``ref' - ref`` of ``ref = rel·p_last + v·Δt`` (``ego.propagated_shift``) and the slot then goes through the location
model above (evidence at the new place, snap, memory evidence × falloff of the shift). As recorded / scale 1 change
nothing (bit-identical to the baseline).

All numbers are synthetic and labelled so in the response notes; real measurements come from the model server.
"""
from __future__ import annotations

import math
import threading
from collections import OrderedDict

from gtdebug_live import ego as EGO

from .. import store as S
from ..explain.common import map_groups
from . import protocol as P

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
EGO_STRIP_HALF = 200         # ego strip: frames around the focus frame
MAX_SHIFT_ROWS = 64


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
        feature_maps=[{"id": fid, "group": g} for fid, g in zip(run.feature_map_ids, groups, strict=False)],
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

                def rm(name, row=row, z=z):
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

    def partners_frac(self, a: int, others: set) -> float:
        """Share of the slots ``others`` among a's last-layer self-attention partners (0 when none / no weights)."""
        if self.attn_idx is None or self.attn_w is None:
            return 0.0
        ids = list(self.attn_idx.block(self.L - 1, a))
        ws = list(self.attn_w.block(self.L - 1, a))
        tot = sum(w for i, w in zip(ids, ws, strict=False) if i != a and i >= 0 and w > 0)
        if tot <= 0:
            return 0.0
        return sum(w for i, w in zip(ids, ws, strict=False) if i in others and i != a and w > 0) / tot

    def partner_frac(self, a: int, b: int) -> float | None:
        """Share of slot b among a's last-layer self-attention partners (None if not in its top-K)."""
        if self.attn_idx is None or self.attn_w is None:
            return None
        L, K = self.L, self.attn_idx.shape[-1]
        ids = list(self.attn_idx.block(L - 1, a))
        ws = list(self.attn_w.block(L - 1, a))
        tot = sum(w for i, w in zip(ids, ws, strict=False) if i != a and i >= 0 and w > 0)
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
        w = [v / cnt[g] for v, g in zip(w, self.groups, strict=False)]
        tw = sum(w) or 1.0
        return [v / tw for v in w]

    def field(self, loc, cls: int | None = None, exclude: set | None = None, exclude_near=None) -> dict:
        best, bf, bE = None, 0.0, E_BG
        for s in self.sources():
            if exclude and s.get("slot") in exclude:
                continue
            if exclude_near is not None and math.hypot(s["center"][0] - exclude_near[0][0],
                                                       s["center"][1] - exclude_near[0][1]) < exclude_near[1]:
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
        self._models: OrderedDict[tuple, FrameModel] = OrderedDict()
        self._ego: OrderedDict[tuple, dict] = OrderedDict()
        self._lock = threading.Lock()
        from ..resources.registry import MappingCache
        self._reg = {"models": MappingCache("live.synthetic.models", self._models, max_items=48, lock=self._lock),
                     "ego": MappingCache("live.synthetic.ego", self._ego, max_items=4096, lock=self._lock,
                                         sizer=lambda v: 2048)}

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
        ctx.ego = self.ego_session(ctx)
        if run.temporal and not ctx.ego["has_motion"]:
            ctx.notes.append("this run has no recorded ego motion (identity ego poses, no frame.ego_motion): the ego "
                             "modes relative to the recording change nothing; 'delta' and dt_override still apply")
        return ctx

    # ---- ego motion
    def ego_frame(self, ctx: _Ctx, index: int, prev: int | None = None) -> dict:
        """Recorded relative ego motion curr<-prev of one frame (prev = the previous frame of the sequence unless a
        stride replay gives another one): {rel, dt, first, readout}."""
        run, seq = ctx.run, ctx.spec["seq"]
        prev_default = run.prev_index(seq, index)
        if prev is None:
            prev = prev_default
        key = ("ego", run.key, run.mtime, seq, index, prev)
        with self._lock:
            hit = self._ego.get(key)
        if hit is not None:
            return hit
        fr = run.frame(seq, index)
        em = fr.get("ego_motion") if isinstance(fr.get("ego_motion"), dict) else None
        rates = None
        rates_src = None
        if em is not None:
            v = em.get("velocity")
            if isinstance(v, (list, tuple)) and len(v) >= 2 and all(isinstance(x, (int, float)) for x in v[:2]):
                rates = {"vx": float(v[0]), "vy": float(v[1]), "yaw_rate": float(em.get("yaw_rate") or 0.0)}
                rates_src = f"frame.ego_motion ({em.get('source') or 'recorded'})"
        if prev is None:
            rel, dt, src, first = EGO.eye(), None, "first frame of the sequence: no previous frame (memory starts empty)", True
        else:
            first = False
            fp = run.frame(seq, prev)
            ts, tp = fr.get("timestamp_ns"), fp.get("timestamp_ns")
            dt = (int(ts) - int(tp)) / 1e9 if isinstance(ts, int) and isinstance(tp, int) and ts > tp else None
            if dt is None and ctx.info.get("frame_dt_s"):
                dt = float(ctx.info["frame_dt_s"]) * max(1, run._pos[seq][index] - run._pos[seq][prev])
            T, Tp = fr.get("ego_pose"), fp.get("ego_pose")
            rel = EGO.relative(T, Tp) if EGO.valid_pose(T) and EGO.valid_pose(Tp) else None
            if rel is not None and not EGO.is_identity(rel):
                src = "ego_pose: inv(T_curr)·T_prev"
            elif rates is not None and dt and (abs(rates["vx"]) + abs(rates["vy"]) + abs(rates["yaw_rate"])) > 0:
                rel = EGO.from_rates(rates["vx"], rates["vy"], rates["yaw_rate"], dt)
                src = "frame.ego_motion integrated over Δt (ego_pose identity)"
            else:
                rel = EGO.eye()
                src = "no ego motion recorded (identity ego_pose, no frame.ego_motion)"
        if prev != prev_default:
            rates, rates_src = None, None  # instantaneous rates do not describe a stride step
        ro = EGO.readout(rel, dt, source=src, rates=rates, rates_source=rates_src, first=first)
        ro["index"], ro["prev"] = index, prev
        out = {"rel": rel, "dt": dt, "first": first, "readout": ro}
        with self._lock:
            self._ego[key] = out
            while len(self._ego) > 4096:
                self._ego.popitem(last=False)
        self._reg["ego"].added(key)
        return out

    def ego_session(self, ctx: _Ctx) -> dict:
        """Recorded ego motion of the focus frame and the per-sequence strip (speed, yaw rate, Δt)."""
        frames = ctx.run.seq_frames[ctx.spec["seq"]]
        p = frames.index(ctx.spec["focus"])
        win = frames[max(0, p - EGO_STRIP_HALF):p + EGO_STRIP_HALF + 1]
        rows = [EGO.strip_row(i, self.ego_frame(ctx, i)["readout"]) for i in win]
        focus = self.ego_frame(ctx, ctx.spec["focus"])["readout"]
        has = any(not r["identity"] for r in rows if not r["first"])
        return {"focus": focus, "strip": rows, "has_motion": has, "window": [win[0], win[-1]] if win else None,
                "sequence_frames": len(frames), "engine_source": "bundle frames (ego_pose, ego_motion, timestamps)"}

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
        self._reg["models"].added(key)
        return m

    # ---- evaluation
    def evaluate(self, ctx: _Ctx, frame: int, norm: list, params: dict) -> dict:
        from gtdebug_live.model_engine import replay_frames

        stride = int(params.get("stride", 1))
        need_seq = any(n["scope"] == "all" and n["op"] in ("scale_input", "calib_perturb", "memory", "ego_motion",
                                                           "dt_override") for n in norm)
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
            prev = frames[k - 1] if k > 0 and stride > 1 else None
            state = self._frame(ctx, fm, norm, params, is_focus=(f == frame), carry=carry, stride=stride, prev=prev)
            if f != frame:
                bs = P.summarize(self._base_state(fm), ctx.info, P.post_params([], ctx.info, dist_thr=params["dist_thr"]))
                ns = P.summarize(state, ctx.info, params)
                seq_rows.append({"index": f, "counts_base": bs["counts"], "counts_new": ns["counts"],
                                 "memory_lost": state["_lost"]})
            carry = self._carry(ctx, fm, state, params) if k + 1 < len(frames) else None
        state["sequence"] = seq_rows
        if "ego" not in state:
            prev = frames[-2] if len(frames) > 1 and stride > 1 else None
            state["ego"] = {"frame": frame, "recorded": self.ego_frame(ctx, frame, prev)["readout"], "applied": None}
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
               stride: int, prev: int | None = None) -> dict:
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
        disabled: set[int] = set()
        ego_spec = dt_spec = None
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
            elif op == "ego_motion":
                ego_spec = nv
            elif op == "dt_override":
                dt_spec = nv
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
            elif op == "disable_slots":
                disabled |= set(nv["slots"])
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

        # ego motion / Δt: memory slots' propagated reference points move (explicit move_ref wins)
        ego_out = None
        mem_shift = None
        if ego_spec is not None or dt_spec is not None:
            rec = self.ego_frame(ctx, fm.index, prev)
            ego_out = {"frame": fm.index, "recorded": rec["readout"], "applied": None}
            if rec["first"]:
                notes.append(f"frame {fm.index} is the first of its sequence: the memory starts empty, so the ego "
                             "motion / Δt intervention has nothing to propagate")
            else:
                rel2, dt2 = EGO.apply(rec["rel"], rec["dt"], ego_spec, dt_spec)
                ap = EGO.readout(rel2, dt2, source="intervened")
                ap["index"], ap["prev"] = fm.index, rec["readout"]["prev"]
                ego_out["applied"] = ap
                if ego_spec is not None and ego_spec["mode"] not in ("delta", "as_recorded") and EGO.is_identity(rec["rel"]):
                    notes.append(f"frame {fm.index} has no recorded ego motion (identity): '{ego_spec['mode']}' changes "
                                 "nothing; use 'delta' to add motion")
                rows = []
                for n in range(ms, ms + nm):
                    s = EGO.propagated_shift(fm.ref[n], fm.vel.get(n, [0.0, 0.0]), rec["rel"], rec["dt"], rel2, dt2)
                    d = math.hypot(s[0], s[1])
                    if d <= 1e-7 and abs(s[2]) <= 1e-7:
                        continue
                    rows.append({"slot": n, "ref_base": [round(v, 3) for v in fm.ref[n]],
                                 "ref_new": [round(fm.ref[n][i] + s[i], 3) for i in range(3)], "shift_m": round(d, 4),
                                 "score_base": round(fm.scores[n], 4)})
                    if fm.comps[n]["E"] > 0 and n not in moved:
                        moved[n] = {"loc": [fm.ref[n][i] + s[i] for i in range(3)], "shift": s, "keep_own": True,
                                    "cls": None, "why": "ego_motion"}
                rows.sort(key=lambda r: (-r["score_base"], r["slot"]))
                sh = [r["shift_m"] for r in rows]
                mem_shift = {"frame": fm.index, "n": len(rows), "max_m": round(max(sh), 4) if sh else 0.0,
                             "mean_m": round(sum(sh) / len(sh), 4) if sh else 0.0, "slots": rows[:MAX_SHIFT_ROWS],
                             "order": "baseline score (memory slots that matter first)"}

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
            if m["why"] == "ego_motion":
                mv_out[n] = self._ego_slot(fm, n, m, dz_o[n] + dz_s[n])
                continue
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
            E = o["sensor"] + o["memory"] + o["sattn"] + o["init"] + o.get("dz", 0.0)
            sup = None
            for s in range(N):
                if o["m"]["why"] == "ego_motion" and o["src"] is None:
                    break  # still on its own object: the baseline coexistence with neighbours is kept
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
            if o["m"]["why"] != "ego_motion":
                records.append(rec)
        ego_mv = [o for o in mv_out.values() if o["m"]["why"] == "ego_motion"]
        if ego_mv:
            lost = sum(1 for o in ego_mv if o["src"] is None and o["f"] < 0.5)
            switched = sum(1 for o in ego_mv if o["src"] is not None)
            notes.append(f"ego motion / Δt moved the propagated reference points of {len(ego_mv)} memory slot(s) with "
                         f"evidence: {lost} lost their object (shift > {SIGMA * math.sqrt(2 * math.log(2)):.1f} m), "
                         f"{switched} landed on another object")
        if mv_out or shift:
            layer_centers = [[list(c) for c in lay] for lay in fm.layer_centers]
            for n in set(shift) - set(mv_out):
                for li in range(L):
                    layer_centers[li][n] = [fm.layer_centers[li][n][i] + shift[n][i] * (li + 1) / L for i in range(3)]
            for n, o in mv_out.items():
                if o["m"]["why"] == "ego_motion":  # the whole decoder trajectory starts from the shifted reference
                    dc = [o["center"][i] - fm.centers[n][i] for i in range(3)]
                    for li in range(L):
                        layer_centers[li][n] = [fm.layer_centers[li][n][i] + dc[i] for i in range(3)]
                    continue
                for li in range(L):
                    a = (li + 1) / L
                    layer_centers[li][n] = [o["m"]["loc"][i] + (o["center"][i] - o["m"]["loc"][i]) * a for i in range(3)]
        else:
            layer_centers = fm.layer_centers
        if disabled:
            # fewer queries: the switched-off slots leave the output; the others lose what they read from them
            # through self-attention (as block_attention); duplicate suppression between queries is not modelled
            scores = list(scores)
            layer_scores = [list(r) for r in layer_scores]
            changed = 0
            for x in range(N):
                if x in disabled:
                    continue
                lost_s = fm.partners_frac(x, disabled) * fm.comps[x]["sattn"]
                if lost_s:
                    changed += 1
                    for li in range(L):
                        z = logit(layer_scores[li][x]) - lost_s * (li + 1) / L
                        layer_scores[li][x] = sigmoid(z)
                    scores[x] = layer_scores[L - 1][x]
            for d in disabled:
                scores[d] = 0.0
                for li in range(L):
                    layer_scores[li][d] = 0.0
                active[d] = False
            records.append({"op": "disable_slots", "slots_off": len(disabled), "others_changed": changed})
            notes.append(f"fewer queries: {len(disabled)} slot(s) off; {changed} remaining slot(s) lost self-attention "
                         "input from them (synthetic: hypothesis; duplicate suppression is not modelled)")
        out = {"scores": scores, "layer_scores": layer_scores, "centers": centers, "layer_centers": layer_centers,
               "sizes": sizes, "yaws": yaws, "cls": cls, "active": active, "gt": fm.gt,
               "det_ids": {k: v for k, v in fm.det_ids.items()
                           if k not in disabled and (k not in mv_out or (mv_out[k]["m"]["why"] == "ego_motion"
                                                                         and mv_out[k]["src"] is None))},
               "records": records, "notes": notes, "_lost": lost}
        if disabled:
            out["disabled"] = sorted(disabled)
        if ego_out is not None:
            out["ego"] = ego_out
            out["memory_shift"] = mem_shift
        return out

    def _ego_slot(self, fm: FrameModel, n: int, m: dict, dz: float) -> dict:
        """A memory slot whose propagated reference point moved by ``m['shift']`` (ego motion / Δt intervention).

        Continuous in the shift (no jump for tiny shifts): its own object's evidence (sensor, memory, self-attention)
        falls off with the shift, the box is regressed back towards its object by the same falloff
        (``centre + shift·(1 - f)``); if another object (a different slot's source or GT prior, not the slot's own
        object) gives more evidence at the new place, the query takes that object instead (association switch)."""
        c = fm.comps[n]
        s = m["shift"]
        d = math.hypot(s[0], s[1])
        fo = falloff(d)
        own = fm.centers[n]
        loc = [own[i] + s[i] for i in range(3)]
        fld = fm.field(loc, fm.cls[n], exclude={n}, exclude_near=(own, DUP_DIST))
        carry = sum(c["maps"]) * fo
        other = fld["E"] * (1.0 - fo)  # another object only pulls the query as it leaves its own (continuity)
        src = fld["src"] if fld["src"] is not None and other > carry else None
        if src is not None:
            sensor, maps = other, [v * (1.0 - fo) for v in fld["maps"]]
            if fld["f"] >= SNAP_F:
                sc = src["center"]
                cen = [sc[i] + (loc[i] - sc[i]) * (1.0 - fld["f"]) for i in range(2)] + [sc[2]]
                size, yaw_, cl = list(src["size"]), src["yaw"], int(src["cls"])
            else:
                cen, size, yaw_, cl = loc, list(fm.sizes[n]), fm.yaws[n], fm.cls[n]
        else:
            sensor, maps = carry, [v * fo for v in c["maps"]]
            cen = [own[i] + s[i] * (1.0 - fo) for i in range(3)]
            size, yaw_, cl = list(fm.sizes[n]), fm.yaws[n], fm.cls[n]
        return {"sensor": sensor, "maps": maps, "memory": c["memory"] * fo, "sattn": c["sattn"] * fo, "init": c["init"],
                "dz": dz, "center": cen, "size": size, "yaw": yaw_, "cls": cl, "src": src,
                "f": fo if src is None else fld["f"], "move_m": d, "m": m}
