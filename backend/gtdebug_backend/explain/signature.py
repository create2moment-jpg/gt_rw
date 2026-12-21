"""FP trace signatures (W20): a compact, versioned fingerprint of one FP's evidence chain, computed by the trace code.

A signature holds the ranked factor codes with weights and kinds plus the key measured values of the chain:
dominant sensor group and its share, ablation drop per sensor group, matching margin and the deciding cost term,
rank / logit margin to the output cut, slot group, kept-by-boost (now and along the lineage), the layer where the
score crossed the threshold, sensor points in the box per sensor, and context (class, distance, ego motion, track
lifetime). Runs without explain tensors give hypothesis-only signatures (``explain_captured`` false, factor kinds
"hypothesis"); the same fields are filled from rules and the tensors that exist.

Batch mode traces every FP of a run once (light traces with sensor evidence) and is cached in memory by a content key
(run file signature + analysis parameters + SIGNATURE_VERSION). Bump SIGNATURE_VERSION whenever a field's meaning
or the distance changes; materialised stores key their ``sig:`` stages on it.
"""
from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from collections import OrderedDict

from ..analysis import analyze_frame
from ..hypotheses import Params
from ..resources import persist as PS
from ..resources.registry import MappingCache
from ..store import Run
from ..studies.runner import run_signature
from .common import CAP_TENSORS, r, run_has_gt
from .trace import COMPETE_M, build_trace

SIGNATURE_VERSION = "fp-signature-1.0.0"
WAIT_S = 300.0              # bounded wait for another request's computation of the same key (then 503 busy)
P_SIGNATURES = PS.producer("explain.signatures", SIGNATURE_VERSION,
                           ("gtdebug_backend.explain.*", "gtdebug_backend.analysis", "gtdebug_backend.hypotheses",
                            "gtdebug_backend.matching", "gtdebug_backend.lineage", "gtdebug_backend.profile",
                            "gtdebug_backend.studies.runner", "gtdebug_backend.sensors.derived",
                            "gtdebug_backend.det3d_common"),
                           ram_caches=("explain.signatures",),
                           description="FP signatures of a run (batch traces with sensor evidence)")
SENSOR_GROUPS = ("camera", "lidar", "radar")
MAX_SIGNATURES = 5000
TURN_DEG_S = 3.0          # |ego yaw rate| above this counts as turning (cohort context)


# ---------------------------------------------------------------- per-run context (ego motion, track lifetime)

def _pose_xy_yaw(pose):
    try:
        return float(pose[0][3]), float(pose[1][3]), math.atan2(float(pose[1][0]), float(pose[0][0]))
    except (TypeError, IndexError, ValueError):
        return None


def ego_motion(run: Run, seq: str) -> dict[int, dict]:
    """{frame index: {speed_m_s, yaw_rate_deg_s}} by central differences of the ego poses (None without poses)."""
    idxs = list(run.seq_frames.get(seq, []))
    st = []
    for i in idxs:
        fr = run.frame(seq, i)
        st.append((fr.get("timestamp_ns"), _pose_xy_yaw(fr.get("ego_pose"))))
    out = {}
    for k, i in enumerate(idxs):
        a, b = max(0, k - 1), min(len(idxs) - 1, k + 1)
        (ta, pa), (tb, pb) = st[a], st[b]
        if a == b or pa is None or pb is None or ta is None or tb is None or tb == ta:
            out[i] = {"speed_m_s": None, "yaw_rate_deg_s": None}
            continue
        dt = (tb - ta) / 1e9
        dyaw = math.atan2(math.sin(pb[2] - pa[2]), math.cos(pb[2] - pa[2]))
        out[i] = {"speed_m_s": r(math.hypot(pb[0] - pa[0], pb[1] - pa[1]) / dt, 3),
                  "yaw_rate_deg_s": r(math.degrees(dyaw) / dt, 3)}
    return out


def track_lifetimes(run: Run, score_thr: float) -> dict[tuple[str, int], int]:
    """(seq, predicted track id) -> frames in which the track has a detection >= score_thr."""
    out: dict[tuple[str, int], int] = {}
    for seq, idxs in run.seq_frames.items():
        for i in idxs:
            seen = set()
            for d in run.frame(seq, i)["detections"]:
                t = d.get("track_id")
                if t is None or t < 0 or d["score"] < score_thr or t in seen:
                    continue
                seen.add(t)
                out[(seq, t)] = out.get((seq, t), 0) + 1
    return out


# ---------------------------------------------------------------- signature of one trace

def _sensor_shares(saw: dict) -> tuple[dict | None, str | None]:
    """Share per sensor group: ablation drops (measured) > positive contribution shares (measured) > norm excess (rule)."""
    gd = saw.get("group_drops") or {}
    if gd and sum(v or 0 for v in gd.values()) > 0:
        tot = sum(max(0.0, v or 0.0) for g, v in gd.items() if g in SENSOR_GROUPS)
        if tot > 0:
            return {g: r(max(0.0, gd.get(g) or 0.0) / tot) for g in SENSOR_GROUPS if g in gd}, "ablation"
    con = saw.get("contrib") or {}
    gs = ((con.get("group_shares") or {}).get("mean") or {}) if con.get("source") == "q.layer.contrib" else {}
    if gs:
        pos = {g: max(0.0, gs.get(g) or 0.0) for g in SENSOR_GROUPS if g in gs}
        tot = sum(pos.values())
        if tot > 0:
            return {g: r(v / tot) for g, v in pos.items()}, "contribution"
    ne = saw.get("norm_excess_shares") or {}
    ne = {g: v for g, v in ne.items() if g in SENSOR_GROUPS}
    if ne and sum(ne.values()) > 0:
        tot = sum(ne.values())
        return {g: r(v / tot) for g, v in ne.items()}, "norm_excess"
    return None, None


def signature_from_trace(tr: dict, ctx: dict | None = None) -> dict:
    """Signature of one trace (build_trace output). ctx: optional {ego: {...}, lifetime: int, classes: [...]}."""
    ctx = ctx or {}
    links = {lk["id"]: lk for lk in tr.get("links", [])}
    d = lambda lid: (links.get(lid) or {}).get("data") or {}  # noqa: E731
    facs = tr.get("factors") or []
    wmax = max([f["weight"] for f in facs] + [0.0])
    factors = [{"code": f["code"], "weight": f["weight"], "weight_norm": r(f["weight"] / wmax) if wmax > 0 else 0.0,
                "kind": f["kind"], "basis": f["basis"]} for f in facs[:8]]
    caps = tr.get("capabilities") or {}
    explain_captured = any(bool(caps.get(k)) for k in CAP_TENSORS)
    top = factors[0] if factors else None
    saw, out, org, lay, mt, mem, sen, oc = d("saw"), d("output"), d("origin"), d("layers"), d("matching"), d("memory"), d("sensors"), d("outcome")
    shares, share_src = _sensor_shares(saw)
    dom = max(shares, key=lambda g: (shares[g] or 0.0, g)) if shares else None
    drops = saw.get("group_drops") or None
    far = ((mt.get("gt") or {}).get("dist") or 0.0) > COMPETE_M  # a GT this far is not competed for (trace link 8)
    margin = (mt.get("margin") or {}) if mt.get("available") and not far else {}
    lin = org.get("lineage") or {}
    box = tr.get("box") or {}
    c = box.get("center") or [0.0, 0.0]
    near = [g for g in (oc.get("nearest_gts") or []) if g.get("same_class") and not g.get("ignore")]
    pts = {sid: v.get("points") for sid, v in (sen.get("sensors") or {}).items()} if sen.get("sensors") else None
    det = tr.get("detection") or {}
    classes = ctx.get("classes") or []
    cls = box.get("cls")
    ego = ctx.get("ego") or {}
    planted = tr.get("planted")
    return {
        "signature_version": SIGNATURE_VERSION,
        "run": tr.get("run"), "seq_id": tr.get("seq_id"), "index": tr.get("index"), "det_id": det.get("id"),
        "slot": tr.get("slot"), "status": tr.get("status"), "score": r(det.get("score", out.get("score"))),
        "cls": cls, "class_name": classes[cls] if isinstance(cls, int) and 0 <= cls < len(classes) else None,
        "track_id": det.get("track_id"),
        "kind": top["kind"] if top else "hypothesis",
        "explain_captured": explain_captured,
        "factors": factors,
        "top_factor": top["code"] if top else None,
        # sensors
        "sensor_share": shares, "sensor_share_source": share_src, "dominant_sensor": dom,
        "dominant_share": shares[dom] if dom else None,
        "ablation_drop": {g: r(v) for g, v in drops.items()} if drops else None,
        # matching
        "match_available": bool(mt.get("available")),
        "match_margin": margin.get("total"), "match_decided_by": margin.get("decided_by"),
        "match_self_won": mt.get("self_won") if mt.get("available") else None,
        "match_winner_slot": mt.get("winner_slot") if mt.get("available") else None,
        "never_assigned": (not mt.get("assigned_any")) if mt.get("available") else None,
        # output cut
        "rank": out.get("rank"), "rank_margin_to_k": out.get("rank_margin_to_k"),
        "logit_margin_to_thr": out.get("logit_margin_to_thr"), "class_margin": out.get("class_margin"),
        # origin / memory
        "slot_group": org.get("group") or org.get("kind"), "slot_kind": org.get("kind"),
        "is_memory": bool(org.get("is_memory")),
        "kept_by_boost": mem.get("kept_by_boost"),
        "ancestor_kept_by_boost": bool(lin.get("boost_recent")) if org.get("is_memory") else None,
        "lineage_gt_lost": bool(lin.get("gt_lost")) if org.get("is_memory") else None,
        # layers
        "num_layers": len(lay.get("layers") or []) or None,
        "cross_layer": lay.get("cross_layer"), "sattn_share": lay.get("sattn_share_at_cross"), "rise": lay.get("rise"),
        # sensor points in the box
        "points_in_box": pts,
        "lidar_points": sen.get("lidar_points"), "radar_points": sen.get("radar_points"),
        # context
        "distance_m": r(math.hypot(c[0], c[1]), 2),
        "nearest_same_gt_dist_m": near[0]["dist"] if near else None,
        "ego_speed_m_s": ego.get("speed_m_s"), "ego_yaw_rate_deg_s": ego.get("yaw_rate_deg_s"),
        "track_lifetime_frames": ctx.get("lifetime"),
        "planted_cause": planted.get("cause") if planted else None,
    }


# ---------------------------------------------------------------- batch over a run (cached)

def content_key(run: Run, p: Params) -> str:
    sig = {"v": SIGNATURE_VERSION, "run": run_signature(run), "params": list(p.key())}
    return hashlib.sha256(json.dumps(sig, sort_keys=True).encode()).hexdigest()[:24]


def fp_targets(run: Run, p: Params) -> list[tuple[str, int, int]]:
    """Every FP of the run under p; none without GT labels (TP/FP unknown)."""
    out = []
    if not run_has_gt(run):
        return out
    for seq, idxs in run.seq_frames.items():
        for i in idxs:
            a = analyze_frame(run, seq, i, p)
            out.extend((seq, i, x["id"]) for x in a["det"] if x["status"] == "FP")
    return out


def batch_signatures(run: Run, p: Params, workspace_root: str | None = None,
                     targets: list[tuple[str, int, int]] | None = None, max_n: int = MAX_SIGNATURES,
                     workers: int | None = None) -> dict:
    """Signatures of the given detections (default: every FP of the run under p), in run order.

    W31: the traces run on a process pool (``workers``, default min(server.process_workers, studies.workers); 1 =
    serial) in frame-contiguous chunks; results are concatenated in target order, identical to the serial run."""
    from .. import parallel
    from ..stages import stage
    t0 = time.perf_counter()
    tg = fp_targets(run, p) if targets is None else list(targets)
    truncated = len(tg) > max_n
    tg = tg[:max_n]
    with stage("derive", "ego motion + track lifetimes"):
        egos = {seq: ego_motion(run, seq) for seq in dict.fromkeys(t[0] for t in tg)}
        life = track_lifetimes(run, p.score_thr)
    w = parallel.workers_for("studies.workers", workers)
    with stage("derive", f"{len(tg)} FP traces"):
        if w > 1 and len(tg) > 1:
            units = []
            for ch in parallel.chunks(tg, w, per_worker=4):
                seqs = dict.fromkeys(t[0] for t in ch)
                units.append((run.path, run.key, p, workspace_root, ch, {s: egos[s] for s in seqs},
                              {k: v for k, v in life.items() if k[0] in seqs}))
            res = parallel.map_units(signature_unit, units, workers=w, label="FP signatures", est_mb=768)
        else:
            res = [_signatures_of(run, p, workspace_root, tg, egos, life)]
    sigs, errors = [], []
    for s_, e_ in res:
        sigs.extend(s_)
        errors.extend(e_)
    explain = any(s["explain_captured"] for s in sigs)
    return {"run": run.key, "signature_version": SIGNATURE_VERSION, "params": {"dist_thr": p.dist_thr, "score_thr": p.score_thr},
            "n": len(sigs), "targets": len(tg), "truncated": truncated, "errors": errors[:20],
            "explain_captured": explain,
            "kind_counts": {"measured": sum(1 for s in sigs if s["kind"] == "measured"),
                            "hypothesis": sum(1 for s in sigs if s["kind"] != "measured")},
            "has_gt": run_has_gt(run),
            "label": "no GT labels: FPs are unknown, no signatures" if not run_has_gt(run) and targets is None else
                     "measured signatures (explain capture)" if explain else
                     "hypothesis-only signatures: this run has no explain tensors (rules on detections, scores and lineage)",
            "signatures": sigs, "compute_s": r(time.perf_counter() - t0, 2)}


def signature_unit(run_path: str, run_key: str, p: Params, workspace_root: str | None, targets: list,
                   egos: dict, life: dict) -> tuple[list, list]:
    """Process-pool unit (W31): signatures of a chunk of targets (run opened once per worker)."""
    from ..parallel import worker_run
    return _signatures_of(worker_run(run_path, run_key), p, workspace_root, targets, egos, life)


def _signatures_of(run: Run, p: Params, workspace_root: str | None, targets: list, egos: dict,
                   life: dict) -> tuple[list, list]:
    from ..guard import pace
    sigs, errors = [], []
    for n, (seq, i, det_id) in enumerate(targets):
        pace(signatures=n)
        try:
            tr = build_trace(run, seq, i, p, det_id=det_id, workspace_root=workspace_root, light=True, sensors=True)
        except Exception as e:  # one broken frame must not kill the batch
            errors.append({"seq_id": seq, "index": i, "det_id": det_id, "error": f"{type(e).__name__}: {e}"})
            continue
        t = (tr.get("detection") or {}).get("track_id")
        sigs.append(signature_from_trace(tr, {"ego": egos[seq].get(i), "classes": run.classes,
                                              "lifetime": life.get((seq, t), 1) if t is not None and t >= 0 else 1}))
    return sigs, errors


class ContentCache:
    """content key -> value: RAM LRU -> disk tier (``producer``, resources/persist.py) -> compute; one computation per
    key at a time with bounded waits (guard.singleflight). ``get`` returns (value, {"key", "hit", "tier"})."""

    def __init__(self, compute, keyfn, max_keys: int = 8, name: str = "explain.signatures",
                 producer: PS.Producer | None = None):
        self.compute, self.keyfn = compute, keyfn
        self.d: OrderedDict = OrderedDict()
        self.max = max_keys
        self.lock = threading.Lock()
        self.reg = MappingCache(name, self.d, max_items=max_keys, lock=self.lock)
        self.producer = producer
        from ..guard.singleflight import SingleFlight
        self.sf = SingleFlight(timeout_s=WAIT_S)

    def peek(self, key: str):
        """The RAM value of ``key`` or None (no computation, no disk read)."""
        with self.lock:
            val = self.d.get(key)
            if val is not None:
                self.d.move_to_end(key)
        if val is not None:
            self.reg.touch(True)
            PS.ram_hit(self.reg.name)
        return val

    def put(self, key: str, value) -> None:
        """Seed the RAM tier with a value computed elsewhere (the W32 background job layer, det3d_jobs.py)."""
        with self.lock:
            self.d[key] = value
            self.d.move_to_end(key)
            while len(self.d) > self.max:
                self.d.popitem(last=False)
        self.reg.added(key)

    def get(self, run: Run, p: Params, workspace_root: str | None):
        key = self.keyfn(run, p)
        with self.lock:
            val = self.d.get(key)
            if val is not None:
                self.d.move_to_end(key)
        if val is not None:
            self.reg.touch(True)
            PS.ram_hit(self.reg.name)
            return val, {"key": key, "hit": True, "tier": "ram"}

        def load() -> tuple:
            with self.lock:
                if key in self.d:
                    return self.d[key], "ram"
            self.reg.touch(False)
            if self.producer is not None:
                from .internals import workspace_inputs
                pkey = PS.content_key(self.producer, [key, workspace_inputs(workspace_root)])
                v, tier = PS.through_json(self.producer, pkey, lambda: self.compute(run, p, workspace_root),
                                          runs=[run.key], desc=self.reg.name)
            else:
                with PS.derive_stage(self.reg.name):
                    v, tier = self.compute(run, p, workspace_root), "compute"
            with self.lock:
                self.d[key] = v
                while len(self.d) > self.max:
                    self.d.popitem(last=False)
            self.reg.added(key)
            return v, tier

        val, tier = self.sf.do(key, load)
        return val, {"key": key, "hit": tier == "ram", "tier": tier}


def signature_cache() -> ContentCache:
    return ContentCache(lambda run, p, ws: batch_signatures(run, p, ws), content_key, producer=P_SIGNATURES)
