"""What-if intervention protocol ``gtdebug.live/1`` (features/what_if_replay.md, adapters/live/README.md).

One implementation for both engines (synthetic engine in the backend, real model server here):

- :func:`normalize` validates a list of interventions against the model info and the engine's support table and
  returns the normalised list (defaults filled, targets resolved to feature-map indices, ``scope`` set);
- :func:`post_params` extracts the post-processing parameters (score threshold, top-k, memory size / boost);
- :func:`summarize` turns an engine *state* (final scores and boxes of all N slots) into the funnel, the output
  detections, the metric matching vs GT and the memory keep;
- :func:`diff` compares two summaries (appeared / vanished / moved / score delta / matching change).

Engine state (what an engine returns for one frame; lists indexed by slot, N slots, L layers)::

    {"scores": [N], "layer_scores": [L][N], "centers": [N][3], "layer_centers": [L][N][3] (optional),
     "sizes": [N][3], "yaws": [N], "cls": [N], "active": [N] bool (active track -> memory boost),
     "gt": [{id, cls, center, size, yaw, ignore}], "det_ids": {slot: det id} (baseline only),
     "records": [...], "notes": [...], "sequence": [...] (optional)}

Stdlib only.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

from . import ego as EGO

API_VERSION = "gtdebug.live/1"
GROUPS = ("camera", "lidar", "radar")
GROUP_ALIASES = {"camera_all": "camera", "cameras": "camera", "camera": "camera", "lidar": "lidar", "radar": "radar"}
MOVE_THR_M = 0.5
SCORE_EPS = 0.01

# op -> (description, default scope). scope: "focus" (only the focus frame), "all" (every replayed frame),
# "post" (post-processing of the head output, no replay needed)
OPS: dict[str, tuple[str, str]] = {
    "scale_input": ("scale a feature map or sensor group (0 = drop) globally or for listed slots", "all"),
    "drop_input": ("alias of scale_input with scale 0", "all"),
    "clear_memory": ("clear the memory input of the focus frame (all memory slots restart, no track boost)", "focus"),
    "reset_memory_slot": ("reset listed memory slots to a fresh learned query (content zeroed, position kept)", "focus"),
    "move_ref": ("move one slot's reference point to a BEV location (x, y, z)", "focus"),
    "inject_query": ("inject a query at a BEV location: replaces the lowest-score learned slot (recorded)", "focus"),
    "score_threshold": ("output score threshold", "post"),
    "top_k": ("number of detections kept by the top-k (max_num_detections)", "post"),
    "memory": ("memory size (<= the model's) and the active-track boost on/off for memory selection", "all"),
    "stride": ("replay the sequence at another frame stride (temporal runs): 2 = every 2nd frame", "all"),
    "ego_motion": ("change the recorded relative ego motion (curr<-prev) used to propagate the memory: mode "
                   "as_recorded | no_compensation | scale (k) | zero_yaw | zero_translation | delta (dx, dy, dz m, "
                   "dyaw deg on top)", "focus"),
    "ego_perturb": ("alias of ego_motion mode 'delta' (translation m, yaw deg on top of the recorded motion)", "focus"),
    "dt_override": ("the time step the head sees for target-motion prediction (predicted = points + v·dt): "
                    "dt_s seconds or hz", "focus"),
    "calib_perturb": ("perturb a sensor's extrinsic calibration (translation m, rotation deg roll/pitch/yaw)", "all"),
    "block_attention": ("block self-attention between slot pairs", "focus"),
    "disable_slots": ("fewer queries: switch slots off for the head run (listed slots, or keep only the first N of a "
                      "slot group); they are masked out of self-attention and dropped from the output", "all"),
}
LIMITS = {"scale": (0.0, 4.0), "translation_m": 5.0, "calib_translation_m": 1.0, "yaw_deg": 15.0, "rotation_deg": 5.0,
          "stride": (1, 30), "max_interventions": 32, "max_pairs": 64, "max_slots": 512, "ego_scale": (0.0, 4.0),
          "dt_s": (0.005, 5.0), "hz": (0.2, 200.0)}
SINGLE_OPS = ("score_threshold", "top_k", "memory", "stride", "ego_motion", "dt_override")
NO_TEMPORAL = "the model has no temporal memory (memory_size = 0 or temporal_memory off)"
NO_TEMPORAL_EGO = ("the model has no temporal memory: ego motion (rel_odometry) only enters the fusion head through the "
                   "memory propagation, so there is nothing to intervene on")


class InterventionError(ValueError):
    """Malformed intervention (HTTP 400, code ``bad_intervention``)."""

    status = 400
    code = "bad_intervention"


class UnsupportedIntervention(Exception):
    """Intervention not supported for this model / engine (HTTP 422, code ``unsupported_intervention``)."""

    status = 422
    code = "unsupported_intervention"

    def __init__(self, op: str, reason: str):
        super().__init__(f"intervention {op!r} is not supported here: {reason}")
        self.op = op
        self.reason = reason


# ------------------------------------------------------------------------------------------------ model info
def model_info(*, num_slots: int, num_layers: int, classes: Sequence[str], feature_maps: Sequence[dict],
               slot_groups: Sequence[dict], memory_start: int, memory_size: int, temporal: bool,
               self_attention: bool, score_threshold: float = 0.3, top_k: int | None = None,
               bev_range: dict | None = None, frame_dt_s: float | None = None) -> dict:
    """Normalised model info both engines publish in ``GET .../info`` and session responses."""
    return {"num_slots": int(num_slots), "num_layers": int(num_layers), "classes": list(classes),
            "feature_maps": [{"id": str(f["id"]), "group": str(f.get("group", "other"))} for f in feature_maps],
            "slot_groups": [dict(g) for g in slot_groups], "memory_start": int(memory_start),
            "memory_size": int(memory_size), "temporal": bool(temporal), "self_attention": bool(self_attention),
            "score_threshold": float(score_threshold), "top_k": int(top_k if top_k else num_slots),
            "bev_range": bev_range, "frame_dt_s": frame_dt_s}


def group_maps(info: dict) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for i, f in enumerate(info["feature_maps"]):
        out.setdefault(f["group"], []).append(i)
    return out


def slot_kind(info: dict, slot: int) -> str:
    for g in info["slot_groups"]:
        if g["start"] <= slot < g["start"] + g["count"]:
            return g["kind"]
    return "other"


def learned_slots(info: dict) -> list[int]:
    out = []
    for g in info["slot_groups"]:
        if g["kind"] == "learned":
            out.extend(range(g["start"], g["start"] + g["count"]))
    return out


def is_memory(info: dict, slot: int) -> bool:
    return info["memory_start"] <= slot < info["memory_start"] + info["memory_size"]


def resolve_target(info: dict, target: Any, op: str) -> tuple[str, list[int]]:
    """(canonical target name, feature-map indices) for a map id or a sensor group name."""
    if not isinstance(target, str) or not target:
        raise InterventionError(f"{op}: 'target' must be a feature-map id or one of camera_all, lidar, radar")
    ids = [f["id"] for f in info["feature_maps"]]
    if target in ids:
        return target, [ids.index(target)]
    g = GROUP_ALIASES.get(target)
    if g is None:
        raise InterventionError(f"{op}: unknown target {target!r}; feature maps: {ids}; groups: camera_all, lidar, radar")
    maps = group_maps(info).get(g, [])
    if not maps:
        raise UnsupportedIntervention(op, f"this model has no {g} feature map (feature maps: {ids})")
    return ("camera_all" if g == "camera" else g), maps


# ------------------------------------------------------------------------------------------------ validation
def _num(v: Any, what: str, lo: float | None = None, hi: float | None = None) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise InterventionError(f"{what} must be a finite number, got {v!r}")
    v = float(v)
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        raise InterventionError(f"{what} must be in [{lo}, {hi}], got {v}")
    return v


def _int(v: Any, what: str, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        else:
            raise InterventionError(f"{what} must be an integer, got {v!r}")
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        raise InterventionError(f"{what} must be in [{lo}, {hi}], got {v}")
    return int(v)


def _vec(v: Any, what: str, n: int = 3, bound: float | None = None) -> list[float]:
    if not isinstance(v, (list, tuple)) or len(v) not in (n, 2 if n == 3 else n):
        raise InterventionError(f"{what} must be a list of {n} numbers")
    out = [_num(x, f"{what}[{i}]") for i, x in enumerate(v)]
    if len(out) == 2:
        out.append(0.0)
    if bound is not None and math.sqrt(sum(x * x for x in out)) > bound:
        raise InterventionError(f"{what} magnitude must be <= {bound}")
    return out


def _slots(v: Any, info: dict, what: str) -> list[int] | None:
    if v is None:
        return None
    if not isinstance(v, (list, tuple)) or not v or len(v) > LIMITS["max_slots"]:
        raise InterventionError(f"{what} must be a non-empty list of slot indices (<= {LIMITS['max_slots']}) or null")
    return sorted({_int(s, what, 0, info["num_slots"] - 1) for s in v})


def disabled_slots(iv: dict, info: dict, what: str) -> list[int]:
    """Slots of a ``disable_slots`` intervention: ``slots`` and / or ``group`` (id or kind) + ``keep`` (the first
    ``keep`` slots of the group stay on, the rest are switched off). At least one slot must stay on."""
    out = set(_slots(iv.get("slots"), info, f"{what}.slots") or [])
    grp = iv.get("group")
    if grp is not None:
        gs = [g for g in info["slot_groups"] if g.get("id", g["kind"]) == grp or g["kind"] == grp]
        if not gs:
            have = sorted({str(g.get("id", g["kind"])) for g in info["slot_groups"]})
            raise InterventionError(f"{what}.group {grp!r} is not a slot group of this model ({', '.join(have)})")
        g = gs[0]
        keep = _int(iv.get("keep", 0), f"{what}.keep", 0, g["count"])
        out |= set(range(g["start"] + keep, g["start"] + g["count"]))
    if not out:
        raise InterventionError(f"{what}: give 'slots' and / or 'group' with 'keep' (fewer than the group's slots)")
    if len(out) >= info["num_slots"]:
        raise InterventionError(f"{what}: at least one slot must stay on")
    return sorted(out)


def normalize(interventions: Any, info: dict, unsupported: dict[str, str] | None = None, *,
              has_range: bool = False) -> list[dict]:
    """Validated, normalised interventions (raises InterventionError / UnsupportedIntervention).

    ``unsupported`` maps op -> reason for ops the engine cannot do for this model."""
    if interventions is None:
        return []
    if not isinstance(interventions, list):
        raise InterventionError("interventions must be a list of objects")
    if len(interventions) > LIMITS["max_interventions"]:
        raise InterventionError(f"at most {LIMITS['max_interventions']} interventions per request")
    unsupported = unsupported or {}
    out: list[dict] = []
    seen_post: set[str] = set()
    for k, iv in enumerate(interventions):
        if not isinstance(iv, dict) or not isinstance(iv.get("op"), str):
            raise InterventionError(f"interventions[{k}] must be an object with an 'op' string")
        op = iv["op"]
        if op not in OPS:
            raise InterventionError(f"interventions[{k}]: unknown op {op!r}; ops: {sorted(OPS)}")
        canon = {"drop_input": "scale_input", "ego_perturb": "ego_motion"}.get(op, op)
        for name in (op, canon):
            if name in unsupported:
                raise UnsupportedIntervention(op, unsupported[name])
        n = _normalize_one(canon, iv, info, f"interventions[{k}] ({op})", has_range)
        if canon in SINGLE_OPS:
            if canon in seen_post:
                raise InterventionError(f"interventions[{k}]: {canon} given twice")
            seen_post.add(canon)
        out.append(n)
    inj = [n for n in out if n["op"] == "inject_query"]
    moved = [n["slot"] for n in out if n["op"] == "move_ref"]
    if len(moved) != len(set(moved)):
        raise InterventionError("move_ref: a slot can be moved only once per request")
    if len(inj) > 16:
        raise InterventionError("at most 16 injected queries per request")
    return out


def _normalize_one(op: str, iv: dict, info: dict, what: str, has_range: bool) -> dict:
    temporal = info["temporal"] and info["memory_size"] > 0
    n: dict[str, Any] = {"op": op}
    if op == "scale_input":
        scale = 0.0 if iv["op"] == "drop_input" else _num(iv.get("scale", 0.0), f"{what}.scale", *LIMITS["scale"])
        n["target"], n["maps"] = resolve_target(info, iv.get("target"), iv["op"])
        n["scale"] = scale
        n["slots"] = _slots(iv.get("slots"), info, f"{what}.slots")
    elif op in ("ego_motion", "dt_override"):
        if not temporal:
            raise UnsupportedIntervention(iv["op"], NO_TEMPORAL_EGO)
        if op == "dt_override":
            if iv.get("dt_s") is not None and iv.get("hz") is not None:
                raise InterventionError(f"{what}: give dt_s or hz, not both")
            if iv.get("hz") is not None:
                hz = _num(iv["hz"], f"{what}.hz", *LIMITS["hz"])
                n["hz"] = hz
                n["dt_s"] = 1.0 / hz
            elif iv.get("dt_s") is not None:
                n["dt_s"] = _num(iv["dt_s"], f"{what}.dt_s", *LIMITS["dt_s"])
            else:
                raise InterventionError(f"{what}: give dt_s (seconds) or hz")
        else:
            mode = "delta" if iv["op"] == "ego_perturb" else iv.get("mode", "as_recorded")
            if mode not in EGO.MODES:
                raise InterventionError(f"{what}: unknown mode {mode!r}; modes: {list(EGO.MODES)}")
            n["mode"] = mode
            if iv["op"] == "ego_perturb":
                n["alias"] = "ego_perturb"
            if mode == "scale":
                n["k"] = _num(iv.get("k", iv.get("scale", 1.0)), f"{what}.k", *LIMITS["ego_scale"])
            elif mode == "delta":
                n["translation"] = _vec(iv.get("translation", [0, 0, 0]), f"{what}.translation", 3, LIMITS["translation_m"])
                n["yaw_deg"] = _num(iv.get("yaw_deg", 0.0), f"{what}.yaw_deg", -LIMITS["yaw_deg"], LIMITS["yaw_deg"])
    elif op in ("clear_memory", "reset_memory_slot", "memory", "stride"):
        if not temporal:
            raise UnsupportedIntervention(op, NO_TEMPORAL)
        if op == "reset_memory_slot":
            slots = _slots(iv.get("slots"), info, f"{what}.slots")
            if not slots:
                raise InterventionError(f"{what}: 'slots' (memory slots) is required")
            bad = [s for s in slots if not is_memory(info, s)]
            if bad:
                raise InterventionError(f"{what}: slots {bad[:5]} are not memory slots "
                                        f"[{info['memory_start']}, {info['memory_start'] + info['memory_size']})")
            n["slots"] = slots
        elif op == "memory":
            if iv.get("size") is None and iv.get("boost") is None:
                raise InterventionError(f"{what}: give 'size' and/or 'boost'")
            if iv.get("size") is not None:
                size = _int(iv["size"], f"{what}.size", 0, None)
                if size > info["memory_size"]:
                    raise UnsupportedIntervention("memory", f"memory size {size} exceeds the model's static memory "
                                                            f"token count {info['memory_size']} (static shapes)")
                n["size"] = size
            if iv.get("boost") is not None:
                if not isinstance(iv["boost"], bool):
                    raise InterventionError(f"{what}.boost must be true/false")
                n["boost"] = iv["boost"]
        elif op == "stride":
            n["value"] = _int(iv.get("value", iv.get("stride")), f"{what}.value", *LIMITS["stride"])
            if n["value"] > 1 and not has_range:
                raise InterventionError(f"{what}: stride > 1 needs a session over a frame range (frames: [a, b])")
    elif op in ("move_ref", "inject_query"):
        if op == "move_ref":
            n["slot"] = _int(iv.get("slot"), f"{what}.slot", 0, info["num_slots"] - 1)
        else:
            if not learned_slots(info):
                raise UnsupportedIntervention(op, "the model has no learned query slots to replace")
            c = iv.get("cls")
            n["cls"] = None if c is None else _int(c, f"{what}.cls", 0, len(info["classes"]) - 1)
        n["xyz"] = _vec(iv.get("xyz"), f"{what}.xyz", 3)
        br = info.get("bev_range")
        if br:
            x, y = n["xyz"][0], n["xyz"][1]
            if not (br["x"][0] <= x <= br["x"][1] and br["y"][0] <= y <= br["y"][1]):
                raise InterventionError(f"{what}.xyz ({x:.1f}, {y:.1f}) is outside the BEV range {br['x']} x {br['y']}")
    elif op == "score_threshold":
        n["value"] = _num(iv.get("value"), f"{what}.value", 0.0, 1.0)
    elif op == "top_k":
        n["value"] = _int(iv.get("value"), f"{what}.value", 1, info["num_slots"])
    elif op == "calib_perturb":
        n["target"], n["maps"] = resolve_target(info, iv.get("target"), op)
        n["translation"] = _vec(iv.get("translation", [0, 0, 0]), f"{what}.translation", 3, LIMITS["calib_translation_m"])
        n["rotation_deg"] = _vec(iv.get("rotation_deg", [0, 0, 0]), f"{what}.rotation_deg", 3, LIMITS["rotation_deg"])
    elif op == "block_attention":
        if not info["self_attention"]:
            raise UnsupportedIntervention(op, "no self-attention weights for this run (capture with --attention hooks)")
        pairs = iv.get("pairs")
        if not isinstance(pairs, list) or not pairs or len(pairs) > LIMITS["max_pairs"]:
            raise InterventionError(f"{what}.pairs must be a non-empty list of [a, b] slot pairs (<= {LIMITS['max_pairs']})")
        out = []
        for p in pairs:
            if not isinstance(p, (list, tuple)) or len(p) != 2:
                raise InterventionError(f"{what}.pairs entries must be [a, b]")
            a, b = (_int(x, f"{what}.pairs", 0, info["num_slots"] - 1) for x in p)
            if a == b:
                raise InterventionError(f"{what}.pairs: a slot cannot be blocked from itself ({a})")
            out.append([a, b])
        n["pairs"] = out
        n["symmetric"] = bool(iv.get("symmetric", True))
    elif op == "disable_slots":
        n["slots"] = disabled_slots(iv, info, what)
        if iv.get("group") is not None:
            n["group"], n["keep"] = str(iv["group"]), int(iv.get("keep", 0))
    scope = OPS[op][1]
    if op == "scale_input" and n["slots"] is not None:
        scope = "focus"
    want = iv.get("scope", iv.get("frames"))
    if want is not None and OPS[op][1] != "post":
        if want not in ("focus", "all"):
            raise InterventionError(f"{what}.scope must be 'focus' or 'all', got {want!r}")
        scope = want
    n["scope"] = scope
    if isinstance(iv.get("label"), str):
        n["label"] = iv["label"][:80]
    return n


def post_params(norm: Sequence[dict], info: dict, *, dist_thr: float = 2.0) -> dict:
    """Post-processing parameters after the interventions (defaults = the model's)."""
    p = {"score_threshold": info["score_threshold"], "top_k": info["top_k"], "memory_size": info["memory_size"],
         "memory_boost": True, "stride": 1, "dist_thr": float(dist_thr), "boost_value": 1.0}
    for n in norm:
        if n["op"] == "score_threshold":
            p["score_threshold"] = n["value"]
        elif n["op"] == "top_k":
            p["top_k"] = n["value"]
        elif n["op"] == "memory":
            if "size" in n:
                p["memory_size"] = n["size"]
            if "boost" in n:
                p["memory_boost"] = n["boost"]
        elif n["op"] == "stride":
            p["stride"] = n["value"]
    return p


def replay_ops(norm: Sequence[dict]) -> list[dict]:
    """Interventions that need a head replay (everything except pure post-processing)."""
    return [n for n in norm if OPS[n["op"]][1] != "post"]


def describe(n: dict) -> str:
    """Short human label of a normalised intervention."""
    op = n["op"]
    if op == "scale_input":
        where = "all slots" if n.get("slots") is None else f"slots {','.join(map(str, n['slots'][:4]))}" + ("…" if len(n["slots"]) > 4 else "")
        return f"{'drop' if n['scale'] == 0 else 'scale ×' + format(n['scale'], 'g')} {n['target']} ({where})"
    if op == "reset_memory_slot":
        return f"reset memory slot(s) {','.join(map(str, n['slots'][:4]))}"
    if op == "move_ref":
        return f"move slot {n['slot']} to ({n['xyz'][0]:.1f}, {n['xyz'][1]:.1f})"
    if op == "inject_query":
        return f"inject query at ({n['xyz'][0]:.1f}, {n['xyz'][1]:.1f})"
    if op in ("score_threshold", "top_k", "stride"):
        return f"{op} = {n['value']}"
    if op == "memory":
        return "memory " + ", ".join(f"{k}={n[k]}" for k in ("size", "boost") if k in n)
    where = " (all frames)" if n.get("scope") == "all" else ""
    if op == "ego_motion":
        return EGO.describe_mode(n) + where
    if op == "dt_override":
        return f"Δt = {n['dt_s']:.4g} s ({1.0 / n['dt_s']:.3g} Hz){where}"
    if op == "calib_perturb":
        return f"calibration {n['target']} +{n['translation']} m, {n['rotation_deg']}°"
    if op == "disable_slots":
        if n.get("group") is not None:
            return f"fewer queries: {n['group']} keeps {n['keep']} ({len(n['slots'])} slots off)"
        return f"disable {len(n['slots'])} slot(s) {', '.join(map(str, n['slots'][:5]))}{' …' if len(n['slots']) > 5 else ''}"
    if op == "block_attention":
        return f"block self-attention {'; '.join(f'{a}↔{b}' if n['symmetric'] else f'{a}→{b}' for a, b in n['pairs'][:3])}"
    return op.replace("_", " ")


# ------------------------------------------------------------------------------------------------ matching
def match(dets: Sequence[dict], gts: Sequence[dict], dist_thr: float = 2.0) -> tuple[list[str], list[int], list[str], list[int]]:
    """Greedy centre-distance matching (same rule as ``gtdebug_backend.matching.match_frame``): detections (already
    above threshold) in descending score order take the nearest free same-class GT if closer than ``dist_thr``.

    Returns (det_status TP/FP, det_gt index or -1, gt_status TP/FN/IGNORED, gt_det index or -1)."""
    det_status = ["FP"] * len(dets)
    det_gt = [-1] * len(dets)
    gt_status = ["IGNORED" if g.get("ignore") else "FN" for g in gts]
    gt_det = [-1] * len(gts)
    by_cls: dict[int, list[int]] = {}
    for gi, g in enumerate(gts):
        if not g.get("ignore"):
            by_cls.setdefault(int(g["cls"]), []).append(gi)
    order = sorted(range(len(dets)), key=lambda i: (-dets[i]["score"], dets[i]["slot"]))
    taken: set[int] = set()
    for di in order:
        d = dets[di]
        best, bgi = math.inf, -1
        for gi in by_cls.get(int(d["cls"]), ()):
            if gi in taken:
                continue
            c = gts[gi]["center"]
            dd = math.hypot(c[0] - d["center"][0], c[1] - d["center"][1])
            if dd < best:
                best, bgi = dd, gi
        if bgi >= 0 and best < dist_thr:
            taken.add(bgi)
            det_status[di], det_gt[di] = "TP", bgi
            gt_status[bgi], gt_det[bgi] = "TP", di
    return det_status, det_gt, gt_status, gt_det


# ------------------------------------------------------------------------------------------------ summaries
def _r(x: float, d: int = 4) -> float:
    return round(float(x), d) if math.isfinite(float(x)) else None  # type: ignore[return-value]


def memory_keep(scores: Sequence[float], active: Sequence[bool], size: int, boost: bool,
                boost_value: float = 1.0) -> tuple[set[int], set[int]]:
    """(kept slots, kept only because of the boost): ``topk(scores + active·boost)`` (fusion_head.py:1225-1231)."""
    n = len(scores)
    size = max(0, min(int(size), n))
    boosted = [float(scores[i]) + (boost_value if boost and active[i] else 0.0) for i in range(n)]
    keep = set(sorted(range(n), key=lambda i: (-boosted[i], i))[:size])
    raw = set(sorted(range(n), key=lambda i: (-float(scores[i]), i))[:size])
    return keep, (keep - raw) if boost else set()


def summarize(state: dict, info: dict, params: dict) -> dict:
    """Funnel, output detections (top-k ∩ score ≥ threshold), matching vs GT and memory keep of one engine state."""
    scores = state["scores"]
    n = len(scores)
    thr = params["score_threshold"]
    off = set(state.get("disabled") or ())          # disable_slots: never an output, never kept in memory
    k = min(params["top_k"], n - len(off))
    order = [i for i in sorted(range(n), key=lambda i: (-float(scores[i]), i)) if i not in off]
    topk = order[:k]
    det_ids = state.get("det_ids") or {}
    dets = []
    for rank, s in enumerate(topk):
        sc = float(scores[s])
        if sc < thr:
            break
        dets.append({"slot": s, "rank": rank, "score": _r(sc), "cls": int(state["cls"][s]),
                     "center": [_r(v, 3) for v in state["centers"][s]], "size": [_r(v, 3) for v in state["sizes"][s]],
                     "yaw": _r(state["yaws"][s]), "kind": slot_kind(info, s), "det_id": det_ids.get(s)})
    gts = state.get("gt") or []
    ds, dg, gs, gd = match(dets, gts, params["dist_thr"])
    for d, st, gi in zip(dets, ds, dg, strict=False):
        d["status"] = st
        d["gt_id"] = gts[gi]["id"] if gi >= 0 else None
    gt_rows = [{"id": g["id"], "cls": int(g["cls"]), "status": st, "slot": dets[di]["slot"] if di >= 0 else None}
               for g, st, di in zip(gts, gs, gd, strict=False)]
    counts = {"tp": ds.count("TP"), "fp": ds.count("FP"), "fn": gs.count("FN"), "detections": len(dets)}
    by_group: dict[str, int] = {}
    for d in dets:
        by_group[d["kind"]] = by_group.get(d["kind"], 0) + 1
    funnel = {"slots": n, "top_k": k, "above_threshold": len(dets), "score_threshold": thr, "by_group": by_group,
              "topk_min_score": _r(scores[topk[-1]]) if topk else None}
    mem = None
    if info["temporal"] and info["memory_size"] > 0:
        keep, by_boost = memory_keep(scores, state.get("active") or [False] * n, params["memory_size"],
                                     params["memory_boost"], params.get("boost_value", 1.0))
        mem = {"size": params["memory_size"], "boost": params["memory_boost"], "kept": len(keep),
               "kept_by_boost": len(by_boost), "keep": sorted(keep), "kept_by_boost_slots": sorted(by_boost)}
    return {"detections": dets, "gt": gt_rows, "counts": counts, "funnel": funnel, "memory": mem, "_order": order}


def diff(base: dict, new: dict, *, move_thr: float = MOVE_THR_M, score_eps: float = SCORE_EPS) -> dict:
    """Detections keyed by slot: appeared / vanished (above threshold in only one), moved (centre shift >
    ``move_thr``), score deltas (``|Δ| >= score_eps``), matching changes (status or GT differs); GT status changes;
    memory keep changes."""
    bd = {d["slot"]: d for d in base["detections"]}
    nd = {d["slot"]: d for d in new["detections"]}
    appeared = [_entry(None, nd[s]) for s in sorted(set(nd) - set(bd), key=lambda s: -nd[s]["score"])]
    vanished = [_entry(bd[s], None) for s in sorted(set(bd) - set(nd), key=lambda s: -bd[s]["score"])]
    moved, scored, matching = [], [], []
    for s in sorted(set(bd) & set(nd)):
        e = _entry(bd[s], nd[s])
        if e["shift_m"] is not None and e["shift_m"] > move_thr:
            moved.append(e)
        if abs(e["delta"]) >= score_eps:
            scored.append(e)
        if e["status_base"] != e["status_new"] or e["gt_base"] != e["gt_new"]:
            matching.append(e)
    for e in appeared + vanished:
        matching.append(e)
    scored.sort(key=lambda e: -abs(e["delta"]))
    gb = {g["id"]: g for g in base["gt"]}
    gt_changes = [{"id": g["id"], "cls": g["cls"], "status_base": gb[g["id"]]["status"], "status_new": g["status"],
                   "slot_base": gb[g["id"]]["slot"], "slot_new": g["slot"]}
                  for g in new["gt"] if g["id"] in gb and (gb[g["id"]]["status"] != g["status"] or gb[g["id"]]["slot"] != g["slot"])]
    mem = None
    if base.get("memory") and new.get("memory"):
        kb, kn = set(base["memory"]["keep"]), set(new["memory"]["keep"])
        mem = {"added": sorted(kn - kb)[:200], "removed": sorted(kb - kn)[:200], "n_added": len(kn - kb),
               "n_removed": len(kb - kn)}
    cb, cn = base["counts"], new["counts"]
    return {"appeared": appeared, "vanished": vanished, "moved": moved, "score_changed": scored,
            "matching_changed": matching, "gt_changes": gt_changes, "memory": mem,
            "counts": {k: {"base": cb[k], "new": cn[k], "delta": cn[k] - cb[k]} for k in ("tp", "fp", "fn", "detections")},
            "n": {"appeared": len(appeared), "vanished": len(vanished), "moved": len(moved),
                  "score_changed": len(scored), "matching_changed": len(matching), "gt_changes": len(gt_changes)}}


def _entry(b: dict | None, n: dict | None) -> dict:
    ref = n or b
    sb = b["score"] if b else 0.0
    sn = n["score"] if n else 0.0
    shift = None
    if b and n:
        shift = _r(math.hypot(n["center"][0] - b["center"][0], n["center"][1] - b["center"][1]), 3)
    return {"slot": ref["slot"], "cls": ref["cls"], "kind": ref["kind"], "det_id": (b or {}).get("det_id"),
            "score_base": b["score"] if b else None, "score_new": n["score"] if n else None,
            "delta": _r(sn - sb), "shift_m": shift, "center_base": b["center"] if b else None,
            "center_new": n["center"] if n else None, "status_base": b["status"] if b else None,
            "status_new": n["status"] if n else None, "gt_base": b["gt_id"] if b else None,
            "gt_new": n["gt_id"] if n else None}


def slot_layers(state: dict, slot: int) -> list[dict]:
    """Per-layer score (and centre when the engine gives layer centres) of one slot."""
    ls = state.get("layer_scores")
    lc = state.get("layer_centers")
    if not ls:
        return [{"layer": 0, "score": _r(state["scores"][slot]), "center": [_r(v, 3) for v in state["centers"][slot]]}]
    out = []
    for li in range(len(ls)):
        c = lc[li][slot] if lc else (state["centers"][slot] if li == len(ls) - 1 else None)
        out.append({"layer": li, "score": _r(ls[li][slot]), "center": [_r(v, 3) for v in c] if c is not None else None})
    return out


def watch_slots(requested: Iterable[int] | None, d: dict | None, records: Sequence[dict], limit: int = 48) -> list[int]:
    """Slots whose per-layer evolution is returned: requested + moved/injected + diff slots (capped)."""
    out: list[int] = []

    def add(s):
        if s is not None and s not in out and len(out) < limit:
            out.append(int(s))

    for s in requested or ():
        add(s)
    for r in records:
        add(r.get("slot"))
    if d:
        for key in ("appeared", "vanished", "matching_changed", "moved", "score_changed"):
            for e in d[key]:
                add(e["slot"])
    return out


def public_summary(s: dict) -> dict:
    return {k: v for k, v in s.items() if not k.startswith("_")}
