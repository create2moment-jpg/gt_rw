"""FP population search (W20): distance between trace signatures, "find similar" and deterministic FP clusters.

Distance between signatures a and b (all parts in [0, 1]; d = sum_k w_k d_k / sum_k w_k over the parts available
for both; default weights DEFAULT_WEIGHTS, configurable per request as ``w=factors:0.4,top:0.2,...``):

- ``factors``: 1 - cosine similarity of the factor-weight vectors (weights normalised by the trace's strongest
  factor, so traces are comparable although raw weights only compare within one trace);
- ``top``: 0 when the top factor codes agree, else 1;
- ``sensor``: half the L1 distance of the per-sensor-group shares (camera / lidar / radar; ablation drops, else
  contribution shares, else the norm-excess fallback); skipped when either side has none;
- ``values``: mean of the per-value terms present on both sides, each clipped to [0, 1]:
  |delta logit margin to the score threshold| / 1, |delta Hungarian margin| / 2, |delta crossing layer| / (L - 1),
  |delta self-attention share at the crossing|, |delta nearest same-class GT distance| / 4 m (distances capped at
  10 m), slot group / class / kept-by-boost (now or along the lineage) / never-assigned / matching decided-by
  equality (0 or 1), |delta log1p(points in the box)| / log1p(50) per sensor.

Clusters (deterministic, stdlib): 1) group by (top factor, dominant sensor, slot group, near-GT bucket); 2) merge
groups greedily by average linkage (mean distance over at most LINK_SAMPLE members per group, highest score first)
while the closest pair is below ``threshold``; ties break on the group keys. Cluster ids are hashes of the founding
group key, so they are stable when the threshold changes and other groups merge.

W30: ``cluster`` reads through the derived disk tier (producer ``explain.clusters``, resources/persist.py) for
populations of at least PERSIST_MIN signatures; the key hashes the signatures themselves (canonical JSON), the
weights, the threshold, the bucket parameters and the code version.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter

from ..resources import persist as PS
from ..store import BadRequest
from .common import r

DEFAULT_WEIGHTS = {"factors": 0.40, "top": 0.20, "sensor": 0.15, "values": 0.25}
DEFAULT_THRESHOLD = 0.30
LINK_SAMPLE = 40
DIST_BINS = [0, 30, 60, 100, 1e9]
PTS_SCALE = math.log1p(50)
PERSIST_MIN = 50            # smaller populations cluster in milliseconds: not worth a disk object
P_CLUSTERS = PS.producer("explain.clusters", "1", ("gtdebug_backend.explain.similarity",),
                         ram_caches=("explain.clusters",),
                         description="deterministic FP clusters of a signature population")


def parse_weights(s: str | None) -> dict:
    """'factors:0.5,top:0.2' -> weights (missing keys keep their defaults)."""
    w = dict(DEFAULT_WEIGHTS)
    if not s:
        return w
    for part in str(s).split(","):
        if not part.strip():
            continue
        k, _, v = part.partition(":")
        k = k.strip()
        if k not in DEFAULT_WEIGHTS:
            raise BadRequest(f"unknown weight {k!r} (known: {', '.join(DEFAULT_WEIGHTS)})")
        try:
            f = float(v)
        except ValueError:
            raise BadRequest(f"weight {k} must be a number, got {v!r}")
        if not 0 <= f <= 10 or not math.isfinite(f):
            raise BadRequest(f"weight {k} must be in [0, 10]")
        w[k] = f
    if sum(w.values()) <= 0:
        raise BadRequest("at least one weight must be > 0")
    return w


def _fvec(sig: dict) -> dict:
    return {f["code"]: float(f.get("weight_norm") or 0.0) for f in sig.get("factors") or []}


def _cos_dist(a: dict, b: dict) -> float:
    if not a and not b:
        return 0.0
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0 or nb == 0:
        return 0.0 if na == nb else 1.0
    dot = sum(v * b.get(k, 0.0) for k, v in a.items())
    return max(0.0, min(1.0, 1.0 - dot / (na * nb)))


def _num(a, b, scale: float, cap: float | None = None):
    if a is None or b is None:
        return None
    if cap is not None:
        a, b = min(a, cap), min(b, cap)
    return min(1.0, abs(float(a) - float(b)) / scale)


def _eq(a, b):
    if a is None or b is None:
        return None
    return 0.0 if a == b else 1.0


def _boost(s):
    if s.get("kept_by_boost") is None and s.get("ancestor_kept_by_boost") is None:
        return None
    return bool(s.get("kept_by_boost")) or bool(s.get("ancestor_kept_by_boost"))


def value_terms(a: dict, b: dict) -> dict:
    L = max(2, a.get("num_layers") or 2, b.get("num_layers") or 2)
    t = {"logit_margin": _num(a.get("logit_margin_to_thr"), b.get("logit_margin_to_thr"), 1.0),
         "match_margin": _num(a.get("match_margin"), b.get("match_margin"), 2.0),
         "cross_layer": _num(a.get("cross_layer"), b.get("cross_layer"), L - 1),
         "sattn_share": _num(a.get("sattn_share"), b.get("sattn_share"), 1.0),
         "gt_dist": _num(a.get("nearest_same_gt_dist_m"), b.get("nearest_same_gt_dist_m"), 4.0, 10.0),
         "slot_group": _eq(a.get("slot_group"), b.get("slot_group")),
         "class": _eq(a.get("cls"), b.get("cls")),
         "kept_by_boost": _eq(_boost(a), _boost(b)),
         "never_assigned": _eq(a.get("never_assigned"), b.get("never_assigned")),
         "decided_by": _eq(a.get("match_decided_by"), b.get("match_decided_by"))}
    pa, pb = a.get("points_in_box") or {}, b.get("points_in_box") or {}
    for sid in sorted(set(pa) & set(pb)):
        if pa[sid] is not None and pb[sid] is not None:
            t[f"points:{sid}"] = min(1.0, abs(math.log1p(pa[sid]) - math.log1p(pb[sid])) / PTS_SCALE)
    return {k: v for k, v in t.items() if v is not None}


def distance(a: dict, b: dict, w: dict | None = None, parts: bool = False):
    w = w or DEFAULT_WEIGHTS
    comp = {"factors": _cos_dist(_fvec(a), _fvec(b)),
            "top": 0.0 if a.get("top_factor") == b.get("top_factor") else 1.0}
    sa, sb = a.get("sensor_share"), b.get("sensor_share")
    if sa and sb:
        keys = set(sa) | set(sb)
        comp["sensor"] = min(1.0, 0.5 * sum(abs((sa.get(k) or 0.0) - (sb.get(k) or 0.0)) for k in keys))
    vt = value_terms(a, b)
    if vt:
        comp["values"] = sum(vt.values()) / len(vt)
    den = sum(w.get(k, 0.0) for k in comp)
    d = sum(w.get(k, 0.0) * v for k, v in comp.items()) / den if den > 0 else 0.0
    if parts:
        return d, {k: r(v) for k, v in comp.items()}, {k: r(v) for k, v in vt.items()}
    return d


def sig_key(s: dict) -> str:
    return f"{s['seq_id']}/{s['index']}/{s['det_id']}"


def deep_link(s: dict) -> dict:
    return {"tab": "explain", "label": "FP Backtrace", "state": {"frame": s["index"], "seq": s["seq_id"], "selectedDet": s["det_id"]}}


def shared_factors(a: dict, b: dict, k: int = 3) -> list[str]:
    ta = [f["code"] for f in (a.get("factors") or [])[:k]]
    tb = {f["code"] for f in (b.get("factors") or [])[:k]}
    return [c for c in ta if c in tb]


def find_similar(sigs: list[dict], target: dict, n: int = 20, w: dict | None = None,
                 threshold: float = DEFAULT_THRESHOLD) -> dict:
    """Rank the other signatures by distance to target; top-N with distance parts, shared factors and deep links."""
    tk = sig_key(target)
    rows = []
    for s in sigs:
        if sig_key(s) == tk:
            continue
        d, comp, vt = distance(target, s, w, parts=True)
        rows.append((d, sig_key(s), s, comp))
    rows.sort(key=lambda x: (x[0], x[1]))
    within = sum(1 for x in rows if x[0] <= threshold)
    out = []
    for d, _k, s, comp in rows[:n]:
        out.append({"key": sig_key(s), "seq_id": s["seq_id"], "index": s["index"], "det_id": s["det_id"], "slot": s["slot"],
                    "score": s.get("score"), "class_name": s.get("class_name"), "top_factor": s.get("top_factor"),
                    "kind": s.get("kind"), "dominant_sensor": s.get("dominant_sensor"), "slot_group": s.get("slot_group"),
                    "distance": r(d), "parts": comp, "shared_factors": shared_factors(target, s),
                    "same_frame": s["seq_id"] == target["seq_id"] and s["index"] == target["index"],
                    "planted_cause": s.get("planted_cause"), "deep_link": deep_link(s)})
    return {"target": {k: target.get(k) for k in ("seq_id", "index", "det_id", "slot", "top_factor", "kind", "dominant_sensor",
                                                   "slot_group", "factors", "explain_captured", "planted_cause")},
            "n_total": len(rows), "n_within": within, "threshold": threshold, "weights": w or DEFAULT_WEIGHTS,
            "similar": out}


# ---------------------------------------------------------------- clustering

def _gt_bucket(s: dict, dist_thr: float, loc_max: float) -> str:
    g = s.get("nearest_same_gt_dist_m")
    if g is None:
        return "no_gt"
    return "on_gt" if g < dist_thr else "near_gt" if g <= loc_max else "far"


def group_key(s: dict, dist_thr: float = 2.0, loc_max: float = 4.0) -> tuple:
    return (s.get("top_factor") or "none", s.get("dominant_sensor") or "-", s.get("slot_group") or "-",
            _gt_bucket(s, dist_thr, loc_max))


def _cid(key: tuple) -> str:
    return "c" + hashlib.sha1("|".join(key).encode()).hexdigest()[:8]


def _median(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else 0.5 * (xs[m - 1] + xs[m])


def cluster(sigs: list[dict], w: dict | None = None, threshold: float = DEFAULT_THRESHOLD,
            dist_thr: float = 2.0, loc_max: float = 4.0) -> list[dict]:
    """Deterministic clusters: list of {id, key, members: [sig indices]} sorted by size desc, then id.
    Read through the derived disk tier for populations >= PERSIST_MIN (identical result, see module doc)."""
    w = w or DEFAULT_WEIGHTS
    if len(sigs) < PERSIST_MIN or PS.tier() is None:
        return _cluster(sigs, w, threshold, dist_thr, loc_max)
    ident = hashlib.sha256(json.dumps(sigs, sort_keys=True, default=repr, separators=(",", ":")).encode()).hexdigest()
    key = PS.content_key(P_CLUSTERS, [ident, len(sigs)], [sorted(w.items()), threshold, dist_thr, loc_max])
    runs = sorted({str(s.get("run")) for s in sigs if s.get("run")})[:8]
    val, _tier = PS.through_json(P_CLUSTERS, key, lambda: _cluster(sigs, w, threshold, dist_thr, loc_max), runs=runs,
                                 desc="explain clusters")
    return val


def _cluster(sigs: list[dict], w: dict, threshold: float, dist_thr: float, loc_max: float) -> list[dict]:
    groups: dict[tuple, list[int]] = {}
    for i, s in enumerate(sigs):
        groups.setdefault(group_key(s, dist_thr, loc_max), []).append(i)
    cl = [{"key": k, "id": _cid(k), "members": v} for k, v in sorted(groups.items())]

    def sample(c):
        return sorted(c["members"], key=lambda i: (-(sigs[i].get("score") or 0.0), sig_key(sigs[i])))[:LINK_SAMPLE]
    memo: dict = {}

    def dd(i, j):
        k = (i, j) if i < j else (j, i)
        if k not in memo:
            memo[k] = distance(sigs[i], sigs[j], w)
        return memo[k]

    samples = {c["key"]: sample(c) for c in cl}

    def link(a, b):
        sa, sb = samples[a["key"]], samples[b["key"]]
        return sum(dd(i, j) for i in sa for j in sb) / (len(sa) * len(sb))
    links: dict = {}
    for x in range(len(cl)):
        for y in range(x + 1, len(cl)):
            links[(cl[x]["key"], cl[y]["key"])] = link(cl[x], cl[y])
    while len(cl) > 1 and links:
        (ka, kb), d = min(links.items(), key=lambda kv: (kv[1], kv[0]))
        if d >= threshold:
            break
        a = next(c for c in cl if c["key"] == ka)
        b = next(c for c in cl if c["key"] == kb)
        keep, drop = (a, b) if (len(a["members"]), b["key"]) >= (len(b["members"]), a["key"]) else (b, a)
        keep["members"] = sorted(keep["members"] + drop["members"])
        keep.setdefault("merged", []).extend([drop["key"]] + drop.get("merged", []))
        cl = [c for c in cl if c is not drop]
        samples[keep["key"]] = sample(keep)
        links = {k: v for k, v in links.items() if drop["key"] not in k and keep["key"] not in k}
        for c in cl:
            if c is not keep:
                k = (keep["key"], c["key"]) if keep["key"] < c["key"] else (c["key"], keep["key"])
                links[k] = link(keep, c) if k[0] == keep["key"] else link(c, keep)
    cl.sort(key=lambda c: (-len(c["members"]), c["id"]))
    return cl


def _example(s: dict, why: str) -> dict:
    return {"why": why, "key": sig_key(s), "seq_id": s["seq_id"], "index": s["index"], "det_id": s["det_id"], "slot": s["slot"],
            "score": s.get("score"), "track_lifetime_frames": s.get("track_lifetime_frames"), "deep_link": deep_link(s)}


def _dist_label(k: int) -> str:
    return f"{DIST_BINS[k]}-{DIST_BINS[k + 1]:g} m" if DIST_BINS[k + 1] < 1e8 else f">= {DIST_BINS[k]} m"


def _dist_bin(d) -> int:
    for k in range(len(DIST_BINS) - 1):
        if DIST_BINS[k] <= (d or 0.0) < DIST_BINS[k + 1]:
            return k
    return len(DIST_BINS) - 2


def summarize_clusters(sigs: list[dict], clusters: list[dict], w: dict | None = None, threshold: float = DEFAULT_THRESHOLD) -> dict:
    """Cluster table: counts, share of all FPs, factor/kind make-up, cohort context and representative examples."""
    w = w or DEFAULT_WEIGHTS
    total = len(sigs)
    rows = []
    for rank, c in enumerate(clusters):
        ms = [sigs[i] for i in c["members"]]
        top = Counter(s.get("top_factor") or "none" for s in ms).most_common()
        sens = Counter(s.get("dominant_sensor") or "-" for s in ms).most_common()
        grp = Counter(s.get("slot_group") or "-" for s in ms).most_common()
        cls = Counter(s.get("class_name") or str(s.get("cls")) for s in ms).most_common()
        dist = Counter(_dist_label(_dist_bin(s.get("distance_m"))) for s in ms)
        yr = [s.get("ego_yaw_rate_deg_s") for s in ms if s.get("ego_yaw_rate_deg_s") is not None]
        # medoid (typical member) over a deterministic sample
        smp = sorted(c["members"], key=lambda i: (-(sigs[i].get("score") or 0.0), sig_key(sigs[i])))[:60]
        med = min(smp, key=lambda i: (sum(distance(sigs[i], sigs[j], w) for j in smp), sig_key(sigs[i])))
        cohesion = sum(distance(sigs[med], sigs[j], w) for j in smp) / len(smp)
        by_score = sorted(ms, key=lambda s: (-(s.get("score") or 0.0), sig_key(s)))
        longest = max(ms, key=lambda s: (s.get("track_lifetime_frames") or 0, s.get("score") or 0.0, sig_key(s)))
        examples = [_example(by_score[0], "highest score"), _example(longest, "longest-lived track"),
                    _example(by_score[len(by_score) // 2], "median score"), _example(sigs[med], "typical (medoid)")]
        planted = Counter(s.get("planted_cause") for s in ms if s.get("planted_cause"))
        label = " · ".join(x for x in (top[0][0], f"{sens[0][0]}-dominant" if sens[0][0] != "-" else None,
                                       f"{grp[0][0]} slots" if grp[0][0] != "-" else None) if x)
        bt = [_boost(s) for s in ms]
        rows.append({
            "id": c["id"], "rank": rank + 1, "label": label, "key": list(c["key"]), "merged": [list(k) for k in c.get("merged", [])],
            "n": len(ms), "share": r(len(ms) / total) if total else None,
            "top_factor": top[0][0], "top_factors": [{"code": k, "n": v} for k, v in top[:4]],
            "measured_share": r(sum(1 for s in ms if s.get("kind") == "measured") / len(ms)),
            "dominant_sensor": [{"group": k, "n": v} for k, v in sens[:3]],
            "slot_group": [{"group": k, "n": v} for k, v in grp[:3]],
            "classes": [{"class": k, "n": v} for k, v in cls[:4]],
            "distance_m": {"median": r(_median([s.get("distance_m") for s in ms]), 1),
                           "bins": [{"bin": _dist_label(k), "n": dist.get(_dist_label(k), 0)} for k in range(len(DIST_BINS) - 1)]},
            "ego": {"speed_median_m_s": r(_median([s.get("ego_speed_m_s") for s in ms]), 2),
                    "turning_share": r(sum(1 for v in yr if abs(v) > 3.0) / len(yr)) if yr else None},
            "values": {"logit_margin_median": r(_median([s.get("logit_margin_to_thr") for s in ms]), 3),
                       "match_margin_median": r(_median([s.get("match_margin") for s in ms]), 3),
                       "cross_layer_median": _median([s.get("cross_layer") for s in ms]),
                       "kept_by_boost_share": r(sum(1 for v in bt if v) / sum(1 for v in bt if v is not None)) if any(v is not None for v in bt) else None,
                       "score_median": r(_median([s.get("score") for s in ms]), 3)},
            "cohesion": r(cohesion), "examples": examples,
            "planted": dict(planted) if planted else None,
            "members": [sig_key(s) for s in ms],
        })
    out = {"n_fp": total, "n_clusters": len(rows), "threshold": threshold, "weights": w, "clusters": rows}
    out["planted"] = planted_purity(sigs, clusters)
    return out


def planted_purity(sigs: list[dict], clusters: list[dict]) -> dict | None:
    """Per planted cause: its dominant cluster, purity (share of that cluster's planted FPs with this cause) and
    completeness (share of the cause's FPs inside that cluster)."""
    causes = Counter(s.get("planted_cause") for s in sigs if s.get("planted_cause"))
    if not causes:
        return None
    of = {}
    for c in clusters:
        for i in c["members"]:
            of[i] = c["id"]
    rows = []
    for cause, n in sorted(causes.items()):
        per = Counter(of[i] for i, s in enumerate(sigs) if s.get("planted_cause") == cause)
        cid, k = sorted(per.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        planted_in = [s.get("planted_cause") for i, s in enumerate(sigs) if of[i] == cid and s.get("planted_cause")]
        rows.append({"cause": cause, "n": n, "cluster": cid, "in_cluster": k, "clusters_used": len(per),
                     "purity": r(k / len(planted_in)), "completeness": r(k / n)})
    return {"by_cause": rows, "min_purity": min(x["purity"] for x in rows),
            "mean_completeness": r(sum(x["completeness"] for x in rows) / len(rows))}
