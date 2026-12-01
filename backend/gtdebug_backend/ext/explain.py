"""Explain extension: FP backtrace and sparse-head internals (schema 1.3, docs/architecture/EXPLAIN_DESIGN.md).

Routes (GET, under /api/x/explain/; analysis params dist_thr, score_thr, dup_dist, loc_max, bg_dist as everywhere):
  ""                                            this route list
  runs/{run}/capabilities                       declared + captured explain capabilities, has_gt, planted causes count
  runs/{run}/internals                          run aggregates (funnel, scores, contributions, OOB, matching, DN,
                                                memory boost, top factor per FP, planted-cause recovery); cached
  runs/{run}/planted                            synthetic runs: manifest.synthetic.planted_causes
  runs/{run}/frames/{seq}/{i}/trace             [det=<id> | slot=<n>] evidence chain (links 1-11) + ranked factors;
                                                default: the highest-score FP of the frame
  runs/{run}/frames/{seq}/{i}/matching          [slots=a,b, gts=a,b] Hungarian assignment per layer, cost matrix
                                                with per-term breakdown, layer switches
  runs/{run}/frames/{seq}/{i}/funnel            N -> top-k -> output -> score threshold, memory keep / boost
  runs/{run}/frames/{seq}/{i}/dn                DN queries, predictions, error vs noise per class
  runs/{run}/frames/{seq}/{i}/contrib           [slot] per-slot layer x map shares + ablations; frame mean without slot
  runs/{run}/signatures                         trace signature of every FP (batch light traces, cached by content key)
                                                W32: signatures / fp-clusters / signature / similar are background
                                                jobs: 202 + job status while computing (wait=, force=; jobs/http.py)
  runs/{run}/fp-clusters                        [thr, w=factors:..,top:..,sensor:..,values:..] FP clusters by signature:
                                                counts, share, cohort context, representative examples, planted purity
  runs/{run}/frames/{seq}/{i}/signature         [det=<id> | slot=<n>] signature of one detection
  runs/{run}/frames/{seq}/{i}/similar           [det | slot, n=20, thr, w] FPs of the run ranked by signature distance
  runs/{run}/frames/{seq}/{i}/diff              run_b=<run> [det | slot | gt, b_det, radius] trace diff A vs B, link by link
Missing capabilities never fail a route: links / sections say kind "missing" and which capture flag provides them.
"""
from __future__ import annotations

from ..analysis import params_from_query
from ..explain.common import CAP_TENSORS, XF, needs, run_has_gt
from ..explain.contrib import ablation, frame_contrib, slot_contrib
from ..explain.diff import trace_diff
from ..explain.dn import frame_dn
from ..explain.funnel import frame_funnel
from ..explain.internals import InternalsCache
from ..explain.matching import frame_matching
from ..explain.signature import SIGNATURE_VERSION, signature_cache, signature_from_trace
from ..explain.similarity import DEFAULT_THRESHOLD, find_similar, parse_weights, sig_key
from ..explain.trace import build_trace
from ..store import BadRequest, NotFound
from . import ExtResponse

NAME = "explain"
DESCRIPTION = "FP backtrace (evidence chain + ranked factors) and sparse-head internals (matching, funnel, DN, contributions)"
ROUTES = [line.strip() for line in __doc__.split("\n") if line.strip().startswith(("runs/", '""'))]


def _flat(q: dict) -> dict:
    return {k: (v[-1] if isinstance(v, list) and v else v) for k, v in (q or {}).items()}


def _int(v, what: str):
    if v in (None, ""):
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        raise BadRequest(f"{what} must be an integer, got {v!r}")


def _ints(v, what: str):
    if v in (None, ""):
        return None
    out = []
    for x in str(v).split(","):
        if x.strip():
            out.append(_int(x.strip(), what))
    return out


def _index(s: str) -> int:
    if not s.isdigit() or len(s) > 9:
        raise BadRequest(f"frame index must be a non-negative integer, got {s!r}")
    return int(s)


def _cache(app) -> InternalsCache:
    st = app.ext_state.setdefault(NAME, {})
    if "internals" not in st:
        st["internals"] = InternalsCache()
    return st["internals"]


def _sigs(app, run, p, q: dict | None = None) -> dict:
    """W32: the run's FP signatures through the background job layer (jobs/kinds.SignaturesSpec): RAM -> disk ->
    job; raises jobs.http.Pending (-> 202 + job status) while the job runs longer than the request's wait."""
    from ..jobs.http import run_job
    from ..jobs.kinds import SignaturesSpec
    st = app.ext_state.setdefault(NAME, {})
    if "signatures" not in st:
        st["signatures"] = signature_cache()
    spec = SignaturesSpec(run, p, app.workspace_root, st["signatures"])
    val, info = run_job(spec, q)
    return {**val, "cache": {"key": spec.sig_key, "hit": info["tier"] == "ram", "tier": info["tier"],
                             "job": info["job"]}}


def _thr(q) -> float:
    v = q.get("thr")
    if v in (None, ""):
        return DEFAULT_THRESHOLD
    try:
        f = float(v)
    except ValueError:
        raise BadRequest(f"thr must be a number, got {v!r}")
    if not 0 < f <= 1:
        raise BadRequest("thr must be in (0, 1]")
    return f


def _clusters(app, run, p, w, thr, q: dict | None = None) -> tuple:
    """(clusters, summary): signatures first (job), then the clustering as its own job (jobs/kinds.ClustersSpec)."""
    from ..jobs.http import run_job
    from ..jobs.kinds import ClustersSpec
    S = _sigs(app, run, p, q)
    root = app.ext_state.setdefault(NAME, {})
    st = root.setdefault("clusters", {})
    if "_reg_clusters" not in root:
        from ..resources.registry import MappingCache
        root["_reg_clusters"] = MappingCache("explain.clusters", st, max_items=16)
    key = (S["cache"]["key"], thr, tuple(sorted(w.items())))
    if key not in st:
        val, _info = run_job(ClustersSpec(run, p, S, S["cache"]["key"], w, thr, st, key), q)
        st[key] = (val["clusters"], val["summary"])
        root["_reg_clusters"].added(key)
    return st[key]


def _target_signature(app, run, p, seq, index, det, slot, q: dict | None = None) -> tuple[dict, dict]:
    S = _sigs(app, run, p, q)
    if det is not None:
        hit = next((s for s in S["signatures"] if sig_key(s) == f"{seq}/{index}/{det}"), None)
        if hit:
            return hit, S
    tr = build_trace(run, seq, index, p, det_id=det, slot=None if det is not None else slot,
                     workspace_root=app.workspace_root, light=True, sensors=True)
    d = tr.get("detection")
    if d is not None:
        k = f"{seq}/{index}/{d['id']}"
        hit = next((s for s in S["signatures"] if sig_key(s) == k), None)
        if hit:
            return hit, S
    return signature_from_trace(tr, {"classes": run.classes}), S


def _capabilities(run, p) -> dict:
    declared = {k: bool(run.caps.get(k)) for k in CAP_TENSORS}
    captured = {k: False for k in CAP_TENSORS}
    probed = 0
    for seq, idxs in run.seq_frames.items():
        for i in idxs[:2]:
            xf = XF(run, seq, i, p)
            probed += 1
            for k, v in xf.caps().items():
                if k in captured and v:
                    captured[k] = True
    planted = (run.manifest.get("synthetic") or {}).get("planted_causes") or []
    return {"run": run.key, "schema_version": run.manifest.get("schema_version"), "declared": declared,
            "captured": captured, "frames_probed": probed, "has_gt": run_has_gt(run), "temporal": run.temporal,
            "planted_causes": len(planted), "missing": [needs(k) for k, v in captured.items() if not v],
            "capture_level": (run.manifest.get("source") or {}).get("capture_level")}


def handle(app, method: str, parts: list[str], query: dict, body: bytes | None):
    from ..jobs.http import Pending
    try:
        return _handle(app, method, parts, query, body)
    except Pending as pending:   # W32: a sequence-wide result is still computed by a background job
        return ExtResponse(pending.status, pending.body(), "application/json; charset=utf-8")


def _handle(app, method: str, parts: list[str], query: dict, body: bytes | None):
    if method not in ("GET", "HEAD"):
        raise BadRequest(f"{method} not allowed on /api/x/explain")
    if not parts:
        return {"name": NAME, "description": DESCRIPTION, "routes": ROUTES}
    q = _flat(query)
    if parts[0] == "runs" and len(parts) >= 3:
        run = app.store.get(parts[1])
        p = params_from_query(q)
        rest = parts[2:]
        if rest == ["capabilities"]:
            return _capabilities(run, p)
        if rest == ["internals"]:
            return _cache(app).get(run, p, app.workspace_root)
        if rest == ["signatures"]:
            return _sigs(app, run, p, q)
        if rest == ["fp-clusters"]:
            w, thr = parse_weights(q.get("w")), _thr(q)
            S = _sigs(app, run, p, q)
            _, summ = _clusters(app, run, p, w, thr, q)
            return {"run": run.key, "signature_version": SIGNATURE_VERSION, "explain_captured": S["explain_captured"],
                    "label": S["label"], "kind_counts": S["kind_counts"], "params": S["params"], "cache": S["cache"],
                    "truncated": S["truncated"], **summ}
        if rest == ["planted"]:
            pc = (run.manifest.get("synthetic") or {}).get("planted_causes") or []
            return {"run": run.key, "planted": pc, "cause_factors": (run.manifest.get("synthetic") or {}).get("planted_cause_factors")}
        if rest[0] == "frames" and len(rest) == 4:
            seq, index, what = rest[1], _index(rest[2]), rest[3]
            run.check_frame(seq, index)
            if what == "trace":
                det, slot = _int(q.get("det"), "det"), _int(q.get("slot"), "slot")
                return build_trace(run, seq, index, p, det_id=det, slot=None if det is not None else slot,
                                   workspace_root=app.workspace_root)
            if what in ("signature", "similar"):
                det, slot = _int(q.get("det"), "det"), _int(q.get("slot"), "slot")
                sig, S = _target_signature(app, run, p, seq, index, det, slot, q)
                if what == "signature":
                    return {"signature": sig, "explain_captured": S["explain_captured"], "label": S["label"]}
                w, thr = parse_weights(q.get("w")), _thr(q)
                n = _int(q.get("n"), "n")
                n = 20 if n is None else n
                if not 1 <= n <= 500:
                    raise BadRequest("n must be in [1, 500]")
                res = find_similar(S["signatures"], sig, n, w, thr)
                cl, summ = _clusters(app, run, p, w, thr, q)
                k = sig_key(sig)
                mine = next((c for c in summ["clusters"] if k in c["members"]), None)
                res["cluster"] = ({kk: mine[kk] for kk in ("id", "rank", "label", "n", "share", "top_factor")} if mine else None)
                return {"run": run.key, "seq_id": seq, "index": index, "signature_version": SIGNATURE_VERSION,
                        "explain_captured": S["explain_captured"], "label": S["label"], "n_fp": S["n"], **res}
            if what == "diff":
                rb = q.get("run_b")
                if not rb:
                    raise BadRequest("run_b is required")
                run_b = app.store.get(rb)
                radius = q.get("radius")
                try:
                    radius = float(radius) if radius not in (None, "") else None
                except ValueError:
                    raise BadRequest(f"radius must be a number, got {radius!r}")
                if radius is not None and not 0 < radius <= 50:
                    raise BadRequest("radius must be in (0, 50] m")
                return trace_diff(run, run_b, seq, index, p, det=_int(q.get("det"), "det"), slot=_int(q.get("slot"), "slot"),
                                  gt=_int(q.get("gt"), "gt"), b_det=_int(q.get("b_det"), "b_det"), radius=radius,
                                  workspace_root=app.workspace_root)
            xf = XF(run, seq, index, p)
            if what == "matching":
                return {"seq_id": seq, "index": index, **frame_matching(xf, _ints(q.get("slots"), "slots"), _ints(q.get("gts"), "gts"))}
            if what == "funnel":
                return frame_funnel(xf)
            if what == "dn":
                return {"seq_id": seq, "index": index, **frame_dn(xf)}
            if what == "contrib":
                slot = _int(q.get("slot"), "slot")
                if slot is None:
                    return {"seq_id": seq, "index": index, **frame_contrib(xf)}
                if not 0 <= slot < xf.N:
                    raise BadRequest(f"slot {slot} out of range [0, {xf.N})")
                return {"seq_id": seq, "index": index, **slot_contrib(xf, slot), "ablation": ablation(xf, slot)}
    raise NotFound(f"no explain route /api/x/explain/{'/'.join(parts)}")
