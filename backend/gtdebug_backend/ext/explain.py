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
Missing capabilities never fail a route: links / sections say kind "missing" and which capture flag provides them.
"""
from __future__ import annotations

from ..analysis import params_from_query
from ..store import BadRequest, NotFound
from ..explain.common import CAP_TENSORS, XF, needs, run_has_gt
from ..explain.contrib import ablation, frame_contrib, slot_contrib
from ..explain.dn import frame_dn
from ..explain.funnel import frame_funnel
from ..explain.internals import InternalsCache
from ..explain.matching import frame_matching
from ..explain.trace import build_trace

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
