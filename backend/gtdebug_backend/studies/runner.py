"""Study runner: requirement checks, execution with error isolation, per-run content-key cache, ranking, export.

W30: per-study results read through RAM (``studies.results``) -> the derived disk tier (producer
``studies.results``, resources/persist.py; key = content key + study id + its parameter override + code version of
the studies package) -> compute. Results with status ``error`` are not persisted. The export document counts
``cached`` (RAM) and ``persisted`` (disk) results.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import traceback
from collections import OrderedDict

from ..hypotheses import Params
from ..resources import persist as PS
from ..resources.registry import MappingCache
from ..store import Run
from .context import RunContext
from .core import CATEGORIES, REGISTRY, SEVERITY_RANK, Skip, rank_findings

REGISTRY_VERSION = "studies-1.1.0"
P_STUDIES = PS.producer("studies.results", REGISTRY_VERSION,
                        ("gtdebug_backend.studies.*", "gtdebug_backend.analysis", "gtdebug_backend.hypotheses",
                         "gtdebug_backend.matching", "gtdebug_backend.profile", "gtdebug_backend.fov", "gtdebug_backend.tracks",
                         "gtdebug_backend.summary"),
                        ram_caches=("studies.results",), description="Insights study results per run and study")
_lock = threading.Lock()


def _dir_signature(path: str) -> list:
    """(file count, total size, max mtime) over a directory tree (cheap content proxy)."""
    n = size = 0
    mt = 0.0
    if not os.path.isdir(path):
        return [0, 0, 0]
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                st = os.stat(os.path.join(root, f))
            except OSError:
                continue
            n += 1
            size += st.st_size
            mt = max(mt, st.st_mtime)
    return [n, size, round(mt, 3)]


def run_signature(run: Run) -> dict:
    with open(os.path.join(run.path, "manifest.json"), "rb") as f:
        msha = hashlib.sha256(f.read()).hexdigest()
    return {"run": run.key, "manifest_sha256": msha, "frames": _dir_signature(os.path.join(run.path, "frames")),
            "tensors": _dir_signature(os.path.join(run.path, "tensors"))}


def content_key(run: Run, params: Params, run_b: Run | None = None, study_params: dict | None = None) -> str:
    sig = {"v": REGISTRY_VERSION, "a": run_signature(run), "b": run_signature(run_b) if run_b else None,
           "params": list(params.key()), "study_params": study_params or {}}
    return hashlib.sha256(json.dumps(sig, sort_keys=True).encode()).hexdigest()[:24]


class ResultCache:
    """content key -> {study_id: result}; plus a few live RunContexts (shared tables)."""

    def __init__(self, max_keys: int = 16, max_contexts: int = 3):
        self.results: OrderedDict = OrderedDict()
        self.contexts: OrderedDict = OrderedDict()
        self.max_keys, self.max_contexts = max_keys, max_contexts
        self.lock = threading.Lock()
        self.reg_results = MappingCache("studies.results", self.results, max_items=max_keys, lock=self.lock)
        self.reg_contexts = MappingCache("studies.contexts", self.contexts, max_items=max_contexts, lock=self.lock)

    def get_results(self, key):
        with self.lock:
            r = self.results.get(key)
            if r is not None:
                self.results.move_to_end(key)
            return r

    def put_result(self, key, sid, res):
        with self.lock:
            d = self.results.setdefault(key, {})
            d[sid] = res
            self.results.move_to_end(key)
            while len(self.results) > self.max_keys:
                self.results.popitem(last=False)
        self.reg_results.added(key)

    def context(self, key, factory):
        with self.lock:
            c = self.contexts.get(key)
            if c is not None:
                self.contexts.move_to_end(key)
                return c
        c = factory()
        with self.lock:
            self.contexts[key] = c
            while len(self.contexts) > self.max_contexts:
                self.contexts.popitem(last=False)
        self.reg_contexts.added(key)
        return c


def select(ids=None, categories=None, query: str | None = None) -> list:
    out = []
    q = (query or "").lower().strip()
    for s in REGISTRY.values():
        if ids and s.id not in ids:
            continue
        if categories and s.category not in categories:
            continue
        if q and q not in (s.id + " " + s.title + " " + s.description).lower():
            continue
        out.append(s)
    return out


def applicability(ctx: RunContext, s) -> tuple[bool, str]:
    for req in s.requires:
        ok, reason = ctx.check(req)
        if not ok:
            return False, reason
    return True, ""


def run_one(ctx: RunContext, s, params_override: dict | None = None) -> dict:
    from ..guard import GuardError, pace
    pace(study=s.id)    # W31: deadline / cancel / pause act between studies
    t0 = time.perf_counter()
    base = {"study_id": s.id, "title": s.title, "category": s.category}
    ok, reason = applicability(ctx, s)
    if not ok:
        return dict(base, status="skipped", reason=reason, findings=[], ms=0.0)
    params = dict(s.params)
    if params_override:
        params.update({k: v for k, v in params_override.items() if k in s.params})
    try:
        findings = s.fn(ctx, params) or []
        status, reason = "ok", ""
    except Skip as e:
        findings, status, reason = [], "skipped", str(e) or "not applicable"
    except GuardError:      # deadline / cancel / memory pressure stop the whole run, not one study
        raise
    except Exception as e:  # noqa: BLE001 - one broken study must not break the run
        findings, status = [], "error"
        reason = f"{type(e).__name__}: {e}"
        base["traceback"] = traceback.format_exc(limit=6)
    findings.sort(key=lambda f: SEVERITY_RANK.get(f["severity"], 9))
    return dict(base, status=status, reason=reason, findings=findings, params=params,
                ms=round((time.perf_counter() - t0) * 1000.0, 1))


def run_studies(run: Run, params: Params | None = None, run_b: Run | None = None, ids=None, categories=None,
                query=None, cache: ResultCache | None = None, force: bool = False,
                study_params: dict | None = None) -> dict:
    """Run the selected studies (all by default). Returns the result document (see export_document)."""
    params = params or Params()
    t0 = time.perf_counter()
    key = content_key(run, params, run_b, study_params)
    studies = select(ids, categories, query)
    if cache is None:
        cache = ResultCache()
    ctx = None                 # built on the first study computed (all may come from RAM / disk)
    have = {} if force else (cache.get_results(key) or {})
    if have:
        PS.ram_hit("studies")
    tier = PS.tier()
    runs = [run.key] + ([run_b.key] if run_b else [])
    results = []
    cached = persisted = 0
    for s in studies:
        if s.id in have:
            results.append(have[s.id])
            cached += 1
            continue
        sp = (study_params or {}).get(s.id)
        pkey = PS.content_key(P_STUDIES, [key], [s.id, sp])
        res = PS.MISS if (tier is None or force) else tier.get_json(P_STUDIES, pkey)
        if res is PS.MISS:
            if ctx is None:
                ctx = cache.context(key, lambda: RunContext(run, params, run_b))
            with PS.derive_stage(f"study {s.id}"):
                res = run_one(ctx, s, sp)
            if tier is not None and res.get("status") != "error":
                tier.put_json(P_STUDIES, pkey, res, runs)
        else:
            persisted += 1
        cache.put_result(key, s.id, res)
        results.append(res)
    doc = export_document(run, run_b, params, key, results, cached, time.perf_counter() - t0)
    doc["persisted"] = persisted
    return doc


def summarize(results: list) -> dict:
    st = {"ok": 0, "skipped": 0, "error": 0}
    sev = {s: 0 for s in SEVERITY_RANK}
    for r in results:
        st[r["status"]] = st.get(r["status"], 0) + 1
        for f in r["findings"]:
            sev[f["severity"]] += 1
    return {"studies": len(results), "status": st, "findings_by_severity": sev}


def export_document(run, run_b, params, key, results, cached=0, seconds=0.0) -> dict:
    return {"schema": "gtdebug.studies", "schema_version": "1.0.0", "registry_version": REGISTRY_VERSION,
            "run": run.key, "run_b": run_b.key if run_b else None, "content_key": key,
            "params": {"dist_thr": params.dist_thr, "score_thr": params.score_thr, "dup_dist": params.dup_dist,
                       "loc_max": params.loc_max, "bg_dist": params.bg_dist, "fov_max_valid": params.fov_max_valid,
                       "fov_edge_margin_deg": params.fov_edge_margin_deg},
            "summary": summarize(results), "cached": cached, "seconds": round(seconds, 3),
            "results": results, "ranked_findings": rank_findings(results),
            "note": "Findings are observations, correlations or hypotheses from deterministic rules; none is a "
                    "causal claim."}


def catalogue() -> dict:
    cats = []
    for c in CATEGORIES:
        n = sum(1 for s in REGISTRY.values() if s.category == c["id"])
        cats.append(dict(c, count=n))
    templ = sum(1 for s in REGISTRY.values() if s.template)
    return {"registry_version": REGISTRY_VERSION, "count": len(REGISTRY), "templated": templ,
            "hand_written": len(REGISTRY) - templ, "categories": cats,
            "studies": [s.meta() for s in REGISTRY.values()]}
