"""Job kinds of the sequence-wide results (W32 item 3): run summary, tracks, FP signatures, FP clusters, studies.

Each kind is a :class:`~.core.Spec`: units (chunks), the content key of the result, how a batch of units is computed
and how the chunks merge. The merged result equals the synchronous code path's result (summary.run_summary,
tracks.compute_tracks, explain.signature.batch_signatures, explain.similarity.cluster + summarize_clusters,
studies.run_studies), and it is stored under the same keys where those already persist (FP signatures:
``explain.signatures``; studies: one ``studies.results`` object per study), so both paths share their results.

Chunking: frame-based kinds split every sequence into chunks of at most ``jobs.chunk_frames`` frames (unit id
``<seq>#<first frame>``); studies have one unit per study; tracks and clusters are single-unit jobs.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from collections.abc import Callable
from typing import Any

from .. import parallel
from ..hypotheses import Params
from ..resources import persist as PS
from ..store import Run
from .core import Spec, Unit, _setting

CHUNK_FRAMES = 120
RUN_SIG_TTL_S = 10.0
COMMON_MODULES = ("gtdebug_backend.analysis", "gtdebug_backend.hypotheses", "gtdebug_backend.matching",
                  "gtdebug_backend.profile", "gtdebug_backend.fov", "gtdebug_backend.jobs.kinds")
P_SUMMARY = PS.producer("jobs.summary", "1", ("gtdebug_backend.summary", *COMMON_MODULES),
                        ram_caches=("jobs.results",), description="run summary (background job result)")
P_TRACKS = PS.producer("jobs.tracks", "1", ("gtdebug_backend.tracks", "gtdebug_backend.lineage", *COMMON_MODULES),
                       ram_caches=("jobs.results",), description="track list of one sequence (background job result)")
AEB_MODULES = ("gtdebug_backend.aeb.*", "gtdebug_backend.tracks", "gtdebug_backend.fov", "gtdebug_backend.lineage",
               "gtdebug_backend.evidence.extraction", "gtdebug_backend.jobs.kinds")
AEB_PLUGIN = "surrogate/1"     # identity of the AEB function in the cache keys (a plugin changes it)
P_AEB = PS.producer("jobs.aeb", "1", AEB_MODULES, ram_caches=("jobs.results",),
                    description="AEB surrogate report of one run (background job result; one unit per sequence)")
P_AEB_SCREEN = PS.producer("jobs.aeb_screen", "1", AEB_MODULES, ram_caches=("jobs.results",),
                           description="AEB surrogate screening over several runs (one unit per run)")
P_FP_CLUSTERS = PS.producer("jobs.fp_clusters", "1", ("gtdebug_backend.explain.similarity", "gtdebug_backend.jobs.kinds"),
                            ram_caches=("jobs.results",), description="FP clusters + summary (background job result)")
P_STUDIES_DOC = PS.producer("jobs.studies", "1", ("gtdebug_backend.studies.*", "gtdebug_backend.fov", "gtdebug_backend.jobs.kinds"),
                            ram_caches=("jobs.results",),
                            description="studies result document of one selection (background job result)")


# ------------------------------------------------------------------------------------------------ helpers

_sig_memo: dict[str, tuple[float, dict]] = {}
_sig_lock = threading.Lock()


def run_signature(run: Run) -> dict:
    """studies.runner.run_signature (a walk over the bundle files), memoised RUN_SIG_TTL_S per bundle: one request
    computes it once even when several kinds need it, and status polls never walk the bundle."""
    from ..studies.runner import run_signature as walk
    now = time.monotonic()
    with _sig_lock:
        hit = _sig_memo.get(run.path)
        if hit is not None and now - hit[0] < RUN_SIG_TTL_S:
            return hit[1]
    sig = walk(run)
    with _sig_lock:
        if len(_sig_memo) > 64:
            _sig_memo.clear()
        _sig_memo[run.path] = (now, sig)
    return sig


def chunk_frames() -> int:
    try:
        return max(1, int(_setting("jobs.chunk_frames", CHUNK_FRAMES)))
    except (TypeError, ValueError):
        return CHUNK_FRAMES


def frame_units(run: Run, size: int | None = None) -> list[Unit]:
    """Every sequence of the run in chunks of at most ``size`` frames (run order)."""
    n = size or chunk_frames()
    out = []
    for seq, idxs in run.seq_frames.items():
        for i in range(0, len(idxs), n):
            fr = tuple(int(x) for x in idxs[i:i + n])
            out.append(Unit(f"{seq}#{fr[0]}", seq, fr))
    return out


def _pool_workers(key: str) -> int:
    return parallel.workers_for(key)


def map_chunks(spec: Spec, batch: list[Unit], local: Callable[[Run, Unit], Any], unit_fn: Callable[..., Any],
               args: Callable[[Unit], tuple], label: str, est_mb: float) -> list[Any]:
    """Serial in the job thread on the request's Run (its caches) with one worker; else ``parallel.map_units``."""
    w = spec.workers()
    if w <= 1 or len(batch) <= 1:
        return [local(spec.run, u) for u in batch]
    return parallel.map_units(unit_fn, [args(u) for u in batch], workers=w, label=label, est_mb=est_mb)


# ------------------------------------------------------------------------------------------------ summary


def summary_unit(run_path: str, run_key: str, p: Params, frames: list) -> dict:
    """Process-pool unit: summary partial of one chunk."""
    from ..summary import summary_partial
    return summary_partial(parallel.worker_run(run_path, run_key), p, frames)


class SummarySpec(Spec):
    kind = "summary"

    def __init__(self, run: Run, p: Params, worst_n: int = 10) -> None:
        key = PS.content_key(P_SUMMARY, [run_signature(run)], [list(p.key()), worst_n])
        super().__init__(run, P_SUMMARY, key, frame_units(run),
                         {"dist_thr": p.dist_thr, "score_thr": p.score_thr})
        self.p, self.worst_n = p, worst_n

    def workers(self) -> int:
        return _pool_workers("studies.workers")

    def compute(self, units: list[Unit]) -> list[Any]:
        from ..summary import summary_partial

        def frames(u: Unit) -> list:
            return [(u.seq, i) for i in (u.frames or ())]
        return map_chunks(self, units, lambda run, u: summary_partial(run, self.p, frames(u)), summary_unit,
                          lambda u: (self.run.path, self.run.key, self.p, frames(u)), "summary chunks", 256)

    def merge(self, values: dict[str, Any], sources: dict[str, str]) -> Any:
        from ..summary import summary_merge
        doc = summary_merge(self.run, self.p, [values[u.id] for u in self.units], self.worst_n)
        doc["compute_ms"] = round((time.perf_counter() - self.t_start) * 1000.0, 1)
        return doc


# ------------------------------------------------------------------------------------------------ tracks


class TracksSpec(Spec):
    kind = "tracks"
    persist_chunks = False

    def __init__(self, run: Run, seq: str, p: Params) -> None:
        key = PS.content_key(P_TRACKS, [run_signature(run), seq], [list(p.key())])
        super().__init__(run, P_TRACKS, key, [Unit(seq, seq, None)],
                         {"seq": seq, "dist_thr": p.dist_thr, "score_thr": p.score_thr})
        self.seq, self.p = seq, p

    def compute(self, units: list[Unit]) -> list[Any]:
        from ..tracks import compute_tracks
        return [compute_tracks(self.run, self.seq, self.p) for _u in units]

    def merge(self, values: dict[str, Any], sources: dict[str, str]) -> Any:
        return values[self.seq]


# ------------------------------------------------------------------------------------------------ FP signatures


def _seq_lifetimes(run: Run, seq: str, score_thr: float) -> dict:
    """explain.signature.track_lifetimes restricted to one sequence (keys (seq, track id) are per sequence)."""
    out: dict = {}
    for i in run.seq_frames.get(seq, []):
        seen = set()
        for d in run.frame(seq, i)["detections"]:
            t = d.get("track_id")
            if t is None or t < 0 or d["score"] < score_thr or t in seen:
                continue
            seen.add(t)
            out[(seq, t)] = out.get((seq, t), 0) + 1
    return out


def signature_chunk(run: Run, p: Params, workspace_root: str | None, seq: str, frames: list) -> dict:
    """FP targets of the chunk's frames and their signatures (explain.signature internals, chunk by chunk)."""
    from ..analysis import analyze_frame
    from ..explain.common import run_has_gt
    from ..explain.signature import _signatures_of, ego_motion
    from ..guard import pace
    if not run_has_gt(run):
        return {"targets": [], "sigs": [], "errors": []}
    targets = []
    for i in frames:
        pace(frames=f"{seq}#{i}")
        a = analyze_frame(run, seq, int(i), p)
        targets.extend((seq, int(i), x["id"]) for x in a["det"] if x["status"] == "FP")
    if not targets:
        return {"targets": [], "sigs": [], "errors": []}
    egos = {seq: ego_motion(run, seq)}
    life = _seq_lifetimes(run, seq, p.score_thr)
    sigs, errors = _signatures_of(run, p, workspace_root, targets, egos, life)
    return {"targets": [list(t) for t in targets], "sigs": sigs, "errors": errors}


def signature_unit(run_path: str, run_key: str, p: Params, workspace_root: str | None, seq: str,
                   frames: list) -> dict:
    """Process-pool unit: signatures of one chunk."""
    return signature_chunk(parallel.worker_run(run_path, run_key), p, workspace_root, seq, frames)


def signature_cache_key(run: Run, p: Params) -> str:
    """explain.signature.content_key with the memoised run signature (same value)."""
    from ..explain.signature import SIGNATURE_VERSION
    sig = {"v": SIGNATURE_VERSION, "run": run_signature(run), "params": list(p.key())}
    return hashlib.sha256(json.dumps(sig, sort_keys=True).encode()).hexdigest()[:24]


class SignaturesSpec(Spec):
    """FP signatures of every FP of the run; the result is the ``batch_signatures`` document under the
    ``explain.signatures`` producer key the explain extension's ContentCache reads (shared persisted result)."""
    kind = "signatures"

    def __init__(self, run: Run, p: Params, workspace_root: str | None, cache: Any = None) -> None:
        from ..explain.internals import workspace_inputs
        from ..explain.signature import P_SIGNATURES
        self.sig_key = signature_cache_key(run, p)
        key = PS.content_key(P_SIGNATURES, [self.sig_key, workspace_inputs(workspace_root)])
        super().__init__(run, P_SIGNATURES, key, frame_units(run),
                         {"dist_thr": p.dist_thr, "score_thr": p.score_thr})
        self.p, self.ws, self.cache = p, workspace_root, cache

    def workers(self) -> int:
        return _pool_workers("studies.workers")

    def compute(self, units: list[Unit]) -> list[Any]:
        return map_chunks(self, units, lambda run, u: signature_chunk(run, self.p, self.ws, str(u.seq), list(u.frames or ())),
                          signature_unit, lambda u: (self.run.path, self.run.key, self.p, self.ws, u.seq, list(u.frames or ())),
                          "FP signature chunks", 768)

    def merge(self, values: dict[str, Any], sources: dict[str, str]) -> Any:
        from ..explain.common import r, run_has_gt
        from ..explain.signature import MAX_SIGNATURES, SIGNATURE_VERSION
        p = self.p
        targets: list = []
        for u in self.units:
            targets.extend(tuple(t) for t in values[u.id]["targets"])
        truncated = len(targets) > MAX_SIGNATURES
        keep = set(targets[:MAX_SIGNATURES])
        sigs, errors = [], []
        for u in self.units:
            v = values[u.id]
            sigs.extend(s for s in v["sigs"] if (s.get("seq_id"), s.get("index"), s.get("det_id")) in keep)
            errors.extend(e for e in v["errors"] if (e.get("seq_id"), e.get("index"), e.get("det_id")) in keep)
        explain = any(s["explain_captured"] for s in sigs)
        has_gt = run_has_gt(self.run)
        return {"run": self.run.key, "signature_version": SIGNATURE_VERSION,
                "params": {"dist_thr": p.dist_thr, "score_thr": p.score_thr},
                "n": len(sigs), "targets": min(len(targets), MAX_SIGNATURES), "truncated": truncated,
                "errors": errors[:20], "explain_captured": explain,
                "kind_counts": {"measured": sum(1 for s in sigs if s["kind"] == "measured"),
                                "hypothesis": sum(1 for s in sigs if s["kind"] != "measured")},
                "has_gt": has_gt,
                "label": "no GT labels: FPs are unknown, no signatures" if not has_gt else
                         "measured signatures (explain capture)" if explain else
                         "hypothesis-only signatures: this run has no explain tensors (rules on detections, scores and lineage)",
                "signatures": sigs, "compute_s": r(time.perf_counter() - self.t_start, 2)}

    def peek(self) -> Any:
        if self.cache is None:
            return PS.MISS
        v = self.cache.peek(self.sig_key)
        return PS.MISS if v is None else v

    def seed(self, value: Any) -> None:
        if self.cache is not None:
            self.cache.put(self.sig_key, value)


# ------------------------------------------------------------------------------------------------ FP clusters


class ClustersSpec(Spec):
    """Clusters + their summary over a finished signature population (single unit)."""
    kind = "fp_clusters"
    persist_chunks = False

    def __init__(self, run: Run, p: Params, sigs: dict, sig_key: str, w: dict, thr: float,
                 store: dict | None = None, store_key: Any = None) -> None:
        key = PS.content_key(P_FP_CLUSTERS, [sig_key, sigs.get("n")],
                             [sorted(w.items()), thr, p.dist_thr, p.loc_max])
        super().__init__(run, P_FP_CLUSTERS, key, [Unit("clusters")],
                         {"dist_thr": p.dist_thr, "score_thr": p.score_thr, "thr": thr, "w": w})
        self.p, self.sigs, self.w, self.thr = p, sigs, w, thr
        self.store, self.store_key = store, store_key

    def compute(self, units: list[Unit]) -> list[Any]:
        from ..explain.similarity import cluster, summarize_clusters
        S = self.sigs["signatures"]
        cl = cluster(S, self.w, self.thr, self.p.dist_thr, self.p.loc_max)
        return [{"clusters": cl, "summary": summarize_clusters(S, cl, self.w, self.thr)}]

    def merge(self, values: dict[str, Any], sources: dict[str, str]) -> Any:
        return values["clusters"]

    def peek(self) -> Any:
        if self.store is not None and self.store_key in self.store:
            cl, summ = self.store[self.store_key]
            return {"clusters": cl, "summary": summ}
        return PS.MISS

    def seed(self, value: Any) -> None:
        if self.store is not None:
            self.store[self.store_key] = (value["clusters"], value["summary"])


# ------------------------------------------------------------------------------------------------ studies


class StudiesSpec(Spec):
    """The selected studies of a run (one unit per study). Chunks are the per-study ``studies.results`` objects of
    studies/runner.py (same keys), so the synchronous runner and the job share every finished study."""
    kind = "studies"

    def __init__(self, run: Run, params: Params, run_b: Run | None, studies: list, study_params: dict | None,
                 cache: Any) -> None:
        from ..studies.runner import content_key
        self.ckey = content_key(run, params, run_b, study_params)
        ids = [s.id for s in studies]
        key = PS.content_key(P_STUDIES_DOC, [self.ckey], [ids])
        super().__init__(run, P_STUDIES_DOC, key, [Unit(s.id) for s in studies],
                         {"run_b": run_b.key if run_b else None, "studies": len(ids),
                          "dist_thr": params.dist_thr, "score_thr": params.score_thr},
                         runs=[run.key] + ([run_b.key] if run_b else []))
        self.ap, self.run_b, self.studies = params, run_b, {s.id: s for s in studies}
        self.study_params = study_params or {}
        self.cache = cache

    def _pkey(self, sid: str) -> str:
        from ..studies.runner import P_STUDIES
        return PS.content_key(P_STUDIES, [self.ckey], [sid, self.study_params.get(sid)])

    def chunk_key(self, unit: Unit) -> tuple[str, str]:
        from ..studies.runner import P_STUDIES
        return P_STUDIES.name, self._pkey(unit.id)

    def load_chunk(self, unit: Unit, tier: Any) -> tuple[Any, str] | None:
        have = self.cache.get_results(self.ckey) or {}
        if unit.id in have:
            return have[unit.id], "ram"
        if tier is None:
            return None
        from ..studies.runner import P_STUDIES
        v = tier.get_json(P_STUDIES, self._pkey(unit.id))
        if v is PS.MISS:
            return None
        self.cache.put_result(self.ckey, unit.id, v)
        return v, "disk"

    def persist_chunk(self, value: Any) -> bool:
        return value.get("status") != "error"

    def compute(self, units: list[Unit]) -> list[Any]:
        from ..studies.context import RunContext
        from ..studies.runner import run_one
        ctx = self.cache.context(self.ckey, lambda: RunContext(self.run, self.ap, self.run_b))
        out = []
        for u in units:
            res = run_one(ctx, self.studies[u.id], self.study_params.get(u.id))
            self.cache.put_result(self.ckey, u.id, res)
            out.append(res)
        return out

    def merge(self, values: dict[str, Any], sources: dict[str, str]) -> Any:
        from ..studies.runner import export_document
        results = [values[u.id] for u in self.units]
        cached = sum(1 for u in self.units if sources.get(u.id) == "ram")
        doc = export_document(self.run, self.run_b, self.ap, self.ckey, results, cached,
                              time.perf_counter() - self.t_start)
        doc["persisted"] = sum(1 for u in self.units if sources.get(u.id) == "disk")
        return doc


# ------------------------------------------------------------------------------------------------ AEB surrogate


class AebSpec(Spec):
    """The AEB surrogate report of one run (aeb/report.py): one unit per sequence, merged into the run report. The key is the
    run signature, the GT mode, the profile (canonical parameters), the resolved expectations and the plugin identity; the
    result lives in the persistent cache only, never in the bundle."""
    kind = "aeb"

    def __init__(self, run: Run, params: Any, run_setting: Any = None, rules: list | None = None,
                 sidecar: Any = None, gt: str = "auto") -> None:
        from ..aeb import expectations as EX
        from ..aeb import report as RP
        self.seqs = list(run.seq_frames)
        self.aeb_params, self.run_setting, self.rules, self.sidecar, self.gt = params, run_setting, rules, sidecar, gt
        self.expects = RP.expectations_for(run, self.seqs, run_setting, rules, sidecar)
        key = PS.content_key(P_AEB, [run_signature(run), gt, AEB_PLUGIN],
                             [params.canonical(), EX.digest(self.expects)])
        super().__init__(run, P_AEB, key, [Unit(q, q, None) for q in self.seqs],
                         {"profile": params.name, "profile_key8": params.key8(), "gt": gt, "plugin": AEB_PLUGIN})

    def compute(self, units: list[Unit]) -> list[Any]:
        from ..aeb import report as RP
        from ..guard import pace
        from ..stages import stage
        out = []
        for u in units:
            pace(frames=f"aeb {u.id}")
            with stage("compute", f"aeb surrogate {u.id}"):
                out.append(RP.run_report(self.run, self.aeb_params, run_setting=self.run_setting, rules=self.rules,
                                         sidecar=self.sidecar, gt=self.gt, seqs=[str(u.seq)]))
        return out

    def merge(self, values: dict[str, Any], sources: dict[str, str]) -> Any:
        from ..aeb import report as RP
        return RP.merge_parts(self.run, self.aeb_params, [values[u.id] for u in self.units], self.seqs, self.gt,
                              run_signature(self.run))


class AebScreenSpec(Spec):
    """Screening: the AEB surrogate over several runs (one unit per run; a run that cannot be simulated is reported in
    ``errors``, not fatal). The result is :func:`aeb.screen.screen_document`."""
    kind = "aeb_screen"

    def __init__(self, store: Any, run_keys: list[str], params: Any, run_setting: Any = None, rules: list | None = None,
                 gt: str = "auto", expect_label: str = "", include_coarse: bool = False) -> None:
        from ..aeb import expectations as EX
        from ..aeb import report as RP
        self.store, self.run_keys = store, list(run_keys)
        self.aeb_params, self.run_setting, self.rules, self.gt, self.expect_label = params, run_setting, rules, gt, expect_label
        self.include_coarse = include_coarse
        runs = [store.get(k) for k in self.run_keys]
        ident = [[r.key, run_signature(r), EX.digest(RP.expectations_for(r, list(r.seq_frames), run_setting, rules))]
                 for r in runs]
        key = PS.content_key(P_AEB_SCREEN, [ident, gt, AEB_PLUGIN, include_coarse], [params.canonical()])
        super().__init__(None, P_AEB_SCREEN, key, [Unit(k, k, None) for k in self.run_keys],
                         {"runs": len(self.run_keys), "profile": params.name, "profile_key8": params.key8(), "gt": gt,
                          "plugin": AEB_PLUGIN}, runs=self.run_keys)

    def persist_chunk(self, value: Any) -> bool:
        return not (isinstance(value, dict) and "error" in value)

    def compute(self, units: list[Unit]) -> list[Any]:
        from ..aeb import report as RP
        from ..guard import pace
        from ..stages import stage
        out: list[Any] = []
        for u in units:
            pace(frames=f"aeb screen {u.id}")
            try:
                run = self.store.get(u.id)
                with stage("compute", f"aeb surrogate {u.id}"):
                    out.append(RP.run_report(run, self.aeb_params, run_setting=self.run_setting, rules=self.rules,
                                             gt=self.gt, run_signature=run_signature(run), include_coarse=self.include_coarse))
            except Exception as e:      # one malformed bundle (any error, e.g. a TypeError in the frames) must not stop the screening
                out.append({"run": u.id, "error": f"{type(e).__name__}: {e}"})
        return out

    def merge(self, values: dict[str, Any], sources: dict[str, str]) -> Any:
        from ..aeb import screen as SC
        vals = [values[u.id] for u in self.units]
        return SC.screen_document([v for v in vals if "error" not in v], [v for v in vals if "error" in v],
                                  profile={"name": self.aeb_params.name, "key8": self.aeb_params.key8(),
                                           "description": self.aeb_params.description, "label": self.aeb_params.label()},
                                  expect=self.expect_label, include_coarse=self.include_coarse)
