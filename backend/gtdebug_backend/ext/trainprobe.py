"""Training timeline extension (W27): probe bundles of a training run on the training step axis.

Routes (GET, JSON; ``task`` defaults to the run's first task; ``dist_thr`` / ``score_thr`` as everywhere):
    /api/x/trainprobe/runs                                     training runs (index or manifest ``training`` blocks)
    /api/x/trainprobe/runs/<id>                                steps (bundle run keys, trigger, checkpoint, cost), meta
    /api/x/trainprobe/runs/<id>/timeline                       per-step summaries (metric-over-steps series)
    /api/x/trainprobe/runs/<id>/steps/<step>                   one step: summary + per-frame GT / FP records
    /api/x/trainprobe/runs/<id>/objects?kind=tracks|fp&sort=&category=&limit=
                                                               per-object evolution (GT tracks, FP sites)
    /api/x/trainprobe/runs/<id>/events                         learned / never / forgotten / FP appeared / gone
    /api/x/trainprobe/runs/<id>/diff?a=<step>&b=<step>         step vs step (metrics, objects, FP sites)
    /api/x/trainprobe/runs/<id>/trace_diff?a=&b=&seq=&frame=&gt=|det=|slot=[&b_det=&radius=]
                                                               W21 trace diff of one object, bundle(a) vs bundle(b)
    /api/x/trainprobe/runs/<id>/losses?max_points=             the linked Training & Loss log on the same step axis
    /api/x/trainprobe/runs/<id>/batch[/<step>]                 training-batch snapshots (what the loss saw)

Discovery reads ``<runs_dir>/_trainprobe/<id>/index.json`` and run manifests; results are cached (registered,
bounded) and invalidated by manifest / index mtimes.
"""
from __future__ import annotations

import json
import os
import re

from ..analysis import params_from_query
from ..store import BadRequest, NotFound, safe_join
from ..trainprobe import aggregate as AG
from ..trainprobe import diff as DF
from ..trainprobe import discovery as DS
from ..trainprobe import objects as OB

NAME = "trainprobe"
DESCRIPTION = "Training timeline: probe bundles over training steps, per-object evolution, events, step diff"
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,127}$")
CATEGORIES = ("early", "mid", "late", "never", "flicker", "forgotten", "unseen")
SITE_CATEGORIES = ("persistent", "resolved", "appeared_mid", "new")


def _state(app) -> dict:
    st = app.ext_state.setdefault(NAME, {"discovery": {}, "steps": {}, "objects": {}})
    if "_reg" not in st:
        from ..resources.registry import MappingCache
        st["_reg"] = {"discovery": MappingCache("trainprobe.discovery", st["discovery"], max_items=2),
                      "steps": MappingCache("trainprobe.steps", st["steps"], max_items=256),
                      "objects": MappingCache("trainprobe.objects", st["objects"], max_items=16)}
    return st


def _q(query: dict, key: str, default=None):
    v = (query or {}).get(key)
    if isinstance(v, (list, tuple)):
        v = v[-1] if v else None
    return default if v in (None, "") else v


def _int(v, name: str, default=None):
    if v in (None, ""):
        return default
    try:
        return int(v)
    except (TypeError, ValueError):
        raise BadRequest(f"{name} must be an integer, got {v!r}") from None


def runs(app) -> dict[str, DS.TrainingRun]:
    st = _state(app)
    sig = DS.signature(app.store)
    hit = st["discovery"].get("all")
    if hit and hit[0] == sig:
        return hit[1]
    found = DS.discover(app.store)
    st["discovery"]["all"] = (sig, found)
    st["_reg"]["discovery"].added("all")
    return found


def _run(app, rid: str) -> DS.TrainingRun:
    if not _ID_RE.match(rid or ""):
        raise BadRequest(f"invalid training run id {rid!r}")
    r = runs(app).get(rid)
    if r is None:
        raise NotFound(f"no training run {rid!r} (no _trainprobe index and no manifest with training.training_run_id)")
    return r


def _task(tr: DS.TrainingRun, query: dict) -> str:
    t = _q(query, "task") or (tr.tasks[0] if tr.tasks else None)
    if t not in tr.tasks:
        raise BadRequest(f"task {t!r} not in {tr.tasks}")
    return str(t)


def step_result(app, tr: DS.TrainingRun, step: int, task: str, p) -> dict:
    key = tr.run_key(step, task)
    run = app.store.get(key)
    ck = (key, run.mtime, p.key())
    st = _state(app)
    hit = st["steps"].get(ck)
    if hit is None:
        hit = AG.step_summary(run, p)
        st["steps"][ck] = hit
        st["_reg"]["steps"].added(ck)
    return hit


def step_unit(path: str, key: str, p) -> dict:
    """Process-pool unit (W31): the summary of one probe step's bundle."""
    from ..parallel import worker_run
    return AG.step_summary(worker_run(path, key), p)


def _all_steps(app, tr: DS.TrainingRun, task: str, p) -> list[tuple[int, dict]]:
    """Per-step summaries; steps not in the RAM cache are computed on the process pool (W31, one unit per step;
    min(server.process_workers, studies.workers) workers, serial on the light tier)."""
    from .. import parallel
    steps = [s.step for s in tr.steps if task in s.bundles]
    w = parallel.workers_for("studies.workers")
    if w > 1:
        st = _state(app)
        todo = []
        for step in steps:
            k = tr.run_key(step, task)
            run = app.store.get(k)
            ck = (k, run.mtime, p.key())
            if st["steps"].get(ck) is None:
                todo.append((ck, run))
        if len(todo) > 1:
            res = parallel.map_units(step_unit, [(run.path, run.key, p) for _, run in todo], workers=w,
                                     label="trainprobe steps", est_mb=512)
            for (ck, _run), hit in zip(todo, res, strict=True):
                st["steps"][ck] = hit
                st["_reg"]["steps"].added(ck)
    return [(step, step_result(app, tr, step, task, p)) for step in steps]


def _objects(app, tr: DS.TrainingRun, task: str, p) -> dict:
    steps = _all_steps(app, tr, task, p)
    ck = (tr.id, task, p.key(), tuple((s, r["run"]) for s, r in steps), tuple(id(r) for _, r in steps))
    st = _state(app)
    hit = st["objects"].get(ck)
    if hit is None:
        keys = {s.step: s.bundles[task] for s in tr.steps if task in s.bundles}
        classes = app.store.get(steps[0][1]["run"]).classes if steps else []
        trows = OB.tracks(steps, keys, classes)
        srows, sinfo = OB.fp_sites(steps, keys, classes)
        hit = {"tracks": trows, "sites": srows, "sites_info": sinfo,
               "events": OB.events(trows, srows, [s for s, _ in steps]), "steps": [s for s, _ in steps]}
        st["objects"][ck] = hit
        st["_reg"]["objects"].added(ck)
    return hit


SORTS = {
    "learned_late": lambda x: (x.get("learned_step") is None, -(x.get("learned_step") or 0), x["key"]),
    "never": lambda x: (x["category"] != "never", -(x.get("frames") or 0), x["key"]),
    "flicker": lambda x: (-(x.get("crossings") or 0), x["key"]),
    "final_recall": lambda x: (x.get("final_recall") if x.get("final_recall") is not None else 2, x["key"]),
    "key": lambda x: x["key"],
}


def info(app, tr: DS.TrainingRun) -> dict:
    return {**tr.summary(), "steps": [s.as_dict() for s in tr.steps], "meta": tr.meta,
            "failures": tr.failures[-20:], "removed": tr.removed[-50:], "batch": tr.batch_snapshots}


def losses(app, tr: DS.TrainingRun, query: dict) -> dict:
    from . import training as TRX

    name = str(tr.meta.get("training_log") or tr.id)
    try:
        log = TRX._get_log(app, name)
    except (NotFound, BadRequest) as e:
        return {"log": None, "wanted": name, "reason": str(getattr(e, "message", e))}
    cl = log.classification
    cols = [c for c in list((cl.get("totals") or {}).values()) + list(cl.get("lr") or []) if c in log.cols]
    res = TRX.series(app, name, {"cols": ",".join(cols), "max_points": _q(query, "max_points", "800")})
    res["totals"] = cl.get("totals") or {}
    res["lr"] = cl.get("lr") or []
    res["probe_steps"] = [s.step for s in tr.steps]
    return res


def batch(app, tr: DS.TrainingRun, step: int | None) -> dict:
    if step is None:
        return {"training_run_id": tr.id, "snapshots": tr.batch_snapshots}
    snap = next((b for b in tr.batch_snapshots if int(b.get("step", -1)) == step), None)
    if snap is None or not tr.index_path:
        raise NotFound(f"no batch snapshot at step {step}")
    path = safe_join(os.path.dirname(tr.index_path), str(snap["path"]))
    if not os.path.isfile(path):
        raise NotFound(f"batch snapshot file missing: {snap['path']}")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def handle(app, method: str, parts: list[str], query: dict, body: bytes | None):
    if method not in ("GET", "HEAD"):
        raise BadRequest(f"{method} not allowed on /api/x/trainprobe")
    if not parts or parts == [""]:
        return {"name": NAME, "description": DESCRIPTION,
                "routes": ["runs", "runs/<id>", "runs/<id>/timeline", "runs/<id>/steps/<step>", "runs/<id>/objects",
                           "runs/<id>/events", "runs/<id>/diff", "runs/<id>/trace_diff", "runs/<id>/losses",
                           "runs/<id>/batch"]}
    if parts[0] != "runs":
        raise NotFound(f"unknown route /api/x/trainprobe/{'/'.join(parts)}")
    if len(parts) == 1:
        return {"runs": [r.summary() for r in runs(app).values()], "runs_dir": app.store.runs_dir}
    tr = _run(app, parts[1])
    if len(parts) == 2:
        return info(app, tr)
    what = parts[2]
    p = params_from_query(query)
    if what == "losses":
        return losses(app, tr, query)
    if what == "batch":
        return batch(app, tr, _int(parts[3], "step") if len(parts) > 3 else None)
    task = _task(tr, query)
    if what == "timeline":
        rows = []
        for s in tr.steps:
            if task not in s.bundles:
                continue
            res = step_result(app, tr, s.step, task, p)
            rows.append({**s.as_dict(), "run": s.bundles[task], "summary": res["summary"]})
        return {"training_run_id": tr.id, "task": task, "params": {"dist_thr": p.dist_thr, "score_thr": p.score_thr},
                "steps": rows, "classes": app.store.get(rows[0]["run"]).classes if rows else []}
    if what == "steps" and len(parts) == 4:
        step = _int(parts[3], "step")
        if not isinstance(step, int):
            raise BadRequest("step must be an integer")
        res = step_result(app, tr, step, task, p)
        return {"training_run_id": tr.id, "task": task, "step": step, **res}
    if what == "objects":
        ob = _objects(app, tr, task, p)
        kind = _q(query, "kind", "tracks")
        limit = max(1, min(5000, int(_int(_q(query, "limit"), "limit", 500) or 500)))
        if kind == "tracks":
            rows = ob["tracks"]
            cat = _q(query, "category")
            if cat:
                if cat not in CATEGORIES:
                    raise BadRequest(f"category must be one of {CATEGORIES}")
                rows = [x for x in rows if x["category"] == cat]
            sort = _q(query, "sort", "learned_late")
            if sort not in SORTS:
                raise BadRequest(f"sort must be one of {sorted(SORTS)}")
            rows = sorted(rows, key=SORTS[sort])
            counts: dict[str, int] = {}
            for x in ob["tracks"]:
                counts[x["category"]] = counts.get(x["category"], 0) + 1
            return {"kind": kind, "steps": ob["steps"], "n": len(rows), "counts": counts, "rows": rows[:limit]}
        if kind == "fp":
            rows = ob["sites"]
            cat = _q(query, "category")
            if cat:
                if cat not in SITE_CATEGORIES:
                    raise BadRequest(f"category must be one of {SITE_CATEGORIES}")
                rows = [x for x in rows if x["category"] == cat]
            if _q(query, "notable", "1") not in ("0", "false"):
                rows = [x for x in rows if x["notable"]]
            return {"kind": kind, "steps": ob["steps"], "n": len(rows), "info": ob["sites_info"], "rows": rows[:limit]}
        raise BadRequest("kind must be tracks or fp")
    if what == "events":
        ob = _objects(app, tr, task, p)
        return {"training_run_id": tr.id, "task": task, "steps": ob["steps"], "events": ob["events"]}
    if what == "diff":
        a, b = _int(_q(query, "a"), "a"), _int(_q(query, "b"), "b")
        if not isinstance(a, int) or not isinstance(b, int):
            raise BadRequest("a and b (probe steps) are required")
        ra, rb = step_result(app, tr, a, task, p), step_result(app, tr, b, task, p)
        ob = _objects(app, tr, task, p)
        return {"training_run_id": tr.id, "task": task,
                **DF.step_diff(a, b, ra["summary"], rb["summary"], ob["tracks"], ob["sites"], ra["run"], rb["run"])}
    if what == "trace_diff":
        a, b = _int(_q(query, "a"), "a"), _int(_q(query, "b"), "b")
        seq, frame = _q(query, "seq"), _int(_q(query, "frame"), "frame")
        if not isinstance(a, int) or not isinstance(b, int) or not seq or not isinstance(frame, int):
            raise BadRequest("a, b (probe steps), seq and frame are required")
        det, gt, slot = _int(_q(query, "det"), "det"), _int(_q(query, "gt"), "gt"), _int(_q(query, "slot"), "slot")
        if det is None and gt is None and slot is None:
            raise BadRequest("one of det, gt, slot is required")
        radius = _q(query, "radius")
        try:
            radius = float(radius) if radius is not None else None
        except ValueError:
            raise BadRequest(f"radius must be a number, got {radius!r}") from None
        run_a, run_b = app.store.get(tr.run_key(a, task)), app.store.get(tr.run_key(b, task))
        out = DF.trace(run_a, run_b, str(seq), frame, p, det=det, gt=gt, slot=slot,
                       b_det=_int(_q(query, "b_det"), "b_det"), radius=radius, workspace_root=app.workspace_root)
        return {"training_run_id": tr.id, "step_a": a, "step_b": b, **out}
    raise NotFound(f"unknown route /api/x/trainprobe/{'/'.join(parts)}")
