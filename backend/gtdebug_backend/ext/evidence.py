"""Extension 'evidence': query-first evaluation over materialised evidence stores (backend/gtdebug_backend/evidence/).

Routes (under /api/x/evidence; JSON):
  GET    /                                         {versions, evidence_dir, datasets}
  GET    /datasets                                 dataset versions (artifacts/evidence/<dv>/manifest.json)
  GET    /datasets/{dv}                            manifest
  GET    /datasets/{dv}/schema                     tables/views with columns, units, descriptions, row counts
  GET    /datasets/{dv}/models                     model table
  GET    /datasets/{dv}/match-configs              match_config table
  POST   /datasets/{dv}/query                      {sql, limit?, timeout_s?} -> {columns, rows, truncated, ...}  read-only
  GET    /datasets/{dv}/cohorts                    saved cohorts
  GET    /datasets/{dv}/cohorts/{id}               one cohort
  PUT    /datasets/{dv}/cohorts/{id}               {title?, where, fp_where?, description?} -> cohort (population size/hash)
  DELETE /datasets/{dv}/cohorts/{id}
  POST   /datasets/{dv}/cohort-eval                {where? | cohort_id?, models: [..], match_config_id?, fp_mode?,
                                                   fp_where?, fp_radius_m?, exclude_ignore_region_fps?}
  POST   /datasets/{dv}/forensics                  {model_id, match_config_id?, fp_where?, baseline_model_id?, top_n?}
  GET    /examples                                 example queries
  POST   /materialize                              {runs: [run ids], dataset_version, match_configs?: [spec|{..}], dry_run?, force?,
                                                   signatures?}  (signatures: also fp_signature, FP trace signatures + clusters)
"""
from __future__ import annotations

import json
import os

from ..store import BadRequest, NotFound, StoreError
from ..evidence import versions
from ..evidence.analysis import EvidenceAnalysis
from ..evidence.cohorts import CohortRepository
from ..evidence.domain import EvidenceError, MatchConfig, QueryEngine, check_dataset_version
from ..evidence.examples import EXAMPLES
from ..evidence.materialize import MaterializeRequest, dataset_dir, list_datasets, materialize, read_manifest
from ..evidence.schema import DatasetSchema
from ..evidence.stores import has_store, open_query_engine

NAME = "evidence"
DESCRIPTION = "Evidence platform: read-only SQL over scene/frame/object/track state and evaluation records, cohorts, FP forensics"


def _evidence_dir(app) -> str:
    st = app.ext_state.setdefault(NAME, {})
    return st.get("evidence_dir") or os.path.join(app.workspace_root, "artifacts", "evidence")


def _body(body: bytes | None) -> dict:
    if not body:
        return {}
    try:
        d = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise BadRequest(f"body is not valid JSON: {e}")
    if not isinstance(d, dict):
        raise BadRequest("body must be a JSON object")
    return d


def _err(e: EvidenceError) -> StoreError:
    err = StoreError(e.message, e.details)
    err.status, err.code = e.status, e.code
    return err


def _engine(app, dv: str, analysis: bool = False) -> QueryEngine:
    ddir = dataset_dir(_evidence_dir(app), dv)
    if not has_store(ddir):
        raise NotFound(f"dataset version {dv!r} is not materialised")
    return open_query_engine(ddir, max_limit=5_000_000 if analysis else 50_000)


def handle(app, method: str, parts: list[str], query: dict, body: bytes | None):
    try:
        return _handle(app, method, parts, query, body)
    except EvidenceError as e:
        raise _err(e)


def _handle(app, method, parts, query, body):
    ed = _evidence_dir(app)
    if not parts:
        _only(method, "GET")
        return {"versions": versions(), "evidence_dir": ed, "datasets": list_datasets(ed)}
    if parts == ["examples"]:
        _only(method, "GET")
        return {"examples": EXAMPLES}
    if parts == ["materialize"]:
        _only(method, "POST")
        b = _body(body)
        runs = b.get("runs")
        if not isinstance(runs, list) or not runs or not all(isinstance(r, str) for r in runs):
            raise BadRequest("runs: expected a non-empty list of run ids")
        for r in runs:
            app.store.get(r)  # only runs known to this server (no arbitrary paths over HTTP)
        cfgs = []
        for c in b.get("match_configs") or []:
            cfgs.append(MatchConfig.parse(c) if isinstance(c, str) else MatchConfig.from_dict(c))
        req = MaterializeRequest(runs=runs, dataset_version=check_dataset_version(b.get("dataset_version") or ""),
                                 evidence_dir=ed, runs_dir=app.store.runs_dir, match_configs=cfgs or [MatchConfig()],
                                 dry_run=bool(b.get("dry_run")), force=bool(b.get("force")),
                                 signatures=bool(b.get("signatures")), workspace_root=app.workspace_root)
        return materialize(req)
    if parts == ["datasets"]:
        _only(method, "GET")
        return list_datasets(ed)
    if parts[0] != "datasets" or len(parts) < 2:
        raise NotFound(f"no evidence route /{'/'.join(parts)}")
    dv = check_dataset_version(parts[1])
    rest = parts[2:]
    if not rest:
        _only(method, "GET")
        return read_manifest(ed, dv)
    if rest == ["schema"]:
        _only(method, "GET")
        man = read_manifest(ed, dv)
        sch = DatasetSchema(man["gt"]["camera_ids"])
        counts = {t["name"]: t["rows"] for t in _engine(app, dv).tables()}
        tables = sch.describe()
        for t in tables:
            t["rows"] = counts.get(t["name"])
        return {"dataset_version": dv, "versions": man.get("versions"), "tables": tables}
    if rest == ["models"]:
        _only(method, "GET")
        return EvidenceAnalysis(_engine(app, dv)).models()
    if rest == ["match-configs"]:
        _only(method, "GET")
        return EvidenceAnalysis(_engine(app, dv)).match_configs()
    if rest == ["query"]:
        _only(method, "POST")
        b = _body(body)
        res = _engine(app, dv).execute(b.get("sql") or "", b.get("params") or (), limit=b.get("limit"),
                                       timeout_s=b.get("timeout_s"))
        return res.to_json()
    if rest[0] == "cohorts":
        repo = CohortRepository(dataset_dir(ed, dv), dv)
        if len(rest) == 1:
            _only(method, "GET")
            return repo.list()
        if len(rest) != 2:
            raise NotFound("no such cohorts route")
        if method in ("GET", "HEAD"):
            return repo.get(rest[1]).to_json()
        if method == "PUT":
            return repo.put(rest[1], _body(body), _engine(app, dv, analysis=True)).to_json()
        if method == "DELETE":
            return repo.delete(rest[1])
        raise BadRequest(f"{method} not allowed on cohorts/{{id}}")
    if rest == ["cohort-eval"]:
        _only(method, "POST")
        b = _body(body)
        where, fp_where = b.get("where"), b.get("fp_where")
        cohort = None
        if b.get("cohort_id"):
            cohort = CohortRepository(dataset_dir(ed, dv), dv).get(b["cohort_id"])
            where, fp_where = cohort.where, fp_where or cohort.fp_where
        models = b.get("models")
        if isinstance(models, str):
            models = [models]
        if not isinstance(models, list) or not models:
            raise BadRequest("models: expected a non-empty list of model ids")
        r = EvidenceAnalysis(_engine(app, dv, analysis=True)).cohort_eval(
            where, models, b.get("match_config_id"), b.get("fp_mode") or "auto", fp_where,
            b.get("fp_radius_m"), bool(b.get("exclude_ignore_region_fps", True)))
        r["dataset_version"] = dv
        r["cohort"] = cohort.to_json() if cohort else None
        return r
    if rest == ["forensics"]:
        _only(method, "POST")
        b = _body(body)
        if not isinstance(b.get("model_id"), str):
            raise BadRequest("model_id: expected a string")
        r = EvidenceAnalysis(_engine(app, dv, analysis=True)).forensics(
            b["model_id"], b.get("match_config_id"), b.get("fp_where"), b.get("baseline_model_id"),
            int(b.get("top_n") or 8), int(b.get("min_support") or 3))
        r["dataset_version"] = dv
        return r
    raise NotFound(f"no evidence route /{'/'.join(parts)}")


def _only(method: str, *allowed: str) -> None:
    ok = set(allowed) | ({"HEAD"} if "GET" in allowed else set())
    if method not in ok:
        raise BadRequest(f"{method} not allowed here (use {'/'.join(allowed)})")
