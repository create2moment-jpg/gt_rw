"""Saved cohorts: logical datasets = predicate + dataset version, stored as JSON next to the evidence store
(`artifacts/evidence/<dataset_version>/cohorts/<id>.json`), never copies of data (brief §10)."""
from __future__ import annotations

import hashlib
import json
import os

from .analysis import check_predicate
from .domain import COHORT_ID_RE, CohortDefinition, EvidenceError, NotFoundError, QueryEngine
from .stores import utcnow

MAX_COHORT_BYTES = 64 * 1024


class CohortRepository:
    def __init__(self, dataset_dir: str, dataset_version: str):
        self.dir = os.path.join(dataset_dir, "cohorts")
        self.dv = dataset_version

    def _path(self, cid: str) -> str:
        if not isinstance(cid, str) or not COHORT_ID_RE.match(cid):
            raise EvidenceError(f"invalid cohort id {cid!r} (allowed: {COHORT_ID_RE.pattern})")
        return os.path.join(self.dir, cid + ".json")

    def list(self) -> list[dict]:
        if not os.path.isdir(self.dir):
            return []
        out = []
        for name in sorted(os.listdir(self.dir)):
            if not name.endswith(".json"):
                continue
            try:
                out.append(self.get(name[:-5]).to_json())
            except (EvidenceError, ValueError, KeyError, OSError):
                continue
        return out

    def get(self, cid: str) -> CohortDefinition:
        p = self._path(cid)
        if not os.path.isfile(p):
            raise NotFoundError(f"no cohort {cid!r} in dataset version {self.dv!r}")
        with open(p, "r", encoding="utf-8") as f:
            return CohortDefinition.from_json(json.load(f))

    def put(self, cid: str, body: dict, q: QueryEngine) -> CohortDefinition:
        self._path(cid)
        if not isinstance(body, dict):
            raise EvidenceError("cohort body must be a JSON object")
        where = check_predicate(body.get("where"))
        fp_where = body.get("fp_where")
        if fp_where is not None and str(fp_where).strip():
            fp_where = check_predicate(fp_where, "fp_where")
            q.execute(f"SELECT COUNT(*) FROM pred_as_object WHERE ({fp_where})", limit=1)
        else:
            fp_where = None
        res = q.execute(f"SELECT obj_key FROM object_state WHERE ignore = 0 AND ({where}) ORDER BY obj_key",
                        limit=getattr(q, "max_limit", 50000))
        keys = [r[0] for r in res.rows]
        c = CohortDefinition(id=cid, dataset_version=self.dv, where=where, title=str(body.get("title") or cid)[:200],
                             description=str(body.get("description") or "")[:4000], fp_where=fp_where,
                             created=utcnow(), population_size=len(keys) if not res.truncated else None,
                             population_sha256=hashlib.sha256(",".join(map(str, keys)).encode()).hexdigest()
                             if not res.truncated else None,
                             extra={k: body[k] for k in ("models", "match_config_id", "fp_mode") if k in body})
        data = json.dumps(c.to_json(), indent=1, sort_keys=True)
        if len(data) > MAX_COHORT_BYTES:
            raise EvidenceError("cohort definition too large")
        os.makedirs(self.dir, exist_ok=True)
        tmp = self._path(cid) + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(data + "\n")
        os.replace(tmp, self._path(cid))
        return c

    def delete(self, cid: str) -> dict:
        p = self._path(cid)
        if not os.path.isfile(p):
            raise NotFoundError(f"no cohort {cid!r}")
        os.remove(p)
        return {"ok": True, "id": cid}
