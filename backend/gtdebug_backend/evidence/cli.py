"""Command line interface (CI / Azure ML ready: no hard-coded paths, JSON output, dry-run, exit codes).

    py -3.13 -I -B backend\\gtdebug_backend\\evidence\\__main__.py <command> [options]
    (or, from backend/ without -I:  py -3.13 -B -m gtdebug_backend.evidence <command> ...)

Commands:
  materialize  --runs R [R ...] --dataset-version ID [--match SPEC ...] [--dry-run] [--force] [--hash-mode full|stat]
               [--store auto|duckdb|sqlite]
               [--signatures [--signature-threshold T]]   (+ fp_signature: FP trace signatures and clusters)
  list         list materialised dataset versions
  schema       [--dataset-version ID] [--markdown]      table/column/unit catalogue
  query        --dataset-version ID --sql SQL [--limit N] [--format table|json|csv]
  cohort-eval  --dataset-version ID --models M [M ...] [--where EXPR | --cohort ID] [--match-config ID]
               [--fp-mode auto|predicate|near_cohort|all] [--fp-where EXPR]
  forensics    --dataset-version ID --model M [--baseline B] [--match-config ID] [--fp-where EXPR]
  validate     --dataset-version ID                    schema + invariants check

Exit codes: 0 ok, 1 error, 2 usage, 3 conflict (immutable dataset version would change).
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys

from . import versions
from .analysis import EvidenceAnalysis
from .cohorts import CohortRepository
from .domain import ConflictError, EnrichmentParams, EvidenceError, ExtractionParams, MatchConfig, QueryEngine
from .materialize import MaterializeRequest, dataset_dir, list_datasets, materialize, read_manifest
from .schema import OPTIONAL_TABLES, DatasetSchema
from ..explain.similarity import DEFAULT_THRESHOLD
from .stores import has_store, open_query_engine

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def default_dirs() -> dict:
    return {"runs_dir": os.path.join(WS, "artifacts", "runs"), "evidence_dir": os.path.join(WS, "artifacts", "evidence")}


def engine(evidence_dir: str, dv: str, analysis: bool = False) -> QueryEngine:
    d = dataset_dir(evidence_dir, dv)
    if not has_store(d):
        raise EvidenceError(f"dataset version {dv!r} is not materialised (no evidence store in {d})")
    return open_query_engine(d, max_limit=5_000_000 if analysis else 50_000)


def _table(cols, rows, width=28) -> str:
    def cell(v):
        s = "NULL" if v is None else (f"{v:.4g}" if isinstance(v, float) else str(v))
        return s if len(s) <= width else s[:width - 1] + "~"
    w = [max([len(str(c))] + [len(cell(r[i])) for r in rows]) for i, c in enumerate(cols)]
    out = ["  ".join(str(c).ljust(w[i]) for i, c in enumerate(cols)), "  ".join("-" * x for x in w)]
    out += ["  ".join(cell(r[i]).ljust(w[i]) for i in range(len(cols))) for r in rows]
    return "\n".join(out)


def build_parser() -> argparse.ArgumentParser:
    d = default_dirs()
    ap = argparse.ArgumentParser(prog="gtdebug_backend.evidence", description="Evidence platform (query-first evaluation)")
    ap.add_argument("--evidence-dir", default=d["evidence_dir"], help="root of dataset versions (default artifacts/evidence)")
    ap.add_argument("--json", action="store_true", help="machine-readable JSON output")
    sub = ap.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("materialize", help="register a dataset version and materialise its evidence store")
    m.add_argument("--runs", nargs="+", required=True, help="run ids (under --runs-dir) or bundle directories")
    m.add_argument("--runs-dir", default=d["runs_dir"])
    m.add_argument("--dataset-version", required=True)
    m.add_argument("--match", action="append", default=None, metavar="SPEC",
                   help="match config 'dist=2,score=0.3,class_aware=1,strategy=greedy_center_bev' (repeatable)")
    m.add_argument("--dry-run", action="store_true", help="validate and show the stage plan; write nothing")
    m.add_argument("--force", action="store_true", help="rebuild the dataset version from scratch")
    m.add_argument("--hash-mode", choices=["full", "stat"], default="full")
    m.add_argument("--density-radius-m", type=float, default=ExtractionParams.density_radius_m)
    m.add_argument("--pred-evidence-min-score", type=float, default=ExtractionParams.pred_evidence_min_score)
    m.add_argument("--ghost-min-frames", type=int, default=EnrichmentParams.ghost_min_frames)
    m.add_argument("--persistent-min-frames", type=int, default=EnrichmentParams.persistent_min_frames)
    m.add_argument("--signatures", action="store_true",
                   help="also materialise fp_signature: FP backtrace signature + FP cluster per FP record (sig: stages)")
    m.add_argument("--signature-threshold", type=float, default=DEFAULT_THRESHOLD,
                   help="cluster merge threshold on the signature distance (features/fp_population.md)")
    m.add_argument("--store", choices=["auto", "duckdb", "sqlite"], default=None,
                   help="evidence store implementation (default $GTWB_EVIDENCE_STORE, else auto: duckdb if importable)")

    sub.add_parser("list", help="list dataset versions")
    s = sub.add_parser("schema", help="table/column catalogue")
    s.add_argument("--dataset-version")
    s.add_argument("--markdown", action="store_true")

    q = sub.add_parser("query", help="read-only SQL")
    q.add_argument("--dataset-version", required=True)
    q.add_argument("--sql", required=True)
    q.add_argument("--limit", type=int, default=200)
    q.add_argument("--format", choices=["table", "json", "csv"], default="table")

    c = sub.add_parser("cohort-eval", help="cohort x models x match config metrics")
    c.add_argument("--dataset-version", required=True)
    c.add_argument("--models", nargs="+", required=True)
    c.add_argument("--where")
    c.add_argument("--cohort")
    c.add_argument("--match-config")
    c.add_argument("--fp-mode", default="auto", choices=["auto", "predicate", "near_cohort", "all"])
    c.add_argument("--fp-where")

    f = sub.add_parser("forensics", help="FP forensics for one model")
    f.add_argument("--dataset-version", required=True)
    f.add_argument("--model", required=True)
    f.add_argument("--baseline")
    f.add_argument("--match-config")
    f.add_argument("--fp-where")
    f.add_argument("--top", type=int, default=5)

    v = sub.add_parser("validate", help="check schema and invariants of a dataset version")
    v.add_argument("--dataset-version", required=True)
    return ap


def validate(evidence_dir: str, dv: str) -> dict:
    """Schema and invariant checks (used by CI and the tests)."""
    man = read_manifest(evidence_dir, dv)
    q = engine(evidence_dir, dv, analysis=True)
    problems = []
    schema = DatasetSchema(man["gt"]["camera_ids"])
    have = {t["name"]: t for t in q.tables()}
    for t in schema.tables():
        if t.name not in have:
            if t.name not in OPTIONAL_TABLES:
                problems.append(f"missing {t.kind} {t.name}")
            continue
        cols = [c["name"] for c in have[t.name]["columns"]]
        if cols != [c.name for c in t.columns]:
            problems.append(f"{t.name}: columns differ from schema")
    one = lambda sql: q.execute(sql, limit=1).rows[0][0]  # noqa: E731
    checks = {
        "every non-ignored GT has one TP/FN record per (model, config) on covered frames": one(
            "SELECT COUNT(*) FROM (SELECT o.obj_key, mc.match_config_id, mf.model_id FROM object_state o "
            "JOIN model_frame mf ON mf.seq_id = o.seq_id AND mf.frame_index = o.frame_index "
            "JOIN (SELECT DISTINCT model_id, match_config_id FROM evaluation_record) mc ON mc.model_id = mf.model_id "
            "WHERE o.ignore = 0 AND (SELECT COUNT(*) FROM evaluation_record e WHERE e.obj_key = o.obj_key "
            "AND e.model_id = mf.model_id AND e.match_config_id = mc.match_config_id AND e.status IN ('TP','FN')) <> 1)"),
        "every FP record has one fp_forensics row": one(
            "SELECT COUNT(*) FROM evaluation_record e LEFT JOIN fp_forensics f ON f.eval_key = e.eval_key "
            "WHERE e.status = 'FP' AND f.eval_key IS NULL"),
        "evaluation TP/FP counts equal match counts": one(
            "SELECT COUNT(*) FROM (SELECT match_config_id, model_id, status, COUNT(*) n FROM match "
            "WHERE status IN ('TP','FP') GROUP BY 1,2,3) m LEFT JOIN (SELECT match_config_id, model_id, status, COUNT(*) n "
            "FROM evaluation_record WHERE status IN ('TP','FP') GROUP BY 1,2,3) e USING (match_config_id, model_id, status) "
            "WHERE e.n IS NULL OR e.n <> m.n"),
        "fp_forensics categories are known": one(
            "SELECT COUNT(*) FROM fp_forensics WHERE category NOT IN ('instantaneous','persistent','ghost_track','duplicate')"),
    }
    if "fp_signature" in have:
        checks["every fp_signature row references an FP record of its model and config"] = one(
            "SELECT COUNT(*) FROM fp_signature s LEFT JOIN evaluation_record e ON e.eval_key = s.eval_key "
            "AND e.model_id = s.model_id AND e.match_config_id = s.match_config_id AND e.status = 'FP' "
            "WHERE e.eval_key IS NULL")
    for k, n in checks.items():
        if n:
            problems.append(f"{k}: {n} violation(s)")
    return {"dataset_version": dv, "ok": not problems, "problems": problems, "checks": list(checks),
            "versions": man.get("versions"), "tables": man.get("tables")}


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    out = sys.stdout

    def emit(obj, text=None):
        if args.json or text is None:
            out.write(json.dumps(obj, indent=1, sort_keys=False, default=str) + "\n")
        else:
            out.write(text + "\n")

    try:
        if args.cmd == "materialize":
            cfgs = [MatchConfig.parse(s) for s in args.match] if args.match else [MatchConfig()]
            req = MaterializeRequest(
                runs=args.runs, dataset_version=args.dataset_version, evidence_dir=args.evidence_dir,
                runs_dir=args.runs_dir, match_configs=cfgs, dry_run=args.dry_run, force=args.force,
                hash_mode=args.hash_mode,
                extraction=ExtractionParams(density_radius_m=args.density_radius_m,
                                            pred_evidence_min_score=args.pred_evidence_min_score),
                enrichment=EnrichmentParams(ghost_min_frames=args.ghost_min_frames,
                                            persistent_min_frames=args.persistent_min_frames),
                signatures=args.signatures, signature_threshold=args.signature_threshold, store=args.store)
            rep = materialize(req, None if args.json else (lambda s: print("  " + s, file=sys.stderr)))
            lines = [f"dataset version {rep['dataset_version']}{' (dry run)' if rep['dry_run'] else ''}: {rep['db']}"]
            for s in rep["stages"]:
                lines.append(f"  {s['status']:<14} {s['stage']}" + (f"  rows={s['rows']}" if s.get("rows") else ""))
            if not rep["dry_run"]:
                lines.append(f"  computed {rep['computed_stages']} stage(s) in {rep['elapsed_s']} s; tables: {rep['tables']}")
            emit(rep, "\n".join(lines))
        elif args.cmd == "list":
            ds = list_datasets(args.evidence_dir)
            emit(ds, "\n".join(f"{d['dataset_version']}: models={d.get('models')} configs={d.get('match_configs')} "
                               f"frames={d.get('num_frames')}" for d in ds) or "(no dataset versions)")
        elif args.cmd == "schema":
            cams = read_manifest(args.evidence_dir, args.dataset_version)["gt"]["camera_ids"] if args.dataset_version else []
            sch = DatasetSchema(cams)
            emit({"versions": versions(), "tables": sch.describe()}, sch.markdown() if args.markdown else None)
        elif args.cmd == "query":
            res = engine(args.evidence_dir, args.dataset_version).execute(args.sql, limit=args.limit)
            if args.format == "csv" and not args.json:
                buf = io.StringIO()
                w = csv.writer(buf)
                w.writerow(res.columns)
                w.writerows(res.rows)
                emit(None, buf.getvalue().rstrip("\n"))
            else:
                emit(res.to_json(), None if args.format == "json" else
                     _table(res.columns, res.rows) + (f"\n({len(res.rows)} rows{', truncated' if res.truncated else ''})"))
        elif args.cmd == "cohort-eval":
            where, fp_where = args.where, args.fp_where
            if args.cohort:
                c = CohortRepository(dataset_dir(args.evidence_dir, args.dataset_version), args.dataset_version).get(args.cohort)
                where, fp_where = c.where, fp_where or c.fp_where
            a = EvidenceAnalysis(engine(args.evidence_dir, args.dataset_version, analysis=True))
            r = a.cohort_eval(where, args.models, args.match_config, args.fp_mode, fp_where)
            lines = [f"cohort: {r['where']}  population={r['population']['size']} GT boxes in {r['population']['frames']} "
                     f"frames  sha256={r['population']['sha256'][:12]}  FPs: {r['fp_mode_resolved']} ({r['fp_note']})"]
            for m in r["models"]:
                lines.append(f"  {m['model_id']}: recall {m['recall']} {m['recall_ci95']}  precision {m['precision']} "
                             f"{m['precision_ci95']}  tp={m['tp']} fn={m['fn']} fp={m['fp']}  loc_err mean "
                             f"{m['loc_err_m']['mean']} m  tracks MT/PT/ML {m['tracking']['mostly_tracked']}/"
                             f"{m['tracking']['partially_tracked']}/{m['tracking']['mostly_lost']}  fp_categories {m['fp_categories']}")
            for c in r["comparisons"]:
                lines.append(f"  {c['candidate']} vs {c['baseline']}: recall delta {c['recall_delta']}  "
                             f"discordant {c['baseline_only_tp']}/{c['candidate_only_tp']}  McNemar p={c['mcnemar_p']}")
            emit(r, "\n".join(lines))
        elif args.cmd == "forensics":
            a = EvidenceAnalysis(engine(args.evidence_dir, args.dataset_version, analysis=True))
            r = a.forensics(args.model, args.match_config, args.fp_where, args.baseline, args.top)
            lines = [f"{r['model_id']}: {r['total_fp']} FPs  categories {r['categories']}", "  top concentrations:"]
            for b in r["concentrations"]["top"][:8]:
                lines.append(f"    {b['feature']} {b['bin']}: fp={b['fp']}/{b['n']} rate={b['fp_rate']} lift={b['lift']}")
            lines.append("  cases:")
            for cs in r["cases"]:
                lines.append(f"    {cs['kind']:<20} {cs['seq_id']}/{cs['frame_index']} det {cs['det_id']}  {cs['why']}  {cs['link']}")
            emit(r, "\n".join(lines))
        elif args.cmd == "validate":
            r = validate(args.evidence_dir, args.dataset_version)
            emit(r, ("OK" if r["ok"] else "FAILED") + "".join(f"\n  {p}" for p in r["problems"]))
            return 0 if r["ok"] else 1
        return 0
    except ConflictError as e:
        print(f"conflict: {e.message}", file=sys.stderr)
        return 3
    except EvidenceError as e:
        print(f"error: {e.message}", file=sys.stderr)
        return 1
