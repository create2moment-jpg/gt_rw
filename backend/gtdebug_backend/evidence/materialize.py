"""Materialisation pipeline: register a dataset version and build its evidence store once (brief §10, §12, §15).

Stages and their content/version cache keys (stage_cache table):
- ``dataset``: scene/frame/object/track state. Key = scene hashes of every frame (GT, ego pose, cameras,
  sensor tensors) + extractor/schema versions + extraction params. Immutable per dataset version: a different
  key for an existing version is refused (409) unless --force rebuilds it.
- ``pred:<model>``: model + predictions + frame coverage. Key = dataset key + bundle content hash + extractor version.
- ``eval:<model>:<match_config>``: match + evaluation_record + fp_forensics. Key = pred key + match config +
  matcher/evaluator/enrichment versions and params.
- ``sig:<model>:<match_config>`` (only with ``signatures``/--signatures): fp_signature = the FP backtrace signature
  and FP cluster of every FP record. Key = eval key + explain SIGNATURE_VERSION + SIGNATURE_STAGE_VERSION + cluster
  parameters. Recomputing an evaluation stage deletes its signatures (they reference its eval keys).
A stage whose key is unchanged is not recomputed (no re-matching, no re-extraction). Bundles added later must
show exactly the dataset's scene for every frame they cover (scene hash check), so all models are evaluated
against one GT.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

from . import MANIFEST_SCHEMA, SIGNATURE_STAGE_VERSION, versions
from ..explain.signature import SIGNATURE_VERSION, batch_signatures
from ..explain.similarity import DEFAULT_THRESHOLD, DEFAULT_WEIGHTS, cluster, summarize_clusters
from ..hypotheses import Params
from .dataset import BundleDatasetAdapter, RunBundle
from .domain import (ConflictError, EnrichmentParams, EvidenceError, ExtractionParams, MatchConfig, NotFoundError,
                     check_dataset_version, fingerprint, sha256_text)
from .enrichment import FpEnricher
from .evaluation import RecordEvaluationEngine
from .extraction import BundleStateExtractor
from .matching import FrameMatchingEngine
from .schema import DatasetSchema
from .stores import DB_NAME, SQLiteEvidenceStore, utcnow

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def _lock_for(path: str) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(os.path.realpath(path), threading.Lock())


@dataclass
class MaterializeRequest:
    runs: list[str]
    dataset_version: str
    evidence_dir: str
    runs_dir: str | None = None
    match_configs: list[MatchConfig] = field(default_factory=lambda: [MatchConfig()])
    dry_run: bool = False
    force: bool = False
    hash_mode: str = "full"
    extraction: ExtractionParams = field(default_factory=ExtractionParams)
    enrichment: EnrichmentParams = field(default_factory=EnrichmentParams)
    signatures: bool = False                 # also materialise fp_signature (sig:<model>:<config> stages)
    signature_threshold: float = DEFAULT_THRESHOLD
    workspace_root: str | None = None        # knowledge base for sensor hints (default: this workspace)
    workers: int | None = None               # W31 worker processes (default min(server.process_workers, evidence.workers))


def dataset_dir(evidence_dir: str, dv: str) -> str:
    return os.path.join(evidence_dir, check_dataset_version(dv))


def db_path(evidence_dir: str, dv: str) -> str:
    return os.path.join(dataset_dir(evidence_dir, dv), DB_NAME)


def read_manifest(evidence_dir: str, dv: str) -> dict:
    p = os.path.join(dataset_dir(evidence_dir, dv), "manifest.json")
    if not os.path.isfile(p):
        raise NotFoundError(f"dataset version {dv!r} is not materialised (no {p})")
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def list_datasets(evidence_dir: str) -> list[dict]:
    out = []
    if not os.path.isdir(evidence_dir):
        return out
    for name in sorted(os.listdir(evidence_dir)):
        if name.startswith(("_", ".")):
            continue
        p = os.path.join(evidence_dir, name, "manifest.json")
        if not os.path.isfile(p):
            continue
        try:
            with open(p, "r", encoding="utf-8") as f:
                m = json.load(f)
            out.append({"dataset_version": name, "created": m.get("created"), "updated": m.get("updated"),
                        "models": [s["model_id"] for s in m.get("sources", [])],
                        "match_configs": [c["match_config_id"] for c in m.get("match_configs", [])],
                        "num_frames": (m.get("selection") or {}).get("num_frames"),
                        "evidence_schema_version": m.get("evidence_schema_version"), "tables": m.get("tables")})
        except (OSError, ValueError) as e:
            out.append({"dataset_version": name, "error": str(e)})
    return out


def _write_json_atomic(path: str, obj: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


class Materializer:
    def __init__(self, req: MaterializeRequest, progress: Callable[[str], None] | None = None):
        self.req = req
        self.log = progress or (lambda s: None)
        self.extractor = BundleStateExtractor(req.extraction)

    def run(self) -> dict:
        req = self.req
        dv = check_dataset_version(req.dataset_version)
        cfgs = []
        for c in req.match_configs or [MatchConfig()]:
            c = c.validated()
            if c.id not in [x.id for x in cfgs]:
                cfgs.append(c)
        ddir = dataset_dir(req.evidence_dir, dv)
        with _lock_for(ddir):
            return self._run(dv, ddir, cfgs)

    def _run(self, dv: str, ddir: str, cfgs: list[MatchConfig]) -> dict:
        req = self.req
        t_start = time.perf_counter()
        bundles = BundleDatasetAdapter(req.runs_dir, req.hash_mode).resolve(req.runs)
        dbp = os.path.join(ddir, DB_NAME)
        mpath = os.path.join(ddir, "manifest.json")
        old_manifest = None
        if os.path.isfile(mpath) and os.path.isfile(dbp) and not req.force:
            with open(mpath, "r", encoding="utf-8") as f:
                old_manifest = json.load(f)
        existing = self._existing_state(dbp) if old_manifest else None

        # ---- choose the GT/scene source and check scene identity of every bundle
        self.log(f"hashing {len(bundles)} bundle(s) ...")
        scene = {b.model_id: {(s, i): b.scene_hash(s, i) for s in b.sequences() for i in b.frame_indices(s)}
                 for b in bundles}
        gt_src = bundles[0]
        if existing:
            names = [b.model_id for b in bundles]
            src_id = existing["gt_source"]
            gt_src = bundles[names.index(src_id)] if src_id in names else None
            ref = existing["frame_hashes"]
        else:
            ref = scene[gt_src.model_id]
        for b in bundles:
            bad = [f"{s}/{i}" for (s, i), h in sorted(scene[b.model_id].items()) if ref.get((s, i)) != h]
            if bad:
                missing = [x for x in bad if tuple([x.split("/")[0], int(x.split("/")[1])]) not in ref]
                raise ConflictError(
                    f"run {b.model_id!r} does not match the scene of dataset version {dv!r} in {len(bad)} frame(s) "
                    f"({len(missing)} not in the dataset): {', '.join(bad[:10])}. A dataset version has one GT/scene; "
                    "use a new --dataset-version (or --force to rebuild this one).", {"frames": bad[:100]})
        scene_sha = sha256_text("\n".join(f"{s}\t{i}\t{h}" for (s, i), h in sorted(ref.items())))
        classes = gt_src.classes() if gt_src else existing["classes"]
        cams = gt_src.camera_ids() if gt_src else existing["camera_ids"]
        ds_fp = fingerprint("dataset", versions()["evidence_schema"], versions()["extractor"], self.extractor.params(),
                            scene_sha, classes, cams)
        if existing and existing["stages"].get("dataset") != ds_fp:
            raise ConflictError(
                f"dataset version {dv!r} exists with a different dataset fingerprint (extractor/schema version or "
                "parameters changed). Dataset versions are immutable: use a new --dataset-version, or --force.")

        schema = DatasetSchema(cams)
        stages_old = existing["stages"] if existing else {}
        plan = []
        plan.append(("dataset", ds_fp, "dataset", None, None))
        pred_fps = {}
        for b in bundles:
            ch = b.content_hash()
            pfp = fingerprint("pred", ds_fp, ch["sha256"], versions()["extractor"], self.extractor.params())
            pred_fps[b.model_id] = pfp
            plan.append((f"pred:{b.model_id}", pfp, "prediction", b, None))
        eval_fps = {}
        for b in bundles:
            for c in cfgs:
                enr = FpEnricher(c, req.enrichment, req.extraction.density_radius_m)
                efp = fingerprint("eval", pred_fps[b.model_id], c.to_dict(), versions(), enr.params())
                eval_fps[(b.model_id, c.id)] = efp
                plan.append((f"eval:{b.model_id}:{c.id}", efp, "evaluation", b, c))
        if req.signatures:
            for b in bundles:
                for c in cfgs:
                    sfp = fingerprint("sig", eval_fps[(b.model_id, c.id)], SIGNATURE_VERSION, SIGNATURE_STAGE_VERSION,
                                      self._sig_params())
                    plan.append((f"sig:{b.model_id}:{c.id}", sfp, "signature", b, c))

        report = {"dataset_version": dv, "dry_run": req.dry_run, "db": dbp, "manifest_path": mpath, "stages": [],
                  "gt_source": gt_src.model_id if gt_src else existing["gt_source"]}
        if req.dry_run:
            for stage, fp, kind, _b, _c in plan:
                report["stages"].append({"stage": stage, "kind": kind, "fingerprint": fp,
                                         "status": "cached" if stages_old.get(stage) == fp else "would_compute"})
            report["sources"] = [{"model_id": b.model_id, **b.content_hash()} for b in bundles]
            report["elapsed_s"] = round(time.perf_counter() - t_start, 3)
            return report

        os.makedirs(ddir, exist_ok=True)
        if req.force:
            for p in (dbp, dbp + "-journal", mpath):
                if os.path.exists(p):
                    os.remove(p)
        store = SQLiteEvidenceStore(dbp, schema)
        computed = 0
        from .. import parallel
        from ..guard import pace
        from ..stages import stage as timed
        workers = parallel.workers_for("evidence.workers", req.workers)
        try:
            store.ensure_schema()
            have = store.stage_fingerprints()
            obj_cache = None
            frame_cache = None
            for stage_name, fp, kind, b, c in plan:
                pace(stage=stage_name)
                t0 = time.perf_counter()
                if have.get(stage_name) == fp:
                    report["stages"].append({"stage": stage_name, "kind": kind, "status": "cached", "fingerprint": fp})
                    continue
                computed += 1
                self.log(f"computing {stage_name} ...")
                with store.stage():
                    if kind == "dataset":
                        state = self.extractor.extract_dataset(gt_src, scene.get(gt_src.model_id) if gt_src else None,
                                                                 workers=workers)
                        with timed("db_query", "write dataset state"):
                            rows = store.replace_dataset(state)
                        details = rows
                    elif kind == "prediction":
                        assert b is not None    # prediction stages always carry their bundle
                        store.delete_model_outputs(b.model_id)
                        start = store.next_key("prediction", "pred_key")
                        preds, mframes = self.extractor.extract_predictions(b, classes, start, workers=workers)
                        with timed("db_query", "write predictions"):
                            n = store.replace_predictions(b.model_id, preds, mframes)
                        store.write_model({**b.describe(), "content_sha256": b.content_hash()["sha256"],
                                           "num_frames": len(mframes), "num_predictions": n,
                                           "is_gt_source": int(b.model_id == report["gt_source"])})
                        details = {"prediction": n, "model_frame": len(mframes)}
                    elif kind == "signature":
                        details = self._signatures(store, b, c, workers)
                    else:
                        if obj_cache is None:
                            obj_cache, frame_cache = store.objects_by_frame(), store.frames()
                        details = self._evaluate(store, b, c, obj_cache, frame_cache)
                    total = sum(v for v in details.values() if isinstance(v, int))
                    store.record_stage(stage_name, kind, fp, total, details)
                    if kind == "dataset":
                        obj_cache = frame_cache = None
                report["stages"].append({"stage": stage_name, "kind": kind, "status": "computed", "fingerprint": fp,
                                         "rows": details, "elapsed_s": round(time.perf_counter() - t0, 3)})
            manifest = self._manifest(store, dv, old_manifest, ds_fp, scene_sha, classes, cams, bundles,
                                      report["gt_source"], computed)
            if manifest != old_manifest:
                with store.stage():
                    store.write_provenance(manifest)
                _write_json_atomic(mpath, manifest)
                report["manifest_written"] = True
            else:
                report["manifest_written"] = False
            report["tables"] = manifest["tables"]
        finally:
            store.close()
        report["computed_stages"] = computed
        report["elapsed_s"] = round(time.perf_counter() - t_start, 3)
        return report

    # ---- evaluation stage
    def _evaluate(self, store: SQLiteEvidenceStore, b: RunBundle, cfg: MatchConfig, objs, frames) -> dict:
        model = b.model_id
        store.write_match_config(cfg)
        store.delete_signatures(model, cfg.id)   # they reference this stage's eval keys
        for t in ("fp_forensics", "evaluation_record", "match"):
            store.conn.execute(f'DELETE FROM "{t}" WHERE model_id = ? AND match_config_id = ?', (model, cfg.id))
        key = store.next_key("evaluation_record", "eval_key")
        preds = store.predictions_by_frame(model)
        engine = FrameMatchingEngine(cfg)
        evaluator = RecordEvaluationEngine(cfg, model)
        enricher = FpEnricher(cfg, self.req.enrichment, self.req.extraction.density_radius_m)
        matches, records, forensics = [], [], []
        by_seq: dict[str, list] = {}
        for seq, index in store.model_frames(model):
            by_seq.setdefault(seq, []).append(index)
        from ..guard import pace
        for seq in sorted(by_seq):
            pace(sequence=seq)
            seq_frames = []
            for index in sorted(by_seq[seq], key=lambda i: frames[(seq, i)]["frame_pos"]):
                fs = frames[(seq, index)]
                gts = objs.get((seq, index), [])
                pr = preds.get((seq, index), [])
                m = engine.match(gts, pr)
                matches.extend(engine.match_rows(model, seq, index, gts, pr, m))
                rec = evaluator.evaluate_frame(seq, index, fs["timestamp_s"], gts, pr, m, key)
                key += len(rec)
                records.extend(rec)
                bf = b.frame(seq, index)
                seq_frames.append({"seq": seq, "index": index, "pos": fs["frame_pos"], "ts": fs["timestamp_s"],
                                   "gts": gts, "preds": pr, "m": m, "records": rec, "fstate": fs,
                                   "hyp": b.hypothesis_inputs(seq, index), "mss": bf.get("memory_selected_slots")})
            forensics.extend(enricher.enrich_sequence(seq_frames))
        return store.replace_evaluation(model, cfg.id, matches, records, forensics)

    # ---- signature stage
    @staticmethod
    def _sig_manifest(conn) -> dict:
        """manifest.signatures (only when a sig: stage exists, so stores without signatures keep their manifest)."""
        st = {}
        for stage, details in conn.execute("SELECT stage, details_json FROM stage_cache WHERE stage LIKE 'sig:%' ORDER BY stage"):
            try:
                st[stage] = json.loads(details or "{}")
            except ValueError:
                st[stage] = {}
        if not st:
            return {}
        return {"signatures": {"signature_version": SIGNATURE_VERSION, "stage_version": SIGNATURE_STAGE_VERSION,
                               "distance_weights": DEFAULT_WEIGHTS, "stages": st,
                               "definition": "features/fp_population.md; explain/signature.py, explain/similarity.py"}}

    def _sig_params(self) -> dict:
        return {"threshold": float(self.req.signature_threshold), "weights": DEFAULT_WEIGHTS}

    def _signatures(self, store: SQLiteEvidenceStore, b: RunBundle, cfg: MatchConfig, workers: int | None = None) -> dict:
        recs = store.fp_records(b.model_id, cfg.id)
        p = Params(dist_thr=cfg.dist_thr_m, score_thr=cfg.score_thr)
        res = batch_signatures(b.run, p, self.req.workspace_root or WS,
                               targets=[(x["seq_id"], x["frame_index"], x["det_id"]) for x in recs], max_n=10 ** 9,
                               workers=workers)
        sigs = res["signatures"]
        thr = float(self.req.signature_threshold)
        cl = cluster(sigs, DEFAULT_WEIGHTS, thr, p.dist_thr, p.loc_max)
        summ = summarize_clusters(sigs, cl, DEFAULT_WEIGHTS, thr)
        cof = {}
        for c in summ["clusters"]:
            for k in c["members"]:
                cof[k] = c
        rec_of = {(x["seq_id"], x["frame_index"], x["det_id"]): x for x in recs}
        rows = []
        for sg in sigs:
            x = rec_of[(sg["seq_id"], sg["index"], sg["det_id"])]
            f = sg["factors"]
            sh = sg["sensor_share"] or {}
            ad = sg["ablation_drop"] or {}
            c = cof.get(f"{sg['seq_id']}/{sg['index']}/{sg['det_id']}")
            rows.append({
                "eval_key": x["eval_key"], "match_config_id": cfg.id, "model_id": b.model_id, "seq_id": sg["seq_id"],
                "frame_index": sg["index"], "pred_key": x["pred_key"], "det_id": sg["det_id"], "query_slot": sg["slot"],
                "signature_version": SIGNATURE_VERSION, "kind": sg["kind"], "explain_captured": sg["explain_captured"],
                "trace_status": sg["status"], "top_factor": sg["top_factor"],
                "top_weight": f[0]["weight"] if f else None, "top_basis": f[0]["basis"] if f else None,
                "factor_2": f[1]["code"] if len(f) > 1 else None, "factor_2_weight": f[1]["weight"] if len(f) > 1 else None,
                "factor_3": f[2]["code"] if len(f) > 2 else None, "factor_3_weight": f[2]["weight"] if len(f) > 2 else None,
                "factors_json": f, "dominant_sensor": sg["dominant_sensor"], "dominant_share": sg["dominant_share"],
                "sensor_share_source": sg["sensor_share_source"], "camera_share": sh.get("camera"),
                "lidar_share": sh.get("lidar"), "radar_share": sh.get("radar"),
                "camera_ablation_drop": ad.get("camera"), "lidar_ablation_drop": ad.get("lidar"),
                "radar_ablation_drop": ad.get("radar"), "match_margin": sg["match_margin"],
                "match_decided_by": sg["match_decided_by"], "match_self_won": sg["match_self_won"],
                "never_assigned": sg["never_assigned"], "logit_margin_to_thr": sg["logit_margin_to_thr"],
                "rank": sg["rank"], "rank_margin_to_k": sg["rank_margin_to_k"], "class_margin": sg["class_margin"],
                "slot_group": sg["slot_group"], "is_memory": sg["is_memory"], "kept_by_boost": sg["kept_by_boost"],
                "ancestor_kept_by_boost": sg["ancestor_kept_by_boost"], "lineage_gt_lost": sg["lineage_gt_lost"],
                "cross_layer": sg["cross_layer"], "sattn_share": sg["sattn_share"],
                "nearest_same_gt_dist_m": sg["nearest_same_gt_dist_m"], "lidar_points_in_box": sg["lidar_points"],
                "radar_points_in_box": sg["radar_points"], "points_in_box_json": sg["points_in_box"],
                "track_lifetime_frames": sg["track_lifetime_frames"],
                "cluster_id": c["id"] if c else None, "cluster_label": c["label"] if c else None,
                "cluster_rank": c["rank"] if c else None, "cluster_size": c["n"] if c else None,
                "planted_cause": sg["planted_cause"],
                "signature_json": {k: v for k, v in sg.items() if k != "run"}})
        n = store.replace_signatures(b.model_id, cfg.id, rows)
        return {**n, "fp_records": len(recs), "errors": len(res["errors"]), "clusters": summ["n_clusters"],
                "explain_captured": int(res["explain_captured"]), "threshold": thr}

    # ---- existing database
    @staticmethod
    def _existing_state(dbp: str) -> dict | None:
        try:
            conn = sqlite3.connect("file:" + os.path.abspath(dbp).replace("\\", "/") + "?mode=ro", uri=True)
        except sqlite3.Error:
            return None
        try:
            stages = {r[0]: r[1] for r in conn.execute("SELECT stage, fingerprint FROM stage_cache")}
            if "dataset" not in stages:
                return None
            fh = {(r[0], r[1]): r[2] for r in conn.execute("SELECT seq_id, frame_index, scene_hash FROM frame_state")}
            prov = {r[0]: json.loads(r[1]) for r in conn.execute("SELECT key, value_json FROM provenance")}
            gt = prov.get("gt") or {}
            return {"stages": stages, "frame_hashes": fh, "gt_source": gt.get("source_model"),
                    "classes": gt.get("classes") or [], "camera_ids": gt.get("camera_ids") or []}
        except sqlite3.Error:
            return None
        finally:
            conn.close()

    def _manifest(self, store, dv, old, ds_fp, scene_sha, classes, cams, bundles, gt_source, computed) -> dict:
        conn = store.conn
        models = [dict(zip([d[0] for d in cur.description], r)) for cur in [conn.execute("SELECT * FROM model ORDER BY model_id")]
                  for r in cur.fetchall()]
        hashes = {b.model_id: b.content_hash() for b in bundles}
        old_sources = {s["model_id"]: s for s in (old or {}).get("sources", [])}
        sources = []
        for mrow in models:
            h = hashes.get(mrow["model_id"])
            prev = old_sources.get(mrow["model_id"], {})
            sources.append({"model_id": mrow["model_id"], "path": mrow["source_path"],
                            "manifest_run_id": mrow["manifest_run_id"], "config_name": mrow["config_name"],
                            "content_sha256": mrow["content_sha256"],
                            "files": h["files"] if h else prev.get("files"), "bytes": h["bytes"] if h else prev.get("bytes"),
                            "hash_mode": h["mode"] if h else prev.get("hash_mode"),
                            "num_frames": mrow["num_frames"], "prediction_version": mrow["content_sha256"][:16],
                            "is_gt_source": bool(mrow["is_gt_source"])})
        cfgs = [json.loads(r[0]) for r in conn.execute("SELECT params_json FROM match_config ORDER BY match_config_id")]
        seqs = [dict(zip(["seq_id", "num_frames", "mean_sampling_frequency_hz", "duration_s"], r)) for r in conn.execute(
            "SELECT seq_id, num_frames, mean_sampling_frequency_hz, duration_s FROM scene_state ORDER BY seq_id")]
        stages = {r[0]: r[1] for r in conn.execute("SELECT stage, fingerprint FROM stage_cache ORDER BY stage")}
        enr = FpEnricher(MatchConfig(), self.req.enrichment, self.req.extraction.density_radius_m)
        now = utcnow()
        m = {
            "schema": MANIFEST_SCHEMA, "evidence_schema_version": versions()["evidence_schema"],
            "dataset_version": dv, "created": (old or {}).get("created") or now,
            "updated": now if computed or not old else old.get("updated"),
            "selection": {"definition": "all frames of the GT source bundle", "runs": [b.model_id for b in bundles],
                          "sequences": [s["seq_id"] for s in seqs], "num_frames": sum(s["num_frames"] for s in seqs)},
            "sampling": {"definition": "every frame as captured (no subsampling)", "sequences": seqs},
            "gt": {"source_model": gt_source, "classes": classes, "camera_ids": cams, "scene_sha256": scene_sha,
                   "gt_version": (old or {}).get("gt", {}).get("gt_version") or scene_sha[:16]},
            "versions": versions(), "dataset_fingerprint": ds_fp,
            "extraction_params": self.extractor.params(), "enrichment_params": {k: v for k, v in enr.params().items()},
            "sources": sources, "match_configs": cfgs, "stages": stages,
            "tables": {k: v for k, v in store.table_counts().items() if k != "provenance"},
            **self._sig_manifest(conn),
            "storage": {"engine": "sqlite", "file": DB_NAME, "sqlite_version": sqlite3.sqlite_version},
        }
        if old and {k: v for k, v in m.items() if k != "updated"} == {k: v for k, v in old.items() if k != "updated"}:
            m["updated"] = old.get("updated")
        return m


def materialize(req: MaterializeRequest, progress: Callable[[str], None] | None = None) -> dict:
    try:
        return Materializer(req, progress).run()
    except EvidenceError:
        raise
    except sqlite3.Error as e:
        raise EvidenceError(f"evidence store error: {e}")
