"""Evidence platform on the synthetic fixture (1 sequence x 24 frames, variants a and b; helpers.synth_runs):
materialisation, content-based caching, provenance, read-only SQL, consistency with the core backend,
example queries, CLI and the HTTP extension routes.

Every test runs against both store implementations (SQLite and DuckDB + Parquet, stores.py). The equivalence tests
(test_evidence_stores.py) compare their tables, example queries and analysis results directly."""
import hashlib
import http.client
import io
import json
import os
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from typing import Any

from helpers import BundleBuilder, fixture_runs, synth_runs, tmpdir
from gtdebug_backend.evidence import versions
from gtdebug_backend.evidence.analysis import EvidenceAnalysis, check_predicate
from gtdebug_backend.evidence.cli import main as cli_main, validate
from gtdebug_backend.evidence.dataset import BundleDatasetAdapter
from gtdebug_backend.evidence.domain import EvidenceError, MatchConfig, QueryRejected
from gtdebug_backend.evidence.examples import EXAMPLES
from gtdebug_backend.evidence.materialize import MaterializeRequest, dataset_dir, materialize, read_manifest
from gtdebug_backend.evidence.stores import duckdb_available, open_query_engine, stored_kinds
from gtdebug_backend.hypotheses import Params
from gtdebug_backend.server import App, make_server
from gtdebug_backend.store import Store
from gtdebug_backend.summary import run_summary

DV = "synth_test"
CA = MatchConfig()
CAG = MatchConfig(dist_thr_m=4.0, class_aware=False)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def store_digest(ev: str, dv: str) -> str:
    """sha256 over every file of a dataset version's evidence store (either implementation), by relative path."""
    root = dataset_dir(ev, dv)
    h = hashlib.sha256()
    files = [os.path.join(root, "evidence.sqlite")] if os.path.isfile(os.path.join(root, "evidence.sqlite")) else []
    for dp, _dn, fns in os.walk(os.path.join(root, "parquet")):
        files += [os.path.join(dp, f) for f in fns if f != ".lock"]
    for f in sorted(files):
        h.update((os.path.relpath(f, root).replace(os.sep, "/") + " " + sha(f) + "\n").encode())
    return h.hexdigest()


def engine(ev: str, dv: str, **kw):
    return open_query_engine(dataset_dir(ev, dv), **kw)


STORES = ("sqlite", "duckdb")


def needs_store(kind: str) -> None:
    if kind == "duckdb" and not duckdb_available():
        raise unittest.SkipTest("duckdb / pyarrow not installed")


class _EvidenceSynthetic:
    """The synthetic-fixture tests; run once per store implementation by the subclasses below."""
    STORE = "sqlite"
    assertEqual: Any
    assertTrue: Any
    assertIn: Any
    assertNotIn: Any
    assertGreater: Any
    assertGreaterEqual: Any
    assertLessEqual: Any
    assertRaises: Any

    @classmethod
    def setUpClass(cls):
        needs_store(cls.STORE)
        cls.s = synth_runs()
        cls.ev = os.path.join(tmpdir(), "evidence")
        cls.req = lambda self=None, **kw: MaterializeRequest(**{
            "runs": ["synth_a", "synth_b"], "dataset_version": DV, "evidence_dir": cls.ev,
            "runs_dir": cls.s["runs_dir"], "match_configs": [CA], "store": cls.STORE, **kw})
        cls.rep = materialize(cls.req())
        cls.q = engine(cls.ev, DV)
        cls.a = EvidenceAnalysis(engine(cls.ev, DV, max_limit=5_000_000))

    def test_store_kind(self):
        self.assertEqual(stored_kinds(dataset_dir(self.ev, DV)), [self.STORE])
        self.assertEqual(self.rep["store"], self.STORE)
        self.assertEqual(read_manifest(self.ev, DV)["storage"]["engine"],
                         "sqlite" if self.STORE == "sqlite" else "duckdb+parquet")

    # ---- materialisation
    def test_tables_match_bundles(self):
        store = Store(self.s["runs_dir"])
        ra = store.get("synth_a")
        n_gt = n_det = 0
        for seq, idxs in ra.seq_frames.items():
            for i in idxs:
                fr = ra.frame(seq, i)
                n_gt += len(fr["gt"])
                n_det += len(fr["detections"])
        t = self.rep["tables"]
        self.assertEqual(t["object_state"], n_gt)
        self.assertEqual(t["frame_state"], 24)
        self.assertEqual(t["scene_state"], 1)
        self.assertEqual(t["model"], 2)
        self.assertGreater(t["prediction"], n_det)  # both models
        self.assertGreater(t["fp_forensics"], 0)
        self.assertEqual([s["status"] for s in self.rep["stages"]], ["computed"] * 5)
        cols = {c["name"] for c in self.q.tables()[[x["name"] for x in self.q.tables()].index("object_state")]["columns"]}
        for c in ("distance_m", "azimuth_deg", "side", "lateral_m", "longitudinal_m", "speed_m_s", "cams_visible",
                  "in_tv_front_fov", "in_camera_fc1_0_fov", "in_tv_fov", "lidar_points_in_gt_box", "ego_yaw_rate_deg_s",
                  "track_age_s", "occlusion_fraction", "manual", "ignore"):
            self.assertIn(c, cols)
        # no schema-1.2 point tensors in the fixture -> sensor columns NULL
        self.assertEqual(self.q.execute("SELECT COUNT(*) FROM object_state WHERE lidar_points_in_gt_box IS NOT NULL").rows[0][0], 0)
        # cylindrical camera model: something is visible, rear objects are not in the front camera
        r = self.q.execute("SELECT SUM(in_tv_front_fov), SUM(x_m < -5 AND in_tv_front_fov = 1), COUNT(*) FROM object_state").rows[0]
        self.assertGreater(r[0], 0)
        self.assertEqual(r[1], 0)

    def test_idempotent_cache_and_incremental_stage(self):
        before = store_digest(self.ev, DV)
        mbefore = sha(os.path.join(self.ev, DV, "manifest.json"))
        rep = materialize(self.req())
        self.assertEqual(rep["computed_stages"], 0)
        self.assertTrue(all(s["status"] == "cached" for s in rep["stages"]))
        self.assertEqual(store_digest(self.ev, DV), before)
        self.assertEqual(sha(os.path.join(self.ev, DV, "manifest.json")), mbefore)
        dry = materialize(self.req(match_configs=[CA, CAG], dry_run=True))
        st = {s["stage"]: s["status"] for s in dry["stages"]}
        self.assertEqual(st["dataset"], "cached")
        self.assertEqual(st[f"eval:synth_a:{CAG.id}"], "would_compute")
        self.assertEqual(store_digest(self.ev, DV), before)  # dry run writes nothing

    def test_new_match_config_only_computes_its_stages(self):
        ev = os.path.join(tmpdir(), "evidence")
        materialize(self.req(evidence_dir=ev))
        rep = materialize(self.req(evidence_dir=ev, match_configs=[CA, CAG]))
        computed = sorted(s["stage"] for s in rep["stages"] if s["status"] == "computed")
        self.assertEqual(computed, [f"eval:synth_a:{CAG.id}", f"eval:synth_b:{CAG.id}"])
        q = engine(ev, DV)
        ids = [r[0] for r in q.execute("SELECT match_config_id FROM match_config ORDER BY 1").rows]
        self.assertEqual(ids, sorted([CA.id, CAG.id]))
        # class-agnostic matching with a larger gate never has fewer TPs
        n = {r[0]: r[1] for r in q.execute("SELECT match_config_id, COUNT(*) FROM evaluation_record WHERE "
                                           "model_id = 'synth_a' AND status = 'TP' GROUP BY 1").rows}
        self.assertGreaterEqual(n[CAG.id], n[CA.id])

    def test_provenance_manifest(self):
        m = read_manifest(self.ev, DV)
        self.assertEqual(m["schema"], "gtdebug.evidence.manifest")
        self.assertEqual(m["dataset_version"], DV)
        self.assertEqual(m["versions"], versions())
        self.assertEqual(m["gt"]["source_model"], "synth_a")
        self.assertEqual([s["model_id"] for s in m["sources"]], ["synth_a", "synth_b"])
        b = BundleDatasetAdapter(self.s["runs_dir"]).resolve(["synth_a"])[0]
        self.assertEqual(m["sources"][0]["content_sha256"], b.content_hash()["sha256"])
        self.assertEqual(m["match_configs"][0]["match_config_id"], CA.id)
        self.assertIn("dataset", m["stages"])
        self.assertEqual(m["selection"]["num_frames"], 24)
        prov = dict(self.q.execute("SELECT key, value_json FROM provenance").rows)
        self.assertEqual(json.loads(prov["versions"]), versions())
        self.assertTrue(validate(self.ev, DV)["ok"])

    def test_conflicting_scene_is_refused(self):
        b = BundleBuilder(os.path.join(tmpdir(), "runs"), "other_scene")
        b.add_frame("seq_0001", 0, [], [])
        b.write()
        with self.assertRaises(EvidenceError) as cm:
            materialize(self.req(runs=[b.dir]))
        self.assertEqual(cm.exception.status, 409)

    # ---- one source of truth: the same numbers as the core backend
    def test_matches_core_summary_and_hypotheses(self):
        store = Store(self.s["runs_dir"])
        for model in ("synth_a", "synth_b"):
            core = run_summary(store.get(model), Params())
            r = self.a.cohort_eval(None, [model], CA.id, fp_mode="all", exclude_ignore_region_fps=False)
            m = r["models"][0]
            self.assertEqual((m["tp"], m["fn"], m["fp"]),
                             (core["totals"]["tp"], core["totals"]["fn"], core["totals"]["fp"]), model)
            hyp = self.a.forensics(model, CA.id)["hypotheses"]
            self.assertEqual(hyp, core["fp_hypotheses"], model)

    def test_cohort_eval_identical_population_and_ci(self):
        r = self.a.cohort_eval("class = 'car' AND distance_m > 30", ["synth_a", "synth_b"], CA.id)
        a, b = r["models"]
        self.assertEqual(a["n_gt"], b["n_gt"])
        self.assertEqual(a["tp"] + a["fn"], r["population"]["size"])
        self.assertEqual(b["tp"] + b["fn"], r["population"]["size"])
        lo, hi = a["recall_ci95"]
        self.assertLessEqual(lo, a["recall"])
        self.assertLessEqual(a["recall"], hi)
        c = r["comparisons"][0]
        self.assertEqual(c["paired_gt"], r["population"]["size"])
        self.assertEqual(c["both_tp"] + c["baseline_only_tp"] + c["candidate_only_tp"] + c["both_fn"], c["paired_gt"])
        self.assertEqual(r["fp_mode_resolved"], "auto")
        # variant b injects fewer errors
        self.assertLessEqual(b["fp"], a["fp"])
        cats = self.a.forensics("synth_a", CA.id)["categories"]
        self.assertTrue(set(cats) <= {"instantaneous", "persistent", "ghost_track", "duplicate"})
        self.assertGreater(cats.get("duplicate", 0), 0)

    def test_predicate_guard(self):
        for bad in ("1); DROP TABLE x; --", "1) OR (1", "x = 'a", "1 -- c", "(1"):
            with self.assertRaises(EvidenceError):
                check_predicate(bad)
        self.assertEqual(check_predicate("class = 'a;b'"), "class = 'a;b'")
        self.assertEqual(check_predicate(""), "1")

    # ---- read-only enforcement
    def test_read_only_sql(self):
        bad = ["INSERT INTO model (model_id) VALUES ('x')", "UPDATE model SET model_id = 'x'", "DELETE FROM model",
               "DROP TABLE model", "CREATE TABLE t (x)", "ATTACH DATABASE 'x.sqlite' AS x", "DETACH DATABASE main",
               "PRAGMA query_only = 0", "PRAGMA writable_schema = 1", "VACUUM", "BEGIN", "REINDEX",
               "SELECT 1; DELETE FROM model", "WITH x AS (SELECT 1) DELETE FROM model",
               "WITH x AS (SELECT 1) INSERT INTO model (model_id) SELECT * FROM x",
               "WITH x AS (SELECT 1) UPDATE model SET model_id = 'y'",
               "SELECT load_extension('x')", "SELECT zeroblob(1000000000)", "", "   ", "SELECT 'unterminated"]
        for sql in bad:
            with self.assertRaises((QueryRejected, EvidenceError), msg=sql):
                self.q.execute(sql)
        self.assertEqual(self.q.execute("SELECT COUNT(*) FROM model").rows[0][0], 2)
        self.assertEqual(self.q.execute("  -- comment\n/* c */ SELECT 1 AS one; ").rows, [[1]])
        self.assertEqual(self.q.execute("SELECT name FROM pragma_table_info('model') LIMIT 1").rows, [["model_id"]])
        res = self.q.execute("SELECT * FROM prediction", limit=5)
        self.assertTrue(res.truncated)
        self.assertEqual(len(res.rows), 5)
        with self.assertRaises(QueryRejected) as cm:
            self.q.execute("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT COUNT(*) FROM c",
                           timeout_s=0.3)
        self.assertIn("timeout", cm.exception.message)
        with self.assertRaises(QueryRejected):
            self.q.execute("SELECT 1", limit=0)
        with self.assertRaises(QueryRejected):
            self.q.execute("SELECT 1", limit=10 ** 9)
        self.assertEqual(stored_kinds(dataset_dir(self.ev, DV)), [self.STORE])

    def test_examples_all_run(self):
        self.assertGreaterEqual(len(EXAMPLES), 20)
        ids = set()
        for ex in EXAMPLES:
            self.assertNotIn(ex["id"], ids)
            ids.add(ex["id"])
            res = self.q.execute(ex["sql"], limit=50)
            self.assertTrue(res.columns, ex["id"])
            if ex.get("where"):
                self.a.cohort_eval(ex["where"], ["synth_a"], CA.id)

    def test_cli(self):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = cli_main(["--evidence-dir", self.ev, "--json", "query", "--dataset-version", DV, "--sql",
                           "SELECT COUNT(*) AS n FROM frame_state"])
        self.assertEqual(rc, 0, err.getvalue())
        self.assertEqual(json.loads(out.getvalue())["rows"], [[24]])
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(cli_main(["--evidence-dir", self.ev, "query", "--dataset-version", DV, "--sql",
                                       "DELETE FROM model"]), 1)
            self.assertEqual(cli_main(["--evidence-dir", self.ev, "validate", "--dataset-version", DV]), 0)
            self.assertEqual(cli_main(["--evidence-dir", self.ev, "cohort-eval", "--dataset-version", DV,
                                       "--models", "synth_a", "synth_b", "--where", "distance_m < 40"]), 0)
            self.assertEqual(cli_main(["--evidence-dir", self.ev, "forensics", "--dataset-version", DV,
                                       "--model", "synth_b", "--baseline", "synth_a"]), 0)
            self.assertEqual(cli_main(["--evidence-dir", self.ev, "schema", "--markdown"]), 0)


class EvidenceSyntheticSQLiteTests(_EvidenceSynthetic, unittest.TestCase):
    STORE = "sqlite"


class EvidenceSyntheticDuckDBTests(_EvidenceSynthetic, unittest.TestCase):
    STORE = "duckdb"


class EvidenceSensorTests(unittest.TestCase):
    """Schema-1.2 point tensors (synthetic --sensors) fill the sensor-evidence columns."""

    def test_sensor_columns(self):
        import inspect
        import make_synthetic_run as msr
        if "sensors" not in inspect.signature(msr.generate).parameters:
            self.skipTest("synthetic generator has no sensor points")
        runs = fixture_runs({"sens": dict(seed=3, variant="a", n_seq=1, n_frames=12, images=False, quiet=True,
                                          sensors=True)})
        for kind in STORES:
            if kind == "duckdb" and not duckdb_available():
                continue
            with self.subTest(store=kind):
                self._sensor_columns(runs, kind)

    def _sensor_columns(self, runs, kind):
        ev = os.path.join(tmpdir(), "evidence")
        materialize(MaterializeRequest(runs=["sens"], dataset_version="s", evidence_dir=ev, runs_dir=runs, store=kind))
        q = engine(ev, "s")
        n, lid, rad = q.execute("SELECT COUNT(*), COUNT(lidar_points_in_gt_box), COUNT(radar_points_in_gt_box) "
                                "FROM object_state").rows[0]
        self.assertEqual((lid, rad), (n, n))
        self.assertGreater(q.execute("SELECT SUM(lidar_points_in_gt_box > 0) FROM object_state WHERE ignore = 0 "
                                     "AND distance_m < 40").rows[0][0], 0)
        store = Store(runs)
        t = store.get("sens").tensor("seq_0001", 0, "s0.lidar.points")
        self.assertEqual(q.execute("SELECT lidar_points_total FROM frame_state WHERE frame_index = 0").rows[0][0], t.shape[0])
        self.assertGreater(q.execute("SELECT COUNT(sensor_disagreement) FROM fp_forensics").rows[0][0], 0)
        res = q.execute(next(e["sql"] for e in EXAMPLES if e["id"] == "cars_far_lidar"))
        self.assertTrue(all(r[4] > 5 for r in res.rows))


class EvidenceApiTests(unittest.TestCase):
    """HTTP smoke test of the 'evidence' extension (real server on a free port)."""

    STORE: str | None = None        # None: the configured default ($GTWB_EVIDENCE_STORE, else duckdb if importable)

    @classmethod
    def setUpClass(cls):
        cls._env = os.environ.get("GTWB_EVIDENCE_STORE")
        if cls.STORE:
            os.environ["GTWB_EVIDENCE_STORE"] = cls.STORE
        s = synth_runs()
        root = tmpdir()
        os.makedirs(os.path.join(root, "frontend"))
        cls.app = App(s["runs_dir"], os.path.join(root, "sessions"), os.path.join(root, "frontend"))
        cls.ev = os.path.join(root, "artifacts", "evidence")
        cls.srv = make_server(cls.app, "127.0.0.1", 0)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        if cls._env is None:
            os.environ.pop("GTWB_EVIDENCE_STORE", None)
        else:
            os.environ["GTWB_EVIDENCE_STORE"] = cls._env

    def req(self, method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        data = None if body is None else json.dumps(body).encode()
        c.request(method, "/api/x/evidence" + path, body=data,
                  headers={"Content-Type": "application/json", "Content-Length": str(len(data or b""))})
        r = c.getresponse()
        out = json.loads(r.read() or b"null")
        c.close()
        return r.status, out

    def test_routes(self):
        st, body = self.req("GET", "")
        self.assertEqual(st, 200)
        self.assertEqual(body["datasets"], [])
        self.assertEqual(self.req("POST", "/materialize", {"runs": ["synth_a", "synth_b"], "dataset_version": "api",
                                                            "match_configs": ["dist=2,score=0.3"]})[0], 200)
        want = self.STORE or ("duckdb" if duckdb_available() else "sqlite")
        self.assertEqual(stored_kinds(os.path.join(self.ev, "api")), [want])
        self.assertEqual(self.req("POST", "/materialize", {"runs": ["../x"], "dataset_version": "api"})[0], 404)
        st, ds = self.req("GET", "/datasets")
        self.assertEqual([d["dataset_version"] for d in ds], ["api"])
        st, man = self.req("GET", "/datasets/api")
        self.assertEqual(man["dataset_version"], "api")
        st, sch = self.req("GET", "/datasets/api/schema")
        names = [t["name"] for t in sch["tables"]]
        for t in ("scene_state", "frame_state", "object_state", "track_state", "model", "prediction", "match",
                  "evaluation_record", "fp_forensics", "pred_as_object", "gt_eval"):
            self.assertIn(t, names)
        obj = sch["tables"][names.index("object_state")]
        self.assertGreater(obj["rows"], 0)
        self.assertEqual([c for c in obj["columns"] if c["name"] == "distance_m"][0]["unit"], "m")
        self.assertEqual(len(self.req("GET", "/datasets/api/models")[1]), 2)
        self.assertEqual(len(self.req("GET", "/datasets/api/match-configs")[1]), 1)
        st, res = self.req("POST", "/datasets/api/query", {"sql": "SELECT COUNT(*) AS n FROM model", "limit": 10})
        self.assertEqual((st, res["rows"]), (200, [[2]]))
        st, err = self.req("POST", "/datasets/api/query", {"sql": "DROP TABLE model"})
        self.assertEqual((st, err["error"]["code"]), (400, "query_rejected"))
        st, err = self.req("POST", "/datasets/api/query", {"sql": "ATTACH DATABASE 'x' AS y"})
        self.assertEqual(st, 400)
        st, c = self.req("PUT", "/datasets/api/cohorts/far_cars", {"title": "Far cars", "where": "class = 'car' AND distance_m > 30"})
        self.assertEqual(st, 200)
        self.assertGreater(c["population_size"], 0)
        self.assertEqual(self.req("PUT", "/datasets/api/cohorts/bad", {"where": "nonexistent_col > 1"})[0], 400)
        self.assertEqual(self.req("PUT", "/datasets/api/cohorts/..x", {"where": "1"})[0], 400)
        self.assertEqual([x["id"] for x in self.req("GET", "/datasets/api/cohorts")[1]], ["far_cars"])
        st, ev = self.req("POST", "/datasets/api/cohort-eval", {"cohort_id": "far_cars", "models": ["synth_a", "synth_b"]})
        self.assertEqual(st, 200)
        self.assertEqual(ev["population"]["size"], c["population_size"])
        self.assertEqual(ev["population"]["sha256"], c["population_sha256"])
        self.assertEqual(len(ev["comparisons"]), 1)
        st, fx = self.req("POST", "/datasets/api/forensics", {"model_id": "synth_a", "baseline_model_id": "synth_b", "top_n": 3})
        self.assertEqual(st, 200)
        self.assertTrue(all(cs["link"].startswith("#/investigation?run=") for cs in fx["cases"]))
        self.assertEqual(self.req("POST", "/datasets/api/forensics", {"model_id": "nope"})[0], 400)
        self.assertEqual(self.req("DELETE", "/datasets/api/cohorts/far_cars")[0], 200)
        self.assertEqual(self.req("GET", "/datasets/api/cohorts/far_cars")[0], 404)
        self.assertEqual(self.req("GET", "/datasets/missing/schema")[0], 404)
        self.assertGreaterEqual(len(self.req("GET", "/examples")[1]["examples"]), 20)


class EvidenceApiSQLiteTests(EvidenceApiTests):
    """The same routes with $GTWB_EVIDENCE_STORE=sqlite (the fallback store)."""
    STORE = "sqlite"
