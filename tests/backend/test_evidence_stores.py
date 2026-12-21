"""Equivalence of the two evidence store implementations (SQLite and DuckDB + Parquet, stores.py / parquet_store.py).

The synthetic fixture is materialised into both; every table, every example query and every analysis path the API
uses (cohort-eval, forensics, concentrations, schema, validate) must give the same result. Also: migration between
the formats keeps the stage caches, a failed stage leaves the Parquet store unchanged, readers see a new
materialisation, a second writer waits for the lock, and the store choice follows $GTWB_EVIDENCE_STORE."""
import json
import os
import shutil
import unittest

from gtdebug_backend.evidence.analysis import EvidenceAnalysis
from gtdebug_backend.evidence.cli import validate
from gtdebug_backend.evidence.domain import EvidenceError, MatchConfig
from gtdebug_backend.evidence.examples import EXAMPLES
from gtdebug_backend.evidence.materialize import MaterializeRequest, dataset_dir, materialize
from gtdebug_backend.evidence.schema import DatasetSchema
from gtdebug_backend.evidence.stores import (
    STORE_ENV,
    configured_store,
    duckdb_available,
    open_query_engine,
    stored_kinds,
)
from helpers import synth_runs, tmpdir

DV = "eq"
CA = MatchConfig()
CAG = MatchConfig(dist_thr_m=4.0, class_aware=False)
VOLATILE_PROVENANCE = {"created", "updated", "storage"}


def _sorted_rows(rows):
    return sorted(rows, key=repr)


@unittest.skipUnless(duckdb_available(), "duckdb / pyarrow not installed")
class StoreEquivalenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = synth_runs()
        cls.root = tmpdir()
        cls.ev = {}
        cls.q = {}
        cls.a = {}
        cls.rep = {}
        for kind in ("sqlite", "duckdb"):
            ev = os.path.join(cls.root, kind)
            cls.rep[kind] = materialize(cls.req(ev, kind))
            cls.ev[kind] = ev
            cls.q[kind] = open_query_engine(dataset_dir(ev, DV), max_limit=5_000_000)
            cls.a[kind] = EvidenceAnalysis(cls.q[kind])

    @classmethod
    def req(cls, ev, kind, force=False):
        return MaterializeRequest(runs=["synth_a", "synth_b"], dataset_version=DV, evidence_dir=ev,
                                  runs_dir=cls.s["runs_dir"], match_configs=[CA, CAG], store=kind, force=force)

    def both(self, fn):
        return fn("sqlite"), fn("duckdb")

    # ---- stored data
    def test_kinds_and_reports(self):
        self.assertEqual(stored_kinds(dataset_dir(self.ev["sqlite"], DV)), ["sqlite"])
        self.assertEqual(stored_kinds(dataset_dir(self.ev["duckdb"], DV)), ["duckdb"])
        a, b = self.rep["sqlite"], self.rep["duckdb"]
        self.assertEqual(a["tables"], b["tables"])
        self.assertEqual([(s["stage"], s["fingerprint"], s.get("rows")) for s in a["stages"]],
                         [(s["stage"], s["fingerprint"], s.get("rows")) for s in b["stages"]])

    def test_every_table_identical(self):
        names = [t["name"] for t in self.q["sqlite"].tables()]
        self.assertEqual(names, [t["name"] for t in self.q["duckdb"].tables()])
        for t in names:
            with self.subTest(table=t):
                ra, rb = self.both(lambda k, t=t: self.q[k].execute(f'SELECT * FROM "{t}"', limit=5_000_000))
                self.assertEqual(ra.columns, rb.columns)
                rows_a, rows_b = ra.rows, rb.rows
                if t == "stage_cache":            # computed_at is a wall-clock time
                    i = ra.columns.index("computed_at")
                    rows_a = [r[:i] + r[i + 1:] for r in rows_a]
                    rows_b = [r[:i] + r[i + 1:] for r in rows_b]
                if t == "provenance":
                    rows_a = [r for r in rows_a if r[0] not in VOLATILE_PROVENANCE]
                    rows_b = [r for r in rows_b if r[0] not in VOLATILE_PROVENANCE]
                self.assertEqual(_sorted_rows(rows_a), _sorted_rows(rows_b))

    def test_tables_catalogue(self):
        ta, tb = self.both(lambda k: self.q[k].tables())
        for x, y in zip(ta, tb, strict=True):
            self.assertEqual((x["name"], x["kind"], x["rows"]), (y["name"], y["kind"], y["rows"]))
            self.assertEqual([c["name"] for c in x["columns"]], [c["name"] for c in y["columns"]])
            if x["kind"] == "table":
                self.assertEqual(x["columns"], y["columns"])
        for k in ("sqlite", "duckdb"):
            v = validate(self.ev[k], DV)
            self.assertTrue(v["ok"], (k, v["problems"]))

    # ---- queries
    def test_examples_identical(self):
        for ex in EXAMPLES:
            if ex["id"] == "provenance":
                continue
            with self.subTest(example=ex["id"]):
                ra, rb = self.both(lambda k, ex=ex: self.q[k].execute(ex["sql"], limit=50_000))
                self.assertEqual(ra.columns, rb.columns)
                self.assertEqual(ra.rows, rb.rows)
                self.assertEqual(ra.truncated, rb.truncated)

    def test_sqlite_semantics(self):
        sql = ("SELECT 7 / 2, -7 / 2, COUNT(*) / 10, 1 = 1, CAST(trunc(29.9 / 10) AS INT), "
               "(SELECT gt_id FROM object_state ORDER BY lidar_points_in_gt_box, obj_key LIMIT 1), "
               "(SELECT gt_id FROM object_state ORDER BY lidar_points_in_gt_box DESC, obj_key LIMIT 1) FROM frame_state")
        ra, rb = self.both(lambda k: self.q[k].execute(sql))
        self.assertEqual(ra.rows, rb.rows)
        self.assertEqual(ra.rows[0][:5], [3, -3, 2, 1, 2])

    def test_error_messages(self):
        for k in ("sqlite", "duckdb"):
            with self.assertRaises(EvidenceError) as cm:
                self.q[k].execute("SELECT nonexistent_col FROM object_state")
            self.assertIn("no such column", cm.exception.message, k)
            with self.assertRaises(EvidenceError) as cm:
                self.q[k].execute("SELECT * FROM no_table")
            self.assertIn("no such table", cm.exception.message, k)

    def test_duckdb_sandbox(self):
        q = self.q["duckdb"]
        outside = os.path.join(self.root, "sqlite", DV, "evidence.sqlite").replace("\\", "/")
        for sql in (f"SELECT * FROM read_csv('{outside}')", f"SELECT * FROM read_text('{outside}')",
                    "SELECT * FROM glob('/*')", f"SELECT * FROM read_parquet('{outside}')",
                    "COPY object_state TO 'x.csv'", "INSTALL httpfs", "SET enable_external_access = true",
                    "WITH x AS (SELECT 1) SELECT * FROM x; SELECT 1", "EXPLAIN SELECT 1", "CALL pragma_version()",
                    "SELECT * FROM object_state; COPY object_state TO 'x.csv'"):
            with self.subTest(sql=sql), self.assertRaises(EvidenceError):
                q.execute(sql)
        self.assertEqual(q.execute("SELECT COUNT(*) FROM model").rows, [[2]])

    # ---- analysis paths of the API
    def test_cohort_eval_identical(self):
        wheres = [None, "class = 'car' AND distance_m > 30", "manual = 1"]
        wheres += [ex["where"] for ex in EXAMPLES if ex.get("where")]
        for w in wheres:
            for mode in ("auto", "all", "near_cohort"):
                with self.subTest(where=w, fp_mode=mode):
                    ra, rb = self.both(lambda k, w=w, mode=mode: _try(
                        lambda: self.a[k].cohort_eval(w, ["synth_a", "synth_b"], CA.id, fp_mode=mode)))
                    self.assertEqual(ra, rb)
        ra, rb = self.both(lambda k: self.a[k].cohort_eval("class = 'car'", ["synth_b"], CAG.id, fp_mode="predicate",
                                                            fp_where="score >= 0.5"))
        self.assertEqual(ra, rb)

    def test_forensics_identical(self):
        for model, base in (("synth_a", "synth_b"), ("synth_b", None)):
            for cid in (CA.id, CAG.id):
                with self.subTest(model=model, config=cid):
                    ra, rb = self.both(lambda k, m=model, b=base, c=cid: self.a[k].forensics(m, c, baseline_model_id=b))
                    self.assertEqual(ra, rb)
        self.assertEqual(*self.both(lambda k: self.a[k].models()))
        self.assertEqual(*self.both(lambda k: self.a[k].match_configs()))

    # ---- migration between the formats keeps the caches and the data
    def test_migration_both_ways(self):
        for src, dst in (("sqlite", "duckdb"), ("duckdb", "sqlite")):
            with self.subTest(src=src, dst=dst):
                ev = os.path.join(tmpdir(), "mig")
                shutil.copytree(self.ev[src], ev, ignore=shutil.ignore_patterns(".lock"))
                rep = materialize(self.req(ev, dst))
                self.assertEqual(rep["computed_stages"], 0)
                self.assertEqual(stored_kinds(dataset_dir(ev, DV)), [dst])
                q = open_query_engine(dataset_dir(ev, DV), max_limit=5_000_000)
                for t in ("object_state", "prediction", "evaluation_record", "fp_forensics", "match"):
                    self.assertEqual(_sorted_rows(q.execute(f"SELECT * FROM {t}", limit=5_000_000).rows),
                                     _sorted_rows(self.q[src].execute(f"SELECT * FROM {t}", limit=5_000_000).rows))
                self.assertTrue(validate(ev, DV)["ok"])
                with open(os.path.join(dataset_dir(ev, DV), "manifest.json"), encoding="utf-8") as f:
                    self.assertEqual(json.load(f)["storage"]["engine"], "sqlite" if dst == "sqlite" else "duckdb+parquet")

    # ---- Parquet store: crash safety, readers, writer lock
    def test_failed_stage_leaves_store_unchanged(self):
        from gtdebug_backend.evidence import parquet_store as ps
        ev = os.path.join(tmpdir(), "crash")
        shutil.copytree(self.ev["duckdb"], ev, ignore=shutil.ignore_patterns(".lock"))
        root = ps.parquet_root(dataset_dir(ev, DV))
        with open(ps.catalog_path(root), "rb") as f:
            cat_before = f.read()
        files_before = sorted(ps.catalog_files(ps.read_catalog(root) or {}))
        with open(os.path.join(dataset_dir(ev, DV), "manifest.json"), encoding="utf-8") as f:
            man = json.load(f)
        st = ps.ParquetEvidenceStore(dataset_dir(ev, DV), DatasetSchema(man["gt"]["camera_ids"]))
        try:
            st.ensure_schema()
            with self.assertRaises(RuntimeError), st.stage():
                st.delete_model_outputs("synth_a")
                st.replace_evaluation("synth_b", CA.id, [], [], [])
                raise RuntimeError("crash in the middle of a stage")
            counts = {k: v for k, v in st.table_counts().items() if k != "provenance"}
            self.assertEqual(counts, self.rep["duckdb"]["tables"])
        finally:
            st.close()
        with open(ps.catalog_path(root), "rb") as f:
            self.assertEqual(f.read(), cat_before)
        on_disk = sorted(os.path.relpath(os.path.join(dp, fn), root).replace("\\", "/")
                         for dp, _d, fns in os.walk(root) for fn in fns if fn.endswith(".parquet"))
        self.assertEqual(on_disk, files_before)
        q = open_query_engine(dataset_dir(ev, DV))
        self.assertEqual(q.execute("SELECT COUNT(*) FROM prediction").rows[0][0], self.rep["duckdb"]["tables"]["prediction"])

    def test_reader_sees_new_materialisation(self):
        ev = os.path.join(tmpdir(), "reader")
        materialize(MaterializeRequest(runs=["synth_a"], dataset_version=DV, evidence_dir=ev,
                                       runs_dir=self.s["runs_dir"], match_configs=[CA], store="duckdb"))
        q = open_query_engine(dataset_dir(ev, DV))
        self.assertEqual(q.execute("SELECT COUNT(*) FROM match_config").rows, [[1]])
        rep = materialize(MaterializeRequest(runs=["synth_a"], dataset_version=DV, evidence_dir=ev,
                                             runs_dir=self.s["runs_dir"], match_configs=[CA, CAG], store="duckdb"))
        self.assertEqual(rep["computed_stages"], 1)
        self.assertEqual(q.execute("SELECT COUNT(*) FROM match_config").rows, [[2]])
        n = q.execute("SELECT COUNT(*) FROM evaluation_record WHERE match_config_id = ?", [CAG.id]).rows[0][0]
        self.assertGreater(n, 0)
        # --force rebuilds from scratch; the replaced files are gone, the reader follows
        materialize(MaterializeRequest(runs=["synth_a"], dataset_version=DV, evidence_dir=ev,
                                       runs_dir=self.s["runs_dir"], match_configs=[CA], store="duckdb", force=True))
        self.assertEqual(q.execute("SELECT COUNT(*) FROM match_config").rows, [[1]])

    def test_second_writer_waits_for_lock(self):
        from gtdebug_backend.evidence import parquet_store as ps
        ev = os.path.join(tmpdir(), "lock")
        shutil.copytree(self.ev["duckdb"], ev, ignore=shutil.ignore_patterns(".lock"))
        schema = DatasetSchema([])
        first = ps.ParquetEvidenceStore(dataset_dir(ev, DV), schema)
        old = ps.LOCK_TIMEOUT_S
        ps.LOCK_TIMEOUT_S = 0.3
        try:
            with self.assertRaises(EvidenceError):
                ps.ParquetEvidenceStore(dataset_dir(ev, DV), schema)
        finally:
            ps.LOCK_TIMEOUT_S = old
            first.close()
        ps.ParquetEvidenceStore(dataset_dir(ev, DV), schema).close()   # free again

    def test_store_choice(self):
        old = os.environ.get(STORE_ENV)
        try:
            for v, want in (("", "duckdb"), ("auto", "duckdb"), ("duckdb", "duckdb"), ("sqlite", "sqlite"),
                            ("SQLite", "sqlite")):
                os.environ[STORE_ENV] = v
                self.assertEqual(configured_store(), want, v)
            os.environ[STORE_ENV] = "postgres"
            with self.assertRaises(EvidenceError):
                configured_store()
            self.assertEqual(configured_store("sqlite"), "sqlite")
            # a query uses the store on disk even when the other one is configured
            os.environ[STORE_ENV] = "duckdb"
            self.assertEqual(type(open_query_engine(dataset_dir(self.ev["sqlite"], DV))).__name__, "ReadOnlySQLQueryEngine")
            os.environ[STORE_ENV] = "sqlite"
            self.assertEqual(type(open_query_engine(dataset_dir(self.ev["duckdb"], DV))).__name__, "DuckDBQueryEngine")
        finally:
            if old is None:
                os.environ.pop(STORE_ENV, None)
            else:
                os.environ[STORE_ENV] = old


@unittest.skipUnless(duckdb_available(), "duckdb / pyarrow not installed")
class SignatureStoreEquivalenceTests(unittest.TestCase):
    """The sig: stage (fp_signature, FP clusters) on both stores."""

    def test_fp_signature_identical(self):
        from explain_helpers import explain_runs
        runs = explain_runs()["runs_dir"]
        q = {}
        for kind in ("sqlite", "duckdb"):
            ev = os.path.join(tmpdir(), kind)
            materialize(MaterializeRequest(runs=["x"], dataset_version="sig", evidence_dir=ev, runs_dir=runs,
                                           match_configs=[CA], signatures=True, store=kind))
            q[kind] = open_query_engine(dataset_dir(ev, "sig"), max_limit=1_000_000)
        ra, rb = (q[k].execute("SELECT * FROM fp_signature ORDER BY eval_key", limit=1_000_000) for k in ("sqlite", "duckdb"))
        self.assertGreater(len(ra.rows), 0)
        self.assertEqual((ra.columns, ra.rows), (rb.columns, rb.rows))
        for ex in [e for e in EXAMPLES if e["id"].startswith("fp_")]:
            with self.subTest(example=ex["id"]):
                xa, xb = (q[k].execute(ex["sql"], limit=50_000) for k in ("sqlite", "duckdb"))
                self.assertEqual((xa.columns, xa.rows), (xb.columns, xb.rows))


def _try(fn):
    """Result or the error message (both stores must fail the same way, e.g. a GT-only column in fp_mode=predicate)."""
    try:
        return fn()
    except EvidenceError as e:
        return ("error", type(e).__name__)
