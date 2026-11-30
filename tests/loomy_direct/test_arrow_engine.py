"""U1 (decision 0003): the pyarrow/deltalake engines return exactly what the stdlib readers return.

- library-written files: every codec, nested STRUCT/LIST/MAP, timestamps, INT96, strings vs binary;
- Delta tables written by deltalake: log replay + pyarrow vs deltalake itself; checkpoint-only logs go to deltalake;
- the reference's real Loomy test data (skipped when absent): stdlib vs pyarrow on all 13 Delta tables, row for row.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import math
import os
import shutil
import tempfile
import unittest

try:
    import deltalake
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:  # the stdlib runner without the dev environment
    raise unittest.SkipTest("pyarrow/deltalake not installed (uv sync)") from None

from gtdebug_loomy_direct import arrow_engine, delta, parquet, paths
from gtdebug_loomy_direct.export import DEFAULT_DATA_ROOT

DATA_ROOT = os.environ.get("LOOMY_TEST_DATA", DEFAULT_DATA_ROOT)
HAVE_DATA = os.path.isdir(os.path.join(DATA_ROOT, "train", "data_lake"))


@contextlib.contextmanager
def engine(name: str):
    old = os.environ.get(arrow_engine.ENGINE_ENV)
    os.environ[arrow_engine.ENGINE_ENV] = name
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(arrow_engine.ENGINE_ENV, None)
        else:
            os.environ[arrow_engine.ENGINE_ENV] = old


def norm(v):
    """Deep value with NaN made comparable."""
    if isinstance(v, float) and math.isnan(v):
        return "NaN"
    if isinstance(v, dict):
        return {k: norm(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [norm(x) for x in v]
    return v


def sample_table() -> pa.Table:
    ts = [dt.datetime(2026, 1, 1, 12, 0, 0, 123000), None, dt.datetime(1999, 12, 31, 23, 59, 59)]
    return pa.table({
        "id": pa.array([1, 2, 3], pa.int64()),
        "f": pa.array([1.5, float("nan"), None], pa.float32()),
        "name": pa.array(["a", None, "ü"], pa.string()),
        "blob": pa.array([b"\x00\x01", b"", None], pa.binary()),
        "ts_ms": pa.array(ts, pa.timestamp("ms")),
        "ts_us": pa.array(ts, pa.timestamp("us", tz="UTC")),
        "day": pa.array([dt.date(2026, 1, 1), None, dt.date(1970, 1, 2)], pa.date32()),
        "s": pa.array([{"x": 1.0, "tags": ["p", "q"]}, None, {"x": None, "tags": []}],
                      pa.struct([("x", pa.float64()), ("tags", pa.list_(pa.string()))])),
        "l": pa.array([[1, 2], [], None], pa.list_(pa.int32())),
        "m": pa.array([[("k", 1), ("j", 2)], None, []], pa.map_(pa.string(), pa.int64())),
        "nested": pa.array([[{"a": [1]}], None, [{"a": None}]], pa.list_(pa.struct([("a", pa.list_(pa.int16()))]))),
    })


class ParquetEngineEquivalence(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="u1_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write(self, name: str, table: pa.Table, **kw) -> str:
        p = os.path.join(self.tmp, name)
        pq.write_table(table, p, **kw)
        return p

    def both(self, path: str, columns=None):
        with engine("stdlib"):
            s = parquet.read_table(path, columns)
        with engine("arrow"):
            a = parquet.read_table(path, columns)
        return s, a

    def test_same_rows_for_codecs_the_stdlib_reader_handles(self):
        for codec in ("none", "snappy", "gzip"):
            for v2 in (False, True):
                p = self.write(f"t_{codec}_{v2}.parquet", sample_table(), compression=codec,
                               data_page_version="2.0" if v2 else "1.0")
                s, a = self.both(p)
                self.assertEqual(norm(a), norm(s), f"{codec} v2={v2}")
                s, a = self.both(p, ["m", "id", "missing"])
                self.assertEqual(norm(a), norm(s))
                self.assertEqual(list(a[0]), ["id", "m"])

    def test_contract_values(self):
        p = self.write("c.parquet", sample_table(), compression="snappy")
        with engine("arrow"):
            r = parquet.read_table(p)[0]
        self.assertEqual(r["ts_ms"], 1767268800123)          # physical int64 in the file's unit
        self.assertIsInstance(r["day"], int)
        self.assertEqual(r["m"], {"k": 1, "j": 2})            # MAP -> dict
        self.assertIsInstance(r["name"], str)
        self.assertIsInstance(r["blob"], bytes)

    def test_int96_nanoseconds(self):
        t = pa.table({"t": pa.array([dt.datetime(2020, 5, 17, 1, 2, 3, 456789)], pa.timestamp("ns"))})
        p = self.write("i96.parquet", t, use_deprecated_int96_timestamps=True, compression="snappy")
        s, a = self.both(p)
        self.assertEqual(a, s)

    def test_codecs_only_the_library_reads(self):
        for codec in ("zstd", "lz4", "brotli"):
            p = self.write(f"x_{codec}.parquet", sample_table(), compression=codec)
            ref = self.write(f"x_{codec}_ref.parquet", sample_table(), compression="snappy")
            with engine("stdlib"), self.assertRaises(parquet.ParquetError):
                parquet.read_table(p)
            with engine("arrow"):
                lib = parquet.read_table(p)
            with engine("stdlib"):
                self.assertEqual(norm(lib), norm(parquet.read_table(ref)))  # same rows as the stdlib reads of snappy

    def test_errors_keep_the_contract(self):
        p = os.path.join(self.tmp, "bad.parquet")
        with open(p, "wb") as fh:
            fh.write(b"PAR1" + b"\x00" * 20 + b"PAR1")
        with engine("arrow"), self.assertRaises(parquet.ParquetError):
            parquet.read_table(p)


class EngineSelection(unittest.TestCase):
    def test_fallback_when_the_library_is_missing(self):
        saved = arrow_engine.HAVE_ARROW, arrow_engine.HAVE_DELTALAKE
        arrow_engine.HAVE_ARROW = arrow_engine.HAVE_DELTALAKE = False
        try:
            with engine("auto"):
                self.assertEqual(arrow_engine.engine(), "stdlib")
                self.assertFalse(arrow_engine.delta_library_available())
            with engine("arrow"), self.assertRaises(ImportError):
                arrow_engine.engine()
        finally:
            arrow_engine.HAVE_ARROW, arrow_engine.HAVE_DELTALAKE = saved
        with engine("auto"):
            self.assertEqual(arrow_engine.engine(), "arrow")
        with engine("bogus"), self.assertRaises(ValueError):
            arrow_engine.engine()


class DeltaEngineEquivalence(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="u1d_")
        self.root = os.path.join(self.tmp, "tbl")
        base = pa.table({"id": [1, 2, 3, 4], "part": ["a", "a", "b", "b"], "v": [0.5, None, 2.5, 3.0]})
        deltalake.write_deltalake(self.root, base, partition_by=["part"])
        deltalake.write_deltalake(self.root, pa.table({"id": [5], "part": ["c"], "v": [9.0]}), mode="append",
                                  partition_by=["part"])
        deltalake.write_deltalake(self.root, pa.table({"id": [6, 7], "part": ["a", "d"], "v": [1.0, 2.0]}),
                                  mode="overwrite", partition_by=["part"])  # remove actions for the old files

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    @staticmethod
    def key(rows):
        return sorted((norm({k: v for k, v in r.items() if k != "_file"}) for r in rows), key=repr)

    def test_log_replay_matches_deltalake(self):
        with engine("arrow"):
            replay = delta.read_rows(self.root)
            lib = arrow_engine.read_delta_table(self.root)
        with engine("stdlib"):
            stdlib = delta.read_rows(self.root)
        self.assertEqual(self.key(replay), self.key(lib))
        self.assertEqual(self.key(replay), self.key(stdlib))
        self.assertEqual(sorted(r["id"] for r in replay), [6, 7])

    def test_checkpoint_only_log_goes_to_deltalake(self):
        deltalake.DeltaTable(self.root).create_checkpoint()
        log = os.path.join(self.root, "_delta_log")
        for n in os.listdir(log):
            if n.endswith(".json") and int(n[:-5]) < 2:
                os.remove(os.path.join(log, n))
        with self.assertRaises(delta.DeltaUnsupported):
            delta.load_log(self.root)
        with engine("arrow"):
            rows = delta.read_rows(self.root, ["id", "part"])
        self.assertEqual(sorted((r["id"], r["part"]) for r in rows), [(6, "a"), (7, "d")])
        with engine("stdlib"), self.assertRaises(delta.DeltaUnsupported):
            delta.read_rows(self.root)


@unittest.skipUnless(HAVE_DATA, f"reference test data not found at {DATA_ROOT}")
class RealLoomyDataEquivalence(unittest.TestCase):
    """Read-only over the reference's test data (PROJECT_RULES mode 1)."""

    def tables(self):
        root = paths.long_path(DATA_ROOT)
        out = [dp for dp, dn, _fn in os.walk(root) if "_delta_log" in dn]
        self.assertGreater(len(out), 0)
        return out

    def test_every_table_same_rows_with_both_engines(self):
        n_rows = 0
        for t in self.tables():
            with self.subTest(table=os.path.basename(t)):
                with engine("stdlib"):
                    s = delta.read_rows(t)
                with engine("arrow"):
                    a = delta.read_rows(t)
                self.assertEqual(len(a), len(s))
                self.assertEqual(norm(a), norm(s))
                n_rows += len(s)
        self.assertGreater(n_rows, 0)
