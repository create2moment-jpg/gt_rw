"""loomy_direct through the W24 disk cache: read-through of Delta / parquet / data_lake files (second open never
touches the source), link resolution from the cache, and an integration run over the real test data (skips when it
is absent): first vs second open, digest = sha256 for every data_lake file, export into the cache's bundles
namespace. Cache roots are temp folders outside the workspace; real data never enters tests/."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path

import fixtures
from gtdebug_loomy_direct import cache_io, dataset, delta, export, paths
from gtdebug_loomy_direct.export import DEFAULT_DATA_ROOT

DATA_ROOT = os.environ.get("LOOMY_TEST_DATA", DEFAULT_DATA_ROOT)
HAVE_DATA = os.path.isdir(os.path.join(DATA_ROOT, "train", "data_lake"))
WS = Path(__file__).resolve().parents[2]


def temp_dir(prefix: str) -> str:
    d = tempfile.mkdtemp(prefix=prefix)
    assert not os.path.normcase(os.path.realpath(d)).startswith(os.path.normcase(str(WS))), d
    return d


class CachedIOUnitTests(unittest.TestCase):
    def setUp(self):
        self.base = temp_dir("gtwb_src_")
        self.root = temp_dir("gtwb_cache_")
        pq, self.expected = fixtures.build_parquet()
        fixtures.write_delta_table(os.path.join(self.base, "train", "tbl"), {"part-0.parquet": pq},
                                   [[{"protocol": {"minReaderVersion": 1}},
                                     {"add": {"path": "part-0.parquet", "partitionValues": {}, "size": len(pq)}}]])
        with open(os.path.join(self.base, "tiny_test"), "w", encoding="utf-8") as f:
            f.write("train")  # git symlink placeholder (checkout without symlink support)

    def tearDown(self):
        shutil.rmtree(self.base, ignore_errors=True)
        shutil.rmtree(self.root, ignore_errors=True)

    def test_second_read_never_touches_source(self):
        cio = cache_io.open_cached(self.base, cache_root=self.root, source_name="unit")
        tbl = os.path.join(self.base, "train", "tbl")
        with paths.use_io(cio):
            rows1 = delta.read_rows(tbl)
            res1 = paths.resolve_link(os.path.join(self.base, "tiny_test"))
        self.assertGreater(cio.source.ops["open"], 0)
        cio.source.ops.clear()
        cio2 = cache_io.open_cached(self.base, cache_root=self.root, source_name="unit")  # a new process / open
        with paths.use_io(cio2):
            rows2 = delta.read_rows(tbl)
            res2 = paths.resolve_link(os.path.join(self.base, "tiny_test"))
        self.assertEqual(dict(cio2.source.ops), {}, "second open: no list / stat / open on the source")
        strip = [{k: v for k, v in r.items() if k != "_file"} for r in rows1]
        self.assertEqual(strip, self.expected)
        self.assertEqual(rows1, rows2)
        self.assertEqual(os.path.normcase(str(res1)), os.path.normcase(os.path.join(self.base, "train")))
        self.assertEqual(res1, res2)
        self.assertEqual(res1, paths.LocalIO().resolve_link(os.path.join(self.base, "tiny_test")))

    def test_os_symlink_resolution(self):
        link = os.path.join(self.base, "val")
        try:
            os.symlink("train", link, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks not permitted here")
        cio = cache_io.open_cached(self.base, cache_root=self.root, source_name="unit")
        with paths.use_io(cio):
            self.assertEqual(os.path.normcase(str(paths.resolve_link(link))),
                             os.path.normcase(os.path.join(self.base, "train")))
            self.assertTrue(paths.is_dir(link))
            self.assertIn("tbl", paths.listdir(link))

    def test_default_io_restored(self):
        cio = cache_io.open_cached(self.base, cache_root=self.root, source_name="unit")
        before = paths.get_io()
        with paths.use_io(cio):
            self.assertIs(paths.get_io(), cio)
        self.assertIs(paths.get_io(), before)


def open_all(data_root: str, split: str = "tiny_test") -> dict:
    """Everything a viewer needs: catalog, frames, every datum's bytes (images, PCD, labels), one PCD parsed."""
    t0 = time.perf_counter()
    lay = dataset.SplitLayout.resolve(data_root, split)
    cat = dataset.Catalog(lay)
    n_bytes = n_files = 0
    frames = 0
    for rec in cat.recordings():
        rf = dataset.build_frames(cat, rec)
        for fr in rf.frames:
            frames += 1
            for d in [s["image"] for s in fr.images.values()] + [fr.lidar["point_cloud"], fr.radar["point_cloud"],
                                                                 fr.label["annotation"]]:
                n_bytes += len(paths.read_bytes(cat.datum_path(d)))
                n_files += 1
        dataset.load_points(cat, rf.frames[0].lidar)
    return {"s": time.perf_counter() - t0, "frames": frames, "files": n_files, "bytes": n_bytes}


@unittest.skipUnless(HAVE_DATA, f"reference test data not found at {DATA_ROOT}")
class RealDataCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = temp_dir("gtwb_real_cache_")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    def test_01_digest_is_sha256(self):
        lake = os.path.join(DATA_ROOT, "train", "data_lake")
        bad = []
        names = paths.listdir(lake)
        for n in names:
            dg = n.split(".")[0]
            if hashlib.sha256(paths.read_bytes(os.path.join(lake, n))).hexdigest() != dg:
                bad.append(n)
        self.assertGreater(len(names), 300)
        self.assertEqual(bad, [], "Loomy data_lake digest = sha256 of the file content")

    def test_02_first_vs_second_open(self):
        cio = cache_io.open_cached(DATA_ROOT, cache_root=self.root)
        with paths.use_io(cio):
            first = open_all(DATA_ROOT)
        ops1 = dict(cio.source.ops)
        cio2 = cache_io.open_cached(DATA_ROOT, cache_root=self.root)
        with paths.use_io(cio2):
            second = open_all(DATA_ROOT)
        print(f"\n  real tiny_test open: first {first['s']:.2f} s ({ops1}), second {second['s']:.2f} s "
              f"(source ops {dict(cio2.source.ops)}); {second['files']} datum files, {second['bytes'] / 1e6:.0f} MB")
        self.assertEqual(first["frames"], 20)
        self.assertEqual((first["files"], first["bytes"]), (second["files"], second["bytes"]))
        self.assertEqual(dict(cio2.source.ops), {}, "the second open never touches the source")
        self.assertGreater(ops1.get("open", 0), 100)

    def test_03_export_into_cache_bundles(self):
        old = os.environ.get("GTWB_CACHE_ROOT")
        os.environ["GTWB_CACHE_ROOT"] = self.root
        try:
            export.main(["--split", "tiny_test", "--cache", "--to-cache", "--max-frames", "1", "--run-id", "t_cache",
                         "--max-lidar-points", "2000", "--with-lidar", "--data-root", DATA_ROOT])
        finally:
            if old is None:
                os.environ.pop("GTWB_CACHE_ROOT", None)
            else:
                os.environ["GTWB_CACHE_ROOT"] = old
        run = os.path.join(self.root, "bundles", "t_cache")
        with open(os.path.join(run, "manifest.json"), encoding="utf-8") as f:
            m = json.load(f)
        self.assertEqual(m["source"]["kind"], "loomy_direct")
        self.assertTrue(m["source"]["cache"]["read_through"])
        seq = m["sequences"][0]["id"]
        with open(os.path.join(run, "frames", seq, "000000.json"), encoding="utf-8") as f:
            fr = json.load(f)
        ds = fr["loomy"]["datums"]
        self.assertEqual(len(ds), 8)  # 5 images + lidar + radar + label
        self.assertTrue(all(d["rel"].startswith("train/data_lake/") for d in ds))
        _cfg, disk, _src = cache_io.import_resources()
        dc = disk.DiskCache(self.root, max_bytes=10**12, min_free_bytes=0)
        self.assertIsNotNone(dc.entry("bundle:t_cache"))
        self.assertEqual(paths.get_io().__class__.__name__, "LocalIO", "export restores the default I/O")

    def test_04_lidar_is_opt_in(self):
        """Without --with-lidar the same frames are exported, with no lidar points, sensor or datum."""
        old = os.environ.get("GTWB_CACHE_ROOT")
        os.environ["GTWB_CACHE_ROOT"] = self.root
        try:
            export.main(["--split", "tiny_test", "--cache", "--to-cache", "--max-frames", "1", "--run-id", "t_nolidar",
                         "--data-root", DATA_ROOT])
        finally:
            if old is None:
                os.environ.pop("GTWB_CACHE_ROOT", None)
            else:
                os.environ["GTWB_CACHE_ROOT"] = old
        run = os.path.join(self.root, "bundles", "t_nolidar")
        with open(os.path.join(run, "manifest.json"), encoding="utf-8") as f:
            m = json.load(f)
        self.assertEqual([s["id"] for s in m["model"]["sensors"] if s["kind"] != "camera"], ["radar"])
        self.assertIn("reference lidar not loaded (opt-in: --with-lidar", m["source"]["notes"])
        seq = m["sequences"][0]["id"]
        with open(os.path.join(run, "frames", seq, "000000.json"), encoding="utf-8") as f:
            fr = json.load(f)
        self.assertEqual(len(fr["loomy"]["datums"]), 7)   # 5 images + radar + label
        self.assertNotIn("lidar_sample", fr["loomy"])
        self.assertEqual(list(fr["sensor_stats"]["points"]), ["radar"])
        from pathlib import Path

        from gtdebug_loomy_direct import checks
        res = checks.check_bundle(Path(run))
        self.assertIsNone(res["boxes_with_lidar"])   # n/a, not 0
        self.assertIn("no lidar exported", res["lidar_note"])


if __name__ == "__main__":
    unittest.main()
