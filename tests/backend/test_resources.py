"""W24 data cache and resource management: config (roots, refusal, limits), DiskCache (atomicity under interruption,
LRU / quota / pin / gc / min_free with a fake disk probe, integrity, two-process access, locking), read-through
sources (second read hits the cache, the source is untouched), prefetch (window, cancellation on jumps, bounded
queue, foreground priority).

Every cache root is a fresh folder in the system temp dir (never the user's default root, never inside the
workspace or the reference). POSIX-only branches are marked "Linux-verified only on the target".
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from gtdebug_backend.resources import config as C
from gtdebug_backend.resources import disk as D
from gtdebug_backend.resources import prefetch as P
from gtdebug_backend.resources import sources as S
from helpers import BACKEND, WS, standin_source_kinds

_roots: list[str] = []


def temp_root() -> str:
    r = tempfile.mkdtemp(prefix="gtwb_cache_test_")
    assert not C.is_inside(r, WS), f"system temp {r} is inside the workspace; set TEMP elsewhere"
    _roots.append(r)
    return r


def tearDownModule():
    for r in _roots:
        shutil.rmtree(r, ignore_errors=True)


class FakeDisk:
    """Disk probe: a drive of ``capacity`` bytes whose only content is the cache (+ ``other`` bytes)."""

    def __init__(self, capacity: int, other: int = 0):
        self.capacity, self.other = capacity, other
        self.cache: D.DiskCache | None = None

    def __call__(self, _path: str) -> D.DiskUsage:
        used = self.other + (self.cache.total_bytes() if self.cache else 0)
        return D.DiskUsage(self.capacity, used, self.capacity - used)


def make_cache(root=None, *, max_bytes=10_000, min_free=0, quotas=None, capacity=10**12, other=0, clock=None, **kw):
    probe = FakeDisk(capacity, other)
    t = [1000.0]

    def tick():
        t[0] += 1.0
        return t[0]

    c = D.DiskCache(root or temp_root(), max_bytes=max_bytes, min_free_bytes=min_free, quotas=quotas, probe=probe,
                    clock=clock or tick, regenerable_kinds=kw.pop("regenerable_kinds", ("dataset_export",)), **kw)
    probe.cache = c
    return c, probe


def key(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


# ================================================================================================ config


class ConfigTests(unittest.TestCase):
    def test_default_root_linux_xdg(self):  # POSIX branch, pure logic (runs everywhere)
        self.assertEqual(C.default_cache_root({"XDG_CACHE_HOME": "/data/xdg"}, "linux", "/home/u"),
                         "/data/xdg/gt_workbench")
        self.assertEqual(C.default_cache_root({}, "linux", "/home/u"), "/home/u/.cache/gt_workbench")
        # relative XDG values are invalid per the spec and ignored
        self.assertEqual(C.default_cache_root({"XDG_CACHE_HOME": "rel"}, "linux", "/home/u"),
                         "/home/u/.cache/gt_workbench")
        self.assertEqual(C.default_cache_root({}, "darwin", "/Users/u"),
                         "/Users/u/Library/Caches/gt_workbench")

    def test_default_root_windows(self):
        self.assertEqual(C.default_cache_root({"LOCALAPPDATA": r"C:\Users\u\AppData\Local"}, "win32", r"C:\Users\u"),
                         os.path.join(r"C:\Users\u\AppData\Local", "gt_workbench", "cache"))

    def test_refuses_unsafe_roots(self):
        ref = C.reference_root()
        forb = C.forbidden_roots()
        repo = C.git_repo_root()
        self.assertTrue(any(f == repo for _, f in forb))
        self.assertTrue(C.root_problems(os.path.join(repo, "artifacts", "cache"), forb))
        self.assertTrue(C.root_problems(os.path.dirname(repo), forb), "a root containing the repo is refused")
        if ref:
            self.assertTrue(any("reference" in p for p in C.root_problems(os.path.join(ref, "x"), forb)))
        self.assertTrue(C.root_problems("relative/path", forb))
        self.assertTrue(C.root_problems(os.path.abspath(os.sep), forb))
        self.assertTrue(C.root_problems("/home/u", [], home="/home/u") or os.name == "nt")
        self.assertEqual(C.root_problems(temp_root(), forb), [])

    def test_load_config_precedence_and_settings(self):
        root = temp_root()
        cfg = C.load_config(os.path.join(root, "missing.toml"), env={"GTWB_CACHE_ROOT": root})
        self.assertEqual(cfg["cache"]["root"], os.path.abspath(root))
        self.assertEqual(cfg["cache"]["problems"], [])
        self.assertEqual(cfg["disk"]["max_gb"], C.DEFAULTS["disk"]["max_gb"])
        toml = os.path.join(root, "c.toml")
        with open(toml, "w", encoding="utf-8") as f:
            f.write('[disk]\nmax_gb = 7.5\n[prefetch]\nframes_ahead = 5\n')
        cfg = C.load_config(toml, env={"GTWB_CACHE_ROOT": root})
        self.assertEqual((cfg["disk"]["max_gb"], cfg["prefetch"]["frames_ahead"]), (7.5, 5))
        C.save_settings(root, {"disk.max_gb": 3.0, "disk.quota_gb.raw": 1.0})
        cfg = C.load_config(toml, env={"GTWB_CACHE_ROOT": root})
        self.assertEqual((cfg["disk"]["max_gb"], cfg["disk"]["quota_gb"]["raw"]), (3.0, 1.0))
        self.assertEqual(C.limits_view(cfg)["disk.max_gb"], 3.0)
        # env root inside the workspace -> refused, settings there are not read
        bad = C.load_config(toml, env={"GTWB_CACHE_ROOT": os.path.join(str(WS), "artifacts", "x")})
        self.assertTrue(bad["cache"]["problems"])

    def test_validate_limits(self):
        clean, probs = C.validate_limits({"disk.max_gb": 10, "ram.max_mb": 1024, "disk.quota_gb.thumbs": 0.5})
        self.assertEqual(probs, [])
        self.assertEqual(clean["ram.max_mb"], 1024)
        _, probs = C.validate_limits({"disk.max_gb": -1, "cache.root": 1, "ram.max_mb": "x", "disk.quota_gb.zzz": 1})
        self.assertEqual(len(probs), 4)

    def test_capture_run_dir(self):
        root = temp_root()
        p = C.capture_run_dir("eval_2026_11_30", config_path=os.path.join(root, "none.toml"),
                              env={"GTWB_CACHE_ROOT": root})
        self.assertEqual(str(p), os.path.join(os.path.abspath(root), "bundles", "eval_2026_11_30"))
        self.assertTrue(os.path.isdir(os.path.dirname(p)))
        self.assertFalse(p.exists())
        with self.assertRaises(C.ConfigError):
            C.capture_run_dir("../x", env={"GTWB_CACHE_ROOT": root})
        with self.assertRaises(C.ConfigError):
            C.capture_run_dir("r", env={"GTWB_CACHE_ROOT": os.path.join(str(WS), "tmp_cache")})

    @unittest.skipUnless(os.name == "posix", "Linux-verified only on the target: case-sensitive path policy")
    def test_posix_case_sensitive(self):  # pragma: no cover - POSIX only
        self.assertFalse(C.is_inside("/data/Cache/x", "/data/cache"))


# ================================================================================================ DiskCache


class DiskCacheTests(unittest.TestCase):
    def test_put_get_digest_and_integrity(self):
        c, _ = make_cache()
        data = b"hello"
        k = hashlib.sha256(data).hexdigest()
        p = c.put_bytes(k, data, digest_key=True)
        self.assertTrue(p.startswith(c.root))
        self.assertEqual(c.read_bytes(k), data)
        with self.assertRaises(D.CacheError):
            c.put_bytes(key("other"), b"x", digest_key=True)
        # corrupt the file on disk -> verify finds it and removes it
        with open(c.object_path(k), "wb") as f:
            f.write(b"HELLO")
        self.assertIsNone(c.get_path(k, verify=True))
        self.assertIsNone(c.entry(k))
        k2 = hashlib.sha256(b"abc").hexdigest()
        c.put_bytes(k2, b"abc", digest_key=True)
        with open(c.object_path(k2), "wb") as f:
            f.write(b"abd")
        v = c.verify()
        self.assertEqual(v["corrupt"], [k2])

    def test_orphans_and_missing_files_repaired(self):
        c, _ = make_cache()
        k = key("orphan")
        os.makedirs(os.path.dirname(c.object_path(k)), exist_ok=True)
        with open(c.object_path(k), "wb") as f:  # crash between rename and index insert
            f.write(b"x")
        k2 = key("gone")
        c.put_bytes(k2, b"y")
        os.remove(c.object_path(k2))
        v = c.verify()
        self.assertEqual(v["orphans_removed"], 1)
        self.assertEqual(v["missing"], [k2])
        self.assertFalse(os.path.exists(c.object_path(k)))

    def test_lru_quota(self):
        c, _ = make_cache(quotas={"raw": 300})
        ks = [key(f"k{i}") for i in range(4)]
        for k in ks[:3]:
            c.put_bytes(k, b"x" * 100)
        c.get_path(ks[0])  # ks[0] most recently used now -> ks[1] is the LRU
        c.put_bytes(ks[3], b"x" * 100)
        self.assertIsNotNone(c.entry(ks[0]))
        self.assertIsNone(c.entry(ks[1]))
        self.assertEqual(c.usage()["raw"]["bytes"], 300)
        self.assertEqual(c.counters["raw"]["evictions"], 1)

    def test_max_bytes_and_pins(self):
        c, _ = make_cache(max_bytes=250)
        a, b, d = key("a"), key("b"), key("d")
        c.put_bytes(a, b"x" * 100, refs=["dataset:ds1"])
        c.put_bytes(b, b"x" * 100, refs=["dataset:ds2"])
        c.pin("dataset:ds1")
        c.put_bytes(d, b"x" * 100)
        self.assertIsNotNone(c.entry(a), "pinned entry survives although it is the LRU")
        self.assertIsNone(c.entry(b))
        # everything left pinned -> CacheFull, nothing evicted
        c.pin("key:" + d)
        with self.assertRaises(D.CacheFull):
            c.put_bytes(key("e"), b"x" * 100)
        self.assertIsNotNone(c.entry(d))
        self.assertEqual(c.counters["raw"]["uncached"], 1)
        self.assertTrue(c.unpin("key:" + d))

    def test_min_free_with_fake_probe(self):
        # drive of 1000 bytes, 600 used by others; keep 200 free -> cache can hold at most 200
        c, probe = make_cache(max_bytes=10**6, min_free=200, capacity=1000, other=600)
        for i in range(2):
            c.put_bytes(key(f"m{i}"), b"x" * 100)
        self.assertEqual(c.total_bytes(), 200)
        c.put_bytes(key("m2"), b"x" * 100)  # needs one eviction to keep 200 free
        self.assertEqual(c.total_bytes(), 200)
        self.assertIsNone(c.entry(key("m0")))
        probe.other = 900  # someone else filled the drive: gc frees down to the floor
        plan = c.gc(dry_run=True)
        self.assertEqual(plan["would_free"]["bytes"], 200)
        res = c.gc(dry_run=False)
        self.assertEqual(res["result"]["freed_bytes"], 200)
        self.assertEqual(c.total_bytes(), 0)
        self.assertFalse(res["satisfied"])  # still below the floor (others' data): reported, never "fixed" by force

    def test_bundles_running_capture_and_clear_scopes(self):
        c, _ = make_cache(max_bytes=10**6)
        def bundle(run, kind, state=None, updated=None, size=1000):
            d = os.path.join(c.root, "bundles", run)
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "manifest.json"), "w") as f:
                json.dump({"source": {"kind": kind}}, f)
            with open(os.path.join(d, "blob.bin"), "wb") as f:
                f.write(b"\0" * size)
            if state:
                with open(os.path.join(d, "progress.json"), "w") as f:
                    json.dump({"state": state, "updated": updated or time.strftime("%Y-%m-%dT%H:%M:%S+00:00",
                                                                                     time.gmtime())}, f)
        bundle("exp", "dataset_export")
        bundle("cap", "gt_capture", state="finished")
        bundle("live", "gt_capture", state="running")
        bundle("dead", "gt_capture", state="running", updated="2026-01-01T00:00:00+00:00")
        c.sync_bundles()
        self.assertEqual({e.run_id for e in c.entries("bundles")}, {"exp", "cap", "live", "dead"})
        # objects: one exclusive to run exp, one shared with a dataset
        ex, sh = key("ex"), key("sh")
        c.put_bytes(ex, b"e" * 10, refs=["run:exp"])
        c.put_bytes(sh, b"s" * 10, refs=["run:exp", "dataset:d"])
        dry = c.clear("run:exp", dry_run=True)
        self.assertEqual(sorted(dry["selected"]["keys"]), sorted(["bundle:exp", ex]))
        self.assertEqual([s["reason"] for s in dry["skipped"]], ["shared"])
        res = c.clear("run:exp", dry_run=False)
        self.assertEqual(res["result"]["freed_bytes"], dry["selected"]["bytes"])
        self.assertFalse(os.path.exists(os.path.join(c.root, "bundles", "exp")))
        self.assertIsNotNone(c.entry(sh))
        # running is never cleared; stale running only on request
        res = c.clear("namespace:bundles", dry_run=False)
        self.assertEqual(sorted(res["selected"]["runs"]), ["cap"])
        reasons = {s["key"]: s["reason"] for s in res["skipped"]}
        self.assertEqual(reasons, {"bundle:live": "running", "bundle:dead": "running_stale"})
        res = c.clear("disk", dry_run=False, include_stale_running=True)
        self.assertIn("dead", res["selected"]["runs"])
        self.assertTrue(os.path.isdir(os.path.join(c.root, "bundles", "live")))
        st = c.stats()
        self.assertEqual([r["run_id"] for r in st["runs"]], ["live"])

    def test_gc_never_auto_evicts_captures(self):
        c, _ = make_cache(max_bytes=1500, quotas={"bundles": 1500})
        for run, kind in (("cap", "gt_capture"), ("exp", "dataset_export")):
            d = os.path.join(c.root, "bundles", run)
            os.makedirs(d)
            with open(os.path.join(d, "manifest.json"), "w") as f:
                json.dump({"source": {"kind": kind}}, f)
            with open(os.path.join(d, "b"), "wb") as f:
                f.write(b"\0" * 1000)
        c.sync_bundles()
        plan = c.gc(dry_run=True)
        self.assertNotIn("cap", plan["would_free"]["runs"])
        self.assertIn("exp", plan["would_free"]["runs"])
        self.assertEqual(plan["skipped"].get("capture (not auto-evicted)"), 1)

    def test_safe_delete_confined_to_root(self):
        c, _ = make_cache()
        outside = temp_root()
        with self.assertRaises(D.UnsafePath):
            c._safe_delete(outside)
        with self.assertRaises(D.UnsafePath):
            c._safe_delete(c.root)
        target = os.path.join(outside, "keep.txt")
        with open(target, "w") as f:
            f.write("source data")
        link = os.path.join(c.root, "bundles", "lnk")
        try:
            os.symlink(outside, link, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks not permitted here (Windows without developer mode)")
        with self.assertRaises(D.UnsafePath):  # realpath of the link is outside the root
            c._safe_delete(link)
        c.sync_bundles()  # links are not bundles
        self.assertTrue(os.path.isfile(target))

    def test_meta_ttl(self):
        t = [0.0]
        c, _ = make_cache(clock=lambda: t[0])
        c.meta_put("k", [1, 2])
        t[0] = 50
        self.assertEqual(c.meta_get("k", 100), [1, 2])
        t[0] = 200
        self.assertIsNone(c.meta_get("k", 100))
        self.assertEqual(c.meta_get("k", None), [1, 2])


# ------------------------------------------------------------------------------------------------ interruption / processes

CHILD_PRELUDE = f"import sys; sys.dont_write_bytecode = True; sys.path.insert(0, {BACKEND!r})\n"

SLOW_WRITER = CHILD_PRELUDE + r"""
import time
from gtdebug_backend.resources import disk as D
root, key, size = sys.argv[1], sys.argv[2], int(sys.argv[3])
c = D.DiskCache(root, max_bytes=10**9, min_free_bytes=0, probe=lambda p: D.DiskUsage(10**12, 0, 10**12))
class Slow:
    def __init__(self, off): self.off = off
    def read(self, n):
        time.sleep(0.02)
        n = min(n, 65536, size - self.off)
        b = bytes((self.off + i) % 251 for i in range(n)); self.off += n; return b
    def close(self): pass
c.put_stream(key, lambda off: Slow(off), size, source_tag="t")
print("FINISHED")
"""

WORKER = CHILD_PRELUDE + r"""
import hashlib
from gtdebug_backend.resources import disk as D
root, tag = sys.argv[1], sys.argv[2]
c = D.DiskCache(root, max_bytes=10**9, min_free_bytes=0, probe=lambda p: D.DiskUsage(10**12, 0, 10**12))
for i in range(40):
    data = (f"shared-{i}" if i % 2 else f"{tag}-{i}").encode() * 50
    k = hashlib.sha256(data).hexdigest()
    c.put_bytes(k, data, digest_key=True, refs=[f"dataset:{tag}"])
    assert c.read_bytes(k) == data
print("OK")
"""

LOCK_HOLDER = CHILD_PRELUDE + r"""
import time
from gtdebug_backend.resources import disk as D
with D.FileLock(sys.argv[1]):
    print("LOCKED", flush=True)
    time.sleep(1.5)
"""


def _pattern(size: int) -> bytes:
    return bytes(i % 251 for i in range(size))


class ProcessTests(unittest.TestCase):
    def test_interrupted_copy_leaves_no_object_and_resumes(self):
        root = temp_root()
        size = 3 * 1024 * 1024
        data = _pattern(size)
        k = hashlib.sha256(data).hexdigest()
        p = subprocess.Popen([sys.executable, "-I", "-B", "-c", SLOW_WRITER, root, k, str(size)],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        part = os.path.join(root, "tmp", k + ".part")
        deadline = time.time() + 30
        while time.time() < deadline and (not os.path.exists(part) or os.path.getsize(part) < 256 * 1024):
            time.sleep(0.02)
        p.kill()
        p.wait()
        self.assertTrue(os.path.exists(part), "partial file kept for resume")
        c = D.DiskCache(root, max_bytes=10**9, min_free_bytes=0, probe=lambda _p: D.DiskUsage(10**12, 0, 10**12))
        self.assertIsNone(c.entry(k))
        self.assertFalse(os.path.exists(c.object_path(k)), "no partial object visible")
        have = os.path.getsize(part)
        read = [0]

        def open_at(off):
            self.assertEqual(off, have)
            b = io.BytesIO(data)
            b.seek(off)
            orig = b.read

            def counted(n=-1):
                chunk = orig(n)
                read[0] += len(chunk)
                return chunk
            b.read = counted  # type: ignore[method-assign]
            return b

        c.put_stream(k, open_at, size, source_tag="t", expected_sha256=k)
        self.assertEqual(read[0], size - have, "resumed: only the missing tail was read")
        self.assertEqual(c.read_bytes(k), data)
        e = c.entry(k)
        assert e is not None
        self.assertEqual(e.info.get("resumed_from"), have)
        self.assertFalse(os.path.exists(part))

    def test_resume_refused_when_source_changed(self):
        root = temp_root()
        c = D.DiskCache(root, max_bytes=10**9, min_free_bytes=0, probe=lambda _p: D.DiskUsage(10**12, 0, 10**12))
        data = _pattern(1000)
        k = key("changed")
        with open(os.path.join(root, "tmp", k + ".part"), "wb") as f:
            f.write(b"Z" * 500)
        with open(os.path.join(root, "tmp", k + ".part.json"), "w") as f:
            json.dump({"size": 1000, "source_tag": "old"}, f)
        c.put_stream(k, lambda off: io.BytesIO(data[off:]), 1000, source_tag="new")
        self.assertEqual(c.read_bytes(k), data)

    def test_two_processes(self):
        root = temp_root()
        procs = [subprocess.Popen([sys.executable, "-I", "-B", "-c", WORKER, root, t], stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE) for t in ("A", "B")]
        for p in procs:
            out, err = p.communicate(timeout=120)
            self.assertEqual(p.returncode, 0, err.decode())
            self.assertIn(b"OK", out)
        c = D.DiskCache(root, max_bytes=10**9, min_free_bytes=0, probe=lambda _p: D.DiskUsage(10**12, 0, 10**12))
        es = c.entries()
        self.assertEqual(len(es), 20 + 20 + 20)  # 20 shared + 20 per process
        v = c.verify()
        self.assertEqual((v["ok"], v["corrupt"], v["missing"], v["orphans_removed"]), (60, [], [], 0))
        shared = hashlib.sha256(b"shared-1" * 50).hexdigest()
        self.assertEqual(sorted(c.groups_of(shared)), ["dataset:A", "dataset:B"])
        self.assertEqual(c.usage()["raw"]["bytes"], sum(e.size for e in es))

    def test_file_lock_cross_process(self):
        root = temp_root()
        lock = os.path.join(root, ".lock")
        p = subprocess.Popen([sys.executable, "-I", "-B", "-c", LOCK_HOLDER, lock], stdout=subprocess.PIPE)
        assert p.stdout is not None
        self.assertIn(b"LOCKED", p.stdout.readline())
        with self.assertRaises(TimeoutError), D.FileLock(lock, timeout=0.2):
            pass
        p.wait(timeout=10)
        with D.FileLock(lock, timeout=5):
            pass

    def test_atomic_write_replaces(self):
        root = temp_root()
        f = os.path.join(root, "a.json")
        D.atomic_write_bytes(f, b"1")
        D.atomic_write_bytes(f, b"22")
        with open(f, "rb") as fh:
            self.assertEqual(fh.read(), b"22")
        self.assertEqual([n for n in os.listdir(root) if n.endswith(".tmp")], [])


# ================================================================================================ sources


def make_source_tree() -> str:
    base = temp_root()
    os.makedirs(os.path.join(base, "train", "data_lake"))
    os.makedirs(os.path.join(base, "train", "tbl", "_delta_log"))
    for payload in (b"jpeg-bytes-1", b"pcd-bytes-2"):
        d = hashlib.sha256(payload).hexdigest()
        with open(os.path.join(base, "train", "data_lake", d + ".jpeg"), "wb") as f:
            f.write(payload)
    with open(os.path.join(base, "train", "tbl", "_delta_log", "00000000000000000000.json"), "w") as f:
        f.write('{"add": {}}\n')
    with open(os.path.join(base, "train", "notes.txt"), "w") as f:
        f.write("v1")
    return base


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.base = make_source_tree()
        self.cache, _ = make_cache(max_bytes=10**8)
        self.src = S.LocalSource("t", self.base)
        self.cs = S.CachedSource(self.src, self.cache, listing_ttl_s=3600, groups=("dataset:t",))

    def test_second_read_hits_cache_source_untouched(self):
        lake = self.cs.list("train/data_lake")
        rels = [f"train/data_lake/{n}" for n in lake] + ["train/tbl/_delta_log/00000000000000000000.json",
                                                          "train/notes.txt"]
        first = {r: self.cs.read_bytes(r) for r in rels}
        ops_after_first = dict(self.src.ops)
        self.assertGreater(ops_after_first["open"], 0)
        self.src.ops.clear()
        second = {r: self.cs.read_bytes(r) for r in rels}
        self.cs.list("train/data_lake")
        self.assertEqual(first, second)
        self.assertEqual(dict(self.src.ops), {}, "second open never touches the source")
        self.assertEqual(self.cs.counters["hits"], len(rels))
        # digest-named files are keyed by their digest (shared across datasets / splits)
        n0 = lake[0]
        self.assertIsNotNone(self.cache.entry(n0.split(".")[0]))
        self.assertIn("dataset:t", self.cache.groups_of(n0.split(".")[0]))

    def test_mutable_file_revalidated_after_ttl(self):
        cs = S.CachedSource(self.src, self.cache, listing_ttl_s=0)
        self.assertEqual(cs.read_bytes("train/notes.txt"), b"v1")
        time.sleep(0.01)
        p = os.path.join(self.base, "train", "notes.txt")
        with open(p, "w") as f:
            f.write("v2-longer")
        self.assertEqual(cs.read_bytes("train/notes.txt"), b"v2-longer")

    def test_digest_mismatch_refused_and_source_unchanged(self):
        bad = os.path.join(self.base, "train", "data_lake", key("x") + ".jpeg")
        with open(bad, "wb") as f:
            f.write(b"not the content of the digest")
        before = sorted(os.listdir(os.path.join(self.base, "train", "data_lake")))
        with self.assertRaises(D.CacheError):
            self.cs.read_bytes(f"train/data_lake/{key('x')}.jpeg")
        self.assertEqual(sorted(os.listdir(os.path.join(self.base, "train", "data_lake"))), before)
        self.cache.clear("all", dry_run=False)
        self.assertTrue(os.path.isfile(bad), "clearing the cache never touches the source")

    def test_offline_and_stream_path(self):
        off = S.CachedSource(self.src, self.cache, offline=True)
        with self.assertRaises(S.SourceError):
            off.read_bytes("train/notes.txt")
        old = S.STREAM_THRESHOLD
        S.STREAM_THRESHOLD = 1  # force the resumable path for every file
        try:
            name = self.cs.list("train/data_lake")[0]
            self.assertTrue(self.cs.ensure(f"train/data_lake/{name}"))
            self.assertFalse(self.cs.ensure(f"train/data_lake/{name}"))
        finally:
            S.STREAM_THRESHOLD = old
        self.assertEqual(off.read_bytes(f"train/data_lake/{name}"), self.cs.read_bytes(f"train/data_lake/{name}"))

    def test_illegal_paths_and_remote_stub(self):
        for bad in ("../x", "/etc/passwd", "a/../../b", "C:/x"):
            with self.assertRaises(S.SourceError):
                S.clean_rel(bad)
        stub = S.make_source("prod", {"kind": "azure_blob", "base_path": "https://acct.blob.core.windows.net/c"})
        with self.assertRaises(S.SourceNotConfigured) as cm:
            stub.list("")
        self.assertIn("intentionally not implemented", str(cm.exception))
        self.assertFalse(stub.describe()["configured"])
        with standin_source_kinds():      # a kind an integration adds is built by the integration's class
            self.assertIn("model environment", " ".join(S.make_source("l", {"kind": "runtime_source"}).needs()))

    def test_cache_full_serves_uncached(self):
        c, _ = make_cache(max_bytes=5)
        cs = S.CachedSource(self.src, c)
        self.assertEqual(cs.read_bytes("train/notes.txt"), b"v1")  # 2 bytes fit
        name = cs.list("train/data_lake")[0]
        data = cs.read_bytes(f"train/data_lake/{name}")  # 11-12 bytes do not: served from the source
        self.assertGreater(len(data), 5)
        self.assertEqual(cs.counters["uncached"], 1)


# ================================================================================================ prefetch


class PrefetchTests(unittest.TestCase):
    def test_window(self):
        self.assertEqual(P.window(5, 100, 3, 1), [6, 4, 7, 8])
        self.assertEqual(P.window(0, 3, 3, 2), [1, 2])
        self.assertEqual(P.window(9, 10, 2, 2), [8, 7])
        self.assertEqual(P.window(4, 10, 0, 0), [])

    def test_fetches_neighbours(self):
        pf = P.Prefetcher(frames_ahead=2, frames_behind=1, workers=2)
        got: list[int] = []
        lock = threading.Lock()

        def items_of(f):
            def it(cancelled):
                with lock:
                    got.append(f)
                return True
            return [it]

        pf.focus("ctx", 5, 10, items_of)
        self.assertTrue(pf.wait_idle(5))
        self.assertEqual(sorted(got), [4, 6, 7])
        st = pf.stats()
        self.assertEqual((st["done"], st["items_fetched"], st["errors"]), (3, 3, 0))
        pf.close()

    def test_jump_cancels_old_window(self):
        pf = P.Prefetcher(frames_ahead=4, frames_behind=0, workers=1)
        gate = threading.Event()
        started = threading.Event()
        done: list[tuple[int, int]] = []

        def items_of(f):
            def slow(cancelled, f=f):
                started.set()
                for _ in range(200):
                    if cancelled():
                        return False
                    if gate.wait(0.01):
                        break
                done.append((f, 0))
                return True

            def second(cancelled, f=f):
                done.append((f, 1))
                return True
            return [slow, second]

        pf.focus("ctx", 0, 100, items_of)   # queues 1..4; worker blocks in frame 1
        self.assertTrue(started.wait(5))
        pf.focus("ctx", 50, 100, items_of)  # jump: 1..4 are stale, 51..54 wanted
        gate.set()
        self.assertTrue(pf.wait_idle(10))
        frames = {f for f, _ in done}
        self.assertTrue(frames <= {1, 51, 52, 53, 54}, frames)
        self.assertNotIn((1, 1), done, "the running stale task stopped between items")
        self.assertTrue({51, 52, 53, 54} <= frames)
        self.assertGreaterEqual(pf.stats()["cancelled"], 3)
        pf.close()

    def test_step_keeps_overlap_and_bounded_queue(self):
        pf = P.Prefetcher(frames_ahead=3, frames_behind=0, workers=1, queue_max=2)
        block = threading.Event()
        pf.focus("other", 0, 10, lambda f: [lambda c: block.wait(5)])  # occupy the worker
        time.sleep(0.1)
        pf.focus("ctx", 0, 10, lambda f: [lambda c: True])
        st = pf.stats()
        self.assertLessEqual(st["queue_len"], 2)
        self.assertGreaterEqual(st["dropped"], 1)
        block.set()
        self.assertTrue(pf.wait_idle(5))
        pf.close()

    def test_foreground_has_priority_and_errors_counted(self):
        pf = P.Prefetcher(frames_ahead=1, frames_behind=0, workers=1)
        ran = threading.Event()

        def items_of(f):
            def boom(c):
                raise RuntimeError("source down")

            def ok(c):
                ran.set()
                return True
            return [ok] if f == 2 else [boom]

        with pf.foreground():
            pf.focus("ctx", 0, 10, items_of)
            time.sleep(0.2)
            self.assertEqual(pf.stats()["done"] + pf.stats()["errors"], 0, "workers wait while foreground is busy")
        self.assertTrue(pf.wait_idle(5))
        self.assertEqual(pf.stats()["errors"], 1)
        self.assertIn("source down", pf.stats()["last_error"])
        pf.focus("ctx", 1, 10, items_of)
        self.assertTrue(ran.wait(5))
        self.assertEqual(pf.clear()["cancelled"], 0)
        pf.close()


if __name__ == "__main__":
    unittest.main()
