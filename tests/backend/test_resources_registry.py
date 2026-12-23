"""RAM ResourceRegistry (W24 section 3): accounting, global budget, LRU-by-cache eviction, clear scopes, the
memory probes, and a scan that every in-memory cache of the backend is registered and bounded."""
import ast
import os
import threading
import time
import unittest
from collections import OrderedDict

from gtdebug_backend.resources import registry as R
from gtdebug_backend.store import LRU, CostLRU
from helpers import WS, fixture_runs, tmpdir

BACKEND = os.path.join(WS, "backend", "gtdebug_backend")


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.reg = R.ResourceRegistry(max_mb=1)

    def lru(self, name, maxsize=100, max_bytes=None):
        c = LRU(maxsize, name=name, cost=lambda v: v, max_bytes=max_bytes, register=False)
        self.reg.register(c)
        return c

    def test_status_and_budget_eviction_by_least_recent_cache(self):
        budget = self.reg.budget_bytes
        a, b = self.lru("t.a"), self.lru("t.b")
        a.put("x", budget // 2)
        time.sleep(0.01)
        b.put("y", budget // 2)
        self.assertEqual(self.reg.used_bytes(), 2 * (budget // 2))
        time.sleep(0.01)
        b.put("z", budget // 4)            # over budget: the older cache (a) is evicted first
        self.reg.enforce(protect=b)
        self.assertEqual(len(a), 0)
        self.assertEqual(len(b), 2)
        self.assertLessEqual(self.reg.used_bytes(), budget)
        st = self.reg.status()
        names = {c["name"] for c in st["caches"]}
        self.assertTrue({"t.a", "t.b"} <= names)
        row = next(c for c in st["caches"] if c["name"] == "t.a")
        self.assertEqual(row["evictions"], 1)
        for k in ("hits", "misses", "evictions", "items", "bytes", "max_bytes", "max_items"):
            self.assertIn(k, row)
        self.assertGreaterEqual(st["events"]["budget_evictions"], 1)

    def test_clear_scopes_and_dry_run(self):
        a = LRU(10, name="run:r1/frames", cost=lambda v: v, run="r1", register=False)
        b = LRU(10, name="run:r2/frames", cost=lambda v: v, run="r2", register=False)
        c = LRU(10, name="player.x", cost=lambda v: v, register=False)
        for x in (a, b, c):
            self.reg.register(x)
            x.put(1, 100)
        d = self.reg.clear("run:r1", dry_run=True)
        self.assertEqual(d["freed_bytes"], 100)
        self.assertEqual(len(a), 1)
        self.assertEqual(self.reg.clear("run:r1")["freed_bytes"], 100)
        self.assertEqual((len(a), len(b), len(c)), (0, 1, 1))
        self.assertEqual(self.reg.clear("cache:player.*")["freed_bytes"], 100)
        self.assertEqual(self.reg.clear("all")["freed_bytes"], 100)
        with self.assertRaises(ValueError):
            self.reg.clear("bogus")

    def test_weak_registration(self):
        c = self.lru("t.weak")
        self.assertIn("t.weak", [x.name for x in self.reg.caches()])
        del c
        import gc
        gc.collect()
        self.assertNotIn("t.weak", [x.name for x in self.reg.caches()])

    def test_set_budget_enforces(self):
        a = self.lru("t.big")
        a.put(1, 600_000)
        a.put(2, 600_000)
        self.reg.set_budget(1)
        self.assertLessEqual(self.reg.used_bytes(), self.reg.budget_bytes)
        with self.assertRaises(ValueError):
            self.reg.set_budget(0)

    def test_memory_pressure_sheds(self):
        a = self.lru("t.p")
        for k in range(4):
            a.put(k, 100)
        self.reg.min_free_bytes = 1 << 62         # "free memory is always too low"
        self.reg._last_probe = 0.0
        orig = R.system_memory
        R.system_memory = lambda: {"total_bytes": 1 << 30, "available_bytes": 1, "source": "test"}
        try:
            freed = self.reg.enforce()
        finally:
            R.system_memory = orig
        self.assertGreater(freed, 0)
        self.assertEqual(self.reg.events["pressure_sheds"], 1)

    def test_mapping_and_value_caches(self):
        d: OrderedDict = OrderedDict()
        lock = threading.Lock()
        m = R.MappingCache("t.map", d, max_items=3, lock=lock, sizer=lambda v: 10, register=False)
        self.reg.register(m)
        for k in range(5):
            with lock:
                d[k] = k
            m.added(k)
        self.assertEqual(list(d), [2, 3, 4])
        self.assertEqual(m.cost_bytes(), 30)
        self.assertEqual(m.evict(15), 20)
        self.assertEqual(list(d), [4])
        holder = {"v": list(range(1000))}
        v = R.ValueCache("t.val", lambda: holder.get("v"), lambda: holder.pop("v", None), register=False)
        self.assertGreater(v.cost_bytes(), 1000)
        self.assertGreater(v.clear(), 0)
        self.assertNotIn("v", holder)
        self.assertEqual(v.cost_bytes(), 0)

    def test_lru_single_flight(self):
        c = LRU(10, name="t.sf", register=False)
        calls = []
        gate = threading.Event()

        def slow():
            calls.append(1)
            gate.wait(5)
            return 42

        out = []
        ts = [threading.Thread(target=lambda: out.append(c.get("k", slow))) for _ in range(6)]
        for t in ts:
            t.start()
        time.sleep(0.1)
        gate.set()
        for t in ts:
            t.join(5)
        self.assertEqual(out, [42] * 6)
        self.assertEqual(len(calls), 1)
        self.assertEqual(c.misses, 1)
        self.assertEqual(c.hits, 5)

    def test_lru_factory_error_lets_waiters_retry(self):
        c = LRU(10, name="t.err", register=False)
        n = [0]

        def bad():
            n[0] += 1
            if n[0] == 1:
                raise RuntimeError("boom")
            return 7

        with self.assertRaises(RuntimeError):
            c.get("k", bad)
        self.assertEqual(c.get("k", bad), 7)

    def test_costlru_bytes_and_recost(self):
        box = {"n": 10}
        c = CostLRU(10, max_cost=100, cost=lambda v: v["n"], min_entries=1, register=False)
        c.get("a", lambda: box)
        self.assertEqual(c.cost_bytes(), 10)
        box["n"] = 80
        c.recost("a")
        self.assertEqual(c.cost_bytes(), 80)
        c.get("b", lambda: {"n": 50})              # 130 > 100: a is evicted
        self.assertEqual(c.cost_bytes(), 50)

    def test_probes(self):
        sm = R.system_memory()
        rss = R.process_rss_bytes()
        if os.name == "nt" or os.path.exists("/proc/meminfo"):
            self.assertIsNotNone(sm)
            assert sm is not None
            self.assertGreater(sm["total_bytes"], 0)
            self.assertGreaterEqual(sm["available_bytes"], 0)
            self.assertIsNotNone(rss)
            self.assertGreater(rss or 0, 1 << 20)

    def test_config_file_and_env(self):
        root = tmpdir()
        os.makedirs(os.path.join(root, "config"))
        with open(os.path.join(root, "config", "cache.toml"), "w", encoding="utf-8") as f:
            f.write("[ram]\nmax_mb = 123\nmin_free_mb = 7\n")
        reg = R.ResourceRegistry()
        cfg = reg.configure(root)
        self.assertEqual((cfg["max_mb"], cfg["min_free_mb"]), (123, 7))
        self.assertEqual(reg.budget_bytes, 123 * 2**20)
        os.environ["GTWB_RAM_MAX_MB"] = "77"
        try:
            self.assertEqual(reg.configure(root)["max_mb"], 77)
        finally:
            os.environ.pop("GTWB_RAM_MAX_MB")
        self.assertEqual(R.ResourceRegistry().configure(tmpdir())["max_mb"], R.DEFAULT_MAX_MB)

    def test_approx_sizeof(self):
        import array
        self.assertGreater(R.approx_sizeof(array.array("f", [0.0] * 1000)), 4000)
        big = [{"a": list(range(10)), "b": "x" * 100} for _ in range(5000)]
        est = R.approx_sizeof(big)
        self.assertGreater(est, 5000 * 300)
        self.assertLess(est, 5000 * 3000)


# ---------------------------------------------------------------- every cache registered and bounded

# Module-level / instance dicts that are not data caches (or bounded by construction), with the reason.
NOT_CACHES = {
    ("ext/__init__.py", "_cache"): "imported extension modules (one per extension)",
    ("launcher_browse.py", "_cache"): "Run Control checkpoint search results: at most SCAN_CACHE_MAX (8) entries of file names, kept SCAN_TTL_S (2 min)",
    ("sensor_state_view/catalog.py", "_d"): "opened dataset versions (manifests): at most 2 x size (8) entries, dropped when the catalog folder changes",
    ("sensor_state_view/service.py", "_readers"): "DuckDB readers of the store: at most 3, each a few MB of connection state",
    ("sensor_state_view/masked.py", "_kept"): "DuckDB connections with the views of a sensor set: at most KEEP (4); closed when dropped, which the registry would not do",
    ("sensor_state_view/service.py", "_frames"): "stored facts of recent frames: at most MAX_FRAME_CACHE (512) small dicts",
}
# Other W24 builders own these modules (disk cache, sources, prefetch, API): not scanned here.
SKIP_FILES = {"resources/api.py", "resources/disk.py", "resources/sources.py", "resources/prefetch.py",
              "resources/config.py"}


def _read(p: str) -> str:
    with open(p, encoding="utf-8") as f:
        return f.read()


def _py_files():
    for root, _, files in os.walk(BACKEND):
        for f in files:
            if f.endswith(".py"):
                p = os.path.join(root, f)
                yield os.path.relpath(p, BACKEND).replace(os.sep, "/"), p


class CacheScanTests(unittest.TestCase):
    def test_lru_constructions_are_named(self):
        bad = []
        for rel, p in _py_files():
            tree = ast.parse(_read(p))
            for node in ast.walk(tree):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("LRU", "CostLRU")
                        and not any(k.arg == "name" for k in node.keywords)):
                    bad.append(f"{rel}:{node.lineno}")
        self.assertEqual(bad, [], "LRU / CostLRU without name= (unregistered in the RAM registry status)")

    def test_dict_caches_are_registered(self):
        """Every dict / OrderedDict whose name says cache (or that a class keeps as an LRU) is wrapped in a
        MappingCache / ValueCache, or is listed in NOT_CACHES with a reason."""
        bad = []
        for rel, p in _py_files():
            if rel in SKIP_FILES or rel == "resources/registry.py":
                continue
            src = _read(p)
            tree = ast.parse(src)
            module_level = {id(n) for n in tree.body}
            for node in ast.walk(tree):
                if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                    continue
                value = node.value
                is_dict = (isinstance(value, ast.Dict) and not value.keys) or (
                    isinstance(value, ast.Call) and getattr(value.func, "id", getattr(value.func, "attr", None))
                    in ("dict", "OrderedDict") and not value.args)
                if not is_dict:
                    continue
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for t in targets:
                    # module globals and object attributes live on; function locals do not
                    name = (t.id if isinstance(t, ast.Name) and id(node) in module_level
                            else t.attr if isinstance(t, ast.Attribute) else None)
                    if name is None:
                        continue
                    lname = name.lower()
                    ordered = isinstance(value, ast.Call) and getattr(value.func, "id", None) == "OrderedDict"
                    if not ("cache" in lname or ordered):
                        continue
                    if (rel, name) in NOT_CACHES or (rel == "store.py" and name == "_d"):
                        continue
                    if "MappingCache(" not in src and "ValueCache(" not in src:
                        bad.append(f"{rel}:{node.lineno} {name}")
        self.assertEqual(bad, [], "in-memory caches not registered with resources.registry")

    def test_runtime_caches_registered_and_bounded(self):
        """Browse a synthetic sensor run through the player and frame routes; every registered cache is bounded."""
        from gtdebug_backend.ext import player
        from gtdebug_backend.server import App

        runs = fixture_runs({"regsens": dict(seed=4, n_seq=1, n_frames=12, images=False, quiet=True,
                                             sensors=True)})
        app = App(runs, os.path.join(tmpdir(), "s"), os.path.join(WS, "frontend"))
        run = app.store.get("regsens")
        from gtdebug_backend.analysis import frame_with_analysis, params_from_query
        for i in run.seq_frames["seq_0001"][:4]:
            frame_with_analysis(run, "seq_0001", i, params_from_query({}))
            for tail, q in ((["points"], {"sensor": "lidar", "warm": "0"}), (["boxes"], {}),
                            (["stats", "hist"], {"sensor": "radar", "field": "rcs"})):
                player.handle(app, "GET", ["runs", "regsens", "frames", "seq_0001", str(i), *tail], q, None)
        st = R.registry.status()
        names = {c["name"] for c in st["caches"]}
        for want in ("store.tensors", "player.frame_contexts", "run:regsens/frames", "run:regsens/analysis",
                     "sensors.hints"):
            self.assertIn(want, names)
        for c in st["caches"]:
            self.assertTrue(c["max_items"] is not None or c["max_bytes"] is not None, f"unbounded cache {c['name']}")
        fc = next(c for c in st["caches"] if c["name"] == "player.frame_contexts")
        self.assertGreater(fc["bytes"], 0)
        self.assertGreaterEqual(R.registry.budget_bytes, st["used_bytes"])
        freed = R.registry.clear("run:regsens")
        self.assertGreater(freed["freed_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
