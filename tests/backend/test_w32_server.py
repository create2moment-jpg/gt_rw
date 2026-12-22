"""W32 items 4 and 6 (roadmap/BACKLOG.md, docs/research/scale_benchmark.md):

- TCP_NODELAY on the backend handler: the option is set on accepted sockets, and small responses on a reused
  keep-alive connection are fast (on Linux they waited ~44 ms for the client's delayed ACK with Nagle on).
- CPU work out of the server threads: inside a request (a guard token) the batch work of ``parallel.map_units`` runs
  in a worker process, also with one process worker (light tier); results are identical to the serial run, and a
  small request stays fast while a pure-Python job runs.
- Run listing: cold runs are opened on a few threads (the per-run cost on Windows is the first open of a freshly
  written manifest, not the guard), and the guard's watchdog costs the same with many runs open.
- RAM budget: no config/*.toml pins a key the hardware layer decides, so the A6000 host (128 GB) gets a large budget
  and smaller machines a modest one.
"""
from __future__ import annotations

import contextlib
import faulthandler
import http.client
import json
import os
import shutil
import socket
import statistics
import sys
import threading
import time
import unittest

from gtdebug_backend import guard as G
from gtdebug_backend import parallel as PL
from gtdebug_backend import store as S
from gtdebug_backend.guard import deadline as DL
from gtdebug_backend.hypotheses import Params
from gtdebug_backend.server import App, _Server, make_handler, make_server
from helpers import WS, fixture_runs, tmpdir

SENS = {"sens": dict(seed=11, n_seq=2, n_frames=12, images=False, quiet=True, sensors=True)}   # as test_parallel


TEST_LIMIT_S = 240   # a hang dumps every thread's stack and ends the test process instead of blocking the suite


class Bounded(unittest.TestCase):
    def setUp(self):
        faulthandler.dump_traceback_later(TEST_LIMIT_S, exit=True, file=sys.stderr)

    def tearDown(self):
        faulthandler.cancel_dump_traceback_later()


def runs_dir() -> str:
    return fixture_runs(SENS)


def light_tier(vals: dict | None = None):
    """Patch parallel's settings view: one process worker, one study worker (the light tier), offload on."""
    v = {"server.process_workers": 1, "studies.workers": 1, "evidence.workers": 1, "server.offload_cpu": True,
         **(vals or {})}
    orig = PL._setting
    PL._setting = lambda key, default: v.get(key, orig(key, default))
    return orig


def serve(app: App, handler=None):
    srv = _Server(("127.0.0.1", 0), handler) if handler is not None else make_server(app, "127.0.0.1", 0)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def keepalive_ms(port: int, path: str, n: int) -> list[float]:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    out = []
    for _ in range(n):
        t0 = time.perf_counter()
        c.request("GET", path)
        r = c.getresponse()
        r.read()
        assert r.status == 200, r.status
        out.append((time.perf_counter() - t0) * 1000)
    c.close()
    return out[1:]   # the first request opens the connection


class NodelayTests(Bounded):
    @classmethod
    def setUpClass(cls):
        cls.app = App(runs_dir(), tmpdir(), os.path.join(WS, "frontend"))

    def test_handler_sets_tcp_nodelay(self):
        base = make_handler(self.app)
        self.assertTrue(base.disable_nagle_algorithm)
        seen: list[int] = []

        class Probe(base):   # type: ignore[valid-type, misc]
            def setup(self):
                super().setup()
                seen.append(self.connection.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY))
        srv = serve(self.app, Probe)
        try:
            keepalive_ms(srv.server_address[1], "/api/health", 2)
        finally:
            srv.shutdown()
            srv.server_close()
        self.assertTrue(seen and all(seen), seen)

    def test_small_responses_on_a_reused_connection_are_fast(self):
        """Before the fix, every request after the first on a keep-alive connection took ~44 ms on Linux."""
        srv = serve(self.app)
        try:
            lat = keepalive_ms(srv.server_address[1], "/api/health", 31) + \
                keepalive_ms(srv.server_address[1], "/api/runs", 21)
        finally:
            srv.shutdown()
            srv.server_close()
        self.assertLess(statistics.median(lat), 20.0, lat)


class OffloadTests(Bounded):
    def setUp(self):
        super().setUp()
        self.orig = light_tier()

    def tearDown(self):
        PL._setting = self.orig
        super().tearDown()

    def test_outside_a_request_nothing_changes(self):
        self.assertFalse(PL.offload_wanted())
        self.assertEqual(PL.workers_for("studies.workers"), 1)
        self.assertEqual(PL.map_units(divmod, [(7, 2), (9, 4)], workers=1), [(3, 1), (2, 1)])
        self.assertEqual(PL.last_run["mode"], "serial")
        self.assertEqual(PL.run_in_worker(divmod, 9, 4), (2, 1))
        self.assertEqual(PL.last_run["mode"], "serial")

    def test_inside_a_request_one_worker_process(self):
        with DL.scope("studies", 120, "test"):
            self.assertTrue(PL.offload_wanted())
            w = PL.workers_for("studies.workers")
            self.assertGreaterEqual(w, 2)                       # the callers take their pool path ...
            res = PL.map_units(divmod, [(i, 3) for i in range(9)], workers=w, label="t")
            self.assertEqual((PL.last_run["mode"], PL.last_run["workers"]), ("process", 1))   # ... on ONE process
            self.assertTrue(PL.last_run["offload"])
            pid = PL.run_in_worker(PL.probe_unit, 1.0)
            self.assertNotEqual(pid, os.getpid())
        self.assertEqual(res, [divmod(i, 3) for i in range(9)])
        self.assertEqual(PL.status()["process_workers"], 1)

    def test_offload_can_be_switched_off(self):
        PL._setting = self.orig
        light_tier({"server.offload_cpu": False})
        with DL.scope("studies", 120, "test"):
            self.assertEqual(PL.workers_for("studies.workers"), 1)
            self.assertEqual(PL.run_in_worker(divmod, 9, 4), (2, 1))
        self.assertEqual(PL.last_run["mode"], "serial")

    def test_expired_request_does_not_queue_units(self):
        with self.assertRaises(DL.DeadlineExceeded), DL.scope("studies", 0.0, "test"):
            PL.map_units(time.sleep, [(5.0,)] * 4, workers=2)

    def test_studies_identical_in_a_worker(self):
        from gtdebug_backend.studies import REGISTRY, RunContext
        from gtdebug_backend.studies.runner import run_one
        run = S.Store(runs_dir()).get("sens")
        ids = ("sd.point_counts", "sd.field_ranges", "sd.points_in_gt", "sd.fp_sensor_support")

        def once() -> str:
            ctx = RunContext(run, Params())
            res = [run_one(ctx, REGISTRY[i]) for i in ids]
            for r in res:
                r.pop("ms", None)
                self.assertEqual(r["status"], "ok", r.get("reason"))
            return json.dumps(res, sort_keys=True, default=str)
        serial = once()
        with DL.scope("studies", 300, "test"):
            offloaded = once()
            self.assertEqual(PL.last_run["mode"], "process", PL.last_run)
            self.assertTrue(PL.last_run["offload"])
        self.assertEqual(serial, offloaded)

    def test_server_stays_responsive_during_a_cpu_job(self):
        """A pure-Python job of a request made a small request ~80-126 ms slow (GIL) when it ran in a server thread;
        in the worker process the small request stays at about its idle latency."""
        app = App(runs_dir(), tmpdir(), os.path.join(WS, "frontend"))
        srv = serve(app)
        port = srv.server_address[1]
        with DL.scope("studies", 60, "warm-up"):
            PL.run_in_worker(PL.probe_unit, 1.0)      # start the worker outside the measured window
        done = threading.Event()
        box: dict = {}

        def job():
            try:
                with DL.scope("studies", 120, "cpu job"):
                    box["res"] = PL.map_units(PL.burn_unit, [(0.4,)] * 5, workers=PL.workers_for("studies.workers"),
                                              label="burn")
                    box["run"] = dict(PL.last_run)
            finally:
                done.set()
        th = threading.Thread(target=job)
        lat: list[float] = []
        try:
            th.start()
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
            t_end = time.monotonic() + 90
            while not done.is_set() and time.monotonic() < t_end:
                t0 = time.perf_counter()
                c.request("GET", "/api/health")
                c.getresponse().read()
                lat.append((time.perf_counter() - t0) * 1000)
                time.sleep(0.01)
            c.close()
            th.join(60)
            self.assertFalse(th.is_alive(), "the CPU job did not finish")
        finally:
            srv.shutdown()
            srv.server_close()
        self.assertEqual((box["run"]["mode"], box["run"]["workers"]), ("process", 1), box.get("run"))
        self.assertGreater(len(lat), 20)
        self.assertLess(statistics.median(lat[1:]), 25.0, sorted(lat)[-10:])


class RunListingTests(Bounded):
    @classmethod
    def setUpClass(cls):
        cls.man = os.path.join(runs_dir(), "sens", "manifest.json")

    def many_runs(self, n: int) -> str:
        root = os.path.join(tmpdir(), "runs")
        for i in range(n):
            d = os.path.join(root, f"run_{i:05d}")
            os.makedirs(d)
            shutil.copyfile(self.man, os.path.join(d, "manifest.json"))
        return root

    def test_cold_runs_open_in_parallel(self):
        """The per-run cost of a cold listing is the first open of each manifest (Windows: the on-access scan of a
        freshly written file, ~10-20 ms; a network share: a round trip). Simulated here with 20 ms per read: the
        serial listing took >= n x 20 ms."""
        n, delay = 48, 0.02
        root = self.many_runs(n)
        for k in os.listdir(root):     # take the real first-open cost (virus scan) out of the measurement
            with open(os.path.join(root, k, "manifest.json"), "rb") as f:
                f.read()
        orig = S._read_json

        def slow(path):
            time.sleep(delay)
            return orig(path)
        S._read_json = slow
        try:
            times = []
            for _ in range(3):      # the best of three: a busy machine slows one pass (CPU of 48 manifests), never all three; serial is 0.96 s
                t0 = time.perf_counter()
                rows = S.Store(root).list_runs()
                times.append(time.perf_counter() - t0)
            dt = min(times)
        finally:
            S._read_json = orig
        self.assertEqual([r["run_id"] for r in rows], [f"run_{i:05d}" for i in range(n)])   # order kept
        self.assertTrue(all("error" not in r for r in rows))
        self.assertLess(dt, n * delay * 0.5, f"{dt:.2f} s")

    def test_listing_errors_stay_in_order(self):
        root = self.many_runs(10)
        with open(os.path.join(root, "run_00003", "manifest.json"), "w") as f:
            f.write("{not json")
        rows = S.Store(root).list_runs()
        self.assertEqual(len(rows), 10)
        self.assertIn("error", rows[3])
        self.assertTrue(all("error" not in r for i, r in enumerate(rows) if i != 3))

    def test_guard_cost_does_not_grow_with_runs(self):
        """The watchdog's tick and the per-request guard path cost the same with 300 runs open (the benchmark's
        '22 ms per run with the guard on' was the first open of fresh files; the guard-off pass ran on files
        already scanned)."""
        from gtdebug_backend.guard.core import Guard
        from gtdebug_backend.resources.registry import registry
        g = Guard(registry=registry)

        def tick_ms() -> float:
            ts = []
            for _ in range(5):
                t0 = time.perf_counter()
                g.tick()
                ts.append((time.perf_counter() - t0) * 1000)
            return statistics.median(ts)
        before = tick_ms()
        app = App(self.many_runs(300), tmpdir(), os.path.join(WS, "frontend"))
        self.assertEqual(len(app.store.list_runs()), 300)
        after = tick_ms()
        self.assertLess(after, max(20.0, 3 * before), (before, after))
        prev = G.set_guard(g)
        g.cfg = {**g.cfg, "interval_s": 0.02}
        g.start()                       # watchdog at 50 Hz while the listing is served
        srv = serve(app)
        try:
            lat = keepalive_ms(srv.server_address[1], "/api/runs", 6)
        finally:
            g.stop()
            srv.shutdown()
            srv.server_close()
            G.set_guard(prev)
        self.assertLess(statistics.median(lat) / 300, 1.0, lat)   # ms per run (warm, guard on)


def _alive(pid: int) -> bool:
    if os.name == "nt":
        import ctypes
        k32 = ctypes.windll.kernel32   # type: ignore[attr-defined]
        h = k32.OpenProcess(0x1000, False, pid)   # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return code.value == 259   # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    with contextlib.suppress(OSError), open(f"/proc/{pid}/stat") as f:   # a zombie (exited, not reaped) is gone
        return f.read().split(")")[-1].split()[0] != "Z"
    return True


CHILD = """
import os, sys
sys.path.insert(0, {backend!r})
from gtdebug_backend import parallel as PL
from gtdebug_backend.guard import deadline as DL
if __name__ == "__main__":
    with DL.scope("studies", 60, "child"):
        pid = PL.run_in_worker(PL.probe_unit, 1.0)
    print(pid, flush=True)
    os._exit(0)   # the server dies without shutting its pool down
"""


class WorkerLifetimeTests(Bounded):
    def test_pool_worker_exits_with_its_parent(self):
        import subprocess
        script = os.path.join(tmpdir(), "child.py")
        with open(script, "w") as f:
            f.write(CHILD.format(backend=os.path.join(WS, "backend")))
        out = subprocess.run([sys.executable, "-I", "-B", script], capture_output=True, text=True, timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        pid = int(out.stdout.strip().splitlines()[-1])
        t_end = time.monotonic() + 20
        while _alive(pid) and time.monotonic() < t_end:
            time.sleep(0.2)
        self.assertFalse(_alive(pid), f"pool worker {pid} outlived its parent")


class AutoBudgetTests(Bounded):
    """Item 6: the RAM budget comes from the hardware layer (no config/*.toml pin)."""

    def resolve(self, probe):
        import test_hardware as TH
        from gtdebug_backend.settings import registry as SR
        rep = TH.report(probe)
        reg = SR.SettingsRegistry(WS, env={"GTWB_SETTINGS_FILE": os.path.join(tmpdir(), "settings.toml")})
        reg.hardware_provider = lambda: rep["recommendations"]
        return rep, reg.resolve()

    def test_a6000_host_gets_a_large_budget(self):
        import test_hardware as TH
        rep, res = self.resolve(TH.workstation())
        r = res["resources.ram.max_mb"]
        self.assertEqual(rep["tier"], "workstation_gpu")
        self.assertEqual((r["value"], r["source"]), (65536, "hardware"))
        self.assertGreaterEqual(res["resources.ram.min_free_mb"]["value"], 512)

    def test_smaller_machines_get_a_modest_budget(self):
        import test_hardware as TH
        lap = TH.FakeProbe(files={"/proc/meminfo": TH.meminfo(32, 24), "/proc/cpuinfo": TH.cpuinfo(8, 16)},
                           smi=TH.A3000, cpus=16)                   # 12 GB laptop GPU, 32 GB RAM
        rep, res = self.resolve(lap)
        self.assertEqual(rep["tier"], "laptop_gpu")
        self.assertTrue(8192 <= res["resources.ram.max_mb"]["value"] <= 16384, res["resources.ram.max_mb"])
        _rep, res = self.resolve(TH.mini_pc_windows())               # the 16 GB dev box: light tier
        self.assertLessEqual(res["resources.ram.max_mb"]["value"], 3072)

    def test_no_config_pins_a_hardware_key(self):
        import test_hardware as TH
        rep, res = self.resolve(TH.workstation())
        pinned = [k for k in rep["recommendations"] if k in res and "repo" in res[k]["layers"]]
        self.assertEqual(pinned, [], "config/*.toml pins keys the hardware layer decides (AGENTS.md)")


if __name__ == "__main__":
    unittest.main()
