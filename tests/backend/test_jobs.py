"""W32 item 3: background jobs of sequence-wide results (backend/gtdebug_backend/jobs).

Job layer with a fake kind: content keys, resume after a simulated restart (finished chunks persisted, only the
rest computed), cancel (running and queued), failure, persisted result served without a job, forced reruns.
Real kinds on a synthetic two-sequence fixture run: summary / tracks / signatures / studies equal the synchronous
code paths. HTTP: 202 + job status, polling the jobs routes, then 200; a persisted result after a restart is
answered at once. The derived tier lives in a temporary root outside the workspace and is reset after each test."""
from __future__ import annotations

import http.client
import json
import os
import shutil
import tempfile
import threading
import time
import unittest
from unittest import mock

from gtdebug_backend.guard import checkpoint
from gtdebug_backend.hypotheses import Params
from gtdebug_backend.jobs import JobFailed, JobManager, Spec, Unit, set_manager
from gtdebug_backend.jobs import core as JC
from gtdebug_backend.jobs import kinds as K
from gtdebug_backend.resources import persist as PS
from gtdebug_backend.server import App, make_server
from gtdebug_backend.store import Run
from helpers import WS, fixture_runs, tmpdir

RUN_ARGS = dict(seed=7, variant="b", n_seq=2, n_frames=16, images=False, quiet=True)
GATE_MAX_S = 60.0
P_FAKE = PS.producer("test.jobs.fake", "1", ("gtdebug_backend.jobs.core",))


def jobs_runs() -> str:
    """runs/jobs_a: two sequences x 16 frames, variant b (shared fixture cache, READ-ONLY)."""
    return fixture_runs({"jobs_a": RUN_ARGS})


class FakeSpec(Spec):
    """n units (two per sequence); unit i -> {"i", "sq"}; optional block (until ``gate``) / failure at one unit."""
    kind = "fake"

    def __init__(self, n: int = 6, tag: str = "a", block_at: int | None = None, gate: threading.Event | None = None,
                 fail_at: int | None = None) -> None:
        key = PS.content_key(P_FAKE, ["fake", tag], [n])
        super().__init__(None, P_FAKE, key, [Unit(f"s{i // 2}#{i}", f"s{i // 2}", (i,)) for i in range(n)],
                         {"n": n, "tag": tag}, runs=["fake_run"])
        self.block_at, self.gate, self.fail_at = block_at, gate, fail_at
        self.calls: list[str] = []
        self.blocked = threading.Event()

    def compute(self, units):
        out = []
        for u in units:
            i = (u.frames or (0,))[0]
            if self.fail_at == i:
                raise ValueError("boom")
            if self.block_at == i:
                self.blocked.set()
                end = time.monotonic() + GATE_MAX_S      # bounded: a failed test never leaves a spinning thread
                while self.gate is not None and not self.gate.is_set() and time.monotonic() < end:
                    checkpoint()
                    time.sleep(0.01)
            self.calls.append(u.id)
            out.append({"i": i, "sq": i * i})
        return out

    def merge(self, values, sources):
        return {"total": sum(values[u.id]["sq"] for u in self.units), "n": len(values),
                "sources": sorted(set(sources.values()))}


class TierCase(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="gtwb_jobs_")
        PS.reset()
        PS.configure(self.root)

    def tearDown(self):
        PS.reset()
        shutil.rmtree(self.root, ignore_errors=True)

    def restart(self) -> JobManager:
        """A simulated server restart: a new process tier on the same cache root and a new job manager."""
        PS.reset()
        PS.configure(self.root)
        return JobManager(concurrent=2, register=False)


class JobLayerTests(TierCase):
    def test_keys(self):
        a, b, c = FakeSpec(tag="a"), FakeSpec(tag="a"), FakeSpec(tag="b")
        self.assertEqual(a.key, b.key)
        self.assertNotEqual(a.key, c.key)
        self.assertNotEqual(FakeSpec(n=5).key, a.key)
        ks = {a.chunk_key(u)[1] for u in a.units}
        self.assertEqual(len(ks), len(a.units))
        self.assertEqual(a.chunk_key(a.units[0]), b.chunk_key(b.units[0]))
        self.assertNotEqual(a.chunk_key(Unit("s0#0", "s0", (0,)))[1], a.chunk_key(Unit("s0#0", "s0", (0, 1)))[1])

    def test_resume_after_restart_then_instant_result(self):
        m = JobManager(concurrent=2, register=False)
        gate = threading.Event()
        spec = FakeSpec(block_at=3, gate=gate)
        out = m.serve(spec, wait_s=0.0)
        self.assertFalse(out.done)
        job = out.job
        assert job is not None
        self.assertTrue(spec.blocked.wait(10))
        st = job.public()
        self.assertEqual(st["state"], "running")
        self.assertEqual(st["progress"]["done"], 3)
        self.assertEqual(st["progress"]["total"], 6)
        self.assertEqual(st["progress"]["sequences_done"], 1)
        self.assertEqual(st["progress"]["sequences_total"], 3)
        m.cancel(job.id)
        self.assertTrue(m.wait(job, 10))
        self.assertEqual(job.state, "cancelled")
        gate.set()
        # restart: a new tier object on the same root and a new manager; the same request resumes
        m2 = self.restart()
        spec2 = FakeSpec()
        out = m2.serve(spec2, wait_s=30.0)
        self.assertTrue(out.done)
        assert out.job is not None
        self.assertEqual(out.job.resumed, 3)
        self.assertEqual(out.job.computed, 3)
        self.assertEqual(spec2.calls, ["s1#3", "s2#4", "s2#5"])
        self.assertEqual(out.value, {"total": sum(i * i for i in range(6)), "n": 6, "sources": ["compute", "disk"]})
        # second restart: the merged result is on disk -> served without a job
        m3 = self.restart()
        spec3 = FakeSpec()
        t0 = time.perf_counter()
        out = m3.serve(spec3, wait_s=0.0)
        self.assertTrue(out.done)
        self.assertEqual(out.tier, "disk")
        self.assertIsNone(out.job)
        self.assertEqual(spec3.calls, [])
        self.assertLess(time.perf_counter() - t0, 2.0)
        self.assertEqual(m3.stats["started"], 0)
        # then from RAM
        self.assertEqual(m3.serve(FakeSpec(), wait_s=0.0).tier, "ram")

    def test_join_cancel_queued_and_failure(self):
        m = JobManager(concurrent=1, register=False)
        gate = threading.Event()
        busy = FakeSpec(tag="busy", block_at=0, gate=gate)
        j1 = m.submit(busy)
        self.assertTrue(busy.blocked.wait(10))
        self.assertIs(m.submit(FakeSpec(tag="busy")), j1)          # same key -> joined
        q = m.submit(FakeSpec(tag="queued"))
        time.sleep(0.1)
        self.assertEqual(q.public()["state"], "queued")
        m.cancel(q.id)
        self.assertTrue(m.wait(q, 10))
        self.assertEqual(q.state, "cancelled")
        gate.set()
        self.assertTrue(m.wait(j1, 10))
        self.assertEqual(j1.state, "done")
        with self.assertRaises(JobFailed) as cm:
            m.serve(FakeSpec(tag="bad", fail_at=2), wait_s=10.0)
        self.assertEqual(cm.exception.details["state"], "failed")
        self.assertIn("boom", cm.exception.details["error"])
        failed = m.get(cm.exception.details["id"])
        assert failed is not None
        self.assertEqual(failed.state, "failed")

    def test_force_recomputes_once(self):
        m = JobManager(concurrent=2, register=False)
        self.assertTrue(m.serve(FakeSpec(), wait_s=10.0).done)
        s = FakeSpec()
        out = m.serve(s, wait_s=10.0, force=True)
        self.assertTrue(out.done)
        self.assertEqual(len(s.calls), 6)                            # forced: no chunk reused
        s2 = FakeSpec()
        out = m.serve(s2, wait_s=10.0, force=True)                   # the caller repeating its forced request
        self.assertTrue(out.done)
        self.assertEqual(s2.calls, [])

    def test_ram_only_without_tier(self):
        PS.configure(enabled=False)
        m = JobManager(concurrent=2, register=False)
        out = m.serve(FakeSpec(), wait_s=10.0)
        self.assertTrue(out.done)
        self.assertEqual(m.serve(FakeSpec(), wait_s=0.0).tier, "ram")


class KindTests(TierCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = jobs_runs()

    def setUp(self):
        super().setUp()
        self.R = Run(os.path.join(self.runs, "jobs_a"), "jobs_a")
        self.p = Params()
        self.m = JobManager(concurrent=2, register=False)
        self._chunk = mock.patch.object(JC, "chunk_frames", return_value=5)
        self._chunk.start()

    def tearDown(self):
        self._chunk.stop()
        super().tearDown()

    def serve(self, spec):
        out = self.m.serve(spec, wait_s=120.0)
        self.assertTrue(out.done, out.job.public() if out.job else None)
        return out

    def test_units_chunk_every_sequence(self):
        us = K.frame_units(self.R)
        self.assertEqual(len(self.R.seq_frames), 2)
        self.assertEqual(len(us), 8)                                 # 2 sequences x ceil(16 / 5)
        self.assertEqual([u.id for u in us][:4], [f"{us[0].seq}#{i}" for i in (0, 5, 10, 15)])

    def test_summary_equals_sync(self):
        from gtdebug_backend.summary import _summary
        out = self.serve(K.SummarySpec(self.R, self.p))
        ref = _summary(self.R, self.p, 10)
        got = dict(out.value)
        got.pop("compute_ms")
        ref.pop("compute_ms")
        self.assertEqual(got, ref)
        self.assertGreater(ref["totals"]["frames"], 0)
        assert out.job is not None
        self.assertEqual(out.job.computed, 8)

    def test_tracks_equal_sync(self):
        from gtdebug_backend.tracks import _compute
        seq = next(iter(self.R.seq_frames))
        out = self.serve(K.TracksSpec(self.R, seq, self.p))
        self.assertEqual(out.value, json.loads(json.dumps(_compute(self.R, seq, self.p))))

    def test_signatures_equal_sync_and_share_the_explain_key(self):
        from gtdebug_backend.explain.signature import batch_signatures, content_key, signature_cache
        self.assertEqual(K.signature_cache_key(self.R, self.p), content_key(self.R, self.p))
        cache = signature_cache()
        spec = K.SignaturesSpec(self.R, self.p, WS, cache)
        out = self.serve(spec)
        ref = batch_signatures(self.R, self.p, WS, workers=1)
        self.assertGreater(ref["n"], 0)
        for k in ("n", "targets", "truncated", "kind_counts", "has_gt", "label", "explain_captured", "errors"):
            self.assertEqual(out.value[k], ref[k], k)
        self.assertEqual(json.loads(json.dumps(out.value["signatures"])), json.loads(json.dumps(ref["signatures"])))
        self.assertIs(cache.peek(spec.sig_key), out.value)          # seeded into the explain RAM cache
        # the explain ContentCache reads the job's persisted result after a restart (same producer key)
        self.restart()
        v, info = signature_cache().get(self.R, self.p, WS)
        self.assertEqual(info["tier"], "disk")
        self.assertEqual(v["n"], ref["n"])

    def test_signatures_truncation(self):
        from gtdebug_backend.explain import signature as SG
        with mock.patch.object(SG, "MAX_SIGNATURES", 3):
            out = self.serve(K.SignaturesSpec(self.R, self.p, WS, None))
            ref = SG.batch_signatures(self.R, self.p, WS, workers=1, max_n=3)
        self.assertTrue(out.value["truncated"])
        self.assertEqual([s["det_id"] for s in out.value["signatures"]], [s["det_id"] for s in ref["signatures"]])

    def test_studies_equal_sync_and_resume_per_study(self):
        from gtdebug_backend.studies import ResultCache, run_studies, select
        studies = select(None, ["duplicates"], None)[:4]
        self.assertTrue(studies)
        ids = [s.id for s in studies]
        out = self.serve(K.StudiesSpec(self.R, self.p, None, studies, None, ResultCache()))
        ref = run_studies(self.R, self.p, None, ids=ids, cache=ResultCache())
        strip = lambda d: [{k: v for k, v in r.items() if k != "ms"} for r in d["results"]]  # noqa: E731
        self.assertEqual(strip(out.value), strip(ref))
        self.assertEqual(out.value["content_key"], ref["content_key"])
        # restart: every study comes back from its persisted per-study object (also used by run_studies)
        m2 = self.restart()
        spec = K.StudiesSpec(self.R, self.p, None, studies[:2], None, ResultCache())
        out = m2.serve(spec, wait_s=60.0)
        self.assertTrue(out.done)
        self.assertEqual(out.value["persisted"], 2)
        assert out.job is not None
        self.assertEqual(out.job.computed, 0)


class HttpTests(TierCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = jobs_runs()

    def setUp(self):
        super().setUp()
        self.gates: list[threading.Event] = []
        self.prev = set_manager(JobManager(concurrent=1, register=False))
        self.start_app()

    def start_app(self):
        self.app = App(self.runs, os.path.join(tmpdir(), "sessions"), os.path.join(WS, "frontend"))
        self.srv = make_server(self.app, "127.0.0.1", 0)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def stop_app(self):
        self.srv.shutdown()
        self.srv.server_close()

    def new_gate(self) -> threading.Event:
        g = threading.Event()
        self.gates.append(g)
        return g

    def tearDown(self):
        for g in self.gates:   # release blocked fake jobs even when a test failed early
            g.set()
        self.stop_app()
        set_manager(self.prev)
        super().tearDown()

    def req(self, method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        c.request(method, path, body=None if body is None else json.dumps(body),
                  headers={"Content-Type": "application/json"} if body is not None else {})
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, json.loads(data or b"null")

    def poll(self, job_id, timeout=120.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            st, j = self.req("GET", f"/api/x/jobs/{job_id}")
            self.assertEqual(st, 200)
            if j["state"] in ("done", "failed", "cancelled"):
                return j
            time.sleep(0.05)
        self.fail("job did not finish")

    def test_summary_202_progress_then_result(self):
        from gtdebug_backend.jobs import manager
        gate = self.new_gate()
        blocker = FakeSpec(tag="blocker", block_at=0, gate=gate)
        manager().submit(blocker)                                    # the only runner slot is busy
        self.assertTrue(blocker.blocked.wait(10))
        st, doc = self.req("GET", "/api/runs/jobs_a/summary?wait=0")
        self.assertEqual(st, 202, doc)
        j = doc["job"]
        self.assertEqual((doc["status"], j["kind"], j["run"], j["state"]), ("pending", "summary", "jobs_a", "queued"))
        self.assertEqual(j["status_url"], f"/api/x/jobs/{j['id']}")
        self.assertEqual(j["progress"]["sequences_total"], 2)
        st, lst = self.req("GET", "/api/x/jobs")
        self.assertEqual(st, 200)
        self.assertIn(j["id"], [x["id"] for x in lst["jobs"]])
        gate.set()
        fin = self.poll(j["id"])
        self.assertEqual(fin["state"], "done")
        self.assertEqual(fin["progress"]["done"], fin["progress"]["total"])
        st, summ = self.req("GET", "/api/runs/jobs_a/summary?wait=0")
        self.assertEqual(st, 200)
        self.assertEqual(summ["run_id"], "jobs_a")
        self.assertEqual(summ["totals"]["frames"], 32)
        # bad wait, unknown job, cancel route
        self.assertEqual(self.req("GET", "/api/runs/jobs_a/summary?wait=x")[0], 400)
        self.assertEqual(self.req("GET", "/api/x/jobs/nope")[0], 404)
        st, c = self.req("POST", f"/api/x/jobs/{j['id']}/cancel")
        self.assertEqual((st, c["state"]), (200, "done"))            # finished jobs are not cancelled

    def test_cancel_route_and_resume(self):
        from gtdebug_backend.jobs import manager
        gate = self.new_gate()
        blocker = FakeSpec(tag="blocker2", block_at=0, gate=gate)
        manager().submit(blocker)
        self.assertTrue(blocker.blocked.wait(10))
        st, doc = self.req("GET", "/api/x/explain/runs/jobs_a/signatures?wait=0")
        self.assertEqual(st, 202, doc)
        jid = doc["job"]["id"]
        st, _c = self.req("POST", f"/api/x/jobs/{jid}/cancel")
        self.assertEqual(st, 200)
        self.assertEqual(self.poll(jid)["state"], "cancelled")
        gate.set()
        st, doc = self.req("GET", "/api/x/explain/runs/jobs_a/signatures?wait=120")
        self.assertEqual(st, 200, doc)
        self.assertGreater(doc["n"], 0)
        self.assertFalse(doc["cache"]["hit"])
        st, again = self.req("GET", "/api/x/explain/runs/jobs_a/signatures?wait=0")
        self.assertTrue(again["cache"]["hit"])
        st, cl = self.req("GET", "/api/x/explain/runs/jobs_a/fp-clusters?wait=120")
        self.assertEqual(st, 200, cl)
        self.assertEqual(cl["n_fp"], doc["n"])

    def test_persisted_result_after_restart_is_instant(self):
        st, summ = self.req("GET", "/api/runs/jobs_a/summary?wait=120")
        self.assertEqual(st, 200)
        st, doc = self.req("POST", "/api/x/insights/run", {"run": "jobs_a", "categories": ["duplicates"], "wait": 120})
        self.assertEqual(st, 200, doc)
        t = PS.tier()
        assert t is not None
        t.flush(10)
        # restart: new server, new job manager, new tier object on the same cache root
        self.stop_app()
        PS.reset()
        PS.configure(self.root)
        set_manager(JobManager(concurrent=1, register=False))
        self.start_app()
        from gtdebug_backend.jobs import manager
        t0 = time.perf_counter()
        st, s2 = self.req("GET", "/api/runs/jobs_a/summary?wait=0")
        self.assertEqual(st, 200)
        s2.pop("compute_ms")
        summ.pop("compute_ms")
        self.assertEqual(s2, summ)
        st, d2 = self.req("POST", "/api/x/insights/run", {"run": "jobs_a", "categories": ["duplicates"], "wait": 0})
        self.assertEqual(st, 200, d2)
        self.assertEqual(d2["content_key"], doc["content_key"])
        self.assertLess(time.perf_counter() - t0, 5.0)
        self.assertEqual(manager().stats["started"], 0)
        self.assertEqual(manager().stats["disk_hits"], 2)


if __name__ == "__main__":
    unittest.main()
