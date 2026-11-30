"""W31 batched ablation replay in the live sweep (model engine) and stage timing of the model server, with fakes (no
torch): every variant of a detection in one forward (``replay_batch`` rows), equivalence with the sequential replay,
OOM batch halving, the probe row that switches batching off, the per-row capture of CaptureHooks, the synthetic
engine path unchanged, and Server-Timing / GPU-event stages of the model server."""
from __future__ import annotations

import contextlib
import json
import sys
import unittest
from types import SimpleNamespace as NS
from typing import Any

from gtdebug_live import model_engine as ME
from gtdebug_live import protocol as P
from gtdebug_live import timing as T
from gtdebug_live.server import LiveServer
from gtdebug_live.sessions import SessionStore

N, L = 10, 2
BASE = [0.05, 0.6, 0.9, 0.2, 0.01, 0.4, 0.7, 0.02, 0.55, 0.35]
GT = [{"id": 0, "cls": 0, "center": [10.0, 0.0, 0.0]}, {"id": 1, "cls": 0, "center": [20.0, 0.0, 0.0]}]
FACTOR = {0: 0.5, 1: 0.3, 2: 0.2}     # score factor per dropped feature map (cam_a, lidar_s4, radar)


def info():
    fms = [{"id": "cam_a", "group": "camera"}, {"id": "lidar_s4", "group": "lidar"}, {"id": "radar", "group": "radar"}]
    groups = [{"id": "radar", "kind": "radar", "start": 0, "count": 2},
              {"id": "learned", "kind": "learned", "start": 2, "count": 6},
              {"id": "memory", "kind": "memory", "start": 8, "count": 2}]
    return P.model_info(num_slots=N, num_layers=L, classes=["car", "ped"], feature_maps=fms, slot_groups=groups,
                        memory_start=8, memory_size=2, temporal=True, self_attention=True, score_threshold=0.3,
                        top_k=N, bev_range={"x": [-50, 100], "y": [-40, 40], "z": [-5, 5]})


INFO = info()


def raw_for(row: dict | None, shift: float = 0.0) -> dict:
    """Deterministic fake head output of one attribution row ({"slot", "spec"}; None = no hook)."""
    s = [b + shift for b in BASE]
    if row is not None and row["spec"] is not None:
        for k in (range(N) if row["slot"] is None else [row["slot"]]):
            for m in row["spec"]["maps"]:
                s[k] *= FACTOR[m]
    return {"layer_score": [[x * 0.5 for x in s], s], "layer_center": [[[10.0 * n, 0, 0] for n in range(N)]] * 2,
            "layer_size": [[[4, 2, 1]] * N] * 2, "layer_yaw": [[0.0] * N] * 2, "layer_cls": [[0] * N] * 2,
            "track_id": [-1] * 8 + [3, 4], "memory_selected_slots": [2, 6]}


class Guard:
    def __init__(self):
        self.n = 0

    def check(self, what):
        self.n += 1
        return {"weights_unchanged": True, "what": what}


class OOM(RuntimeError):
    pass


class Eng(ME.ModelEngine):
    """Fake replays: B = 1 via ``_replay``, batched via ``_rows_forward`` (same function of the row)."""

    oom_above: int | None = None
    probe_shift = 0.0

    def _replay(self, cached, plan, memory=None, rel_override=None):
        self.b1 = getattr(self, "b1", 0) + 1
        row = ME._single_attrib_row(plan)
        if row is None and not ME._noop_plan(plan):
            raise AssertionError("test plans are attribution rows only")
        return {"raw": raw_for(row), "guard": self.guard.check("replay")}, None

    def _rows_forward(self, cached, rows):
        if self.oom_above is not None and len(rows) > self.oom_above:
            raise OOM("CUDA out of memory (fake)")
        self.forwards = [*getattr(self, "forwards", []), len(rows)]
        out = []
        for k, r in enumerate(rows):
            probe = k == 0 and r["spec"] is None and self.batched_ok is None
            out.append(raw_for(r, self.probe_shift if probe else 0.0))
        return out


def engine(batch=8) -> Eng:
    e = Eng(run_id="gt", module=None, head=NS(_fusion_head=NS(_num_query=6)), hooks=None, args=None, config=None,
            info=info(), guard=Guard(), hw={"replay_batch": batch, "cuda_sync_timeout_s": 5})
    e.cache.frames[("s", 0)] = {"inp": None, "mem": None, "gt": GT}
    return e


def norms(e, ivs_list):
    return [P.normalize(ivs, INFO, e.unsupported("s"), has_range=False) for ivs in ivs_list]


VARIANTS = [[{"op": "drop_input", "target": g, "slots": [2]}] for g in ("camera_all", "lidar", "radar")] + \
           [[{"op": "drop_input", "target": "lidar"}], [{"op": "drop_input", "target": "radar", "slots": [5]}]]


def strip(st: dict) -> dict:
    return {k: v for k, v in st.items() if k not in ("notes", "guard")}


class BatchedReplayTests(unittest.TestCase):
    def setUp(self):
        import gtdebug_live.vram_tier as VT
        self._is_oom = VT.is_oom
        VT.is_oom = lambda e: isinstance(e, OOM) or self._is_oom(e)

    def tearDown(self):
        import gtdebug_live.vram_tier as VT
        VT.is_oom = self._is_oom

    def ctx(self, e):
        return e.open({"run": "gt", "seq": "s", "frames": [0], "focus": 0})

    def test_equivalent_to_sequential(self):
        seq_e, bat_e = engine(), engine()
        ns = norms(seq_e, VARIANTS)
        params = [P.post_params(n, INFO) for n in ns]
        seq = [seq_e.evaluate(self.ctx(seq_e), 0, n, p) for n, p in zip(ns, params, strict=True)]
        bat = bat_e.evaluate_many(self.ctx(bat_e), 0, ns, params)
        self.assertEqual([strip(s) for s in seq], [strip(s) for s in bat])
        # one forward: the probe row + the 4 single-slot / focus variants; the global lidar drop (scope "all" changes
        # the memory of earlier frames: sequence replay) goes through evaluate()
        self.assertEqual(bat_e.forwards, [5])
        self.assertTrue(bat_e.batched_ok)
        self.assertIn("batched: 4 variants in 1 forward(s) of 4 rows", bat[0]["notes"][0])
        self.assertEqual(bat_e.b1, 2)                                 # B = 1: base scores + the global drop
        self.assertEqual(seq_e.b1, 1 + len(VARIANTS))
        bat_e.forwards = []
        bat_e.evaluate_many(self.ctx(bat_e), 0, ns, params)
        self.assertEqual(bat_e.forwards, [4])                         # probed once per engine

    def test_chunks_follow_replay_batch_and_oom_halves(self):
        e = engine(batch=4)
        ns = norms(e, VARIANTS)
        params = [P.post_params(n, INFO) for n in ns]
        e.evaluate_many(self.ctx(e), 0, ns, params)
        self.assertEqual(e.forwards, [4, 1])                          # 1 probe + 4 rows in batches of 4
        e2 = engine(batch=8)
        e2.oom_above = 2
        bat = e2.evaluate_many(self.ctx(e2), 0, ns, params)
        self.assertEqual(e2.forwards, [2, 2, 1])                       # 8 -> 4 -> 2 after two OOMs
        self.assertEqual(e2.gpu_stats["oom_retries"], 2)
        ref = engine()
        seq = [ref.evaluate(self.ctx(ref), 0, n, p) for n, p in zip(ns, params, strict=True)]
        self.assertEqual([strip(s) for s in seq], [strip(s) for s in bat])

    def test_probe_mismatch_falls_back(self):
        e = engine()
        e.probe_shift = 0.01
        ns = norms(e, VARIANTS)
        params = [P.post_params(n, INFO) for n in ns]
        out = e.evaluate_many(self.ctx(e), 0, ns, params)
        self.assertFalse(e.batched_ok)
        self.assertIn("batched_fallback", e.gpu_stats)
        ref = engine()
        seq = [ref.evaluate(self.ctx(ref), 0, n, p) for n, p in zip(ns, params, strict=True)]
        self.assertEqual([strip(s) for s in seq], [strip(s) for s in out])
        e.forwards = []
        e.evaluate_many(self.ctx(e), 0, ns, params)
        self.assertEqual(e.forwards, [])                              # batching stays off

    def test_non_row_variants_and_batch_one_are_sequential(self):
        e = engine(batch=1)
        ns = norms(e, VARIANTS[:2])
        e.evaluate_many(self.ctx(e), 0, ns, [P.post_params(n, INFO) for n in ns])
        self.assertFalse(hasattr(e, "forwards"))                      # replay_batch 1: no batching
        e = engine()
        mixed = norms(e, [VARIANTS[0], [{"op": "drop_input", "target": "lidar", "slots": [2, 3]}], VARIANTS[1]])
        e.b1 = 0
        # the two-slot drop is not a single attribution row: it goes to evaluate (the fake raises there)
        with contextlib.suppress(AssertionError):
            e.evaluate_many(self.ctx(e), 0, mixed, [P.post_params(n, INFO) for n in mixed])
        self.assertEqual(e.forwards, [3])                             # probe + the two single-row variants

    def test_sweep_uses_one_batched_call(self):
        rows = {}
        for batch in (1, 8):
            e = engine(batch=batch)
            ss = SessionStore({"model": e})
            sid = ss.create({"run": "gt", "seq": "s", "frame": 0})["id"]
            body = {"slot": 2, "variants": [{"label": f"v{k}", "interventions": v} for k, v in enumerate(VARIANTS)]}
            res = ss.sweep(sid, body)
            for r in res["rows"]:
                r.pop("timing_ms")
            res.pop("session")
            rows[batch] = res
            self.assertEqual(getattr(e, "forwards", []), [] if batch == 1 else [5])
        self.assertEqual(rows[1], rows[8])
        self.assertLess(rows[8]["rows"][2]["slot"]["score_new"], rows[8]["rows"][2]["slot"]["score_base"])

    def test_synthetic_style_engine_without_evaluate_many(self):
        class Plain:
            name = "fake"
            calls = 0

            def describe(self):
                return {}

            def open(self, spec):
                return NS(info=info(), unsupported={}, notes=[], spec=spec)

            def evaluate(self, ctx, frame, norm, params):
                Plain.calls += 1
                st = ME.state_from_raw(raw_for(None), GT)
                st.update(records=[], notes=[])
                return st
        ss = SessionStore({"fake": Plain()})
        sid = ss.create({"engine": "fake", "run": "gt", "seq": "s", "frame": 0})["id"]
        ss.sweep(sid, {"variants": [{"interventions": v} for v in VARIANTS[:3]]})
        self.assertEqual(Plain.calls, 4)                              # baseline + one evaluate per variant


class FakeHooks:
    """CaptureHooks surface used by _RowCapture: b, _buf, suspended(), _on_fusion_head, _on_memory_manager, pop_frame."""

    def __init__(self, with_mm=True):
        self.b, self.susp = 0, 0
        self._buf: dict = {"keep": 1}
        self.hook_points = [NS(path="sd._fusion_head")] + ([NS(path="sd._fusion_head._memory_manager")] if with_mm else [])

    def suspended(self):
        import contextlib
        hooks = self

        @contextlib.contextmanager
        def cm():
            hooks.susp += 1
            yield
            hooks.susp -= 1
        return cm()

    def _on_fusion_head(self, module, args, output):
        self._buf["layer_score"] = [output[self.b]]

    def _on_memory_manager(self, module, args, kwargs, output):
        self._buf["memory_selected_slots"] = kwargs["sel"][self.b]

    def pop_frame(self):
        buf, self._buf = self._buf, {}
        return dict(buf)


class FakeModule:
    def __init__(self):
        self.hooks: list = []
        self._memory_manager: Any = None

    def register_forward_hook(self, fn, with_kwargs=False):
        mod = self
        h = NS(remove=lambda: mod.hooks.remove(entry))
        entry = (fn, with_kwargs)
        self.hooks.append(entry)
        return h


class RowCaptureTests(unittest.TestCase):
    def test_per_row_buffers_and_restore(self):
        hooks, fh = FakeHooks(), FakeModule()
        fh._memory_manager = FakeModule()
        with ME._RowCapture(hooks, fh, 3) as cap:
            self.assertEqual(hooks.susp, 1)
            self.assertEqual(len(fh.hooks), 1)
            self.assertEqual(len(fh._memory_manager.hooks), 1)
            fn, kw = fh._memory_manager.hooks[0]
            self.assertTrue(kw)
            fn(fh._memory_manager, (), {"sel": [[1], [2], [3]]}, None)
            fh.hooks[0][0](fh, (), [10, 20, 30])
        self.assertEqual((hooks.susp, fh.hooks, fh._memory_manager.hooks), (0, [], []))
        self.assertEqual((hooks.b, hooks._buf), (0, {"keep": 1}))       # restored
        raws = cap.raws()
        self.assertEqual(raws, [{"layer_score": [10], "memory_selected_slots": [1]},
                                {"layer_score": [20], "memory_selected_slots": [2]},
                                {"layer_score": [30], "memory_selected_slots": [3]}])
        self.assertEqual(hooks._buf, {"keep": 1})

    def test_no_memory_hook_when_capture_has_none(self):
        hooks, fh = FakeHooks(with_mm=False), FakeModule()
        fh._memory_manager = FakeModule()
        with ME._RowCapture(hooks, fh, 2):
            self.assertEqual(fh._memory_manager.hooks, [])


class Event:
    t = 0.0

    def __init__(self):
        self.at = None

    def record(self):
        Event.t += 4.0
        self.at = Event.t

    def elapsed_time(self, end):
        return end.at - self.at


class TimingTests(unittest.TestCase):
    def test_loaded_by_path_without_backend(self):
        self.assertIn(T.S.__name__, ("gtwb_stages", "gtdebug_backend.stages"))
        if "gtdebug_backend" not in sys.modules:
            self.assertEqual(T.S.__name__, "gtwb_stages")

    def test_gpu_timer_events_and_cpu_fallback(self):
        with T.recording() as rec:
            gt = T.GpuTimer(Event)
            with gt.span("gpu_h2d", "in"):
                pass
            with gt.span("gpu_compute", "B=8"):
                pass
            self.assertEqual(gt.flush(), 8.0)
            cpu = T.GpuTimer(None)
            with cpu.span("gpu_compute", "cpu replay"):
                pass
        names = {r["name"]: r["dur"] for r in rec.merged()}
        self.assertEqual((names["gpu_h2d"], names["gpu_compute"]), (4.0, 4.0))
        self.assertIn("compute", names)                               # CPU device: no fake GPU stage
        self.assertEqual(T.GpuTimer.for_device(None).event_factory, None)

    def test_server_timing_on_live_responses(self):
        e = engine()
        srv = LiveServer(SessionStore({"model": e}))
        try:
            st, body, timing = srv.handle_timed("POST", "/v1/sessions", {"Host": "localhost"},
                                                b'{"run": "gt", "seq": "s", "frame": 0}')
            self.assertEqual(st, 200, body)
            sid = json.loads(body)["id"]
            st, body, timing = srv.handle_timed("POST", f"/v1/sessions/{sid}/sweep", {"Host": "localhost"},
                                                json.dumps({"slot": 2, "variants": [{"interventions": v}
                                                                                    for v in VARIANTS]}).encode())
            self.assertEqual(st, 200, body)
            names = [r[0] for r in T.S.parse_header(timing)]
            self.assertIn("encode", names)
            self.assertIn("compute", names)
        finally:
            srv.shutdown()


if __name__ == "__main__":
    unittest.main()
