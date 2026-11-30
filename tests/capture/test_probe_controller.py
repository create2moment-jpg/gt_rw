"""Training probe (W27) with fakes: rank-0 only, every_n_steps / checkpoint scheduling, RNG / mode / buffer restore,
bounded retention, failure isolation (a probe error never reaches training), batch snapshots. No torch needed."""
import contextlib
import json
import random
import tempfile
import unittest
from pathlib import Path

from gtdebug_capture.probe.config import config_from_mapping
from gtdebug_capture.probe.controller import ProbeController, ProbeResult, TrainerFacts, default_training_run_id
from gtdebug_capture.probe.index import bundle_name
from gtdebug_capture.probe.state import ProbeIntegrityError, TrainingStateGuard
from gtdebug_capture.probe.writer import TrainingBundleWriter, training_block


# ------------------------------------------------------------------------------------------------ fake torch
class FakeScalar:
    def __init__(self, v):
        self.v = float(v)

    def item(self):
        return self.v

    def sum(self):
        return self

    def abs(self):
        return FakeScalar(abs(self.v))


class FakeTensor:
    def __init__(self, values):
        self.values = [float(v) for v in values]
        self.grad = None
        self.requires_grad = True

    def numel(self):
        return len(self.values)

    def element_size(self):
        return 4

    def detach(self):
        return self

    def clone(self):
        return FakeTensor(list(self.values))

    def copy_(self, other):
        self.values[:] = other.values
        return self

    def double(self):
        return self

    def sum(self):
        return FakeScalar(sum(self.values))

    def abs(self):
        return FakeTensor([abs(v) for v in self.values])


class FakeCudnn:
    benchmark = True
    deterministic = False


class FakeTorch:
    """The subset of torch the guard uses, with an RNG that probe code can consume."""

    def __init__(self):
        self.rng = random.Random(0)
        self.grad = True
        self.autocast = {"cuda": False, "cpu": False}
        self.cuda = type("C", (), {"is_available": staticmethod(lambda: False)})()
        self.backends = type("B", (), {"cudnn": FakeCudnn()})()

    def get_rng_state(self):
        return self.rng.getstate()

    def set_rng_state(self, s):
        self.rng.setstate(s)

    def is_grad_enabled(self):
        return self.grad

    def set_grad_enabled(self, v):
        self.grad = v

    @contextlib.contextmanager
    def no_grad(self):
        prev, self.grad = self.grad, False
        try:
            yield
        finally:
            self.grad = prev

    def is_autocast_enabled(self, dev):
        return self.autocast[dev]

    def are_deterministic_algorithms_enabled(self):
        return False

    def stack(self, xs):
        return FakeScalar(sum(x.v for x in xs))


class FakeModule:
    def __init__(self, name, children=(), params=(), buffers=None, training=True):
        self.name = name
        self.training = training
        self._inference = False
        self._children = list(children)
        self._params = list(params)
        self._buffers = dict(buffers or {})

    def modules(self):
        yield self
        for c in self._children:
            yield from c.modules()

    def parameters(self):
        for m in self.modules():
            yield from m._params

    def eval(self):
        for m in self.modules():
            m.training = False
            m._inference = False
        return self


def make_model():
    frozen = FakeModule("frozen_encoder", training=False)       # kept in eval during training
    bn = FakeModule("bn", buffers={"running_mean": FakeTensor([0.5, 0.5]), "num_batches": FakeTensor([7])})
    head = FakeModule("head", children=[bn], params=[FakeTensor([1.0, 2.0])])
    root = FakeModule("root", children=[frozen, head], params=[FakeTensor([3.0])])
    root.__dict__["_previous_state"] = {"memory": "training state"}
    root.__dict__["_sequence_index"] = 41
    return root, frozen, bn, head


class StateGuardTests(unittest.TestCase):
    def test_everything_restored(self):
        torch = FakeTorch()
        root, frozen, bn, head = make_model()
        random.seed(5)
        expect_py = random.Random(5).random()
        expect_t = random.Random(0)
        expect_t.setstate(torch.rng.getstate())
        expect_t_val = expect_t.random()
        prev_state = root.__dict__["_previous_state"]
        with TrainingStateGuard(root, torch=torch, numpy=None) as g:
            self.assertFalse(head.training)
            random.random()
            torch.rng.random()                                  # the probe consumed both RNG streams
            bn._buffers["running_mean"].values[0] = 99.0        # in-place buffer update
            bn._buffers["num_batches"] = FakeTensor([8])        # re-assigned buffer
            bn._buffers["new_cache"] = FakeTensor([1])          # added buffer
            root.__dict__["_previous_state"] = {"memory": "probe"}
            torch.backends.cudnn.benchmark = False
        self.assertEqual(random.random(), expect_py)
        self.assertEqual(torch.rng.random(), expect_t_val)
        self.assertTrue(root.training and head.training and bn.training)
        self.assertFalse(frozen.training)                       # exact per-module restore, not train() recursion
        self.assertEqual(bn._buffers["running_mean"].values, [0.5, 0.5])
        self.assertEqual(bn._buffers["num_batches"].values, [7.0])
        self.assertNotIn("new_cache", bn._buffers)
        self.assertIs(root.__dict__["_previous_state"], prev_state)
        self.assertEqual(root.__dict__["_sequence_index"], 41)
        self.assertTrue(torch.backends.cudnn.benchmark)
        self.assertEqual(g.report["buffers"], "clone")
        self.assertEqual(len(g.report["problems"]), 3)

    def test_restored_after_exception(self):
        torch = FakeTorch()
        root, *_ = make_model()
        with self.assertRaises(ValueError), TrainingStateGuard(root, torch=torch):
            raise ValueError("probe failed")
        self.assertTrue(root.training)

    def test_parameter_change_is_an_integrity_error(self):
        torch = FakeTorch()
        root, _, _, head = make_model()
        with self.assertRaises(ProbeIntegrityError), TrainingStateGuard(root, torch=torch):
            head._params[0].values[0] = 1.5
        root2, _, _, head2 = make_model()
        with self.assertRaises(ProbeIntegrityError), TrainingStateGuard(root2, torch=torch):
            head2._params[0].grad = FakeTensor([0.0, 0.0])

    def test_fingerprint_mode_over_budget(self):
        torch = FakeTorch()
        root, _, bn, _ = make_model()
        with TrainingStateGuard(root, torch=torch, max_buffer_bytes=1) as g:
            bn._buffers["running_mean"].values[0] = 3.0
        self.assertEqual(g.report["buffers"], "fingerprint")
        self.assertTrue(any("not restored" in p for p in g.report["problems"]))

    def test_grad_mode_leak_restored(self):
        torch = FakeTorch()
        root, *_ = make_model()
        with TrainingStateGuard(root, torch=torch) as g:
            torch.set_grad_enabled(False)
        self.assertTrue(torch.grad)
        self.assertIn("grad mode differed after the probe (restored)", g.report["problems"])


# ------------------------------------------------------------------------------------------------ controller
class FakeRunner:
    def __init__(self, fail=None):
        self.calls = []
        self.fail = fail
        self.snap = []

    def run(self, module, *, training_run_id, step, epoch, trigger, checkpoint_path, root):
        self.calls.append((step, trigger, checkpoint_path))
        if self.fail is not None:
            raise self.fail
        name = bundle_name(training_run_id, step)
        w = TrainingBundleWriter(root / name, run_id=name, training=training_block(training_run_id, step, epoch,
                                                                                   checkpoint_path=checkpoint_path,
                                                                                   trigger=trigger),
                                 model={"num_learned_queries": 2, "num_layers": 1, "num_memory_tokens": 0,
                                        "classes": ["car"]})
        w.write_frame("s", 0, timestamp_ns=0, frame={})
        w.finalize()
        return ProbeResult(bundles={"sparse_detection": name}, frames=1, forwards=3, seconds_forward=0.3,
                           bytes=100)

    def begin_batch_snapshot(self, module, batch, *, step, epoch):
        self.snap.append(("begin", step, batch))

    def end_batch_snapshot(self):
        self.snap.append(("end",))
        return {"schema": "gtdebug.trainprobe_batch", "step": self.snap[-2][1]}


def ctl(root, runner, **kw):
    base = {"enabled": True, "output_root": str(root), "training_run_id": "tr", "frames": [("s", 0)],
            "every_n_steps": 10, "on_checkpoint": True, "at_train_end": True}
    base.update(kw)
    return ProbeController(config_from_mapping(base), runner=runner, clock=iter(range(10_000)).__next__)


def facts(step, rank0=True, ck=None, epoch=0):
    return TrainerFacts(is_global_zero=rank0, global_step=step, epoch=epoch, checkpoint_path=ck)


def drive(c, steps, rank0=True, ck_at=(), accumulate=1):
    """Simulate Lightning: per batch start/end; optimizer step every `accumulate` batches."""
    c.on_train_start(None, facts(0, rank0))
    step = 0
    for b in range(steps * accumulate):
        c.on_train_batch_start(None, facts(step, rank0, ck=f"/ck/{step}.ckpt"), batch={"b": b})
        if (b + 1) % accumulate == 0:
            step += 1
        c.on_train_batch_end(None, facts(step, rank0))
        if (b + 1) % accumulate == 0 and step in ck_at:
            c.on_save_checkpoint(facts(step, rank0))
    c.on_train_end(None, facts(step, rank0, ck=f"/ck/{step}.ckpt"))
    return step


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def index(self):
        return json.loads((self.root / "_trainprobe" / "tr" / "index.json").read_text(encoding="utf-8"))

    def test_rank0_only(self):
        r = FakeRunner()
        c = ctl(self.root, r)
        drive(c, 35, rank0=False, ck_at=(20,))
        self.assertEqual(r.calls, [])
        self.assertFalse((self.root / "_trainprobe").exists())

    def test_disabled_by_default(self):
        r = FakeRunner()
        c = ProbeController(config_from_mapping({"output_root": str(self.root)}), runner=r)
        drive(c, 30)
        self.assertEqual(r.calls, [])
        self.assertEqual(c.disabled_reason, "not enabled")

    def test_every_n_and_checkpoint_scheduling(self):
        r = FakeRunner()
        c = ctl(self.root, r)
        drive(c, 35, ck_at=(20, 25), accumulate=2)
        self.assertEqual([(s, t) for s, t, _ in r.calls],
                         [(10, "every_n_steps"), (20, "every_n_steps"), (25, "checkpoint"), (30, "every_n_steps"),
                          (35, "train_end")])
        self.assertEqual(r.calls[2][2], "/ck/25.ckpt")    # checkpoint probe on the checkpoint's weights
        ix = self.index()
        p20 = next(p for p in ix["probes"] if p["step"] == 20)
        self.assertEqual(p20["checkpoint_path"], "/ck/20.ckpt")   # same step as an every-N probe: annotated
        self.assertIn("checkpoint", p20["triggers"])
        self.assertTrue(all(p["status"] == "ok" and p["bytes"] == 100 for p in ix["probes"]))
        m = json.loads((self.root / "tr__s000000025" / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual((m["training"]["step"], m["training"]["trigger"]), (25, "checkpoint"))

    def test_bounded_retention(self):
        r = FakeRunner()
        c = ctl(self.root, r, every_n_steps=5, max_probes=4, at_train_end=False, on_checkpoint=False)
        drive(c, 100)
        ix = self.index()
        steps = [p["step"] for p in ix["probes"]]
        self.assertEqual(len(steps), 4)
        self.assertEqual((steps[0], steps[-1]), (5, 100))
        bundles = sorted(p.name for p in self.root.iterdir() if p.name.startswith("tr__"))
        self.assertEqual(bundles, [bundle_name("tr", s) for s in steps])
        self.assertEqual(len(ix["removed"]), 16)

    def test_failure_isolation_and_disable(self):
        r = FakeRunner(fail=RuntimeError("CUDA out of memory"))
        c = ctl(self.root, r, disable_after_failures=3)
        with self.assertLogs("gtdebug_capture.probe", level="WARNING") as logs:
            drive(c, 100)              # must not raise
        self.assertEqual(len(r.calls), 3)
        self.assertTrue(c.disabled)
        self.assertIn("3 failures", str(c.disabled_reason))
        self.assertEqual(len(self.index()["failures"]), 3)
        self.assertTrue(any("CUDA out of memory" in m for m in logs.output))

    def test_system_exit_is_isolated_but_keyboard_interrupt_is_not(self):
        c = ctl(self.root, FakeRunner(fail=SystemExit("config refused")), disable_after_failures=1)
        with self.assertLogs("gtdebug_capture.probe", level="WARNING"):
            drive(c, 20)
        self.assertTrue(c.disabled)
        c2 = ctl(self.root, FakeRunner(fail=KeyboardInterrupt()))
        with self.assertRaises(KeyboardInterrupt):
            drive(c2, 20)

    def test_integrity_error_disables_immediately(self):
        c = ctl(self.root, FakeRunner(fail=ProbeIntegrityError("parameters changed")), disable_after_failures=5)
        with self.assertLogs("gtdebug_capture.probe", level="WARNING"):
            drive(c, 50)
        self.assertTrue(c.disabled)
        self.assertIn("integrity", str(c.disabled_reason))

    def test_index_failure_does_not_escape(self):
        blocker = self.root / "file"
        blocker.write_text("x", encoding="utf-8")
        c = ctl(blocker, FakeRunner(), disable_after_failures=1)  # output root is a file: mkdir fails
        with self.assertLogs("gtdebug_capture.probe", level="WARNING"):
            drive(c, 20)
        self.assertTrue(c.disabled)

    def test_batch_snapshot(self):
        r = FakeRunner()
        c = ctl(self.root, r, every_n_steps=0, on_checkpoint=False, batch_snapshot_every_n_steps=10)
        drive(c, 25, accumulate=2)
        begins = [s for s in r.snap if s[0] == "begin"]
        self.assertEqual([s[1] for s in begins], [0, 10, 20])  # one batch per sampled step (first micro-batch)
        ix = self.index()
        self.assertEqual([b["step"] for b in ix["batch_snapshots"]], [0, 10, 20])
        rec = json.loads((self.root / "_trainprobe" / "tr" / ix["batch_snapshots"][1]["path"]).read_text(encoding="utf-8"))
        self.assertEqual(rec["step"], 10)

    def test_default_run_id(self):
        import datetime as dt
        self.assertEqual(default_training_run_id("lightning logs/v 3", dt.datetime(2026, 1, 2, 3, 4, 5)),
                         "lightning_logs_v_3_20260102T030405")


if __name__ == "__main__":
    unittest.main()
