"""Lightning batch-transfer hook precedence in the capture (regression for KeyError REL_ODOM on the A6000:
the Loomy datamodule's on_before_batch_transfer adds relative odometry and must run once per batch)."""
import sys
import types

from gtdebug_capture import run_capture as rc

# fake "lightning" base classes: methods defined in a module named lightning.* count as not overridden
_lightning = types.ModuleType("lightning.fake")


class _LightningDataModule:
    def on_before_batch_transfer(self, batch, idx):
        return batch

    def transfer_batch_to_device(self, batch, device, idx):
        return batch

    def on_after_batch_transfer(self, batch, idx):
        return batch


class _LightningModule(_LightningDataModule):
    pass


_LightningDataModule.__module__ = "lightning.pytorch.core.datamodule"
_LightningModule.__module__ = "lightning.pytorch.core.module"
sys.modules.setdefault("lightning.fake", _lightning)


class LoomyLikeDM(_LightningDataModule):
    """Overrides on_before_batch_transfer with a stateful relative-odometry step (like LoomyDataModule)."""

    def __init__(self):
        self.prev = None
        self.calls = 0

    def on_before_batch_transfer(self, batch, idx):
        self.calls += 1
        out = dict(batch)
        out["rel_odom_dt"] = None if self.prev is None else batch["t"] - self.prev
        self.prev = batch["t"]
        return out


class MMLikeModule(_LightningModule):
    """Overrides transfer_batch_to_device (like the multimodal training module)."""

    def transfer_batch_to_device(self, batch, device, idx):
        out = dict(batch)
        out["device"] = device
        return out


def test_precedence_and_rel_odom_once_per_batch():
    dm, mod = LoomyLikeDM(), MMLikeModule()
    batches = list(rc.prepare_batches(dm, [{"t": 0.0}, {"t": 0.5}, {"t": 1.0}]))
    assert dm.calls == 3
    assert [b["rel_odom_dt"] for b in batches] == [None, 0.5, 0.5]
    # the equivalence check transfers the same frame twice: the stateful hook must not run again
    a = rc.transfer(mod, batches[1], "cuda:0")
    b = rc.transfer(mod, batches[1], "cuda:0")
    assert dm.calls == 3
    assert a == b and a["rel_odom_dt"] == 0.5 and a["device"] == "cuda:0"     # module's transfer_batch_to_device


def test_without_datamodule_override_the_module_hooks_are_used():
    class PlainDM(_LightningDataModule):
        pass

    class ModWithBefore(_LightningModule):
        def on_before_batch_transfer(self, batch, idx):
            out = dict(batch)
            out["module_before"] = True
            return out

    dm = PlainDM()
    batches = list(rc.prepare_batches(dm, [{"t": 0.0}]))
    out = rc.transfer(ModWithBefore(), batches[0], "cpu", datamodule=dm)
    assert out["module_before"] is True
    assert rc.hook_owner(dm, ModWithBefore(), "transfer_batch_to_device").__class__ is ModWithBefore
    assert rc.is_overridden_hook(LoomyLikeDM(), "on_before_batch_transfer")
    assert not rc.is_overridden_hook(PlainDM(), "on_before_batch_transfer")


def test_equivalence_resets_temporal_state_inside_the_grad_mode():
    """Regression (A6000, 1v5r trifocal, S2): the reset between passes ran outside inference_mode and failed with
    'Inplace update to inference tensor outside InferenceMode'. The reset must be inside the pass's `with`."""
    import ast
    import pathlib

    src = (pathlib.Path(__file__).resolve().parents[2] / "adapters" / "capture" / "gtdebug_capture" /
           "equivalence.py").read_text(encoding="utf-8")
    fn = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "run_pass")
    withs = [n for n in ast.walk(fn) if isinstance(n, ast.With)]
    assert withs, "run_pass has no grad-mode `with` block"
    inside = {id(c) for w in withs for c in ast.walk(w)}
    calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr == "_reset_temporal_state"]
    assert calls and all(id(c) in inside for c in calls)
