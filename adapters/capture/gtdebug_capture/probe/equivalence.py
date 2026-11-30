"""Equivalence checks for the training probe: probe ON vs OFF must give bit-identical training (GPU machine).

T1 (toy, needs torch + pytorch_lightning, no reference):
    python -B -m gtdebug_capture.probe.equivalence toy --steps 60 --every 7 [--devices 2 --strategy ddp]
  A small LightningModule with everything the guard must protect - dropout (RNG), BatchNorm (running stats), a
  buffer counter bumped in forward, a temporal-state attribute, a Python / NumPy RNG draw per step - is trained twice
  with ``deterministic=True`` and the same seed: once without the callback, once with GtWorkbenchProbe driven by a
  probe runner that does an eval forward that *consumes* every RNG stream and bumps the buffer. Passes iff the
  per-step losses and the final parameters / buffers are bit-identical.

T2 (real training, the reference's train.py through the launcher of the integration change set):
    two runs, same seed, ``trainer.deterministic=True``, ``trainer.max_steps=<n>``, probe off / on (``every_n_steps``
    small, e.g. 50), then
    python -B -m gtdebug_capture.probe.equivalence compare --metrics a/metrics.csv b/metrics.csv \\
        --ckpt a/last.ckpt b/last.ckpt
  Passes iff every logged loss column is identical at every step and the checkpoints' state dicts are identical.

The pure comparison helpers are unit-tested on any machine (tests/capture/test_probe.py).
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from typing import Any


def read_metrics(path: str, prefix: str = "train") -> dict[str, dict[int, float]]:
    """Lightning CSVLogger metrics.csv -> {column: {step: value}} for columns starting with ``prefix``."""
    out: dict[str, dict[int, float]] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            try:
                step = int(float(row.get("step") or ""))
            except ValueError:
                continue
            for k, v in row.items():
                if k and k.startswith(prefix) and v not in (None, ""):
                    out.setdefault(k, {})[step] = float(v)
    return out


def compare_series(a: dict[str, dict[int, float]], b: dict[str, dict[int, float]], *, rtol: float = 0.0) -> dict:
    """Column-by-column comparison; ``rtol = 0`` means bit-identical (NaN == NaN)."""
    diffs = []
    only = sorted(set(a) ^ set(b))
    n = 0
    for col in sorted(set(a) & set(b)):
        sa, sb = a[col], b[col]
        for step in sorted(set(sa) | set(sb)):
            va, vb = sa.get(step), sb.get(step)
            n += 1
            if va is None or vb is None:
                diffs.append({"col": col, "step": step, "a": va, "b": vb})
                continue
            same = (math.isnan(va) and math.isnan(vb)) or va == vb or (
                rtol > 0 and abs(va - vb) <= rtol * max(abs(va), abs(vb)))
            if not same:
                diffs.append({"col": col, "step": step, "a": va, "b": vb})
    diff_steps = [int(str(d["step"])) for d in diffs]
    return {"ok": not diffs and not only, "compared": n, "columns_only_in_one": only, "diffs": diffs[:50],
            "n_diffs": len(diffs), "first_diff_step": min(diff_steps) if diff_steps else None}


def compare_state_dicts(a: dict, b: dict) -> dict:
    import torch

    keys = sorted(set(a) | set(b))
    bad = [k for k in keys if k not in a or k not in b or not (
        hasattr(a[k], "shape") and a[k].shape == b[k].shape and torch.equal(a[k], b[k]))]
    return {"ok": not bad, "keys": len(keys), "different": bad[:50], "n_different": len(bad)}


# ---------------------------------------------------------------------------------------------- T1 toy run
def _toy(args: argparse.Namespace) -> int:  # pragma: no cover - GPU / lightning machine only
    import random as pyrandom
    import tempfile

    import numpy as np
    import torch

    from .lightning import _lightning

    pl = _lightning()

    class Toy(pl.LightningModule):
        def __init__(self) -> None:
            super().__init__()
            self.net = torch.nn.Sequential(torch.nn.Linear(8, 32), torch.nn.BatchNorm1d(32), torch.nn.ReLU(),
                                           torch.nn.Dropout(0.3), torch.nn.Linear(32, 1))
            self.register_buffer("calls", torch.zeros((), dtype=torch.long))
            self._previous_state = None
            self.losses: list[float] = []

        def _model(self, x: Any, state: Any) -> Any:
            self.calls += 1
            noise = torch.rand_like(x) * 1e-3  # consumes the torch RNG in train AND eval
            return self.net(x + noise), state

        def training_step(self, batch: Any, _i: int) -> Any:
            x, y = batch
            _ = pyrandom.random() + float(np.random.rand())  # python / numpy streams are part of training
            out, self._previous_state = self._model(x, self._previous_state)
            loss = torch.nn.functional.mse_loss(out, y)
            self.losses.append(float(loss.detach()))
            return loss

        def configure_optimizers(self) -> Any:
            return torch.optim.SGD(self.parameters(), lr=0.05)

    class ToyRunner:
        def run(self, module: Any, **kw: Any) -> Any:
            from .controller import ProbeResult
            from .state import TrainingStateGuard

            with TrainingStateGuard(module), torch.no_grad():
                x = torch.randn(4, 8, device=module.device)
                module._model(x, None)
                pyrandom.random()
                np.random.rand()
            return ProbeResult(bundles={})

        def begin_batch_snapshot(self, *a: Any, **k: Any) -> None:
            return None

        def end_batch_snapshot(self) -> None:
            return None

    def train(with_probe: bool) -> tuple[list[float], dict]:
        pl.seed_everything(1234, workers=True)
        g = torch.Generator().manual_seed(0)
        x = torch.randn(512, 8, generator=g)
        y = x.sum(1, keepdim=True)
        dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=16, shuffle=True)
        model = Toy()
        cbs = []
        if with_probe:
            from .controller import ProbeController
            from .lightning import GtWorkbenchProbe

            cb = GtWorkbenchProbe(enabled=True, every_n_steps=args.every, on_checkpoint=False, at_train_end=False,
                                  frames=[{"sequence": "toy", "frame": 0}], output_root=tempfile.mkdtemp())
            cb.controller = ProbeController(cb.cfg, runner=ToyRunner())
            cbs.append(cb)
        tr = pl.Trainer(max_steps=args.steps, deterministic=True, callbacks=cbs, logger=False,
                        enable_checkpointing=False, enable_progress_bar=False, devices=args.devices,
                        strategy=args.strategy, accelerator=args.accelerator)
        tr.fit(model, dl)
        return model.losses, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    la, sa = train(False)
    lb, sb = train(True)
    rep_l = compare_series({"loss": dict(enumerate(la))}, {"loss": dict(enumerate(lb))})
    rep_p = compare_state_dicts(sa, sb)
    print({"losses": {k: rep_l[k] for k in ("ok", "compared", "n_diffs", "first_diff_step")}, "state": rep_p})
    return 0 if rep_l["ok"] and rep_p["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="gtdebug_capture.probe.equivalence", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("toy")
    t.add_argument("--steps", type=int, default=60)
    t.add_argument("--every", type=int, default=7)
    t.add_argument("--devices", default="auto")
    t.add_argument("--strategy", default="auto")
    t.add_argument("--accelerator", default="auto")
    c = sub.add_parser("compare")
    c.add_argument("--metrics", nargs=2, metavar=("A", "B"))
    c.add_argument("--ckpt", nargs=2, metavar=("A", "B"))
    c.add_argument("--prefix", default="train")
    a = ap.parse_args(argv)
    if a.cmd == "toy":
        return _toy(a)
    ok = True
    if a.metrics:
        rep = compare_series(read_metrics(a.metrics[0], a.prefix), read_metrics(a.metrics[1], a.prefix))
        print({k: rep[k] for k in ("ok", "compared", "n_diffs", "first_diff_step", "columns_only_in_one")})
        ok &= rep["ok"]
    if a.ckpt:  # pragma: no cover - torch only
        import torch

        sd = [torch.load(p, map_location="cpu", weights_only=False)["state_dict"] for p in a.ckpt]
        rep2 = compare_state_dicts(sd[0], sd[1])
        print(rep2)
        ok &= rep2["ok"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
