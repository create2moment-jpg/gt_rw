"""The evaluator with less work in its main process, which was the limit on the target machine (docs/improvement_plans/topics/speed.md). Speed only: the same boxes.

``lean_run.py <evaluate.py> <its options...>``, run by the model python with ``GTWB_LEAN=boxes,metrics``: runs the script as python would, after two changes in memory
(the project's files are not touched):

* ``boxes``: the project's saver reads every value of every box on its own, and on the GPU each read waits for it. Here the boxes of a batch are copied once and
  the saver's own code reads the copy.
* ``metrics``: the project's metrics are not updated in every batch, and the files of each frame that only these metrics read are not written. Only for runs that
  do not want them. The saver of our boxes has written them before the project looks for these files (``on_predict_epoch_end`` comes before ``on_predict_end``).

Whatever does not fit switches that change off with one line; the evaluator goes on as always."""

from __future__ import annotations

import builtins
import functools
import os
import runpy
import sys
from collections.abc import Callable
from typing import Any

ENV = "GTWB_LEAN"
BOXES, METRICS = "boxes", "metrics"
FILE_WRITERS = ("NumpyBevBox3DSaver",)  # two .npz files per frame, for the project's metrics (tasks/sparse_detection/task.py)


class Value(float):
    """One number that answers like a tensor with one element."""

    __slots__ = ()

    def float(self) -> Value:
        return self

    def item(self) -> builtins.float:
        return builtins.float(self)


class Row(list):  # type: ignore[type-arg]
    """The numbers of one box, as float32 like ``tensor.float()``."""

    __slots__ = ()

    def __getitem__(self, i: Any) -> Any:
        return Value(list.__getitem__(self, i))

    def float(self) -> Row:
        return self

    def cpu(self) -> Row:
        return self

    def item(self) -> Any:
        (value,) = self
        return value

    def numpy(self) -> Any:
        import numpy as np

        return np.array(list(self), dtype=np.float32)


class Copy:
    """A tensor on the CPU. Boxes come out of it as ``Row``; everything else (masks, comparisons, shapes) is done by the tensor itself, in its own number format."""

    def __init__(self, tensor: Any) -> None:
        self._tensor = tensor
        self._rows: list[Any] | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tensor, name)

    def __getitem__(self, at: Any) -> Any:
        if type(at) is int and self._tensor.ndim <= 2:
            if self._rows is None:
                self._rows = self._tensor.float().tolist()
            row = self._rows[at]
            return Row(row) if isinstance(row, list) else Value(row)
        return Copy(self._tensor[at])


def on_cpu(fields: Any) -> Any:
    """A named tuple of tensors (also nested) with each tensor copied to the CPU."""
    import torch  # pyrefly: ignore[missing-import]

    def one(v: Any) -> Any:
        if isinstance(v, torch.Tensor):
            return Copy(v.detach().cpu())
        return on_cpu(v) if hasattr(v, "_fields") else v

    return fields._replace(**{name: one(getattr(fields, name)) for name in fields._fields})


def say(text: str) -> None:
    print(f"LEAN: {text}", flush=True)


def lean_boxes(saver: Any, name: str = "_decode_tracked_box3d_decoding") -> None:
    real: Callable[..., Any] = getattr(saver, name)
    broken = False

    @functools.wraps(real)
    def decode(self: Any, boxes: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal broken
        if args and isinstance(args[0], dict) and hasattr(args[0].get("timestamps_ns"), "cpu"):
            args = ({**args[0], "timestamps_ns": args[0]["timestamps_ns"].cpu()}, *args[1:])
        if not broken:
            try:
                return real(self, on_cpu(boxes), *args, **kwargs)
            except Exception as e:
                broken = True
                say(f"the boxes are read one by one as always, the copy does not fit this version ({type(e).__name__})")
        return real(self, boxes, *args, **kwargs)

    setattr(saver, name, decode)


def no_metrics(container: Any) -> None:
    container.update = lambda self, *args, **kwargs: None
    container.compute = lambda self, *args, **kwargs: {}


def no_frame_files(trainer: Any) -> None:
    """Looks at the callbacks when the predictions start: nothing of the project has to be imported early for it."""
    real = trainer.predict

    @functools.wraps(real)
    def predict(self: Any, *args: Any, **kwargs: Any) -> Any:
        for c in self.callbacks:
            if type(c).__name__ in FILE_WRITERS:
                c.on_predict_batch_end = lambda *a, **k: None
                say("the files per frame for the project's metrics are not written")
        return real(self, *args, **kwargs)

    trainer.predict = predict


def install(wanted: str) -> None:
    def boxes() -> None:
        from xtorch_extensions.callbacks.savers.bbox3d_prediction_saver import (  # pyrefly: ignore[missing-import]
            BBox3DPredictionAndGroundtruthSaver,
        )

        lean_boxes(BBox3DPredictionAndGroundtruthSaver)

    def metrics() -> None:
        from xtorch.training.metric_handling import InferenceMetricContainer  # pyrefly: ignore[missing-import]

        no_metrics(InferenceMetricContainer)

    def files() -> None:
        import pytorch_lightning as pl  # pyrefly: ignore[missing-import]

        no_frame_files(pl.Trainer)

    for name, change, text in ((BOXES, boxes, "the boxes of a batch are copied from the GPU at once"), (METRICS, metrics, "the project's metrics are not updated"),
                               (METRICS, files, "files for the project's metrics are looked for")):
        if name in wanted.split(","):
            try:
                change()
                say(text)
            except Exception as e:
                say(f"{name}: not possible here ({type(e).__name__}); this part runs as always")


def main() -> None:
    script = os.path.abspath(sys.argv[1])
    sys.argv = [script, *sys.argv[2:]]
    sys.path[0] = os.path.dirname(script)  # as python itself does it for a script
    install(os.environ.get(ENV, ""))
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
