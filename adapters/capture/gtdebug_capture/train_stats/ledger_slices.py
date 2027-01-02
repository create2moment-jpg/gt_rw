"""Part "slices" of the training ledger (design HR-5 B): loss and hits by class, distance and size.

``slices.jsonl`` holds one line per flush with the sums since the last one:
``{"b0", "b1", "kinds": {kind: {"c": [cell], "fb": [[class, range bin, false boxes]]}}}`` with
cell = ``[class, range bin, length bin, labels, objects loss sum, found, distance sum m, recordings in this flush]``.

A label counts once, under its finest class (a truck as truck, not again as large vehicle), so the cells add up to the
labels and the object loss of the frame entries. A value that is not finite adds nothing. A false box is a query without
a label and not ignored, with a score above 0.3; its class is the best main class and its range bin that of the predicted
centre. Frames left out by the batch mask do not count. Each frame also gets ``nc`` (labels per class) and ``ign``
(queries the ignore mask took out).
"""
from __future__ import annotations

import functools
import json
import os
from collections.abc import Callable
from typing import Any

import torch

from . import ledger_math as M
from .ledger_part import Batch, Detection, Part

RANGE_M = (30.0, 60.0, 100.0)       # BEV distance from us
LENGTH_M = (1.5, 6.0)
LOG_LENGTH = 3                      # of a label box (``GtNormSlices.LOG_DIMS``): logarithm of the length
RANGES, LENGTHS = len(RANGE_M) + 1, len(LENGTH_M) + 1
SUMS = 4                            # labels, loss, found, distance


@functools.cache
def _edges(edges: tuple[float, ...], device: Any) -> Any:
    """Made once per device: building a tensor from Python numbers on a GPU waits for the copy."""
    return torch.tensor(edges, device=device)


def _bins(values: Any, edges: tuple[float, ...]) -> Any:
    return torch.bucketize(values.contiguous(), _edges(edges, values.device), right=True)


def frame_cells(c: Detection) -> Any:
    """Per frame: the cell sums (K*ranges*lengths*4), the false boxes (K*ranges) and the ignored queries, one row."""
    b, _, k = c.logits.shape
    used = c.used.reshape(b, 1)
    offset = torch.arange(b, device=c.logits.device).reshape(b, 1)

    def add(size: int, width: int, where: Any, values: Any) -> Any:
        out = torch.zeros(b * size, width, dtype=torch.float64, device=c.logits.device)
        out.index_add_(0, (offset * size + where).reshape(-1), values.reshape(-1, width))
        return out.reshape(b, size * width)

    label = c.matched & used
    finest = ((c.targets > 0) * torch.arange(1, k + 1, device=c.logits.device)).amax(-1).sub(1).clamp(min=0)
    far = _bins(c.labels[..., :2].float().norm(dim=-1), RANGE_M)
    long = _bins(c.labels[..., LOG_LENGTH].float().exp(), LENGTH_M)
    sums = torch.stack([label.double(), torch.where(label, c.loss.double().nan_to_num(0.0, 0.0, 0.0), 0.0),
                        (c.found & used).double(), torch.where(label, c.dist.double().nan_to_num(0.0, 0.0, 0.0), 0.0)], -1)
    cells = add(k * RANGES * LENGTHS, SUMS, (finest * RANGES + far) * LENGTHS + long, sums)
    score, best = c.logits[..., :c.parents].float().max(-1)
    false = c.counted & used & (score.sigmoid() > M.FOUND_SCORE)
    predicted = _bins(c.boxes[..., :2].float().norm(dim=-1), RANGE_M)
    boxes = add(k * RANGES, 1, best * RANGES + predicted, false.double())
    ignored = (used & ~c.matched & ~c.counted).sum(1, keepdim=True).double()
    return torch.cat([cells, boxes, ignored], 1)


class Slices(Part):
    name = "slices"

    def __init__(self, label_classes: Any = None) -> None:
        """``label_classes``: the label enum of the loss, for the names of the channels (or None)."""
        self.label_classes = label_classes
        self.k = 0
        self.now: Any = None
        self.sums: dict[str, Any] = {}          # recording id -> (cells, false boxes) since the last flush

    def _names(self, k: int) -> list[str]:
        enum = self.label_classes
        if enum is not None and k in (enum.num_parent_classes(), enum.num_valid_classes()):
            members = list(enum)[enum.label_offset():]
            return [m.name.lower().replace("_", " ") for m in members[:k]]
        return [f"class {i}" for i in range(k)]

    def detection(self, call: Detection) -> None:
        self.k = call.logits.shape[-1]
        self.now = frame_cells(call)

    def close(self, batch: Batch) -> tuple[Any, Any] | None:
        now, self.now = self.now, None
        return None if now is None or now.shape[0] != len(batch.ids) else (now, None)

    def _shapes(self) -> tuple[int, int]:
        return self.k * RANGES * LENGTHS * SUMS, self.k * RANGES

    def decode(self, rows: Any, host: Any, batch_ids: list[str]) -> list[dict[str, Any]]:
        cells_n, false_n = self._shapes()
        cells, false, ignored = rows[:, :cells_n], rows[:, cells_n:cells_n + false_n], rows[:, -1]
        per_class = cells.reshape(len(batch_ids), self.k, -1, SUMS)[..., 0].sum(-1)
        for i, rid in enumerate(batch_ids):
            before = self.sums.get(rid)
            self.sums[rid] = (cells[i].clone(), false[i].clone()) if before is None else (before[0] + cells[i], before[1] + false[i])
        return [{"nc": [int(n) for n in per_class[i].tolist()], "ign": int(ignored[i])} for i in range(len(batch_ids))]

    def flush(self, first: int, last: int, kind_of: Callable[[str], str], folder: str) -> None:
        if not self.sums:
            return
        kinds: dict[str, list[tuple[Any, Any]]] = {}
        for rid, sums in self.sums.items():
            kinds.setdefault(kind_of(rid), []).append(sums)
        out = {}
        for kind, rows in sorted(kinds.items()):
            cells = torch.stack([c for c, _ in rows]).reshape(len(rows), self.k, RANGES, LENGTHS, SUMS)
            false = torch.stack([f for _, f in rows]).sum(0).reshape(self.k, RANGES)
            total, seen = cells.sum(0), (cells[..., 0] > 0).sum(0)
            out[kind] = {"c": [[*where, int(total[tuple(where)][0]), float(total[tuple(where)][1]), int(total[tuple(where)][2]),
                                float(total[tuple(where)][3]), int(seen[tuple(where)])] for where in (total[..., 0] > 0).nonzero().tolist()],
                         "fb": [[*where, int(false[tuple(where)])] for where in false.nonzero().tolist()]}
        self.sums = {}
        line = json.dumps({"b0": first, "b1": last, "kinds": out}, separators=(",", ":"), allow_nan=False)
        with open(os.path.join(folder, "slices.jsonl"), "a", encoding="utf-8", newline="\n") as fh:
            fh.write(line + "\n")

    def header(self) -> dict[str, Any]:
        bins = {"bins": {"range": [round(x) for x in RANGE_M], "length": list(LENGTH_M)}}
        return bins | ({"classes": self._names(self.k)} if self.k else {})
