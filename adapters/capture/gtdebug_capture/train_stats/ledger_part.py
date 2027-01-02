"""What an optional part of the training ledger (design HR-5) is given and gives back.

A part computes, per batch, one row of numbers per frame on the device (``close``). The ledger brings them over together
with its own values, once per flush, and hands each part its rows again (``decode``). A part never reads a value off the
device itself. Each part fails alone: the ledger drops it, names it in ``problems`` and goes on.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass
class Detection:
    """The detection call of one batch: last decoder layer, B frames, Q queries, K classes."""

    logits: Any            # (B, Q, K)
    boxes: Any             # (B, Q, D) predictions, centre in metres first
    targets: Any           # (B, Q, K) multi-hot
    labels: Any            # (B, Q, G) labels in the normalized GT format
    parents: int           # how many of the K channels are main classes (they come first)
    loss: Any              # (B, Q) focal loss per query, unweighted
    matched: Any           # (B, Q) the query has a label
    counted: Any           # (B, Q) no label, and not left out by the ignore mask
    found: Any             # (B, Q)
    dist: Any              # (B, Q) BEV centre distance in m, capped
    used: Any              # (B,) the frame is not left out by the batch mask


@dataclass
class Batch:
    """A batch that has ended. ``names``/``ids``: the recording of each frame (host)."""

    meta: Any
    names: list[str]
    ids: list[str]
    ego: tuple[Any, Any] | None        # (T current from previous (B, 4, 4), seconds (B,) or (B, 1))
    device: Any


class Part:
    name = ""

    def switched_off(self, masks: Any) -> None:
        """What the modality dropout of the head decided: (camera, radar, lidar), each (B, 1, 1, 1) bool or None."""

    def head_inputs(self, inputs: Any) -> None:
        """Right before the detection head runs, with what it is given."""

    def detection(self, call: Detection) -> None:
        """Right after the loss of the detection call."""

    def close(self, batch: Batch) -> tuple[Any, Any] | None:
        """(values (B, n) on the device, anything kept on the host), or None."""
        return None

    def decode(self, rows: Any, host: Any, batch_ids: list[str]) -> list[dict[str, Any]]:
        """``rows`` of ``close`` on the host -> what is added to each frame entry."""
        return [{} for _ in batch_ids]

    def flush(self, first: int, last: int, kind_of: Callable[[str], str], folder: str) -> None:
        """After the batches ``first`` .. ``last`` were decoded."""

    def header(self) -> dict[str, Any]:
        """Keys of ``start.json`` that belong to this part."""
        return {}
