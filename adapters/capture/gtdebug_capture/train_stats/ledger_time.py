"""Part "time" of the training ledger (design HR-5 C): time and own motion of each frame.

``dt`` s since the frame before, as the head is told (relative ego pose time), ``em`` m travelled and ``ed`` degrees
turned in it; ``ts`` s since the previous frame of the same batch slot, from the timestamps (null when the slot had no
frame before or holds another recording); ``ff`` the first-frame flag; ``sw`` 1 when the slot holds another recording
than one batch before. A batch without own-motion time gets no ``dt``, ``em``, ``ed`` at all (not judged); a value that
is there but not a number, or one of the others that is not there, is null.

A batch slot keeps its clip from one batch to the next, also with several loader workers: the loader's meta batch puts
the frames of a clip into one column, row after row (``MetaBatchConstructionIterator``), and its producer hands row w to
worker w, whose batches are taken in the same round (``LoomyDataset``). That needs the generator and the loader to have
the same number of workers, as the project's data module sets them; ``ts`` against ``dt`` shows it when they differ.
"""
from __future__ import annotations

import math
from typing import Any

import torch

from .ledger_part import Batch, Part

NAN = float("nan")


def _number(v: float, digits: int = 5) -> float | None:
    return round(v, digits) if math.isfinite(v) else None


class TimeCheck(Part):
    name = "time"

    def __init__(self) -> None:
        self.names: list[str] = []          # per batch slot, of the batch before
        self.stamps: Any = None             # ns, on the device

    def close(self, batch: Batch) -> tuple[Any, Any] | None:
        b, device = len(batch.ids), batch.device
        if not b:
            return None
        values = torch.full((b, 5), NAN, dtype=torch.float64, device=device)      # dt, em, ed, ts, ff
        if batch.ego is not None:
            pose, dt = batch.ego
            pose = pose.to(device, non_blocking=True).double().reshape(b, 4, 4)
            values[:, 0] = dt.to(device, non_blocking=True).double().reshape(b)
            values[:, 1] = pose[:, :3, 3].norm(dim=-1)
            values[:, 2] = torch.atan2(pose[:, 1, 0], pose[:, 0, 0]).abs().rad2deg()
        stamps = getattr(batch.meta, "timestamp_ns", None)
        if stamps is not None and stamps.numel() == b:
            stamps = stamps.detach().to(device, non_blocking=True).reshape(b).long().clone()
            if self.stamps is not None:
                n = min(b, self.stamps.numel())
                values[:n, 3] = (stamps[:n] - self.stamps[:n]).double() / 1e9
        else:
            stamps = None
        first = getattr(batch.meta, "first_frame_in_sequence", None)
        if first is not None and first.numel() == b:
            values[:, 4] = (first.to(device, non_blocking=True).reshape(b) == 1).double()
        switched = [int(i < len(self.names) and name != self.names[i]) for i, name in enumerate(batch.names)]
        had = [i < len(self.names) for i in range(b)]
        self.names, self.stamps = list(batch.names), stamps
        return values, (switched, had, batch.ego is not None)

    def decode(self, rows: Any, host: Any, batch_ids: list[str]) -> list[dict[str, Any]]:
        switched, had, moved = host
        out = []
        for i, (dt, em, ed, ts, ff) in enumerate(rows.tolist()):
            motion = {"dt": _number(dt), "em": _number(em, 4), "ed": _number(ed, 4)} if moved else {}
            out.append({**motion, "ts": _number(ts) if had[i] and not switched[i] else None,
                        "ff": int(ff) if math.isfinite(ff) else None, "sw": switched[i]})
        return out
