"""Sequence-contiguous frame order with DataLoader workers (W33).

The temporal model (memory) and the datamodule's batch hook (stateful relative odometry) must see every sequence's
frames in order and one sequence at a time. With ``num_workers > 0`` the loader may interleave sequences coming from
different workers. ``ordered_by_sequence`` puts them back in order:

* the *current* sequence (the first one that arrived) passes straight through;
* frames of other sequences wait in a buffer (CPU batches) until the current one is finished: it reached
  ``max_frames``, or the loader is exhausted; then the next sequence (in order of first arrival) is replayed from its
  buffer and becomes current;
* frames of a sequence that is already finished are dropped (the capture would skip them anyway);
* if frames *within* one sequence arrive out of order (frame index not increasing), it stops with ``OrderError``:
  wrong temporal results must never be produced silently. Then use ``--num_workers 0``.

``max_buffer`` bounds the waiting frames (memory); without ``--max_frames`` the current sequence only ends with the
loader, so everything else would wait: set ``--max_frames`` with workers.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from typing import Any


class OrderError(RuntimeError):
    pass


def ordered_by_sequence(items: Iterable[Any], seq_of: Callable[[Any], str], idx_of: Callable[[Any], int],
                        max_frames: int | None = None, max_buffer: int = 4000,
                        on_note: Callable[[str], None] | None = None) -> Iterator[Any]:
    order: list[str] = []                 # sequences in order of first arrival
    buf: dict[str, list[Any]] = {}
    count: dict[str, int] = {}
    last: dict[str, int] = {}
    done: set[str] = set()
    held = 0
    peak = 0
    current: str | None = None
    note = on_note or (lambda _m: None)

    def emit(seq: str, item: Any) -> Iterator[Any]:
        i = idx_of(item)
        if seq in last and i <= last[seq]:
            raise OrderError(f"sequence {seq}: frame {i} arrived after frame {last[seq]} (the loader splits one "
                             "sequence across workers); use --num_workers 0 for this data")
        last[seq] = i
        count[seq] = count.get(seq, 0) + 1
        yield item

    def full(seq: str) -> bool:
        return max_frames is not None and count.get(seq, 0) >= max_frames

    def advance() -> Iterator[Any]:
        """The current sequence is finished: replay the next buffered one (repeat while they are full already)."""
        nonlocal current, held
        while True:
            if current is not None:
                done.add(current)
            nxt = next((s for s in order if s not in done), None)
            current = nxt
            if nxt is None:
                return
            items_ = buf.pop(nxt, [])
            held -= len(items_)
            for it in items_:
                if full(nxt):
                    break
                yield from emit(nxt, it)
            if not full(nxt):
                return

    for item in items:
        s = seq_of(item)
        if s not in count and s not in buf and s not in done and s != current:
            order.append(s)
            count.setdefault(s, 0)
        if s in done:
            continue
        if current is None:
            current = s
        if s == current:
            yield from emit(s, item)
            if full(s):
                yield from advance()
            continue
        buf.setdefault(s, []).append(item)
        held += 1
        if held > peak:
            peak = held
        if held > max_buffer:
            raise OrderError(f"{held} frames of other sequences wait while sequence {current} is still running; "
                             "set --max_frames (or fewer workers / sequences) so sequences can finish")
    # loader exhausted: the remaining sequences in order of first arrival
    while current is not None:
        yield from advance()
    if peak:
        note(f"workers: up to {peak} frames of later sequences waited in RAM to keep sequences in order")
