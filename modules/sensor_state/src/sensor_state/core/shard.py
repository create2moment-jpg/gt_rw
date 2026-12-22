"""Splitting one set of recordings over several machines (DR-26): ``--shard I/N`` builds the recordings whose key falls
into part I of N. The part depends on the key alone (not on the other recordings, their order or their number), so a
recording that is added later lands in the same part, and the parts together are the whole set."""

from __future__ import annotations

import hashlib

from sensor_state.core.errors import UsageError


def parse_shard(text: str | None) -> tuple[int, int] | None:
    """``"I/N"`` -> (I, N) with 0 <= I < N; None when no shard is asked for."""
    if text is None or text == "":
        return None
    try:
        a, b = str(text).split("/")
        index, of = int(a), int(b)
    except ValueError:
        raise UsageError(f"--shard {text!r}: write it as I/N, for example 0/4 (parts are counted from 0)") from None
    if of < 1 or not 0 <= index < of:
        raise UsageError(f"--shard {text}: I must be at least 0 and less than N, and N at least 1")
    return index, of


def shard_of(recording_key: str, of: int) -> int:
    """The part (0 to ``of`` - 1) of a recording: from a hash of its key, the same on every machine and Python."""
    return int.from_bytes(hashlib.sha256(recording_key.encode("utf-8")).digest()[:8], "big") % of
