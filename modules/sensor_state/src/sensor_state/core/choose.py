"""Choosing a part of the recordings of a dataset: ``--limit-recordings N`` and ``--recordings FILE``.

Both depend on the recording keys alone (split hashes), never on the order of the dataset, so the same choice is made on every
machine and a recording added later does not move the others. ``--limit-recordings`` mixes road type and time of day when the
reader knows them: the recordings are put in groups by those two values, each group is ordered by a hash of the key, and the
groups give one recording each in turn. A recording without a value is in the group "unknown".
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Sequence

from sensor_state.core.errors import UsageError
from sensor_state.core.model import RecordingInfo, RecordingMetadata

_KEY = re.compile(r"^[0-9a-f]{64}$")
STRATA = ("road_type", "time_of_day")


def _rank(key: str) -> str:
    return hashlib.sha256(("choose|" + key).encode("utf-8")).hexdigest()


def parse_keys(text: str) -> list[str]:
    """The keys of a recordings file (its text): one split hash per line; empty lines and ``#`` comments are ignored."""
    keys: list[str] = []
    for n, line in enumerate(text.splitlines(), 1):
        text = line.split("#", 1)[0].strip()
        if not text:
            continue
        if not _KEY.match(text):
            raise UsageError(f"--recordings: line {n} is not a split hash (64 characters 0-9 a-f)")
        keys.append(text)
    if not keys:
        raise UsageError("--recordings: the file lists no recording")
    return keys


def stratum(meta: RecordingMetadata | None) -> str:
    if meta is None:
        return "unknown"
    parts = []
    for name in STRATA:
        vals = sorted({str(v) for v in meta.fields.get(name, ()) if v not in (None, "", "NotSet")})
        parts.append("+".join(vals) if vals else "?")
    return "|".join(parts)


def limit(infos: Sequence[RecordingInfo], n: int, metadata: Callable[[str], RecordingMetadata] | None = None) -> list[RecordingInfo]:
    """``n`` recordings, mixed over the groups; all of them when there are not more than ``n``."""
    if n < 1:
        raise UsageError("--limit-recordings: at least 1")
    if len(infos) <= n:
        return list(infos)
    groups: dict[str, list[RecordingInfo]] = {}
    for i in infos:
        meta = None
        if metadata is not None:
            try:
                meta = metadata(i.recording_key)
            except Exception:  # a recording whose metadata cannot be read is in the group "unknown"
                meta = None
        groups.setdefault(stratum(meta), []).append(i)
    ordered = {g: sorted(v, key=lambda r: _rank(r.recording_key)) for g, v in sorted(groups.items())}
    out: list[RecordingInfo] = []
    depth = 0
    while len(out) < n:
        for g in ordered:
            if depth < len(ordered[g]) and len(out) < n:
                out.append(ordered[g][depth])
        depth += 1
    return out


def from_file(infos: Sequence[RecordingInfo], keys: Sequence[str]) -> tuple[list[RecordingInfo], int]:
    """The recordings of the file that the dataset has, and how many keys of the file it does not have."""
    want = set(keys)
    chosen = [i for i in infos if i.recording_key in want]
    if not chosen:
        raise UsageError("--recordings: none of the listed recordings is in the dataset")
    return chosen, len(want) - len(chosen)
