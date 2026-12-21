"""Stable keys (interface section 2): the first 32 hex characters (128 bit) of a SHA-256 value of the parts, with a
tag per kind. The parts are stored as columns too, so a key can always be checked."""

from __future__ import annotations

import hashlib

_SEP = "\x1f"
KEY_LENGTH = 32


def _h(*parts: object) -> str:
    return hashlib.sha256(_SEP.join(str(p) for p in parts).encode("utf-8")).hexdigest()[:KEY_LENGTH]


def frame_key(recording_key: str, frame_clock: str, frame_time_ns: int) -> str:
    return _h("frame", recording_key, frame_clock, frame_time_ns)


def track_key(recording_key: str, label_set: str, track_id: int | str) -> str:
    return _h("track", recording_key, label_set, track_id)


def object_key(frame_key_: str, label_set: str, kind: str, id_: int | str) -> str:
    return _h("object", frame_key_, label_set, kind, id_)


def fingerprint(*parts: object) -> str:
    """Name of a stored object: group + settings + inputs + recording content (DR-01)."""
    return _h("fingerprint", *parts)
