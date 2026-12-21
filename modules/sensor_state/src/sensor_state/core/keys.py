"""Stable keys (interface section 2). Combined keys are the first 16 hex characters of a SHA-256 value."""

from __future__ import annotations

import hashlib

_SEP = "\x1f"
KEY_LENGTH = 16


def _h16(*parts: object) -> str:
    return hashlib.sha256(_SEP.join(str(p) for p in parts).encode("utf-8")).hexdigest()[:KEY_LENGTH]


def frame_key(recording_key: str, frame_time_ns: int) -> str:
    return _h16("frame", recording_key, frame_time_ns)


def track_key(recording_key: str, track_id: int | str) -> str:
    return _h16("track", recording_key, track_id)


def object_key(frame_key_: str, kind: str, id_: int | str) -> str:
    return _h16("object", frame_key_, kind, id_)
