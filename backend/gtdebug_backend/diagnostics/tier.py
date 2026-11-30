"""Source-tier response headers (loading progress bar in the browser): ``X-Source-Tier: ram|disk|compute`` and
``X-Disk-Class: nvme|ssd|hdd|unknown``. Isolated hook called by server.py; never raises.

- files (artifacts, blobs, static) are ``disk``; the disk class comes from gtdebug_backend.hardware when it offers a
  ``disk_class(path)`` function (owned by the hardware builder), else ``unknown``; cached per mount / drive.
- JSON answers are ``ram`` when they took < RAM_MS (served from the in-memory caches; a heuristic, the store does not
  report hits per request) and ``compute`` otherwise.
"""
from __future__ import annotations

import importlib
import os
import threading

RAM_MS = 2.0
_classes: dict[str, str] = {}
_lock = threading.Lock()
CLASSES = ("nvme", "ssd", "hdd", "unknown")


def _volume(path: str) -> str:
    p = os.path.abspath(path)
    drive, _ = os.path.splitdrive(p)
    if drive:
        return drive.upper()
    while not os.path.ismount(p) and os.path.dirname(p) != p:
        p = os.path.dirname(p)
    return p


def disk_class(path: str) -> str:
    try:
        vol = _volume(path)
    except (OSError, ValueError):
        return "unknown"
    hit = _classes.get(vol)
    if hit is not None:
        return hit
    cls = "unknown"
    try:
        mod = importlib.import_module("gtdebug_backend.hardware")
        fn = getattr(mod, "disk_class", None)
        if fn is None:
            det = importlib.import_module("gtdebug_backend.hardware.detect")
            fn = getattr(det, "disk_class", None)
        if callable(fn):
            v = str(fn(path) or "unknown").lower()
            cls = v if v in CLASSES else "unknown"
    except Exception:
        cls = "unknown"
    with _lock:
        if len(_classes) < 64:
            _classes[vol] = cls
    return cls


def json_tier(ms: float) -> str:
    return "ram" if ms < RAM_MS else "compute"
