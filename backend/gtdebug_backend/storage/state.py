"""Pins and last-opened times: one small JSON in the workspace state folder (``<workspace>/artifacts/storage/state.json``), never in a bundle.

One ``State`` per app (the extension keeps it in ``app.ext_state``). Written atomically: a unique temp file in the same folder, fsync, then
``os.replace``. It fails closed: an unreadable file raises ``StateError`` (the destructive routes answer 409 with the file name and leave it
untouched); only a missing file means "no pins". Read-only callers (the inventory) use ``pins_safe``.
"""
from __future__ import annotations

import contextlib
import json
import os
import tempfile
import threading
import time
from typing import Any

MAX_NOTE = 200


class StateError(Exception):
    """state.json exists but cannot be read: pins are unknown, so nothing may be removed."""


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class State:
    def __init__(self, path: str) -> None:
        self.path = path
        self._lock = threading.Lock()

    def _load(self) -> dict[str, Any]:
        try:
            with open(self.path, encoding="utf-8") as fh:
                d = json.load(fh)
        except FileNotFoundError:
            return {"pins": {}, "opened": {}}
        except (OSError, ValueError) as e:
            raise StateError(f"{self.path} cannot be read ({e}): the pins are unknown, so nothing is removed. Repair or delete the file, then retry") from None
        if not isinstance(d, dict):
            raise StateError(f"{self.path} is not a JSON object: the pins are unknown, so nothing is removed. Repair or delete the file, then retry")
        return {"pins": dict(d["pins"]) if isinstance(d.get("pins"), dict) else {},
                "opened": dict(d["opened"]) if isinstance(d.get("opened"), dict) else {}}

    def _save(self, d: dict[str, Any]) -> None:
        folder = os.path.dirname(self.path)
        os.makedirs(folder, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=folder, prefix="state.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(d, fh, indent=1)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.remove(tmp)
            raise

    def pins(self) -> dict[str, Any]:
        """The pins; raises StateError when the file is unreadable."""
        with self._lock:
            return self._load()["pins"]

    def pins_safe(self) -> tuple[dict[str, Any], str]:
        """(pins, problem): for display only; with a problem the pins are unknown and shown as none."""
        try:
            return self.pins(), ""
        except StateError as e:
            return {}, str(e)

    def opened(self) -> dict[str, str]:
        try:
            with self._lock:
                return {k: str(v) for k, v in self._load()["opened"].items()}
        except StateError:
            return {}

    def set_pin(self, run_id: str, pinned: bool, note: str = "") -> bool:
        with self._lock:
            d = self._load()
            if pinned:
                d["pins"][run_id] = {"time": _now(), "note": note[:MAX_NOTE]}
            else:
                d["pins"].pop(run_id, None)
            self._save(d)
            return pinned

    def touch_opened(self, run_ids: list[str]) -> None:
        """Record 'seen loaded' for runs that are in the Store's cache now (called at a scan; one write). Skipped when the file is unreadable."""
        if not run_ids:
            return
        with self._lock:
            try:
                d = self._load()
            except StateError:
                return
            t = _now()
            for r in run_ids:
                d["opened"][r] = t
            self._save(d)
