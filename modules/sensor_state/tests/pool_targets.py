"""Tasks for the worker pool tests; they must be importable by name in the worker processes."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path


def work(init: str, key: str) -> str:
    if key == "die":
        os._exit(3)
    if key == "hang":
        time.sleep(3600)
    if key == "boom":
        raise ValueError("this one fails")
    if key == "late":  # answers, then the process ends a moment later (killed for memory, a crash in a library thread)
        threading.Timer(0.3, os._exit, args=(0,)).start()
    if key == "flaky":
        marker = Path(init) / "flaky"
        if not marker.exists():
            marker.write_text("x", encoding="ascii")
            os._exit(3)
    return key.upper()
