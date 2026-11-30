"""Stage timing of the model server (W31): the backend's ``gtdebug_backend/stages.py`` (stdlib only), loaded by file
path as ``gtwb_stages`` when the backend package is not importable (the model server runs with
``PYTHONPATH=adapters/capture:adapters/live``), exactly like ``hwprofile.load_hardware``. One implementation.

GPU stages: :class:`GpuTimer` brackets host->device copies (``gpu_h2d``), the head forward (``gpu_compute``) and
device->host reads (``gpu_d2h``) with CUDA events; ``flush()`` (after the replay's synchronize) records the event
durations. Without CUDA (CPU replays, tests) the spans are timed on the wall clock under the CPU names
(``compute`` / ``decode``), so a CPU model server does not report fake GPU stages.
"""
from __future__ import annotations

import contextlib
import importlib.util
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

WS = Path(__file__).resolve().parents[3]
STAGES_PY = WS / "backend" / "gtdebug_backend" / "stages.py"
CPU_NAME = {"gpu_h2d": "decode", "gpu_compute": "compute", "gpu_d2h": "decode"}


def load_stages() -> ModuleType:
    """``gtdebug_backend.stages`` when importable (same recorder as the backend), else the file as ``gtwb_stages``."""
    with contextlib.suppress(ImportError):
        import gtdebug_backend.stages as S  # pyrefly: ignore
        return S
    name = "gtwb_stages"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, STAGES_PY)
    if spec is None or spec.loader is None:
        raise ImportError(f"stages.py not found at {STAGES_PY}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    with contextlib.suppress(Exception):   # storage stages: disk class from the shared hardware package
        from .hwprofile import load_hardware
        mod.set_disk_classifier(load_hardware().disk_class)
    return mod


S = load_stages()
stage = S.stage
add_stage = S.add_stage
recording = S.recording
server_timing = S.server_timing
wrap = S.wrap


class GpuTimer:
    """CUDA-event spans of one replay. ``event_factory()`` -> object with ``record()`` and
    ``elapsed_time(end) -> ms`` (``torch.cuda.Event(enable_timing=True)``); None = wall-clock CPU spans."""

    def __init__(self, event_factory: Callable[[], Any] | None = None) -> None:
        self.event_factory = event_factory
        self.pending: list[tuple[str, Any, Any, str | None]] = []

    @classmethod
    def for_device(cls, device: Any) -> GpuTimer:
        if getattr(device, "type", None) == "cuda" and S.active():
            with contextlib.suppress(Exception):
                import torch
                if torch.cuda.is_available():
                    return cls(lambda: torch.cuda.Event(enable_timing=True))
        return cls(None)

    @contextlib.contextmanager
    def span(self, name: str, desc: str | None = None) -> Iterator[None]:
        if self.event_factory is None or not S.active():
            with stage(CPU_NAME.get(name, name), desc):
                yield
            return
        a, b = self.event_factory(), self.event_factory()
        a.record()
        try:
            yield
        finally:
            b.record()
            self.pending.append((name, a, b, desc))

    def flush(self) -> float:
        """Record the finished spans (call after the device was synchronized). Returns the GPU ms recorded."""
        total = 0.0
        items, self.pending = self.pending, []
        for name, a, b, desc in items:
            try:
                ms = float(a.elapsed_time(b))
            except Exception:   # event not completed (no synchronize): skip rather than block
                continue
            add_stage(name, ms, desc)
            total += ms
        return total


__all__ = ["GpuTimer", "S", "add_stage", "load_stages", "recording", "server_timing", "stage", "wrap"]
