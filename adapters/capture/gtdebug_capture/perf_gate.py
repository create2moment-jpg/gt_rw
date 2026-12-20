"""The switch in front of the perf package (decision 0009; docs/architecture/PROFILING_DESIGN.md).

Everything the capture needs while profiling is OFF lives here and nowhere else: the mode resolution, the shared
no-op ``NullProfiler`` and the factory. The ``perf`` subpackage is imported only when the mode is not off, so an
off-mode run loads none of it (tests/capture/test_perf_gate.py checks ``sys.modules``). Stdlib only.
"""
from __future__ import annotations

import contextlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

ENV_MODE = "GTDEBUG_PROFILE"
ENV_ORIGIN = "GTDEBUG_PROFILE_ORIGIN"   # set by the workbench launcher when the value came from the perf.mode setting
MODES = ("off", "L0", "L1", "L2")


class PerfModeError(ValueError):
    """An invalid profiling mode or option (the message says what to use instead)."""


def normalize_mode(value: str, where: str) -> str:
    v = str(value).strip()
    for m in MODES:
        if v.lower() == m.lower():
            return m
    raise PerfModeError(f"invalid profiling mode {value!r} from {where}: use one of {', '.join(MODES)} "
                        "(off = no profiling, the default; L0 = host-side timing and a report)")


def resolve_mode(cli: str | None, env: Mapping[str, str]) -> tuple[str, str]:
    """(mode, origin). Precedence: CLI ``--profile`` > env ``GTDEBUG_PROFILE`` > off. The workbench setting
    ``perf.mode`` reaches a capture as that env var (the launcher exports it, origin ``setting``)."""
    if cli is not None and str(cli).strip() != "":
        return normalize_mode(cli, "--profile"), "cli"
    raw = env.get(ENV_MODE)
    if raw is not None and raw.strip() != "":
        origin = "setting" if env.get(ENV_ORIGIN) == "setting" else "env"
        return normalize_mode(raw, ENV_MODE), origin
    return "off", "default"


class _NullCtx:
    __slots__ = ()

    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> None:
        return None


_NULL_CTX = _NullCtx()


class NullProfiler:
    """Profiling off: every call does nothing and allocates nothing. One shared instance (``NULL``)."""

    __slots__ = ()
    enabled = False
    mode = "off"

    def phase(self, name: str, **tags: Any) -> _NullCtx:
        return _NULL_CTX

    def lap(self, name: str, **tags: Any) -> None:
        return None

    def lap_start(self) -> None:
        return None

    def mark(self, stage: str) -> None:
        return None

    def begin_forward(self, idx: int, slots: int) -> None:
        return None

    def end_forward(self) -> None:
        return None

    def count(self, key: str, n: float = 1) -> None:
        return None

    def instrument_iter(self, it: Any) -> Any:
        return it

    def skip(self, seconds: float) -> None:
        return None

    def io_observer(self) -> None:
        return None

    def attach(self, profile_dir: Path | str) -> None:
        return None

    def set_env(self, **kv: Any) -> None:
        return None

    def finish(self, failed: bool = False) -> list[str]:
        return []


NULL = NullProfiler()


def make_profiler(mode: str, origin: str, env: Mapping[str, str], **info: Any) -> Any:
    """``NULL`` when off; else a ``perf.profiler.Profiler`` (the only place the perf package is imported)."""
    if mode == "off":
        return NULL
    from .perf.config import PerfConfig
    from .perf.profiler import Profiler

    return Profiler(PerfConfig.from_env(mode, origin, env), **info)


def prof_of(args: Any) -> Any:
    """The profiler of a capture, carried on the parsed arguments (like ``radar_debug_sink``); NULL when none."""
    return getattr(args, "perf", NULL)


def is_enabled(args: Any) -> bool:
    with contextlib.suppress(Exception):
        return bool(prof_of(args).enabled)
    return False
