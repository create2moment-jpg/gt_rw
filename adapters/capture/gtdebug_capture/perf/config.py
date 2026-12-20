"""Profiler settings: the mode and its options, from the environment."""
from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import dataclass, field

ENV_INJECT = "GTDEBUG_PERF_INJECT"   # "write=50,data=200": sleep that many ms inside that stage (benchmarks / tests)
ENV_STRICT = "GTDEBUG_PERF_STRICT"   # "1": a profiler or report error is raised instead of becoming a note (tests)
INJECT_ALIASES = {"write": "sink"}   # the design's name for the write bucket -> the stage that holds it
LEVEL_NOTE = ("profiling levels above L0 (hook / module / GPU timing) are not built yet: this run is measured as L0 "
              "(host-side wall time)")


@dataclass(frozen=True)
class PerfConfig:
    mode: str = "L0"
    origin: str = "default"
    warmup_forwards: int = 3
    strict: bool = False
    inject: dict[str, float] = field(default_factory=dict)   # stage -> ms to sleep inside it
    flush_every: int = 20                                     # forwards between writes of records.jsonl

    @staticmethod
    def parse_inject(text: str) -> dict[str, float]:
        out: dict[str, float] = {}
        for item in (t.strip() for t in text.split(",") if t.strip()):
            name, sep, val = item.partition("=")
            if not sep or not name.strip():
                raise ValueError(f"{ENV_INJECT} item {item!r}: use stage=milliseconds, e.g. write=50")
            ms = float(val)
            if ms < 0:
                raise ValueError(f"{ENV_INJECT} item {item!r}: milliseconds must be >= 0")
            out[INJECT_ALIASES.get(name.strip(), name.strip())] = ms
        return out

    @classmethod
    def from_env(cls, mode: str, origin: str, env: Mapping[str, str]) -> PerfConfig:
        strict = str(env.get(ENV_STRICT, "")).strip().lower() in ("1", "true", "yes")
        inject: dict[str, float] = {}
        try:
            inject = cls.parse_inject(env.get(ENV_INJECT, ""))
        except ValueError as e:   # a bench knob: ignore it loudly rather than fail the run
            if strict:
                raise
            print(f"perf: ignoring {ENV_INJECT}: {e}", file=sys.stderr, flush=True)
        return cls(mode=mode, origin=origin, strict=strict, inject=inject)
