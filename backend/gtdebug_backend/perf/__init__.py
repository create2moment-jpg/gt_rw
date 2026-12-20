"""Profiling (``perf``): the workbench side of the mode switch (docs/architecture/PROFILING_DESIGN.md, decision 0009).

Leaf package, stdlib only. One setting, ``perf.mode`` (off | L0 | L1 | L2, default off). The launcher exports it to the
commands it starts as ``GTDEBUG_PROFILE`` (+ ``GTDEBUG_PROFILE_ORIGIN=setting``); the capture reads the variable
(``gtdebug_capture.perf_gate``). The name ``profile`` is taken (the model profile), hence ``perf``.
"""
from __future__ import annotations

from collections.abc import Mapping

ENV_MODE = "GTDEBUG_PROFILE"
ENV_ORIGIN = "GTDEBUG_PROFILE_ORIGIN"
MODES = ("off", "L0", "L1", "L2")


def launch_env(mode: object, environ: Mapping[str, str]) -> dict[str, str]:
    """The variables to add to a started command for the setting value ``mode``: none when off or invalid, and none
    when ``environ`` already sets GTDEBUG_PROFILE (the environment beats the setting, as documented)."""
    if not isinstance(mode, str) or mode not in MODES or mode == "off":
        return {}
    if (environ.get(ENV_MODE) or "").strip():
        return {}
    return {ENV_MODE: mode, ENV_ORIGIN: "setting"}
