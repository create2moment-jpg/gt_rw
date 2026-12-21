"""``ModelRuntime`` of the reference model. The work is still done by the functions of ``run_capture``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..api import BuiltModel


class ReferenceRuntime:
    def build_config(self, args: Any, run_dir: Path, reference: Path) -> tuple[Any, list[str]]:
        from .. import run_capture as rc
        return rc.build_config(args, run_dir, reference)

    def build(self, config: Any) -> BuiltModel:
        from .. import run_capture as rc
        return BuiltModel(*rc.build_inference_module(config))

    def load_weights(self, module: Any, checkpoint: str, allow_partial: bool) -> dict:
        from .. import run_capture as rc
        return rc.load_weights(module, checkpoint, allow_partial)

    def autocast(self, config: Any, device: str, disabled: bool) -> tuple[Any, str]:
        from .. import run_capture as rc
        return rc.autocast_context(config, device, disabled)
