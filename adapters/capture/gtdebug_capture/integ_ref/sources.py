"""``DataSource``s of the reference model: the Loomy dataset and raw recordings (scenes)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .. import scene_source
from ..api import Slot


class LoomySource:
    id = "loomy"
    plan: Any = None   # only scenes have one

    def prepare(self, config: Any, args: Any, reference: Path) -> list[str]:
        return []

    def batches(self, config: Any, args: Any) -> Iterator[tuple[Any, list[Slot]]]:
        from .. import run_capture as rc
        if max(1, int(getattr(args, "batch", 1) or 1)) > 1:
            return rc.iterate_slots(config, args)
        return ((batch, [(0, seq, idx)]) for seq, idx, batch in rc.iterate_batches(config, args))

    def provenance(self, args: Any) -> dict:
        return {}


class SceneSource(LoomySource):
    """Raw recordings; ``run_capture.iterate_batches`` reads them through one data module per scene."""

    id = "scene"

    def prepare(self, config: Any, args: Any, reference: Path) -> list[str]:
        plan = self.plan = scene_source.ensure_plan(config, args, reference)
        if plan.radar_debug is not None:
            args.radar_debug_sink = scene_source.SidecarHolder()
        return [f"scene source ({plan.origin} data config): {len(plan.specs)} scene(s): "
                f"{[s.scene_id for s in plan.specs][:10]}",
                *plan.notes]   # e.g. "radar debug fields off: ... common_transforms" (shown in the Radar attributes tab)

    def provenance(self, args: Any) -> dict:
        return {"data": scene_source.scene_provenance(self.plan, args)}


def source_for(args: Any) -> LoomySource:
    return SceneSource() if scene_source.is_scene(args) else LoomySource()
