"""``BatchAdapter`` of the reference model. The work is still done by the functions of ``run_capture``."""

from __future__ import annotations

from typing import Any


class ReferenceBatch:
    def to_device(self, module: Any, batch: Any, device: Any) -> Any:
        from .. import run_capture as rc
        return rc.transfer(module, batch, device)

    def ground_truth(self, batch: Any, b: int = 0) -> tuple[list[dict], int]:
        from .. import run_capture as rc
        return rc.extract_gt(batch, b)

    def has_labels(self, batch: Any) -> bool:
        from .. import run_capture as rc
        return rc.has_label_key(batch)

    def ego_keys(self, head: Any) -> list[Any]:
        """The head's own ego motion key (when it has one), then the odometry input."""
        from xcontract.data.definitions.inputs import InputDataId

        own = getattr(getattr(head, "_data_hook", None), "_em_key", None)
        return [*([own] if own is not None else []), getattr(InputDataId, "ODOM", None)]
