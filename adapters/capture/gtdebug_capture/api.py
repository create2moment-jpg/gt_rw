"""What the capture needs from a model integration. Standard library only; no torch, no model code.

``integ_ref/`` implements these for the reference model. ``run_capture``, ``equivalence`` and the live server call the
model through them. Contract checks: ``api_testing.py``.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any, NamedTuple, Protocol, runtime_checkable

Slot = tuple[int, str, int]   # (batch slot, sequence name, source frame index)


class BuiltModel(NamedTuple):
    module: Any             # has predict_step(batch, batch_idx)
    tasks: dict[str, Any]   # task id -> task
    backend: Any            # .model, .name


@runtime_checkable
class ModelRuntime(Protocol):
    def build_config(self, args: Any, run_dir: Path, reference: Path) -> tuple[Any, list[str]]:
        """(config, notes for the manifest)."""
        ...

    def build(self, config: Any) -> BuiltModel:
        """The model on the CPU, weights not loaded."""
        ...

    def load_weights(self, module: Any, checkpoint: str, allow_partial: bool) -> dict:
        """Load report; SystemExit when the checkpoint does not fit and ``allow_partial`` is off."""
        ...

    def autocast(self, config: Any, device: str, disabled: bool) -> tuple[Any, str]:
        """(context manager, precision name)."""
        ...


@runtime_checkable
class DataSource(Protocol):
    id: str

    def prepare(self, config: Any, args: Any, reference: Path) -> list[str]:
        """Check the selection before the model loads; returns notes for the manifest."""
        ...

    def batches(self, config: Any, args: Any) -> Iterator[tuple[Any, list[Slot]]]:
        """Batches in loader order with the slots to capture."""
        ...

    def provenance(self, args: Any) -> dict:
        """Extra fields for the manifest's ``source``."""
        ...


@runtime_checkable
class BatchAdapter(Protocol):
    def to_device(self, module: Any, batch: Any, device: Any) -> Any: ...

    def ground_truth(self, batch: Any, b: int = 0) -> tuple[list[dict], int]:
        """(boxes, timestamp in ns) of batch slot ``b``."""
        ...

    def has_labels(self, batch: Any) -> bool: ...

    def ego_keys(self, head: Any) -> list[Any]:
        """Batch keys to try first for the ego motion."""
        ...


@runtime_checkable
class Intervention(Protocol):
    """A change to the built model that makes the run a what-if. Always recorded in the manifest."""

    id: str

    def install(self, model: Any) -> None: ...

    def record(self) -> dict: ...

    def uninstall(self) -> None:
        """Put the model back exactly as it was (safe to call twice)."""
        ...
