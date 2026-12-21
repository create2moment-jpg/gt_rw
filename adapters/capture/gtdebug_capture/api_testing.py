"""Contract checks for implementations of ``gtdebug_capture.api`` (used by the tests of an integration)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from . import api


def check_implements(obj: Any, protocol: type) -> None:
    assert isinstance(obj, protocol), f"{type(obj).__name__} does not implement {protocol.__name__}"


def check_intervention(iv: api.Intervention, model: Any, state: Callable[[Any], Any]) -> None:
    """``state(model)`` reads what the intervention changes: it must differ while installed and be restored after."""
    check_implements(iv, api.Intervention)
    before = state(model)
    iv.install(model)
    assert state(model) != before, f"{iv.id}: install changed nothing"
    assert isinstance(iv.record(), dict)
    iv.uninstall()
    assert state(model) == before, f"{iv.id}: uninstall did not restore the model"
    iv.uninstall()
    assert state(model) == before
