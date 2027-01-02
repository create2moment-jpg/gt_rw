"""Makes callbacks of this package usable by their short name in ``trainer.callbacks.<Name>.…`` of the training config."""
from __future__ import annotations

from typing import Any


def register_short(*classes: type[Any]) -> None:
    """Idempotent. ``register_class`` of the project files a class from another package under ``module.Class``, which cannot
    be written as an override without brackets; the same class is therefore also entered under its own name. A name that
    already belongs to another class is an error, never replaced."""
    from xtorch.config.registry.callback_registry import CallbackRegistry

    for cls in classes:
        full = f"{cls.__module__}.{cls.__name__}"
        known = CallbackRegistry._registry
        if known.get(full) is not cls:
            CallbackRegistry.register_class(cls)
        if known.setdefault(cls.__name__, cls) is not cls:
            raise ValueError(f"the training project already has another callback called {cls.__name__}")
        CallbackRegistry.get(cls.__name__)             # what the config will ask for; fails here, not in the middle of the start
