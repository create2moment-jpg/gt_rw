"""The contract of a bundle namespace (decision 0013, card P4.1): who owns which fields of a run on disk.

The store knows the *core* of a bundle: its layout, ids, sequences, frame index and the tensor blob. Everything else belongs
to a namespace of a plugin (``[provides] schemas`` in its manifest), which names its fields, checks them and may add a view of
the open run. Schema v1 field names are frozen, so ``owns`` lists today's paths and no bundle changes.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

PARTS = ("manifest", "frame", "tensors")


@dataclass(frozen=True)
class Namespace:
    """One namespace. Checks return ``"path: problem"`` lines; an empty list means valid. ``run`` is a ``store.Run``.

    A view is built last, on a complete run; the ``sq`` view exists already. Keep the run, not its view: a view should hold the run
    through ``weakref.proxy``, else the two keep each other in memory.
    """
    id: str                                              # "det3d"
    version: str                                         # semver of this namespace
    owns: Mapping[str, tuple[str, ...]] = field(default_factory=dict)      # part -> paths; "a.b" with all below it, "x.*" a prefix
    check_manifest: Callable[[dict[str, Any]], list[str]] | None = None    # each field; ``model`` is an object
    check_relations: Callable[[dict[str, Any]], list[str]] | None = None   # between fields; only when every field check passed
    check_frame: Callable[[Any, dict[str, Any]], list[str]] | None = None  # (run, frame)
    prepare_frame: Callable[[dict[str, Any]], None] | None = None          # fill the defaults of absent fields, in place
    view: Callable[[Any], Any] | None = None             # (run) -> what ``run.view(id)`` returns; built when the run opens


def is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def is_vec(x: Any, n: int) -> bool:
    if type(x) is not list or len(x) != n:       # a plain loop: this runs for every box of every frame
        return False
    for v in x:
        t = type(v)
        if t is not float and t is not int:
            return False
    return True


def claims(ns: Namespace, part: str, path: str) -> int:
    """Length of the longest entry of ``ns.owns[part]`` that covers ``path`` (0 = not its field)."""
    best = 0
    for p in ns.owns.get(part, ()):
        if path == p or path.startswith(p + ".") or (p.endswith("*") and path.startswith(p[:-1])):
            best = max(best, len(p))
    return best
