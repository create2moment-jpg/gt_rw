"""Which labels ``weakspots`` and ``why`` count: the rule of ``metrics`` (``engine._kinds``) in one place. Pure: no store."""

from __future__ import annotations

from collections.abc import Sequence

from sensor_state.core.errors import UsageError


def kind_in_use(kinds: Sequence[str | None], asked: str | None = None) -> tuple[str | None, str | None]:
    """(``name``, ``only``). ``kinds``: the kinds of the counted labels, the one with most labels first, None = not known. ``asked``: what the user chose.

    ``only``: misses and false boxes come from the recordings of this kind alone; None: everything counts, also a false box in a recording without a
    label. Manual and automatic labels are never mixed, so with both of them it is the one with more labels; labels of unknown kind beside ONE known
    kind are counted with it, as ``metrics`` does. ``name``: the kind all counted labels have, None when it is not known or not the same for all.
    Two runs: ask once, with the kinds of the first run, and use the answer for both."""
    known = [k for k in kinds if k is not None]
    if asked is not None:
        if asked not in known:
            raise UsageError(f"there are no {asked} labels in this run (it has: {', '.join(known) or 'none'})")
        return asked, asked
    if len(known) > 1:
        return known[0], known[0]
    return (kinds[0] if len(kinds) == 1 else None), None
