"""Capability tokens: the shared vocabulary between what a run provides and what a study, tab or job needs.

A token is a short identifier (``gt``, ``tensors``, ``radar_slots``). Its owner declares it once with a one-line
description; consumers refer to it in ``requires`` / ``needs`` and are validated against the declared set, so a typo
fails at registration instead of hiding a feature. Today the studies registry declares its requirement tokens
(``studies.core.REQUIREMENTS``); plugins declare theirs the same way (decision 0013, P2.3).

Not to be confused with the manifest's ``model.capabilities`` (model metadata such as ``memory_size``, validated by
``profile.py``): those describe a model; tokens describe what an analysis can rely on.

Thread-safe; declaring the same token again with the same description and owner is a no-op (module re-import).
"""
from __future__ import annotations

import re
import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

TOKEN_RE = re.compile(r"^[a-z][a-z0-9_]{0,47}$")


@dataclass(frozen=True)
class Capability:
    token: str
    description: str
    owner: str  # declaring module or plugin id, for error messages and the Solution page


_lock = threading.Lock()
_declared: dict[str, Capability] = {}


def declare(token: str, description: str, owner: str) -> Capability:
    """Declare one token. ValueError on a malformed token, an empty description, or a conflicting re-declaration."""
    if not isinstance(token, str) or not TOKEN_RE.match(token):
        raise ValueError(f"capability token {token!r}: expected {TOKEN_RE.pattern}")
    if not description or not description.strip():
        raise ValueError(f"capability token {token!r}: description required")
    cap = Capability(token, description.strip(), owner)
    with _lock:
        prev = _declared.get(token)
        if prev is not None and prev != cap:
            raise ValueError(f"capability token {token!r} already declared by {prev.owner!r}")
        _declared[token] = cap
    return cap


def declare_many(tokens: Mapping[str, str], owner: str) -> None:
    """Declare ``{token: description}`` for one owner: all or nothing (malformed entry or conflict declares none)."""
    caps = []
    for t, d in tokens.items():
        if not isinstance(t, str) or not TOKEN_RE.match(t) or not isinstance(d, str) or not d.strip():
            raise ValueError(f"capability token {t!r} of {owner!r}: malformed")
        caps.append(Capability(t, d.strip(), owner))
    with _lock:
        for c in caps:
            prev = _declared.get(c.token)
            if prev is not None and prev != c:
                raise ValueError(f"capability token {c.token!r} already declared by {prev.owner!r}")
        for c in caps:
            _declared[c.token] = c


def is_declared(token: str) -> bool:
    with _lock:
        return token in _declared


def undeclared(tokens: Iterable[str]) -> list[str]:
    """The tokens of ``tokens`` nobody declared, in input order without duplicates."""
    with _lock:
        known = set(_declared)
    out: list[str] = []
    for t in tokens:
        if t not in known and t not in out:
            out.append(t)
    return out


def get(token: str) -> Capability | None:
    with _lock:
        return _declared.get(token)


def declared() -> dict[str, Capability]:
    """A snapshot of every declared token."""
    with _lock:
        return dict(_declared)


__all__ = ["TOKEN_RE", "Capability", "declare", "declare_many", "declared", "get", "is_declared", "undeclared"]
