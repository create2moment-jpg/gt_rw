"""A path named in a store's manifest -> a file inside the store folder, or a refusal. Stdlib only.

The manifest is data from outside: a path in it may be absolute, climb out with ``..``, use a drive or a backslash, or
point through a link to somewhere else. None of that is followed.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

from ..api.errors import BadRequest

_BAD = re.compile(r"^/|(^|/)\.\.(/|$)|\\|:|\0")
MAX_REL = 512


def safe_rel(rel: object) -> str:
    """The relative path, unchanged, when it is a plain forward-slash path with no ``..``; else ``BadRequest``."""
    text = rel if isinstance(rel, str) else ""
    if not text or len(text) > MAX_REL or _BAD.search(text):
        raise BadRequest("the store's manifest names a path outside the store folder; the store is refused "
                         "(build it again with the sensor_state command line)")
    return text


def inside(root: Path, rel: object) -> Path:
    """``root / rel`` as an absolute path that stays below ``root`` even through links. The file need not exist."""
    r = safe_rel(rel)
    base = Path(os.path.realpath(root))
    target = Path(os.path.realpath(base / r))
    if target != base and base not in target.parents:
        raise BadRequest("the store's manifest names a path that leaves the store folder through a link; the store is refused")
    return target
