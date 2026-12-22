"""The query files of ``commands/queries`` (one ``.sql`` file per purpose): list them, save one. Shell script and GUI share the folder.

Who may write is checked by the route (this computer only, same origin, JSON). Here: a plain name, inside this folder only, and only
files that were saved from the workbench (they carry the line ``-- saved: workbench``) are ever replaced, and only when asked to.
"""
from __future__ import annotations

import contextlib
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from .. import workspace
from ..api.errors import BadRequest, StoreError
from .metrics_text import MAX_TEXT, is_select, read_header

NAME = re.compile(r"^[a-z][a-z0-9_]{0,59}$")
_DEVICES = {"con", "prn", "aux", "nul", *(f"{d}{i}" for d in ("com", "lpt") for i in range(10))}      # Windows opens these as devices
MARK = "saved"
MAX_FILES = 500
MAX_BYTES = 64 * 1024


class Exists(StoreError):
    status = 409
    code = "query_exists"


def folder() -> Path:
    return workspace.root() / "commands" / "queries"


def listing() -> dict[str, Any]:
    out, problems = [], []
    for p in sorted(folder().glob("*.sql"))[:MAX_FILES]:
        try:
            if p.stat().st_size > MAX_BYTES:
                raise ValueError(f"larger than {MAX_BYTES // 1024} KB")
            meta, text = read_header(p.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as e:            # UnicodeDecodeError is a ValueError
            problems.append(f"{p.name} cannot be read: {e}")
            continue
        if not text:
            problems.append(f"{p.name} holds no condition or SELECT")
            continue
        out.append({"name": p.stem, "title": meta.get("title") or p.stem.replace("_", " "), "purpose": meta.get("purpose", ""),
                    "by": meta.get("by", ""), "needs": meta.get("needs", ""), "read": meta.get("read", ""), "text": text,
                    "kind": "select" if is_select(text) else "condition", "own": MARK in meta})
    return {"queries": out, "problems": problems, "folder": "commands/queries"}


def _line(v: Any, what: str, limit: int) -> str:
    if v is None:
        return ""
    if not isinstance(v, str) or len(v) > limit:
        raise BadRequest(f"{what} is a text of at most {limit} characters")
    return " ".join(v.replace("\0", " ").split())


def save(doc: dict[str, Any]) -> dict[str, Any]:
    name, text = doc.get("name"), doc.get("text")
    if not isinstance(name, str) or not NAME.match(name) or name in _DEVICES:
        raise BadRequest("the name of a query uses small letters, digits and _ and starts with a letter, for example my_lane_cars")
    if not isinstance(text, str) or len(text) > MAX_TEXT or "\0" in text:
        raise BadRequest(f"the query is a text of at most {MAX_TEXT} characters")
    _, body = read_header(text.replace("\r\n", "\n"))
    if not body:
        raise BadRequest("there is nothing to save: write a condition or a SELECT first")
    title = _line(doc.get("title"), "the title", 120) or name.replace("_", " ")
    head = [f"-- title: {title}", f"-- purpose: {_line(doc.get('purpose'), 'the purpose', 400)}"]
    by = _line(doc.get("by"), "by", 80)
    if by:
        head.append(f"-- by: {by}")
    head.append(f"-- {MARK}: workbench")
    root = folder()
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"{name}.sql"
    if Path(os.path.realpath(target)).parent != Path(os.path.realpath(root)):
        raise BadRequest(f"{name}.sql is a link that leaves the folder of the queries; choose another name")
    new = "\n".join([*head, body, ""])
    if target.exists():
        try:
            own = MARK in read_header(target.read_text(encoding="utf-8-sig"))[0]
        except (OSError, ValueError):
            own = False
        if not own:
            raise Exists(f"{name} is an example or was written by hand; it is not changed from here. Choose another name.", {"own": False})
        if doc.get("overwrite") is not True:
            raise Exists(f"You already saved a query named {name}. Replace it, or choose another name.", {"own": True})
    fd, tmp = tempfile.mkstemp(prefix=".saving_", suffix=".tmp", dir=root)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(new)
        if doc.get("overwrite") is True:
            os.replace(tmp, target)
        else:                                        # two saves of one new name at the same time: the second one is told
            try:
                with open(target, "x", encoding="utf-8", newline="\n") as f:
                    f.write(new)
            except FileExistsError:
                raise Exists(f"You already saved a query named {name}. Replace it, or choose another name.", {"own": True}) from None
    finally:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
    return {"saved": name, **listing()}
