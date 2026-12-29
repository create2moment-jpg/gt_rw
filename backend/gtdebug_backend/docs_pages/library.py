"""List, read and search the Markdown documents of a workspace, and read the pictures they show.

Only ``*.md`` files directly in the workspace root or below one of ``FOLDERS`` exist here; links (symlinks, junctions) and names starting
with a dot do not. Paths are relative to the root with forward slashes. Nothing is cached: all documents together are a few MB.
"""
from __future__ import annotations

import base64
import os
import re
import stat
from collections.abc import Iterator

from ..api.errors import BadRequest, NotFound

FOLDERS = ("docs", "features", "commands", "feature_development", "roadmap", "worklog", "scenario_study", "integration_package", "modules")
MAX_BYTES = 2_000_000     # of one document; the largest today has 0.12 MB
MAX_FILES = 5000
PICTURES = (".svg", ".png")
MAX_HITS = 40
MAX_QUERY = 200
_HEADING = re.compile(r"^#{1,6}\s+(.*?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
_FILE_ID = re.compile(r"([A-Z]{1,4}-\d{1,3})_")
_ROW_ID = re.compile(r"\|\s*([A-Z]{1,4}-\d{1,3})\s*\|")
_MARKS = re.compile(r"[*`]|<[^>]{0,200}>|\]\([^)]{0,500}\)|\[")


def plain(text: str) -> str:
    """A line without the Markdown marks a reader does not want to see in a title or a search hit."""
    return _MARKS.sub("", text).strip()


def _is_link(path: str) -> bool:
    st = os.lstat(path)
    return stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_reparse_tag", 0))


def _paths(root: str) -> Iterator[str]:
    """Every document, relative to the root."""
    def names(folder: str) -> list[str]:
        try:
            return sorted(n for n in os.listdir(folder) if not n.startswith("."))
        except OSError:
            return []

    yield from (n for n in names(root) if n.lower().endswith(".md"))
    for top in FOLDERS:
        stack = [top]
        while stack:
            rel = stack.pop()
            full = os.path.join(root, rel)
            if not os.path.isdir(full) or _is_link(full):
                continue
            for n in names(full):
                if n.lower().endswith(".md"):
                    yield f"{rel}/{n}"
                elif os.path.isdir(os.path.join(full, n)):
                    stack.append(f"{rel}/{n}")


def _read(root: str, rel: str) -> tuple[str, os.stat_result] | None:
    """Text and stat of a document, or None when it is gone, too large, a link or not a file."""
    full = os.path.join(root, rel)
    try:
        st = os.lstat(full)
        if not stat.S_ISREG(st.st_mode) or _is_link(full) or st.st_size > MAX_BYTES:
            return None
        with open(full, encoding="utf-8", errors="replace") as fh:
            return fh.read(), st
    except OSError:
        return None


def _documents(root: str) -> Iterator[tuple[str, str, os.stat_result]]:
    for i, rel in enumerate(_paths(root)):
        if i >= MAX_FILES:
            return
        got = _read(root, rel)
        if got is not None:
            yield rel, *got


def _lines(text: str) -> Iterator[tuple[str, str | None]]:
    """Every line with the heading it is, if it is one (a ``#`` line inside a code block is not)."""
    fence = ""
    for line in text.splitlines():
        m = _FENCE.match(line)
        if m and (not fence or m[1] == fence):
            fence = "" if fence else m[1]
        h = None if fence else _HEADING.match(line)
        yield line, plain(h[1]) if h else None


def title_of(rel: str, text: str) -> str:
    """The first heading, else the file name."""
    return next((h for _, h in _lines(text) if h), os.path.basename(rel)[:-3])


def index(root: str) -> list[dict]:
    """``[{path, title, modified}]`` of every document, sorted by path; ``modified`` in seconds since 1970."""
    return sorted(({"path": rel, "title": title_of(rel, text), "modified": int(st.st_mtime)} for rel, text, st in _documents(root)),
                  key=lambda d: d["path"].lower())


def references(root: str) -> dict[str, str]:
    """``{id: "path#anchor"}``: where an id like FP-10 (a file ``docs/**/FP-10_*.md``) or F-98 (a row of a ``*_findings.md``) is explained.

    An id that names two files is left out: a link that may be wrong is worse than none.
    """
    files: dict[str, list[str]] = {}
    rows: dict[str, str] = {}
    for rel in sorted(p for p in _paths(root) if p.startswith("docs/")):
        name = rel.rsplit("/", 1)[-1]
        if m := _FILE_ID.match(name):
            files.setdefault(m[1], []).append(rel)
        elif name.lower().endswith("_findings.md") and (got := _read(root, rel)):
            for line, _ in _lines(got[0]):
                if m := _ROW_ID.match(line):
                    rows.setdefault(m[1], f"{rel}#{m[1].lower()}")
    return rows | {k: v[0] for k, v in files.items() if len(v) == 1}


def _checked(root: str, rel: str, types: tuple[str, ...]) -> str:
    """The full path of a file a document folder may hold. Raises BadRequest for a path that cannot be one, NotFound when a link leads to it."""
    parts = rel.split("/")
    if (not rel.lower().endswith(types) or any(c in rel for c in '\\:\0') or any(not p or p.startswith(".") for p in parts)
            or (len(parts) > 1 and parts[0] not in FOLDERS)):
        raise BadRequest(f"not a document of this workspace: {rel[:200]!r}")
    try:
        linked = any(_is_link(os.path.join(root, *parts[:i])) for i in range(1, len(parts)))
    except (OSError, ValueError):
        linked = True
    if linked:
        raise NotFound(f"not found: {rel[:200]}")
    return os.path.join(root, *parts)


def picture(root: str, rel: str) -> dict:
    """``{path, type, data}`` of an svg or png in a document folder; ``data`` is base64.

    Not the file itself: an SVG opened by its own address would run its scripts as part of the workbench.
    """
    full = _checked(root, rel, PICTURES)
    try:
        st = os.lstat(full)
        if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_BYTES:
            raise NotFound(f"no picture, or larger than {MAX_BYTES // 1_000_000} MB: {rel[:200]}")
        with open(full, "rb") as fh:
            data = fh.read(MAX_BYTES + 1)
    except OSError:
        raise NotFound(f"picture not found: {rel[:200]}") from None
    return {"path": rel, "type": rel.lower().rsplit(".", 1)[-1], "data": base64.b64encode(data).decode("ascii")}


def page(root: str, rel: str) -> dict:
    """``{path, title, modified, text}`` of one document. Raises BadRequest for a path that cannot be one, NotFound when it is not there."""
    _checked(root, rel, (".md",))
    got = _read(root, rel)
    if got is None:
        raise NotFound(f"document not found: {rel[:200]}")
    text, st = got
    return {"path": rel, "title": title_of(rel, text), "modified": int(st.st_mtime), "text": text}


def search(root: str, query: str) -> dict:
    """Documents that contain every word of ``query`` (any case), best first: words in the title, then in a heading, then in the text.

    ``{query, total, hits: [{path, title, heading, nth, snippet}]}``; ``heading`` is the section of the best line ("" before the first one),
    ``nth`` counts equal headings before it in the document.
    """
    words = query[:MAX_QUERY].lower().split()
    if not words:
        return {"query": query, "total": 0, "hits": []}
    found = []
    for rel, text, _ in _documents(root):
        low = f"{rel}\n{text}".lower()
        if not all(w in low for w in words):
            continue
        title = title_of(rel, text)
        heading, nth, best = "", 0, (0, 0, "", "", 0)          # words in the line, is a heading, section, line, equal headings before
        seen: dict[str, int] = {}
        for line, head in _lines(text):
            if head is not None:
                heading, nth = head, seen.get(head, 0)
                seen[head] = nth + 1
            n = 0 if "-->" in line else sum(w in line.lower() for w in words)          # the text of a diagram reads badly as a hit
            if (n, head is not None) > best[:2]:
                best = (n, head is not None, heading, line, nth)
        in_title = sum(w in f"{title} {rel}".lower() for w in words)
        found.append((-in_title, -best[0], -best[1], rel.lower(), {"path": rel, "title": title, "heading": best[2], "nth": best[4],
                                                                  "snippet": _snippet(best[3], words)}))
    found.sort(key=lambda f: f[:4])
    return {"query": query, "total": len(found), "hits": [f[4] for f in found[:MAX_HITS]]}


def _snippet(line: str, words: list[str], width: int = 160) -> str:
    text = plain(line.strip().lstrip("#>-|").replace("|", " · "))
    at = min((i for i in (text.lower().find(w) for w in words) if i >= 0), default=0)
    start = max(0, at - 50) if len(text) > width else 0
    return ("…" if start else "") + text[start:start + width] + ("…" if start + width < len(text) else "")
