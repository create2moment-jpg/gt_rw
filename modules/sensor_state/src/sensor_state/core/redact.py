"""Hiding what must not leave the program: secrets in a location (user info and query string of a URI) and machine paths
in error texts."""

from __future__ import annotations

import re

_URI = re.compile(r"^(?P<scheme>[A-Za-z][A-Za-z0-9+.-]*)://(?:[^/?#]*@)?(?P<rest>[^?#]*)")
_URI_IN_TEXT = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s'\"<>]+")
_PATH_IN_TEXT = re.compile(
    r"(?:\\\\\?\\)?(?<!\w)[A-Za-z]:[\\/][^\s'\"<>|]*"  # D:\a\b, D:/a/b, \\?\D:\a
    r"|\\\\[^\s'\"<>|\\]+\\[^\s'\"<>|]*"  # \\server\share\f
    r"|(?<![\w.:/-])/(?:[\w.~@+-]+/)+[\w.~@+-]*"  # /a/b/c (two or more parts)
)


def redact_location(location: str) -> str:
    """``abfs://user:secret@host/p?sig=x`` -> ``abfs://host/p``. A plain path is returned unchanged."""
    m = _URI.match(location)
    return location if m is None else f"{m['scheme']}://{m['rest']}"


def _base_name(path: str) -> str:
    return re.split(r"[\\/]", path.rstrip("\\/"))[-1] or "<path>"


def scrub(text: str) -> str:
    """Redact every URI inside a message and cut every absolute path down to its file name."""
    text = _URI_IN_TEXT.sub(lambda m: redact_location(m.group(0)), text)
    return _PATH_IN_TEXT.sub(lambda m: _base_name(m.group(0)), text)


def safe_error(exc: BaseException) -> str:
    """The text of an error that may leave the program: no folder names, no user info of a URI.
    An OS error keeps its reason and the file name only."""
    if isinstance(exc, OSError) and (exc.strerror or exc.filename):
        name = _base_name(str(exc.filename)) if exc.filename else ""
        return f"{type(exc).__name__}: {scrub(exc.strerror or '')}" + (f" ({name})" if name else "")
    return f"{type(exc).__name__}: {scrub(str(exc))}"
