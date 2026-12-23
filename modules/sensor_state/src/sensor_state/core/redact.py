"""Hiding what must not leave the program: secrets in a location (user info and query string of a URI) and machine paths
in error texts."""

from __future__ import annotations

import re

_URI = re.compile(r"^(?P<scheme>[A-Za-z][A-Za-z0-9+.-]*)://(?:[^/?#]*@)?(?P<rest>[^?#]*)")
_URI_IN_TEXT = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s'\"<>]+")
_ROOT = re.compile(
    r"(?P<drive>(?:\\\\\?\\)?(?<!\w)[A-Za-z]:[\\/])"  # D:\a\b, D:/a/b, \\?\D:\a
    r"|\\\\(?=\w)"  # \\server\share\f
    r"|(?<![\w.:/\\~-])/(?=[^\s/])"  # /a/b/c (two or more parts)
)
# one part of a path up to its separator; a folder name can hold a space, a comma and the ' of a name, a closing quote ends the path
_FOLDER = re.compile(r"""((?:[^\\/'"<>|\n]|(?<=\w)'(?=\w))*)[\\/]""")
_FILE = re.compile(r"""(?:[^\s\\/'"<>|]|(?<=\w)'(?=\w))*""")
_ENDINGS = "bin|cfg|ckpt|csv|db|duckdb|gz|html|ini|json|jsonl|lock|log|md|npy|npz|parquet|pcd|pkl|pt|pth|py|sh|sql|tar|tmp|toml|txt|xml|ya?ml|zip"
# text between two separators that is no folder: the path ended before it (a file name, a reason, the next option, the start of another path or address)
_ENDED = re.compile(rf"\.(?:{_ENDINGS})[\s,;:)]|[:;]\s|\s--\w|\s[A-Za-z][\w+.-]*:$|^\s|\s$", re.I)
_SLASH_WORD = re.compile(r"(?:and/or|n/a|w/o|k?m/s²?|km/h|\d+(?:[.,]\d+)?(?:/\d+){1,2})(?![\\/\w])", re.I)  # and/or, 10 m/s, 1/2, 23/12/2026


def redact_location(location: str) -> str:
    """``abfs://user:secret@host/p?sig=x`` -> ``abfs://host/p``. A plain path is returned unchanged."""
    m = _URI.match(location)
    return location if m is None else f"{m['scheme']}://{m['rest']}"


def _base_name(path: str) -> str:
    return re.split(r"[\\/]", path.rstrip("\\/"))[-1] or "<path>"


def scrub(text: str) -> str:
    """Redact every URI inside a message and cut every absolute path down to its file name (``<path>`` when it ends with a separator).

    A folder name can hold spaces. Where the text does not tell if words behind a path still belong to it, they go too: rather too much than half a name."""
    text = _URI_IN_TEXT.sub(lambda m: redact_location(m.group(0)), text)
    out, done = [], 0
    while (root := _ROOT.search(text, done)) is not None:
        end = _folders_end(text, root.end())
        if end == root.end() and root["drive"] is None:  # "/x" alone is no path
            out.append(text[done:end])
        else:
            name = _FILE.match(text, end)
            assert name is not None  # it can be empty
            out += [text[done:root.start()], name[0] or "<path>"]
            end = name.end()
        done = end
    return "".join(out) + text[done:]


def _folders_end(text: str, at: int) -> int:
    """The end of the last folder of the path whose first part starts at ``at``."""
    while (part := _FOLDER.match(text, at)) is not None:
        name = part[1]
        if re.search(r"\s", name) and (_ENDED.search(name) or _SLASH_WORD.match(text, at + max(name.rfind(c) for c in " \t(") + 1)):
            break
        at = part.end()
    return at


def safe_error(exc: BaseException) -> str:
    """The text of an error that may leave the program: no folder names, no user info of a URI.
    An OS error keeps its reason and the file name only."""
    if isinstance(exc, OSError) and (exc.strerror or exc.filename):
        name = _base_name(str(exc.filename)) if exc.filename else ""
        return f"{type(exc).__name__}: {scrub(exc.strerror or '')}" + (f" ({name})" if name else "")
    return f"{type(exc).__name__}: {scrub(str(exc))}"
