"""File access for the Loomy folders. Their paths are longer than 260 characters, so on Windows (only) the
``\\\\?\\`` prefix is added. On Linux nothing changes. Everything is opened read-only."""

from __future__ import annotations

import os
from pathlib import Path


def long_path(p: str | os.PathLike[str]) -> str:
    s = os.path.abspath(os.fspath(p))
    if os.name == "nt" and not s.startswith("\\\\?\\"):
        return "\\\\?\\UNC\\" + s[2:] if s.startswith("\\\\") else "\\\\?\\" + s
    return s


def listdir(p: str | os.PathLike[str]) -> list[str]:
    return sorted(os.listdir(long_path(p)))


def is_dir(p: str | os.PathLike[str]) -> bool:
    return os.path.isdir(long_path(p))


def is_file(p: str | os.PathLike[str]) -> bool:
    return os.path.isfile(long_path(p))


def read_bytes(p: str | os.PathLike[str]) -> bytes:
    with open(long_path(p), "rb") as fh:
        return fh.read()


def read_head(p: str | os.PathLike[str], n: int) -> bytes:
    with open(long_path(p), "rb") as fh:
        return fh.read(n)


def resolve_link(p: str | os.PathLike[str], max_hops: int = 8) -> Path:
    """Follow a symbolic link, or a git placeholder (a small text file that holds a relative path)."""
    cur = Path(os.path.abspath(os.fspath(p)))
    for _ in range(max_hops):
        if cur.is_symlink():
            cur = (cur.parent / os.readlink(cur)).resolve()
        elif cur.is_file() and cur.stat().st_size < 256:
            target = cur.read_text(encoding="utf-8", errors="replace").strip()
            cand = cur.parent / target
            if target and "\n" not in target and cand.exists():
                cur = cand
            else:
                return cur
        else:
            return cur
    raise OSError("too many link hops")
