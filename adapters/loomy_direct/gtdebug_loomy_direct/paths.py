"""Path / I-O helpers for the Loomy test data (read-only).

- The Loomy table directories carry 64-hex suffixes, so file paths exceed Windows MAX_PATH (260); ``long_path`` adds
  the ``\\\\?\\`` prefix **on Windows only** (identity on Linux / POSIX, where long paths and symlinks work natively).
- The splits (``test``, ``tiny_test``, ...) and the per-split dataset folders are git symlinks to ``train`` /
  ``dyo_ground_truth_train_v1``; on a checkout without symlink support they are small text files holding the target.
  ``resolve_link`` follows both forms.
- Every read goes through one pluggable backend (``set_io`` / ``use_io``): ``LocalIO`` reads the files directly
  (default); ``cache_io.CachedIO`` reads them through the workbench disk cache (W24), so a second open of a dataset
  never touches the source.
"""
from __future__ import annotations

import contextlib
import os
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any


def long_path(p: str | os.PathLike) -> str:
    s = os.path.abspath(os.fspath(p))
    if os.name == "nt" and not s.startswith("\\\\?\\"):  # Windows only
        if s.startswith("\\\\"):
            return "\\\\?\\UNC\\" + s[2:]
        return "\\\\?\\" + s
    return s


def strip_long(s: str) -> str:
    return s[4:] if s.startswith("\\\\?\\") else s


class LocalIO:
    """Direct file access (the default backend)."""

    def listdir(self, p: str) -> list[str]:
        return sorted(os.listdir(long_path(p)))

    def is_dir(self, p: str) -> bool:
        return os.path.isdir(long_path(p))

    def is_file(self, p: str) -> bool:
        return os.path.isfile(long_path(p))

    def lexists(self, p: str) -> bool:
        return os.path.lexists(long_path(p))

    def read_bytes(self, p: str) -> bytes:
        with open(long_path(p), "rb") as fh:
            return fh.read()

    def file_size(self, p: str) -> int:
        return os.path.getsize(long_path(p))

    def resolve_link(self, p: str, max_hops: int = 8) -> Path:
        """Follow OS symlinks and git 'symlink as text file' placeholders (a file whose content is a relative path)."""
        cur = Path(os.path.abspath(os.fspath(p)))
        for _ in range(max_hops):
            if os.path.islink(cur):
                cur = (cur.parent / os.readlink(cur)).resolve()
                continue
            if cur.is_file() and cur.stat().st_size < 256:
                target = cur.read_text(encoding="utf-8", errors="replace").strip()
                cand = cur.parent / target
                if target and "\n" not in target and cand.exists():
                    cur = cand
                    continue
            return Path(strip_long(str(cur)))
        raise OSError(f"too many link hops resolving {p}")


_io: Any = LocalIO()
_io_lock = threading.Lock()


def get_io() -> Any:
    return _io


def set_io(io: Any) -> Any:
    """Install an I/O backend (process-wide); returns the previous one."""
    global _io
    with _io_lock:
        prev, _io = _io, io
    return prev


@contextlib.contextmanager
def use_io(io: Any) -> Iterator[Any]:
    prev = set_io(io)
    try:
        yield io
    finally:
        set_io(prev)


def resolve_link(p: str | os.PathLike, max_hops: int = 8) -> Path:
    return _io.resolve_link(os.fspath(p), max_hops)


def listdir(p: str | os.PathLike) -> list[str]:
    return _io.listdir(os.fspath(p))


def is_dir(p: str | os.PathLike) -> bool:
    return _io.is_dir(os.fspath(p))


def is_file(p: str | os.PathLike) -> bool:
    return _io.is_file(os.fspath(p))


def lexists(p: str | os.PathLike) -> bool:
    return _io.lexists(os.fspath(p))


def read_bytes(p: str | os.PathLike) -> bytes:
    return _io.read_bytes(os.fspath(p))


def file_size(p: str | os.PathLike) -> int:
    return _io.file_size(os.fspath(p))
