"""Path helpers for the reference test data (read-only).

- The Loomy table directories carry 64-hex suffixes, so file paths exceed Windows MAX_PATH (260); ``long_path`` adds
  the ``\\\\?\\`` prefix on Windows (``os.listdir`` / ``open`` then work).
- The splits (``test``, ``tiny_test``, ...) and the per-split dataset folders are git symlinks to ``train`` /
  ``dyo_ground_truth_train_v1``; on a checkout without symlink support they are small text files holding the target.
  ``resolve_link`` follows both forms.
"""
from __future__ import annotations

import os
from pathlib import Path


def long_path(p: str | os.PathLike) -> str:
    s = os.path.abspath(os.fspath(p))
    if os.name == "nt" and not s.startswith("\\\\?\\"):
        if s.startswith("\\\\"):
            return "\\\\?\\UNC\\" + s[2:]
        return "\\\\?\\" + s
    return s


def strip_long(s: str) -> str:
    return s[4:] if s.startswith("\\\\?\\") else s


def resolve_link(p: str | os.PathLike, max_hops: int = 8) -> Path:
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


def listdir(p: str | os.PathLike) -> list[str]:
    return sorted(os.listdir(long_path(p)))


def is_dir(p: str | os.PathLike) -> bool:
    return os.path.isdir(long_path(p))


def is_file(p: str | os.PathLike) -> bool:
    return os.path.isfile(long_path(p))


def read_bytes(p: str | os.PathLike) -> bytes:
    with open(long_path(p), "rb") as fh:
        return fh.read()


def file_size(p: str | os.PathLike) -> int:
    return os.path.getsize(long_path(p))
