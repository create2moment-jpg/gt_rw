"""Place a downloaded checkpoint in the owner's checkpoint folder as ``<run name>_<file name>``. Stdlib only, no process.

The source is a file inside Model Forensic's download folder; the target is a flat file in the folder the owner chose (``mf.checkpoint_dir``).
It is always an independent copy (never a hard link: Model Forensic's run files are hard links of its blobs), streamed into a temporary file of the
target folder and then linked into place with ``os.link``, which fails if the name exists: a file that appears meanwhile is never overwritten
(``replace`` is the only mode using ``os.replace``). A symlink at the target is never followed; ``keep`` writes ``..._2`` next to a different file.
"""
from __future__ import annotations

import contextlib
import hashlib
import os
import re
import stat
import uuid
from collections.abc import Callable
from typing import Any

CHUNK = 8 * 1024 * 1024
_BAD = re.compile(r"[^A-Za-z0-9._-]+")
MAX_NAME = 180
ON_CONFLICT = ("ask", "replace", "keep")


class Cancelled(Exception):
    """The owner cancelled the copy; nothing was left at the target."""


def safe_part(text: str) -> str:
    """``text`` reduced to ``[A-Za-z0-9._-]`` (runs of other characters become ``_``), never starting with a dot."""
    s = _BAD.sub("_", text).strip("_")
    return s.lstrip(".") or "x"


def export_name(run_id: str, file_name: str, stage: str = "", with_stage: bool = False) -> str:
    """``<run name>_<file name>``; a stage other than ``train`` is added (``<run>_<stage>_<file>``), and the stage is always added when
    ``with_stage`` (the run has several files of that name). The run name is the pipeline run's own name (never a stage folder's uuid)."""
    parts = [safe_part(run_id)]
    if stage and (with_stage or stage != "train"):
        parts.append(safe_part(stage))
    parts.append(safe_part(os.path.basename(file_name.replace("\\", "/"))))
    name = "_".join(parts)
    if len(name) > MAX_NAME:
        stem, dot, ext = name.rpartition(".")
        name = (stem[: MAX_NAME - len(ext) - 1] + dot + ext) if dot else name[:MAX_NAME]
    return name.rstrip(". ") or "x"


def _sha256(path: str, cancel: Callable[[], bool] | None = None, root: str | None = None, source: bool = False) -> str:
    h = hashlib.sha256()
    with (_open_src(path, root) if source else open(path, "rb")) as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            if cancel is not None and cancel():
                raise Cancelled
            h.update(block)
    return h.hexdigest()


def _kind_of_target(target: str) -> str:
    """``none`` | ``link`` (a symlink: never read through) | ``file`` | ``other`` (a folder, a device)."""
    if not os.path.lexists(target):
        return "none"
    if os.path.islink(target):
        return "link"
    return "file" if os.path.isfile(target) else "other"


def inspect_target(src: str, target: str, cancel: Callable[[], bool] | None = None, root: str | None = None) -> dict[str, Any]:
    """``{state: new | same | clash, ...}`` for ``target``: ``same`` = it is the source's own hard link or has the same size and SHA-256."""
    kind = _kind_of_target(target)
    if kind == "none":
        return {"state": "new"}
    if kind == "link":
        with contextlib.suppress(OSError):                     # our own earlier link to this very checkpoint
            link = os.readlink(target)                         # read, never resolved: a planted link to a share is not touched
            link = link[4:] if link.startswith("\\\\?\\") else link
            if os.path.normcase(link) == os.path.normcase(os.path.realpath(src)):
                return {"state": "same", "existing_size": os.path.getsize(src)}
        return {"state": "clash", "why": "a link", "existing_size": None}
    if kind != "file":
        return {"state": "clash", "why": "not a file", "existing_size": None}
    size = os.path.getsize(target)
    with contextlib.suppress(OSError):
        if os.path.samefile(src, target):
            return {"state": "same", "existing_size": size}
    if size == os.path.getsize(src) and _sha256(src, cancel, root, True) == _sha256(target, cancel):
        return {"state": "same", "existing_size": size}
    return {"state": "clash", "why": "another file with this name", "existing_size": size}


def _free_name(folder: str, name: str) -> str:
    stem, dot, ext = name.rpartition(".")
    if not dot:
        stem, ext = name, ""
    for i in range(2, 1000):
        cand = f"{stem}_{i}{dot}{ext}"
        if not os.path.lexists(os.path.join(folder, cand)):
            return cand
    raise OSError("no free name in the checkpoint folder")


def _check_source(src: str, root: str | None) -> None:
    """The source must be a regular file (not a link) whose real path is inside ``root`` (Model Forensic's download folder) when one is given.
    Checked again right before every open: the caller's earlier check may be stale."""
    st = os.lstat(src)
    if not stat.S_ISREG(st.st_mode):
        raise OSError(f"{src} is not a plain file")
    if root is not None:
        base, real = os.path.realpath(root), os.path.realpath(src)
        if os.path.normcase(real) != os.path.normcase(base) and not os.path.normcase(real).startswith(os.path.normcase(base) + os.sep):
            raise OSError(f"{src} is not inside the download folder")


def _open_src(src: str, root: str | None) -> Any:
    _check_source(src, root)
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(src, flags)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(f"{src} is not a plain file")
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def place(src: str, folder: str, name: str, on_conflict: str = "ask", progress: Callable[[int, int], None] | None = None,
          cancel: Callable[[], bool] | None = None, root: str | None = None) -> dict[str, Any]:
    """Place ``src`` into ``folder`` as ``name``: a symbolic link to Model Forensic's cached file (no second copy), or an independent copy
    where symlinks are not allowed. Returns ``{state: placed | same | clash, target, name, how, size, ...}``:
    ``placed`` (``how`` = ``link`` or ``copy``); ``same`` = already there, nothing written; ``clash`` = a different file is there, nothing written (``ask``, or
    a file that appeared while copying). ``root``: when given, the source's real path must be inside it. Raises OSError or Cancelled."""
    if on_conflict not in ON_CONFLICT:
        raise ValueError(f"on_conflict: one of {', '.join(ON_CONFLICT)}")
    if name != os.path.basename(name) or not name or name.startswith(".") or name != name.rstrip(". "):
        raise ValueError("the target name must be a plain file name")
    if not os.path.isdir(folder) or (os.path.islink(folder) and not os.path.isdir(os.path.realpath(folder))):
        raise OSError(f"{folder} is not a folder")
    _check_source(src, root)
    size = os.path.getsize(src)
    target = os.path.join(folder, name)
    found = inspect_target(src, target, cancel, root)
    if found["state"] == "same":
        return {"state": "same", "target": target, "name": name, "how": "", "size": size}
    if found["state"] == "clash":
        if on_conflict == "ask":
            return {"state": "clash", "target": target, "name": name, "size": size, "existing_size": found["existing_size"], "why": found["why"]}
        if on_conflict == "keep":
            name = _free_name(folder, name)
            target = os.path.join(folder, name)
    linked = _symlink(src, folder, target, name, size, on_conflict, cancel, root)
    if linked is not None:
        return linked
    tmp = os.path.join(folder, f".mfexport-{os.getpid()}-{uuid.uuid4().hex[:12]}.part")
    try:
        _copy(src, tmp, size, progress, cancel, root)
        if on_conflict == "replace":
            if os.path.isdir(target) and not os.path.islink(target):
                raise OSError(f"{target} is a folder: not overwritten")
            os.replace(tmp, target)                            # replaces a link itself, never what it points to
        else:
            try:
                os.link(tmp, target)                           # fails when the name exists: a file that appeared meanwhile is never overwritten
            except FileExistsError:
                again = inspect_target(src, target, cancel, root)
                if again["state"] == "same":
                    return {"state": "same", "target": target, "name": name, "how": "", "size": size}
                return {"state": "clash", "target": target, "name": name, "size": size, "existing_size": again["existing_size"],
                        "why": again.get("why", "another file with this name")}
            except OSError:                                # no hard links on this file system (FAT, some network shares): move the finished temp file
                if os.path.lexists(target):
                    return {"state": "clash", "target": target, "name": name, "size": size, "existing_size": None, "why": "another file with this name"}
                os.rename(tmp, target)
        return {"state": "placed", "target": target, "name": name, "how": "copy", "size": size}
    finally:
        with contextlib.suppress(OSError):
            os.remove(tmp)


def _symlink(src: str, folder: str, target: str, name: str, size: int, on_conflict: str, cancel: Callable[[], bool] | None,
             root: str | None) -> dict[str, Any] | None:
    """Place a symbolic link to the checkpoint in Model Forensic's download folder (no second copy on disk). None when the file system or
    the platform refuses symlinks (Windows without the privilege): the caller copies then. ``os.symlink`` fails when the name exists, so a
    file that appeared meanwhile is never overwritten; ``replace`` swaps a temporary link into place."""
    _check_source(src, root)
    real = os.path.realpath(src)
    try:
        if on_conflict == "replace":
            if os.path.isdir(target) and not os.path.islink(target):
                raise OSError(f"{target} is a folder: not overwritten")
            tmp = os.path.join(folder, f".mflink-{os.getpid()}-{uuid.uuid4().hex[:12]}")
            os.symlink(real, tmp)
            try:
                os.replace(tmp, target)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.remove(tmp)
                raise
        else:
            os.symlink(real, target)
    except FileExistsError:
        again = inspect_target(src, target, cancel, root)
        if again["state"] == "same":
            return {"state": "same", "target": target, "name": name, "how": "", "size": size}
        return {"state": "clash", "target": target, "name": name, "size": size, "existing_size": again["existing_size"],
                "why": again.get("why", "another file with this name")}
    except (OSError, NotImplementedError) as e:
        if isinstance(e, OSError) and "is a folder" in str(e):
            raise
        return None
    return {"state": "placed", "target": target, "name": name, "how": "link", "size": size}


def _copy(src: str, tmp: str, size: int, progress: Callable[[int, int], None] | None, cancel: Callable[[], bool] | None, root: str | None = None) -> None:
    done = 0
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    with os.fdopen(fd, "wb") as out, _open_src(src, root) as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            if cancel is not None and cancel():
                raise Cancelled
            out.write(block)
            done += len(block)
            if progress is not None:
                progress(done, size)
        out.flush()
        os.fsync(out.fileno())
    with contextlib.suppress(OSError):
        os.chmod(tmp, 0o644)
