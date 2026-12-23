"""Where a store is: a plain path or a URI, opened as a pyarrow filesystem (local, Azure, S3, Google, ...).

Login for remote storage comes from the environment or the machine identity, as pyarrow does it; nothing here reads
a credential. Other schemes (or special set-ups) can be added with :func:`register_scheme`.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import secrets
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import pyarrow.fs as pafs

from sensor_state.core.errors import UsageError
from sensor_state.core.redact import redact_location, scrub

Opener = Callable[[str], tuple[pafs.FileSystem, str]]
_SCHEMES: dict[str, Opener] = {}
_URI_START = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]+://")


def register_scheme(scheme: str, opener: Opener) -> None:
    """``opener(uri) -> (filesystem, path inside it)`` for locations that start with ``scheme://``."""
    _SCHEMES[scheme.lower()] = opener


@dataclass(frozen=True)
class Location:
    fs: pafs.FileSystem
    root: str  # path of the store inside ``fs``
    redacted: str  # what may be shown and stored: no user info, no query string
    links: tuple[Location, ...] = ()  # a results folder: the base that has its dataset versions (store/link.py); only read
    pinned: str | None = None  # with links: the dataset version of the base this folder works on

    def __str__(self) -> str:
        return self.redacted

    @property
    def own(self) -> Location:
        """This folder alone, without what it is linked to: what is written or deleted goes here."""
        return replace(self, links=(), pinned=None) if self.links else self

    @property
    def roots(self) -> tuple[str, ...]:
        """Every folder a reader of this location needs."""
        return (self.root, *(x.root for x in self.links))

    @property
    def is_local(self) -> bool:
        return isinstance(self.fs, pafs.LocalFileSystem)

    def path(self, *parts: str) -> str:
        return "/".join([self.root.rstrip("/"), *parts]) if parts else self.root

    def exists(self, path: str) -> bool:
        return self.fs.get_file_info(path).type != pafs.FileType.NotFound

    def is_file(self, path: str) -> bool:
        return self.fs.get_file_info(path).type == pafs.FileType.File

    def read_bytes(self, path: str) -> bytes:
        with self.fs.open_input_stream(path) as src:
            return bytes(src.read())

    def write_bytes(self, path: str, data: bytes) -> None:
        with self.fs.open_output_stream(path) as out:
            out.write(data)

    def put_small(self, path: str, data: bytes) -> None:
        """Write a small file (manifest, catalog entry, sidecar) so that nobody ever reads half of it. Local folder:
        a temporary file and one rename. Object storage: one plain put, which is atomic there. Windows denies the rename while another process
        puts the same file: when that file is there with exactly these bytes, the work is done; anything else is an error as before."""
        parent = path.rsplit("/", 1)[0]
        self.fs.create_dir(parent, recursive=True)
        if self.is_local:
            tmp = f"{path}.{secrets.token_hex(4)}.partial"  # a name of its own: another process may write the same file now
            try:
                self.write_bytes(tmp, data)
                os.replace(tmp, path)
            except OSError as exc:
                with contextlib.suppress(OSError):
                    os.remove(tmp)
                if not isinstance(exc, PermissionError) or not os.path.isfile(path) or self.read_bytes(path) != data:
                    raise
        else:
            self.write_bytes(path, data)

    def size(self, path: str) -> int | None:
        info = self.fs.get_file_info(path)
        return info.size if info.type == pafs.FileType.File else None

    def sha256(self, path: str) -> str:
        h = hashlib.sha256()
        with self.fs.open_input_stream(path) as src:
            while block := src.read(1 << 20):
                h.update(block)
        return h.hexdigest()


def open_location(location: str) -> Location:
    """Open ``location``. Nothing is created or contacted beyond what pyarrow needs to build the filesystem."""
    if not location or not location.strip():
        raise UsageError("no store location: use --out (or --store), or store.location in a config file")
    shown = redact_location(location)
    try:
        if _URI_START.match(location):
            scheme = location.split("://", 1)[0].lower()
            fs, path = _SCHEMES[scheme](location) if scheme in _SCHEMES else pafs.FileSystem.from_uri(location)
        else:
            fs, path = pafs.LocalFileSystem(), Path(os.path.abspath(location)).as_posix()
    except Exception as exc:
        raise UsageError(f"cannot open the store location '{shown}': {type(exc).__name__}: {scrub(str(exc))}") from exc
    return Location(fs, path.rstrip("/") or "/", shown)
