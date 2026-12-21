"""How a finished build becomes the store: two small strategies.

``swap``       local folder, fixed paths ``facts/<group>.<ext>``: build in ``<store>.building``, then rename.
``versioned``  any filesystem: each build in ``builds/<build_id>/``; the manifest, written last, names it.

Both leave the last finished store untouched until the new manifest (versioned) or the new folder (swap) is in place.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Protocol

import pyarrow.fs as pafs

from sensor_state.core.errors import UsageError
from sensor_state.store.location import Location
from sensor_state.store.manifest import MANIFEST_NAME, store_block

_BUILD_PATH = re.compile(r"^builds/([^/]+)/")


@dataclass(frozen=True)
class Work:
    """Where the new tables are written (``physical``) and how the manifest names them (``rel`` prefix)."""

    build_id: str
    physical: str
    rel: str


class CommitStrategy(Protocol):
    name: str

    def view(self, loc: Location) -> Location:
        """The location to read the finished store from (read only)."""

    def recover(self, loc: Location) -> None:
        """Put an interrupted swap back. Writing: only a build that holds the lock calls it."""

    def begin(self, loc: Location, build_id: str) -> Work: ...

    def reuse(self, loc: Location, work: Work, group: str, old_rel: str, ext: str) -> str:
        """Make a table of the previous store part of the new one; returns its path for the manifest."""

    def commit(self, loc: Location, work: Work, manifest: dict[str, Any], previous: dict[str, Any] | None) -> None: ...

    def abort(self, loc: Location, work: Work) -> None: ...


def _delete_dir(loc: Location, path: str) -> None:
    if loc.exists(path):
        loc.fs.delete_dir(path)


class SwapCommit:
    name = "swap"

    def __init__(self, loc: Location) -> None:
        if not loc.is_local:
            raise UsageError("store.commit = 'swap' needs a local folder; use 'versioned' (or 'auto') for this location")
        self._building = loc.root + ".building"
        self._previous = loc.root + ".previous"

    def view(self, loc: Location) -> Location:
        if not loc.exists(loc.root) and loc.exists(self._previous):  # an earlier swap was interrupted
            return Location(loc.fs, self._previous, loc.redacted)
        return loc

    def recover(self, loc: Location) -> None:
        if not loc.exists(loc.root) and loc.exists(self._previous):  # an earlier swap was interrupted
            os.replace(self._previous, loc.root)

    def begin(self, loc: Location, build_id: str) -> Work:
        _delete_dir(loc, self._building)
        loc.fs.create_dir(self._building + "/facts", recursive=True)
        return Work(build_id, self._building, "")

    def reuse(self, loc: Location, work: Work, group: str, old_rel: str, ext: str) -> str:
        rel = f"facts/{group}.{ext}"
        loc.fs.copy_file(loc.path(old_rel), f"{work.physical}/{rel}")
        return rel

    def commit(self, loc: Location, work: Work, manifest: dict[str, Any], previous: dict[str, Any] | None) -> None:
        tmp = work.physical
        if loc.exists(loc.root):  # keep what other parts of the store hold (runs, answers) in later versions
            for info in loc.fs.get_file_info(pafs.FileSelector(loc.root)):
                if info.base_name in {"facts", "builds", MANIFEST_NAME}:
                    continue
                if info.type == pafs.FileType.Directory:
                    pafs.copy_files(info.path, f"{tmp}/{info.base_name}", source_filesystem=loc.fs,
                                    destination_filesystem=loc.fs)
                else:
                    loc.fs.copy_file(info.path, f"{tmp}/{info.base_name}")
        loc.write_bytes(f"{tmp}/{MANIFEST_NAME}.partial", _dump(manifest))
        os.replace(f"{tmp}/{MANIFEST_NAME}.partial", f"{tmp}/{MANIFEST_NAME}")  # the manifest comes last
        _delete_dir(loc, self._previous)
        had_old = loc.exists(loc.root)
        try:
            if had_old:
                os.replace(loc.root, self._previous)
            os.replace(tmp, loc.root)
        except BaseException:
            if had_old and not loc.exists(loc.root) and loc.exists(self._previous):
                os.replace(self._previous, loc.root)  # put the old store back
            raise
        with contextlib.suppress(OSError):
            _delete_dir(loc, self._previous)

    def abort(self, loc: Location, work: Work) -> None:
        with contextlib.suppress(Exception):
            _delete_dir(loc, self._building)


class VersionedCommit:
    name = "versioned"

    def __init__(self, keep_builds: int) -> None:
        self._keep = keep_builds

    def view(self, loc: Location) -> Location:
        return loc

    def recover(self, loc: Location) -> None:
        return None

    def begin(self, loc: Location, build_id: str) -> Work:
        physical = loc.path("builds", build_id)
        loc.fs.create_dir(physical + "/facts", recursive=True)
        return Work(build_id, physical, f"builds/{build_id}/")

    def reuse(self, loc: Location, work: Work, group: str, old_rel: str, ext: str) -> str:
        return old_rel  # no copy: the new manifest points to the file of the earlier build

    def commit(self, loc: Location, work: Work, manifest: dict[str, Any], previous: dict[str, Any] | None) -> None:
        current = work.build_id
        referenced = {m[1] for e in manifest["files"].values() if (m := _BUILD_PATH.match(str(e.get("path", ""))))}
        older = [b for b in store_block(previous or {}).get("builds", []) if b != current]
        kept = older[: self._keep]
        keep = [current, *kept, *sorted(referenced - {current, *kept}, reverse=True)]
        block = {**manifest.get("store", {}), "build_dir": f"builds/{current}", "builds": keep}
        loc.write_bytes(loc.path(MANIFEST_NAME), _dump({**manifest, "store": block}))  # written last, in one piece
        with contextlib.suppress(Exception):  # cleaning up is best effort: the build is already final
            listed = [i.base_name for i in loc.fs.get_file_info(pafs.FileSelector(loc.path("builds"), allow_not_found=True))]
            for old in listed:
                if old not in keep and (old < current or old in older):
                    _delete_dir(loc, loc.path("builds", old))

    def abort(self, loc: Location, work: Work) -> None:
        with contextlib.suppress(Exception):
            _delete_dir(loc, work.physical)


def _dump(manifest: dict[str, Any]) -> bytes:
    return json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")


def choose(name: str, loc: Location, keep_builds: int) -> CommitStrategy:
    kind = ("swap" if loc.is_local else "versioned") if name == "auto" else name
    if kind == "swap":
        return SwapCommit(loc)
    if kind == "versioned":
        return VersionedCommit(keep_builds)
    raise UsageError(f"unknown store.commit '{name}'; choose auto, swap or versioned")
