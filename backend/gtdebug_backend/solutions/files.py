"""Where solution files live, reading and writing them.

Three sources, in this order (an id used twice belongs to the first one):

- ``shipped``  ``<workspace>/solutions/*.toml``;
- ``plugin``   ``<plugin folder>/solutions/*.toml`` of an installed or local plugin (a private integration ships its own);
- ``user``     ``solutions/`` next to the user settings file: the only one that is ever written.

Reading never asks for a setting (the settings registry itself reads the active solution from here).
"""
from __future__ import annotations

import contextlib
import os
import tempfile
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from . import model as M

SUFFIX = ".toml"
MAX_FILES = 200


class NotWritableError(ValueError):
    """The solution cannot be written or removed here."""


@dataclass(frozen=True)
class Entry:
    id: str
    origin: str                          # shipped | plugin | user
    path: Path
    solution: M.Solution | None = None   # None: the file is not usable, see error
    error: str = ""
    plugin: str = ""                     # origin "plugin": its id


def _plugin_dirs() -> list[tuple[str, Path]]:
    from ..plugins import registry
    return [(p.id, p.root / "solutions") for p, _m in registry().valid() if p.origin != "builtin"]


def _free(path: Path, ending: str) -> Path:
    """``<file><ending>``, numbered when that exists."""
    n, out = 1, path.with_name(path.name + ending)
    while out.exists():
        n += 1
        out = path.with_name(f"{path.name}{ending}{n}")
    return out


class SolutionFiles:
    def __init__(self, shipped_dir: Path, user_dir: Callable[[], Path],
                 plugin_dirs: Callable[[], list[tuple[str, Path]]] = _plugin_dirs):
        self._shipped, self._user, self._plugins = shipped_dir, user_dir, plugin_dirs
        self._lock = threading.RLock()
        self._cache: tuple[tuple, tuple[Entry, ...]] | None = None

    def _found(self) -> list[tuple[str, str, Path, tuple]]:
        """(origin, plugin id, file, (path, mtime, size)) of every solution file."""
        out: list[tuple[str, str, Path, tuple]] = []
        for origin, pid, folder in [("shipped", "", self._shipped), *(("plugin", i, d) for i, d in self._plugins()),
                                    ("user", "", self._user())]:
            rows = []
            with contextlib.suppress(OSError), os.scandir(folder) as it:
                for e in it:
                    if e.name.endswith(SUFFIX) and not e.name.startswith("."):
                        with contextlib.suppress(OSError):
                            st = os.stat(e.path)
                            rows.append((origin, pid, Path(e.path), (e.path, st.st_mtime_ns, st.st_size)))
            out += sorted(rows, key=lambda r: r[2].name)[:MAX_FILES]
        return out

    def stamp(self) -> tuple:
        """Changes when a file is added, removed or written."""
        return tuple(f[3] for f in self._found())

    def entries(self) -> tuple[Entry, ...]:
        found = self._found()
        stamp = tuple(f[3] for f in found)
        with self._lock:
            if self._cache is not None and self._cache[0] == stamp:
                return self._cache[1]
        out: list[Entry] = []
        seen: set[str] = set()
        for origin, pid, path, _st in found:
            e = Entry(path.name[:-len(SUFFIX)][:M.MAX_ID], origin, path, plugin=pid)
            try:
                with open(path, "rb") as fh:
                    e = replace(e, solution=M.parse(fh.read(M.MAX_BYTES + 1), path.name[:-len(SUFFIX)]))
            except OSError as err:
                e = replace(e, error=err.strerror or type(err).__name__)
            except Exception as err:       # one bad file is that file's problem only
                e = replace(e, error=str(err)[:500] if isinstance(err, M.SolutionError) else f"{type(err).__name__}: {err}"[:500])
            if e.solution is not None and e.id in seen:
                e = replace(e, solution=None, error=f"the id {e.id!r} is already used by another solution")
            if e.solution is not None:
                seen.add(e.id)
            out.append(e)
        with self._lock:
            self._cache = (stamp, tuple(out))
        return tuple(out)

    def get(self, sid: str) -> Entry | None:
        """The usable solution ``sid``, else a file of that name that is not usable, else None."""
        hits = [e for e in self.entries() if e.id == sid]
        return next((e for e in hits if e.solution is not None), hits[0] if hits else None)

    def user_dir(self) -> Path:
        return self._user()

    # ------------------------------------------------------------------ writing (user folder only)
    def _user_path(self, sid: str) -> Path:
        if not isinstance(sid, str) or not M.ID_RE.fullmatch(sid):
            raise NotWritableError(f"a solution id must match {M.ID_RE.pattern}")
        return self._user() / (sid + SUFFIX)

    def free_id(self, base: str) -> str:
        """``<base>_mine``, or with a number when that is taken."""
        taken = {e.id for e in self.entries()}
        n = 1
        while True:
            tail = "_mine" if n == 1 else f"_mine{n}"
            sid = base[:M.MAX_ID - len(tail)] + tail
            if sid not in taken:
                return sid
            n += 1

    def save(self, sol: M.Solution, overwrite: bool = False) -> None:
        """Write a user solution (atomic). A taken id is refused unless it is a user solution and ``overwrite``; then a file with
        comments or a layout of its own is kept as ``<id>.toml.bak`` (numbered when that exists)."""
        path = self._user_path(sol.id)
        text = M.dumps(sol).encode("utf-8")
        M.parse(text, sol.id)          # never write a file that would not read back
        with self._lock:
            cur = [e for e in self.entries() if e.id == sol.id]
            if any(e.origin != "user" for e in cur):
                raise NotWritableError(f"{sol.id!r} belongs to a solution that comes with the workbench or a plugin; use another id")
            if cur and not overwrite:
                raise NotWritableError(f"you already have a solution {sol.id!r}")
            if cur and cur[0].solution is not None:
                old = path.read_bytes()
                if old != M.dumps(cur[0].solution).encode("utf-8"):
                    _free(path, ".bak").write_bytes(old)
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=".solution.", suffix=".tmp", dir=path.parent)
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(text)
                os.replace(tmp, path)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.remove(tmp)
                raise
            self._cache = None

    def set_aside(self, entry: Entry) -> Path:
        """Rename the file of a user solution to ``<file>.removed`` (numbered when that exists): it leaves the list, its text stays."""
        with self._lock:
            path = entry.path
            if entry.origin != "user" or not any(e.path == path and e.origin == "user" for e in self.entries()):
                raise NotWritableError(f"you have no solution file {path.name[:80]!r}")
            dst = _free(path, ".removed")
            os.replace(path, dst)
            self._cache = None
            return dst
