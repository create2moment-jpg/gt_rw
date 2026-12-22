"""The multi-root run store: ``Store`` listing runs from the primary runs dir plus extra directories.

Moved here from ``resources.api`` (card P1.7): it subclasses ``Store``, so it belongs to the data layer. The resource
manager's ``attach_runs`` reaches it through the factory the app layer registers (``resources.api.set_store_factory``).
"""
from __future__ import annotations

import contextlib
import os
import threading
from typing import Any

from .resources import config as C
from .store import NotFound, Run, SchemaError, Store, StoreError


def make_multi_root_store(primary: Any, extra_dirs: list[str]) -> Any:
    """A Store subclass instance listing runs from the primary runs dir plus ``extra_dirs`` (first root wins)."""
    class MultiRootStore(Store):
        def __init__(self) -> None:
            super().__init__(primary.runs_dir, primary.provider)
            self.extra_dirs = [os.path.realpath(d) for d in extra_dirs
                               if os.path.normcase(os.path.realpath(d)) != os.path.normcase(self.runs_dir)]
            self._extra_runs: dict[str, Any] = {}
            self._xlock = threading.Lock()
            self.shadowed: list[dict] = []

        def _extra_keys(self, d: str) -> list[str]:
            if not os.path.isdir(d):
                return []
            return [n for n in sorted(os.listdir(d)) if not n.startswith(("_", ".")) and C.RUN_ID_RE.match(n)
                    and os.path.isfile(os.path.join(d, n, "manifest.json"))]

        def run_keys(self) -> list[str]:
            keys = self._folder_keys()
            seen = set(keys)
            shadowed = []
            for d in self.extra_dirs:
                for k in self._extra_keys(d):
                    if k in seen:
                        shadowed.append({"run_id": k, "dir": d})
                        continue
                    seen.add(k)
                    keys.append(k)
            self.shadowed = shadowed
            return keys + [k for k in self.virtual_keys() if k not in seen]

        def location(self, run_key: str) -> str | None:
            if os.path.isfile(os.path.join(self.runs_dir, run_key, "manifest.json")):
                return self.runs_dir
            for d in self.extra_dirs:
                if os.path.isfile(os.path.join(d, run_key, "manifest.json")):
                    return d
            return None

        def list_runs(self) -> list[dict]:
            rows = []
            for k in self.run_keys():
                loc = self.location(k)
                try:
                    row = dict(self.get(k).summary_row())
                except SchemaError as e:
                    row = {"run_id": k, "error": e.message}
                except StoreError as e:
                    if loc is not None:
                        raise
                    row = {"run_id": k, "error": e.message}   # the original data of a dataset (no bundle): its failure must not hide the bundles
                row["storage"] = "runs" if loc == self.runs_dir else "cache" if loc is not None else "original"
                rows.append(row)
            return rows

        def get(self, run_key: str) -> Any:
            if not isinstance(run_key, str) or not C.RUN_ID_RE.match(run_key) or run_key.startswith(("_", ".")):
                raise NotFound(f"unknown run {run_key!r}")
            loc = self.location(run_key)
            if loc is None or loc == self.runs_dir:
                return super().get(run_key)
            path = os.path.join(loc, run_key)
            mtime = os.path.getmtime(os.path.join(path, "manifest.json"))
            with self._xlock:
                r = self._extra_runs.get(run_key)
                if r is not None and r.mtime == mtime and r.path == os.path.realpath(path):
                    return r
            r = Run(path, run_key)
            with self._xlock:
                prev = self._extra_runs.get(run_key)
                self._extra_runs[run_key] = r
            if prev is not None and prev is not r and hasattr(prev, "release"):
                with contextlib.suppress(Exception):
                    prev.release()
            return r

    return MultiRootStore()
