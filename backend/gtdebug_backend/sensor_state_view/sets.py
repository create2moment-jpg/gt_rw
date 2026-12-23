"""Sensor sets in the workbench (docs/architecture/SENSOR_SETS.md, sections 2 to 4): which set each run of the store uses, and changing it.

The module owns the sets and the assignment; this file only starts its command ``sensor_state sets`` (never an import) and keeps the
answer of ``list`` for a moment. A set says what the sensors could see of an object; it never changes what a model computed.
"""
from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from typing import Any

from .. import procrun
from ..api.errors import BadRequest, NotFound, StoreError
from . import linked as LK
from . import metrics_cli as CLI
from . import results as R
from .catalog import ID_RE, set_stamp
from .metrics_run import parse

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")
AS_BUILT = "as-built"                  # the totals as the build wrote them (also the answer for a store that holds totals only, section 6)
OWN = "own"                            # the set of the run itself (the default)
PART_GROUPS = ("object_camera_part", "object_radar_point")       # the new fact groups (section 1); a store without them is "as built"
TIMEOUT_S = 60.0
KEEP_S = 5.0                           # how long an answer of ``list`` is reused (the owner may edit a set file by hand)
HELP = ("A sensor set says what the sensors could see of an object. It never changes what the model computed: boxes, scores and matches stay "
        "the same. \"What would the model do without radar X?\" needs a new model run.")
OLD_STORE = "This store has no tables per sensor of this version, so every answer is \"as built\". The module says what to do when a set is asked for."


def check_name(name: Any, what: str = "sensor_set") -> str:
    if not isinstance(name, str) or not (NAME_RE.match(name) or name == AS_BUILT):
        raise BadRequest(f"{what}: the name of a sensor set (a-z, 0-9, _ and -, at most 40 characters)")
    return name


def call(action: str, root: Path, *args: str) -> dict[str, Any]:
    """The JSON answer of ``sensor_state sets ACTION --store ROOT ...``; the message of the module reaches the reader when it refuses."""
    CLI.module_source()
    argv = CLI.command(CLI.SETS, action, *LK.store_args(root), *args, "--json")
    try:
        done = procrun.run(argv, timeout=TIMEOUT_S, env=CLI.environment(), text=False)
    except procrun.TimeoutExpired:
        raise StoreError(f"The sensor sets did not answer within {TIMEOUT_S:g} s.") from None
    out = parse(done.returncode, done.stdout, done.stderr)
    if not isinstance(out, dict):
        raise StoreError("The sensor_state module gave no readable answer for the sensor sets. Is its version older than the workbench?")
    return out


def has_parts(root: Path) -> bool | None:
    """Whether the newest complete dataset version holds the part tables (a store built before them is read "as built"); None without a version."""
    from .catalog import default_version, list_versions
    entries = list_versions(root)
    chosen = default_version(root, entries)
    if chosen is None:
        return None
    row = next(e for e in entries if e["id"] == chosen)
    groups = set(R._manifest_of(root, row, "dataset").get("files") or {})
    return all(g in groups for g in PART_GROUPS)


class Sets:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._kept: dict[str, tuple[float, object, dict[str, Any]]] = {}

    def listing(self, root: Path) -> dict[str, Any]:
        """The sets, and per run of the store its set with where it came from; ``parts`` False says the store is old (answers are "as built")."""
        key, stamp = str(root), set_stamp(root)
        with self._lock:
            hit = self._kept.get(key)
        if hit is not None and hit[1] == stamp and time.monotonic() - hit[0] < KEEP_S:
            return hit[2]
        doc = call("list", root)
        runs = [r for r in doc.get("runs") or [] if isinstance(r, dict)]
        try:
            parts = has_parts(root)
        except (BadRequest, NotFound):
            parts = None
        out = {"sets": [s for s in doc.get("sets") or [] if isinstance(s, dict)], "invalid": doc.get("invalid") or [], "runs": runs,
               "parts": parts, "help": doc.get("border") or HELP, "old_store": OLD_STORE if parts is False else ""}
        with self._lock:
            self._kept[key] = (time.monotonic(), stamp, out)
        return out

    def forget(self) -> None:
        with self._lock:
            self._kept.clear()

    def known(self, root: Path, name: str) -> None:
        """Refuse a set the store does not know before a process is started for it."""
        if name in (AS_BUILT, OWN):
            return
        have = {s.get("name") for s in self.listing(root)["sets"]}
        if name not in have:
            raise BadRequest(f"there is no sensor set {name!r} in this store; choose one from the list: {', '.join(sorted(str(x) for x in have))}")

    def assign(self, root: Path, doc: dict[str, Any]) -> dict[str, Any]:
        """Run R uses set S from now on (an append-only entry of the store's catalog; the run and its id stay). The caller holds the writer lock."""
        extra = set(doc) - {"run_id", "set"}
        if extra:
            raise BadRequest(f"unknown field {sorted(extra)[0]!r}")
        run, name = doc.get("run_id"), check_name(doc.get("set"), "set")
        if not isinstance(run, str) or not ID_RE.match(run):
            raise BadRequest("run_id: the id of a run of this store")
        if not any(e["id"] == run for e in R._entries(root, "run")):
            raise NotFound("this store has no such run; load the list again")
        self.known(root, name)
        got = call("assign", root, f"--run={run}", f"--set={name}")
        self.forget()
        return {"assigned": got, **self.listing(root)}
