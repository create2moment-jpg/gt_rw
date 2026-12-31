"""What the scene facts say about a sequence in a few words: road type, time of day, weather and labelled time, so that a sequence can be told
from another one without its key. Read only, and only these columns: never a place, a street, a vehicle or the metadata text.

The facts keep one small file per recording, so a large store has thousands of them. They are read once per dataset version on a thread of
their own (``Words``); a page request only takes what is there. Two groups are used when the store has them: the ``recording`` table (one
row per recording) and ``frame_scene`` (road types of a recording that has several)."""
from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..sensor_state_view import results as R
from ..sensor_state_view.linked import facts_root
from ..sensor_state_view.safepath import inside

LOG = logging.getLogger(__name__)
MIXED = "mixed"
MAX_WORD = 40
_COLUMNS = ("road_type", "time_of_day", "precipitation", "sky", "atmosphere", "duration_s", "n_frames")
RETRY_S = 60.0                  # a read that failed is tried again after this time
_KEEP = 3                       # dataset versions kept


def word(v: Any) -> str | None:
    """A value as a lower-case word; "none" and "not set" are no word."""
    text = "".join(c for c in v if c.isprintable()).strip().lower()[:MAX_WORD] if isinstance(v, str) else ""
    return None if text in ("", "none", "notset", "not set", "unknown") else text.replace("_", " ")


def words_of(row: dict[str, Any], roads: list[str] | None = None) -> dict[str, Any]:
    """``{"words": [...], "labelled_s", "labelled_frames"}`` of a row of the recording table; ``roads``: its road types per frame, if known.
    A value the data does not have gives no word."""
    out: list[str] = []
    road, light = word(row.get("road_type")), word(row.get("time_of_day"))
    several = sorted({w for x in roads or [] if (w := word(x))})
    if road and road != MIXED:
        out.append(road)
    elif several:
        out += several[:3]
    elif road:
        out.append("several road types")
    if light:
        out.append("changing daylight" if light == MIXED else light)
    rain, sky, air = (word(row.get(k)) for k in ("precipitation", "sky", "atmosphere"))
    weather = ["changing weather" if w == MIXED else w for w in (rain, sky, air) if w and w != "clear"]
    if not weather:                                                # nothing falls and nothing is in the air: say the good weather once
        weather = ["clear"] if "clear" in (sky, air) else ["dry"] if row.get("precipitation") == "None" else []
    out += dict.fromkeys(weather)
    seconds, frames = row.get("duration_s"), row.get("n_frames")
    return {"words": out, "labelled_s": round(float(seconds), 1) if isinstance(seconds, int | float) and seconds == seconds else None,
            "labelled_frames": int(frames) if isinstance(frames, int) else None}


def read(root: Path, files: R.Parts, columns: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Recording key -> ``words_of``, from the files of a dataset version (``columns``: group -> its columns, as the manifest says)."""
    import duckdb
    root = facts_root(root)
    have = [c for c in _COLUMNS if c in columns.get("recording", {})]
    paths = [inside(root, p.file).as_posix() for ps in files.get("recording", {}).values() for p in ps]
    if not have or not paths:
        return {}
    con = duckdb.connect(":memory:", config={"threads": 2, "autoinstall_known_extensions": False, "autoload_known_extensions": False})
    try:
        con.execute("SET allowed_directories = ?", [[root.resolve().as_posix()]])
        con.execute("SET enable_external_access = false")
        rows = con.execute(f"SELECT recording_key, {', '.join(have)} FROM read_parquet(?, union_by_name = true)", [paths]).fetchall()
        table = {str(r[0]): dict(zip(have, r[1:], strict=True)) for r in rows}
        roads: dict[str, list[str]] = {}
        if "road_type" in columns.get("frame_scene", {}):
            scenes = files.get("frame_scene", {})
            of = {inside(root, p.file).as_posix(): rk for rk in table if table[rk].get("road_type") in (None, MIXED) for p in scenes.get(rk, [])}
            if of:
                for name, kinds in con.execute("SELECT filename, list(DISTINCT road_type) FROM read_parquet(?, union_by_name = true, filename = true) "
                                               "WHERE road_type IS NOT NULL GROUP BY 1", [list(of)]).fetchall():
                    roads[of[str(name).replace("\\", "/")]] = kinds
        return {rk: words_of(row, roads.get(rk)) for rk, row in table.items()}
    finally:
        con.close()


class Words:
    """What ``read`` gives per dataset version (the words, or the facts of the sequence finder), read in the background. ``get`` waits a moment (a small store is ready at once) and says how far it is."""

    def __init__(self, wait_s: float = 0.4, read: Callable[[Path, R.Parts, dict[str, dict[str, Any]]], dict[str, dict[str, Any]]] | None = None, name: str = "sequence-words") -> None:
        self.wait_s = wait_s
        self._read = read
        self.name = name
        self._lock = threading.Lock()
        self._done: dict[tuple[str, str], dict[str, dict[str, Any]] | None] = {}      # None: could not be read
        self._failed: dict[tuple[str, str], float] = {}                               # when
        self._running: dict[tuple[str, str], threading.Thread] = {}

    def get(self, root: Path, version: str, files: R.Parts, columns: dict[str, dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], str]:
        """(recording key -> words, "ready" | "reading" | "failed")."""
        key = (root.resolve().as_posix(), version)
        with self._lock:
            if key in self._failed and time.monotonic() - self._failed[key] >= RETRY_S:
                del self._failed[key]
                self._done.pop(key, None)
            if key not in self._done and key not in self._running:
                self._running[key] = threading.Thread(target=self._work, args=(key, root, files, columns), name=self.name, daemon=True)
                self._running[key].start()
            thread = self._running.get(key)
        if thread is not None:
            thread.join(self.wait_s)
        with self._lock:
            if key not in self._done:
                return {}, "reading"
            got = self._done[key]
            return got or {}, "failed" if got is None else "ready"

    def _work(self, key: tuple[str, str], root: Path, files: R.Parts, columns: dict[str, dict[str, Any]]) -> None:
        got: dict[str, dict[str, Any]] | None = None
        try:
            got = (self._read or read)(root, files, columns)
        except Exception as e:                                   # a thread: the list works without the words, the reason goes to the log
            LOG.warning("%s cannot be read: %s: %s", self.name, type(e).__name__, str(e).splitlines()[0][:200] if str(e) else "")
        with self._lock:
            self._done[key] = got
            if got is None:
                self._failed[key] = time.monotonic()
            self._running.pop(key, None)
            while len(self._done) > _KEEP:
                old = next(iter(self._done))
                self._done.pop(old)
                self._failed.pop(old, None)
