"""Persistent review store of AEB events: one SQLite file for all nights and batches. Python stdlib (sqlite3) only.

``artifacts/aeb/review.sqlite``: table ``events`` (one row per event, key ``ukey`` = run | profile key8 | event id), table
``recordings`` (one row per recording of a batch: status, hours, km, error), table ``meta``. The schema is versioned with
``PRAGMA user_version`` and migrated step by step (``MIGRATIONS``); a database written by a NEWER version is refused, never
modified. Re-ingesting an event updates the machine columns (``MACHINE_COLUMNS``) and never touches the owner's review columns
``verdict`` / ``note`` / ``reviewed_at``. Every value is bound as a parameter; sort and filter columns come from whitelists.

The store knows nothing about the simulator: it stores plain dicts (the ingest code builds them), so it can change or be
swapped without touching the core.
"""
from __future__ import annotations

import contextlib
import csv
import io
import math
import os
import sqlite3
import time
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

SCHEMA_VERSION = 4
VERDICTS = ("real", "false", "unsure", "")          # "" = not reviewed yet
MAX_NOTE = 2000

MACHINE_COLUMNS = (
    "batch", "night", "run", "recording", "seq", "event_id", "profile", "profile_key8", "t_start_s", "stage", "ego_speed_m_s",
    "ego_ax_m_s2", "ego_yaw_rate_rad_s", "target_class", "target_score", "target_range_m", "target_rel_speed_m_s", "ttc_s",
    "triage", "suppressor", "mi_hint", "expectation", "thumb_path", "clip_path", "link", "created_at", "t_end_s", "target_track_id")
STATE_COLUMNS = ("stale", "superseded_by")
REVIEW_COLUMNS = ("verdict", "note", "reviewed_at")
ALL_COLUMNS = ("ukey", *MACHINE_COLUMNS, *REVIEW_COLUMNS, *STATE_COLUMNS)
NUMERIC = {"t_start_s", "ego_speed_m_s", "ego_ax_m_s2", "ego_yaw_rate_rad_s", "target_score", "target_range_m",
           "target_rel_speed_m_s", "ttc_s", "t_end_s"}
FACETS = ("night", "batch", "run", "stage", "triage", "target_class", "suppressor", "mi_hint", "verdict", "expectation", "stale")
RECORDING_COLUMNS = ("batch", "night", "recording", "run", "status", "error", "frames", "hours", "km", "duration_s",
                     "known_negative", "events", "finished_at", "profile_key8", "coarse")
PAGE_MAX = 500

_V1 = """
CREATE TABLE events (
  ukey TEXT PRIMARY KEY, batch TEXT NOT NULL DEFAULT '', night TEXT NOT NULL DEFAULT '', run TEXT NOT NULL,
  recording TEXT NOT NULL DEFAULT '', seq TEXT NOT NULL, event_id TEXT NOT NULL, profile TEXT NOT NULL DEFAULT '',
  profile_key8 TEXT NOT NULL DEFAULT '', t_start_s REAL, stage TEXT, ego_speed_m_s REAL, ego_ax_m_s2 REAL,
  ego_yaw_rate_rad_s REAL, target_class TEXT, target_score REAL, target_range_m REAL, target_rel_speed_m_s REAL, ttc_s REAL,
  triage TEXT, suppressor TEXT, mi_hint TEXT, expectation TEXT, thumb_path TEXT NOT NULL DEFAULT '',
  clip_path TEXT NOT NULL DEFAULT '', link TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL DEFAULT '',
  verdict TEXT NOT NULL DEFAULT '', note TEXT NOT NULL DEFAULT '', reviewed_at TEXT NOT NULL DEFAULT '');
CREATE INDEX events_night ON events(night); CREATE INDEX events_run ON events(run); CREATE INDEX events_verdict ON events(verdict);
CREATE TABLE recordings (
  batch TEXT NOT NULL, night TEXT NOT NULL DEFAULT '', recording TEXT NOT NULL, run TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL, error TEXT NOT NULL DEFAULT '', frames INTEGER NOT NULL DEFAULT 0, hours REAL NOT NULL DEFAULT 0,
  km REAL NOT NULL DEFAULT 0, duration_s REAL NOT NULL DEFAULT 0, known_negative INTEGER NOT NULL DEFAULT 0,
  events INTEGER NOT NULL DEFAULT 0, finished_at TEXT NOT NULL DEFAULT '', PRIMARY KEY (batch, recording));
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""
_V2 = "ALTER TABLE recordings ADD COLUMN profile_key8 TEXT NOT NULL DEFAULT ''"      # exposure is per profile (per_night)
_V3 = "ALTER TABLE recordings ADD COLUMN coarse INTEGER NOT NULL DEFAULT 0"       # median frame spacing > 0.25 s: timing approximate
# A re-report that no longer finds a reviewed event marks it stale (never deletes a verdict or note); the new row of the same track may inherit it.
_V4 = ("ALTER TABLE events ADD COLUMN t_end_s REAL; ALTER TABLE events ADD COLUMN target_track_id INTEGER; "
       "ALTER TABLE events ADD COLUMN stale INTEGER NOT NULL DEFAULT 0; ALTER TABLE events ADD COLUMN superseded_by TEXT NOT NULL DEFAULT ''; "
       "CREATE INDEX events_stale ON events(stale)")
MIGRATIONS: tuple[str, ...] = (_V1, _V2, _V3, _V4)      # MIGRATIONS[k] upgrades user_version k to k + 1


class StoreError(ValueError):
    """A request the store cannot serve (bad column, bad verdict, newer database); the message is for the user."""


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def ukey(run: str, profile_key8: str, event_id: str) -> str:
    return f"{run}|{profile_key8}|{event_id}"


class ReviewStore:
    """``ReviewStore(path)``: opens (creating and migrating) the database; use as a context manager or call ``close()``."""

    def __init__(self, path: str) -> None:
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.db = sqlite3.connect(path, timeout=30)
        self.db.row_factory = sqlite3.Row
        try:
            self._migrate()
        except BaseException:
            self.db.close()
            raise

    def _migrate(self) -> None:
        v = int(self.db.execute("PRAGMA user_version").fetchone()[0])
        if v > SCHEMA_VERSION:
            raise StoreError(f"{self.path} has schema version {v}, this workbench understands up to {SCHEMA_VERSION}: refusing to touch it")
        iso = self.db.isolation_level
        self.db.isolation_level = None                      # explicit transactions: sqlite3 does not open one for DDL by itself
        try:
            for k in range(v, SCHEMA_VERSION):
                self.db.execute("BEGIN IMMEDIATE")          # the whole step and its version move together or not at all
                try:
                    for stmt in filter(None, (s.strip() for s in MIGRATIONS[k].split(";"))):
                        self.db.execute(stmt)
                    self.db.execute(f"PRAGMA user_version = {k + 1}")
                    self.db.execute("COMMIT")
                except BaseException:
                    self.db.execute("ROLLBACK")
                    raise
        finally:
            self.db.isolation_level = iso

    def version(self) -> int:
        return int(self.db.execute("PRAGMA user_version").fetchone()[0])

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> ReviewStore:
        return self

    def __exit__(self, *_a: object) -> None:
        self.close()

    # -- writes ----------------------------------------------------------------------------------------------------------
    def upsert_event(self, row: Mapping[str, Any]) -> str:
        """Insert or update one event by ``ukey``; the review columns of an existing row stay. Returns the ukey."""
        for k in ("run", "profile_key8", "event_id", "seq"):
            if not row.get(k):
                raise StoreError(f"event row without {k}")
        key = ukey(str(row["run"]), str(row["profile_key8"]), str(row["event_id"]))
        vals = {c: row.get(c) for c in MACHINE_COLUMNS}
        for c in ("batch", "night", "recording", "profile", "thumb_path", "clip_path", "link", "created_at"):
            vals[c] = "" if vals[c] is None else str(vals[c])
        vals["created_at"] = vals["created_at"] or now_iso()
        cols = ["ukey", *MACHINE_COLUMNS]
        upd = ", ".join(f"{c} = excluded.{c}" for c in MACHINE_COLUMNS if c != "created_at")
        with self.db:
            self.db.execute(f"INSERT INTO events ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))}) "
                            f"ON CONFLICT(ukey) DO UPDATE SET {upd}", [key, *(vals[c] for c in MACHINE_COLUMNS)])
        return key

    def upsert_recording(self, row: Mapping[str, Any]) -> None:
        if not row.get("batch") or not row.get("recording") or not row.get("status"):
            raise StoreError("recording row needs batch, recording and status")
        vals = {c: row.get(c) for c in RECORDING_COLUMNS}
        for c in ("night", "run", "error", "finished_at", "profile_key8"):
            vals[c] = "" if vals[c] is None else str(vals[c])
        vals["finished_at"] = vals["finished_at"] or now_iso()      # "latest ingest" decides which batch counts for a recording (per_night)
        for c in ("frames", "known_negative", "events", "coarse"):
            vals[c] = int(vals[c] or 0)
        for c in ("hours", "km", "duration_s"):
            vals[c] = float(vals[c] or 0.0)
        upd = ", ".join(f"{c} = excluded.{c}" for c in RECORDING_COLUMNS if c not in ("batch", "recording"))
        with self.db:
            self.db.execute(f"INSERT INTO recordings ({', '.join(RECORDING_COLUMNS)}) VALUES ({', '.join('?' * len(RECORDING_COLUMNS))}) "
                            f"ON CONFLICT(batch, recording) DO UPDATE SET {upd}", [vals[c] for c in RECORDING_COLUMNS])

    def prune_run(self, run: str, profile_key8: str, keep: Sequence[str], seqs: Sequence[str] | None = None) -> dict[str, int]:
        """Reconcile (run, profile) rows of the sequences ``seqs`` (None = all) with a new report that found ``keep``: rows not found any more are
        DELETED when they carry no verdict and no note, else marked ``stale`` (kept, hidden from the default view and the counts); rows found
        again are un-staled. Other sequences are untouched. Returns {"deleted", "stale"}."""
        kept = set(keep)
        scope = "run = ? AND profile_key8 = ?"
        args: list[Any] = [run, profile_key8]
        if seqs is not None:
            if not seqs:
                return {"deleted": 0, "stale": 0}
            scope += f" AND seq IN ({', '.join('?' * len(seqs))})"
            args += list(seqs)
        out = {"deleted": 0, "stale": 0}
        with self.db:
            gone = [r for r in self.db.execute(f"SELECT ukey, verdict, note FROM events WHERE {scope}", args) if r["ukey"] not in kept]
            for r in gone:
                if r["verdict"] or r["note"]:
                    self.db.execute("UPDATE events SET stale = 1 WHERE ukey = ?", (r["ukey"],))
                    out["stale"] += 1
                else:
                    self.db.execute("DELETE FROM events WHERE ukey = ?", (r["ukey"],))
                    out["deleted"] += 1
            for k in kept:
                self.db.execute("UPDATE events SET stale = 0, superseded_by = '' WHERE ukey = ? AND stale = 1", (k,))
        return out

    def carry_over(self, run: str, profile_key8: str, keep: Sequence[str]) -> int:
        """Give an unreviewed new row (in ``keep``) the verdict / note of a stale reviewed row of the same run, sequence and track id whose time
        window overlaps (a timing shift re-created the event under a new id). The stale row stays, with ``superseded_by`` pointing at the new one."""
        n = 0
        with self.db:
            stale = self.db.execute("SELECT * FROM events WHERE run = ? AND profile_key8 = ? AND stale = 1 AND superseded_by = '' "
                                    "AND target_track_id IS NOT NULL", (run, profile_key8)).fetchall()
            for key in keep:
                new = self.db.execute("SELECT * FROM events WHERE ukey = ?", (key,)).fetchone()
                if new is None or new["verdict"] or new["note"] or new["target_track_id"] is None:
                    continue
                for old in stale:
                    if (old["seq"] == new["seq"] and old["target_track_id"] == new["target_track_id"] and old["superseded_by"] == ""
                            and (old["t_end_s"] if old["t_end_s"] is not None else old["t_start_s"]) >= new["t_start_s"]
                            and (new["t_end_s"] if new["t_end_s"] is not None else new["t_start_s"]) >= old["t_start_s"]):
                        self.db.execute("UPDATE events SET verdict = ?, note = ?, reviewed_at = ? WHERE ukey = ?",
                                        (old["verdict"], old["note"], old["reviewed_at"], key))
                        self.db.execute("UPDATE events SET superseded_by = ? WHERE ukey = ?", (key, old["ukey"]))
                        n += 1
                        break
        return n

    def set_review(self, key: str, verdict: str | None = None, note: str | None = None) -> dict:
        """Set the verdict and / or the note of an event (``None`` = leave); returns the updated row."""
        if verdict is not None and verdict not in VERDICTS:
            raise StoreError(f"verdict must be one of {[v or '(empty)' for v in VERDICTS]}, got {verdict!r}")
        if note is not None and len(note) > MAX_NOTE:
            raise StoreError(f"note is longer than {MAX_NOTE} characters")
        row = self.event(key)
        if row is None:
            raise KeyError(key)
        v = row["verdict"] if verdict is None else verdict
        n = row["note"] if note is None else note
        with self.db:
            self.db.execute("UPDATE events SET verdict = ?, note = ?, reviewed_at = ? WHERE ukey = ?",
                            (v, n, now_iso() if (v or n) else "", key))
        return self.event(key) or {}

    # -- reads ---------------------------------------------------------------------------------------------------------------
    def event(self, key: str) -> dict | None:
        r = self.db.execute("SELECT * FROM events WHERE ukey = ?", (key,)).fetchone()
        return dict(r) if r else None

    @staticmethod
    def _where(filters: Mapping[str, Any] | None, text: str = "", hide_stale: bool = True) -> tuple[str, list[Any]]:
        """WHERE clause of the filters. Stale rows (a re-report no longer finds them) are hidden unless a ``stale`` filter is given."""
        parts: list[str] = []
        args: list[Any] = []
        if hide_stale and "stale" not in (filters or {}):
            parts.append("stale = 0")
        for k, v in (filters or {}).items():
            if v in (None, "", []):
                continue
            base, _, op = k.partition("__")
            if base not in ALL_COLUMNS:
                raise StoreError(f"cannot filter on {k!r}")
            if op in ("min", "max"):
                if base not in NUMERIC:
                    raise StoreError(f"{base} is not numeric")
                try:
                    num = float(v)
                except (TypeError, ValueError):
                    raise StoreError(f"{k} must be a number, got {v!r}") from None
                if math.isnan(num):
                    raise StoreError(f"{k} must be a number, got NaN")
                parts.append(f"{base} {'>=' if op == 'min' else '<='} ?")
                args.append(num)
            elif op:
                raise StoreError(f"unknown filter suffix {k!r}")
            else:
                vs = v if isinstance(v, (list, tuple)) else [v]
                parts.append(f"{base} IN ({', '.join('?' * len(vs))})")
                args += [str(x) for x in vs]
        if text:
            esc = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            parts.append("(run LIKE ? ESCAPE '\\' OR recording LIKE ? ESCAPE '\\' OR note LIKE ? ESCAPE '\\' OR target_class LIKE ? ESCAPE '\\')")
            args += [f"%{esc}%"] * 4
        return (" WHERE " + " AND ".join(parts)) if parts else "", args

    def query(self, filters: Mapping[str, Any] | None = None, *, text: str = "", sort: str = "night", desc: bool = True,
              limit: int = 100, offset: int = 0) -> dict:
        """{"total", "rows"}: filtered, sorted, paged events (``limit`` <= PAGE_MAX)."""
        if sort not in ALL_COLUMNS:
            raise StoreError(f"cannot sort on {sort!r}")
        where, args = self._where(filters, text)
        limit = max(1, min(int(limit), PAGE_MAX))
        total = int(self.db.execute(f"SELECT COUNT(*) FROM events{where}", args).fetchone()[0])
        order = f"{sort} {'DESC' if desc else 'ASC'}, run, seq, t_start_s, ukey"
        rows = self.db.execute(f"SELECT * FROM events{where} ORDER BY {order} LIMIT ? OFFSET ?",
                               [*args, limit, max(0, int(offset))]).fetchall()
        return {"total": total, "rows": [dict(r) for r in rows]}

    def keys(self, filters: Mapping[str, Any] | None = None, *, text: str = "", sort: str = "night", desc: bool = True) -> list[str]:
        """Every ukey of the filtered table in display order (keyboard next / previous across pages)."""
        if sort not in ALL_COLUMNS:
            raise StoreError(f"cannot sort on {sort!r}")
        where, args = self._where(filters, text)
        order = f"{sort} {'DESC' if desc else 'ASC'}, run, seq, t_start_s, ukey"
        return [r[0] for r in self.db.execute(f"SELECT ukey FROM events{where} ORDER BY {order}", args)]

    def facets(self, filters: Mapping[str, Any] | None = None, *, text: str = "") -> dict[str, list[dict]]:
        """Value counts per facet column over the rows matching the OTHER facets' filters (drill-down)."""
        out: dict[str, list[dict]] = {}
        for f in FACETS:
            others = {k: v for k, v in (filters or {}).items() if k.partition("__")[0] != f}
            where, args = self._where(others, text, hide_stale=f != "stale")
            rs = self.db.execute(f"SELECT {f} AS v, COUNT(*) AS n FROM events{where} GROUP BY {f} ORDER BY n DESC, v", args).fetchall()
            out[f] = [{"value": r["v"], "n": r["n"]} for r in rs]
        return out

    def recordings(self, batch: str | None = None) -> list[dict]:
        where, args = (" WHERE batch = ?", [batch]) if batch else ("", [])
        return [dict(r) for r in self.db.execute(f"SELECT * FROM recordings{where} ORDER BY batch, recording", args)]

    def batches(self) -> list[dict]:
        rs = self.db.execute("SELECT batch, MIN(night) AS night, COUNT(*) AS recordings, SUM(status = 'failed') AS failed, "
                             "SUM(hours) AS hours, SUM(km) AS km, SUM(events) AS events FROM recordings GROUP BY batch ORDER BY batch DESC")
        return [dict(r) for r in rs]

    def per_night(self, profile_key8: str | None = None, include_coarse: bool = False) -> list[dict]:
        """Per night: exposure and activations of the KNOWN-NEGATIVE recordings, and the false activations per hour / km.
        One profile at a time (``profile_key8``; default: the profile of the latest ingest): events and hours of different
        profiles are never mixed. A recording that is in two batches of the same night counts once (its latest ingest).
        Recordings with a coarse frame spacing (``coarse = 1``, > 0.25 s: timing approximate) are NOT mixed into the headline rate of the night:
        they get their own row (``coarse: true``) unless ``include_coarse``.
        An event counts as false activation unless its verdict is 'real'; events with verdict 'false' are the confirmed ones."""
        if profile_key8 is None:
            last = self.db.execute("SELECT profile_key8 FROM recordings WHERE status != 'failed' ORDER BY finished_at DESC, rowid DESC LIMIT 1").fetchone()
            profile_key8 = last[0] if last else ""
        latest: dict[tuple[str, str], sqlite3.Row] = {}
        for r in self.db.execute("SELECT rowid AS rid, * FROM recordings WHERE known_negative = 1 AND status != 'failed' AND profile_key8 = ? "
                                 "ORDER BY finished_at, rowid", (profile_key8,)):
            latest[(r["night"], r["recording"])] = r              # the last ingest of (night, recording) wins
        by_night: dict[tuple[str, bool], list[sqlite3.Row]] = {}
        for (night, _rec), r in sorted(latest.items()):
            by_night.setdefault((night, bool(r["coarse"]) and not include_coarse), []).append(r)
        out = []
        for (night, coarse), recs in sorted(by_night.items()):
            runs = [r["run"] for r in recs]
            ev = {"n": 0, "confirmed": 0, "real": 0, "open": 0}
            for chunk in _chunks(runs, 500):
                row = self.db.execute(
                    "SELECT COUNT(*) AS n, SUM(verdict = 'false') AS confirmed, SUM(verdict = 'real') AS real, SUM(verdict = '') AS open "
                    f"FROM events WHERE stale = 0 AND profile_key8 = ? AND run IN ({', '.join('?' * len(chunk))})", [profile_key8, *chunk]).fetchone()
                for k in ev:
                    ev[k] += int(row[k] or 0)
            hours, km = sum(float(r["hours"] or 0) for r in recs), sum(float(r["km"] or 0) for r in recs)
            out.append({"night": night, "coarse": coarse, "profile_key8": profile_key8, "hours": round(hours, 4), "km": round(km, 2), "recordings": len(recs),
                        "events": ev["n"], "confirmed_false": ev["confirmed"], "real": ev["real"], "open": ev["open"],
                        "per_hour": round((ev["n"] - ev["real"]) / hours, 4) if hours > 0 else None,
                        "per_km": round((ev["n"] - ev["real"]) / km, 5) if km > 0 else None})
        return out

    def profiles(self) -> list[dict]:
        """The profiles that have recordings in the store (newest ingest first): key8, name (from its events, else the key), recordings, last ingest."""
        rs = self.db.execute("SELECT profile_key8 AS key8, COUNT(*) AS recordings, MAX(finished_at) AS last FROM recordings "
                             "WHERE status != 'failed' GROUP BY profile_key8 ORDER BY last DESC, key8")
        out = []
        for r in rs:
            nm = self.db.execute("SELECT profile FROM events WHERE profile_key8 = ? AND profile != '' LIMIT 1", (r["key8"],)).fetchone()
            out.append({"key8": r["key8"], "name": nm[0] if nm else "", "recordings": r["recordings"], "last": r["last"]})
        return out

    def cause_counts(self, filters: Mapping[str, Any] | None = None, *, text: str = "") -> list[dict]:
        where, args = self._where(filters, text)
        rs = self.db.execute(f"SELECT COALESCE(NULLIF(mi_hint, ''), NULLIF(triage, ''), 'unknown') AS cause, COUNT(*) AS n "
                             f"FROM events{where} GROUP BY cause ORDER BY n DESC, cause", args)
        return [dict(r) for r in rs]

    # -- export ----------------------------------------------------------------------------------------------------------------
    def export_csv(self, filters: Mapping[str, Any] | None = None, *, text: str = "", sort: str = "night", desc: bool = True) -> bytes:
        """The filtered table as CSV (all rows, CRLF, text cells starting with = + - @ tab or CR get a leading quote)."""
        keys = self.keys(filters, text=text, sort=sort, desc=desc)
        buf = io.StringIO(newline="")
        w = csv.writer(buf, lineterminator="\r\n")
        cols = [c for c in ALL_COLUMNS if c != "ukey"]
        w.writerow(cols)
        for chunk in _chunks(keys, 500):
            marks = ", ".join("?" * len(chunk))
            by = {r["ukey"]: r for r in self.db.execute(f"SELECT * FROM events WHERE ukey IN ({marks})", chunk)}
            for k in chunk:
                w.writerow([_cell(by[k][c]) for c in cols])
        return buf.getvalue().encode("utf-8")


def _cell(v: Any) -> Any:
    if isinstance(v, str) and v[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + v
    return v


def _chunks(seq: Sequence[Any], n: int) -> Iterator[Sequence[Any]]:
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


@contextlib.contextmanager
def open_store(path: str) -> Iterator[ReviewStore]:
    s = ReviewStore(path)
    try:
        yield s
    finally:
        s.close()


__all__ = ["ALL_COLUMNS", "FACETS", "MACHINE_COLUMNS", "MIGRATIONS", "PAGE_MAX", "SCHEMA_VERSION", "VERDICTS", "ReviewStore",
           "StoreError", "now_iso", "open_store", "ukey"]
