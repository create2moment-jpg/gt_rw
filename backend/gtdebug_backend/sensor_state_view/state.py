"""The store reader: DuckDB over the Parquet files of one dataset version, read-only (card S4.1).

Only files the manifest lists are opened (checked inside the store folder, ``safepath``), and the connection itself may read
nothing else (``enable_external_access`` off, ``allowed_directories`` = the store folder). Values reach SQL only as bound
parameters; column names only after the whitelist of the manifest. Each request uses its own cursor, so requests run in
parallel. Threads and memory of DuckDB are bounded (``THREADS``, ``MEMORY_LIMIT``).
"""
from __future__ import annotations

import contextlib
import math
import os
from collections.abc import Sequence
from typing import Any

from ..api.errors import BadRequest, NotFound
from . import linked as LK
from . import query as Q
from .catalog import TYPES, Group, Version, base_group, columns_of, joined

THREADS = max(1, min(4, (os.cpu_count() or 2) // 2))
MEMORY_LIMIT = "768MB"
# presentation only: a column is a default of the table when it exists (the store decides what exists)
PREFERRED = ("class", "track_id", "frame_index", "distance_m", "speed_m_s", "label_occlusion", "radar_points", "radar_status",
             "lidar_points", "lidar_status")
HIDE = ("meta_json",)
EGO = ("ego_x_m", "ego_y_m", "ego_yaw_deg", "ego_speed_m_s")      # pose relative to the first frame of the recording
BUNDLE_COLS = 32
BUNDLE_ROWS = 50000


def _clean(v: Any) -> Any:
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, bytes | bytearray):
        return None
    if isinstance(v, int | float | str | bool) or v is None:
        return v
    return str(v)


def _lane_count(meta_json: Any) -> int | None:
    """The one lane count that all frames of a recording agree on, in the text of its meta; None otherwise."""
    import json
    try:
        doc = json.loads(meta_json) if isinstance(meta_json, str) else None
        counts = doc["map"]["road_lane_count"] if isinstance(doc, dict) else None
    except (ValueError, KeyError, TypeError):
        return None
    if not isinstance(counts, list) or not counts or any(isinstance(c, bool) or not isinstance(c, int) or c < 1 for c in counts):
        return None
    return counts[0] if len(set(counts)) == 1 else None


class StateReader:
    def __init__(self, version: Version) -> None:
        import duckdb
        self.v = version
        self.base = base_group(version)
        self.joined = joined(version, self.base)
        self.columns = columns_of(version)
        self.by_name = {c.name: c for c in self.columns}
        self.types = {c.name: c.type for c in self.columns}
        self.owner = {c.name: version.groups[c.group] for c in self.columns}
        self.key = self.base.key
        self.con = duckdb.connect(":memory:", config={
            "threads": THREADS, "memory_limit": MEMORY_LIMIT, "autoinstall_known_extensions": False,
            "autoload_known_extensions": False})
        # from here on the connection may read nothing but the store folder and the scene facts it is linked to (and cannot be set back)
        self.con.execute("SET allowed_directories = ?", [[p.resolve().as_posix() for p in LK.folders(version.root)]])
        self.con.execute("SET enable_external_access = false")

    # ------------------------------------------------------------------------------------------------ columns
    def default_columns(self) -> list[str]:
        have = [c for c in PREFERRED if c in self.by_name]
        if len(have) < 4:
            have += [c.name for c in self.columns if c.name not in have and c.name not in HIDE and c.level == "object"
                     and not c.name.endswith("_key")][: 6 - len(have)]
        return have

    def columns_doc(self) -> list[dict[str, Any]]:
        defaults = set(self.default_columns())
        return [{**c.doc(), "default": c.name in defaults, "hidden": c.name in HIDE or (c.type == "text" and c.name.endswith("_json"))}
                for c in self.columns]

    # ------------------------------------------------------------------------------------------------ SQL
    def _files(self, g: Group, recording: str | None) -> list[str]:
        paths = g.files.get(recording, []) + g.files.get("", []) if recording else g.all_files()
        return [p.as_posix() for p in paths]

    def _from(self, needed: set[str], recording: str | None) -> tuple[str, list[Any], dict[str, str]]:
        """FROM / JOIN text, its parameters and the SQL expression of every column in ``needed`` (plus the keys)."""
        params: list[Any] = []
        refs: dict[str, str] = {}
        groups = {self.owner[c].name for c in needed if c in self.owner}
        base_files = self._files(self.base, recording)
        if not base_files:
            return "", [], {}
        sql = " FROM read_parquet(?, union_by_name = true) AS t0"
        params.append(base_files)
        alias = {self.base.name: "t0"}
        for i, g in enumerate(self.joined, start=1):
            if g.name not in groups:
                continue
            files = self._files(g, recording)
            if not files:
                continue
            alias[g.name] = f"t{i}"
            sql += f" LEFT JOIN read_parquet(?, union_by_name = true) AS t{i} ON t{i}.{Q.quote(g.key)} = t0.{Q.quote(g.key)}"
            params.append(files)
        for name in needed:
            c = self.by_name.get(name)
            if c is None:
                continue
            g = self.owner[name]
            refs[name] = f"{alias[g.name]}.{Q.quote(name)}" if g.name in alias else f"CAST(NULL AS {TYPES.get(c.type, 'VARCHAR')})"
        return sql, params, refs

    def _recording_of(self, filters: Sequence[Q.Filter]) -> str | None:
        """A filter ``recording_key = X`` narrows the files that are read (the store keeps one file per recording)."""
        for f in filters:
            if f.column == "recording_key" and f.op == "eq" and isinstance(f.value, str):
                return f.value
        return None

    # ------------------------------------------------------------------------------------------------ table
    def rows(self, cols: Sequence[str] | None, filters: Sequence[Q.Filter], sort: str | None, direction: str | None,
             offset: int, limit: int) -> dict[str, Any]:
        chosen = [c for c in (cols or self.default_columns())]
        for c in chosen:
            if c not in self.by_name:
                raise BadRequest(f"cols: there is no column {c[:60]!r} in this store")
        keys = [k for k in (self.key, "recording_key", "frame_key") if k in self.base.columns]
        extra = [r for c in chosen if (r := self.by_name[c].reason_column) and r not in chosen]
        out_cols = list(dict.fromkeys([*keys, *chosen, *extra]))
        need = set(out_cols) | {f.column for f in filters} | ({sort} if sort else set())
        recording = self._recording_of(filters)
        frm, fparams, refs = self._from(need, recording)
        if not frm:
            return {"columns": out_cols, "rows": [], "total": 0, "offset": offset, "limit": limit}
        where, wparams = Q.where_sql(filters, lambda c: refs[c])
        order = Q.order_sql(sort, direction, self.types, lambda c: refs[c], self.key)
        select = ", ".join(refs[c] for c in out_cols)
        cur = self.con.cursor()
        try:
            if not filters:
                total = self.base.total_rows()
            else:
                cnt_frm, cparams, crefs = self._from({f.column for f in filters} | {self.key}, recording)
                cwhere, cwp = Q.where_sql(filters, lambda c: crefs[c])
                counted = cur.execute("SELECT count(*)" + cnt_frm + cwhere, [*cparams, *cwp]).fetchone()
                total = int(counted[0]) if counted else 0      # count(*) always answers one row
            data = cur.execute(f"SELECT {select}{frm}{where}{order} LIMIT {int(limit)} OFFSET {int(offset)}", [*fparams, *wparams]).fetchall()
        finally:
            cur.close()
        return {"columns": out_cols, "rows": [[_clean(v) for v in r] for r in data], "total": total, "offset": offset, "limit": limit}

    def values(self, column: str, limit: int = 50) -> dict[str, Any]:
        """The most frequent values of a text / whole-number column with their counts (for filter menus)."""
        c = self.by_name.get(column)
        if c is None:
            raise BadRequest(f"there is no column {column[:60]!r} in this store")
        if c.type not in ("text", "bool", "int"):
            raise BadRequest(f"{column} is a measured number: filter it with a range, not a list of values")
        frm, params, refs = self._from({column}, None)
        if not frm:
            return {"column": column, "values": []}
        cur = self.con.cursor()
        try:
            rows = cur.execute(f"SELECT {refs[column]} AS v, count(*) AS n{frm} GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT {max(1, min(int(limit), 200))}", params).fetchall()
        finally:
            cur.close()
        return {"column": column, "values": [{"value": _clean(v), "count": int(n)} for v, n in rows]}

    # ------------------------------------------------------------------------------------------------ recordings
    def recordings(self) -> dict[str, Any]:
        rec = next((g for g in self.v.groups.values() if g.level == "recording" and g.key == "recording_key" and g.name != "recording_sensors"), None)   # that one lists the sensors, not the recording
        frame = self._frame_group()
        info: dict[str, dict[str, Any]] = {}
        keys = sorted({*self.base.files, *(rec.files if rec else {}), *(frame.files if frame else {})} - {""})
        for k in keys:
            info[k] = {"recording_key": k, "objects": self.base.rows.get(k), "frames": frame.rows.get(k) if frame else None}
        cols: list[str] = []
        if rec is not None and rec.all_files():
            cols = [c for c in rec.columns if c not in HIDE and not c.endswith("_json") and c != "recording_key"]
            cur = self.con.cursor()
            try:
                sel = ", ".join(Q.quote(c) for c in ["recording_key", *cols])
                for r in cur.execute(f"SELECT {sel} FROM read_parquet(?, union_by_name = true)", [[p.as_posix() for p in rec.all_files()]]).fetchall():
                    if r[0] in info:
                        info[r[0]].update({c: _clean(v) for c, v in zip(cols, r[1:], strict=True)})
            finally:
                cur.close()
        return {"columns": ["recording_key", "frames", "objects", *cols], "recordings": list(info.values())}

    # ------------------------------------------------------------------------------------------------ one object
    def _frame_group(self) -> Group | None:
        for g in self.v.groups.values():
            if "frame_time_ns" in g.columns and g.key == "frame_key" and g.key in g.columns:
                return g
        return None

    def lane_count(self, recording_key: str) -> int | None:
        """Number of lanes of the road of a recording as its map says (``map.road_lane_count`` of the recording's meta), only when every
        frame says the same; None when the store has no meta, a frame has none, or they differ. Nothing is stored or changed."""
        g = next((x for x in self.v.groups.values() if x.level == "recording" and "meta_json" in x.columns and x.key == "recording_key"), None)
        if g is None:
            return None
        files = self._files(g, recording_key)
        if not files:
            return None
        cur = self.con.cursor()
        try:
            row = cur.execute("SELECT meta_json FROM read_parquet(?, union_by_name = true) WHERE recording_key = ? LIMIT 1", [files, recording_key]).fetchone()
        finally:
            cur.close()
        return _lane_count(row[0] if row else None)

    def frame(self, recording_key: str, frame_key: str) -> dict[str, Any]:
        g = self._frame_group()
        if g is None:
            raise NotFound("this store has no frame table with frame_time_ns, so a frame cannot be found in the original data")
        files = self._files(g, recording_key)
        if not files:
            raise NotFound("this recording is not in the store")
        cols = [c for c in ("frame_time_ns", "frame_index") if c in g.columns]
        cur = self.con.cursor()
        try:
            r = cur.execute(f"SELECT {', '.join(Q.quote(c) for c in cols)} FROM read_parquet(?, union_by_name = true) WHERE {Q.quote(g.key)} = ? LIMIT 1",
                            [files, frame_key]).fetchone()
        finally:
            cur.close()
        if r is None:
            raise NotFound("this frame is not in the store")
        d = dict(zip(cols, r, strict=True))
        if d.get("frame_time_ns") is None:
            raise NotFound("the store has no time for this frame")
        return {"frame_time_ns": int(d["frame_time_ns"]), "frame_index": d.get("frame_index")}

    def frames(self, recording_key: str) -> list[dict[str, Any]]:
        """Every frame of a recording in time order: key, time, index and the ego pose, as stored."""
        g = self._frame_group()
        if g is None:
            raise NotFound("this store has no frame table with frame_time_ns, so its frames cannot be matched to a run")
        files = self._files(g, recording_key)
        cols = [c for c in (g.key, "frame_time_ns", "frame_index", *EGO) if c in g.columns]
        if not files:
            return []
        cur = self.con.cursor()
        try:
            rows = cur.execute(f"SELECT {', '.join(Q.quote(c) for c in cols)} FROM read_parquet(?, union_by_name = true) "
                               "WHERE frame_time_ns IS NOT NULL ORDER BY frame_time_ns", [files]).fetchall()
        finally:
            cur.close()
        return [{"frame_key" if c == g.key else c: _clean(v) for c, v in zip(cols, r, strict=True)} for r in rows]

    def frame_facts(self, recording_key: str, frame_key: str) -> dict[str, Any]:
        """All facts of all objects of one recording frame (every column of the store except the hidden ones), as stored."""
        cols = [c.name for c in self.columns if c.name not in HIDE and c.name not in (self.key, "recording_key", "frame_key")]
        got = self.rows(cols, [Q.Filter("recording_key", "eq", recording_key), Q.Filter("frame_key", "eq", frame_key)], None, None, 0, 1000)
        names = got["columns"]
        return {"columns": names, "objects": [dict(zip(names, r, strict=True)) for r in got["rows"]], "total": got["total"]}

    def recording_bundle(self, recording_key: str, cols: Sequence[str]) -> dict[str, Any]:
        """A few chosen columns of every object row of one recording, frame by frame, for playback (one request, no per-object asks)."""
        if not cols:
            raise BadRequest("cols: name at least one column")
        if len(cols) > BUNDLE_COLS:
            raise BadRequest(f"cols: at most {BUNDLE_COLS} columns per bundle")
        sortcol = "frame_index" if "frame_index" in self.by_name else "frame_key"
        flt = [Q.Filter("recording_key", "eq", recording_key)]
        got = self.rows([c for c in dict.fromkeys(["frame_index", "track_id", *cols]) if c in self.by_name or c in cols], flt, sortcol, "asc", 0, BUNDLE_ROWS)
        got["truncated"] = got["total"] > len(got["rows"])
        got["max_rows"] = BUNDLE_ROWS
        return got

    def find_frame(self, recording_key: str, frame_time_ns: int, tolerance_ns: int) -> dict[str, Any]:
        """The frame of a recording nearest in time (within the tolerance), for a player that knows times, not frame keys."""
        g = self._frame_group()
        if g is None:
            raise NotFound("this store has no frame table with frame_time_ns")
        files = self._files(g, recording_key)
        if not files:
            raise NotFound("this recording is not in the store")
        cols = [c for c in (g.key, "frame_time_ns", "frame_index") if c in g.columns]
        cur = self.con.cursor()
        try:
            r = cur.execute(f"SELECT {', '.join(Q.quote(c) for c in cols)} FROM read_parquet(?, union_by_name = true) "
                            f"WHERE frame_time_ns IS NOT NULL ORDER BY abs(frame_time_ns - ?) LIMIT 1", [files, int(frame_time_ns)]).fetchone()
        finally:
            cur.close()
        if r is None:
            raise NotFound("this recording has no frames in the store")
        d = dict(zip(cols, r, strict=True))
        if abs(int(d["frame_time_ns"]) - int(frame_time_ns)) > tolerance_ns:
            raise NotFound("no stored frame within the time tolerance")
        return {"frame_key": d[g.key], "frame_time_ns": int(d["frame_time_ns"]), "frame_index": d.get("frame_index")}

    def lookup(self, object_key: str | None, recording_key: str | None, frame_key: str | None, track_id: str | None) -> dict[str, Any]:
        """The two ways of the player link: object_key -> (recording, frame, track id) and (recording, frame, track id) -> object_key.
        ``track_id`` is the source track id the store keeps (the player's ``source_track_id``)."""
        names = [c for c in ("recording_key", "frame_key", "frame_index", "track_id", "class") if c in self.by_name]
        if object_key:
            flt = [Q.Filter(self.key, "eq", object_key)]
        elif recording_key and frame_key and track_id is not None and "track_id" in self.by_name:
            flt = [Q.Filter("recording_key", "eq", recording_key), Q.Filter("frame_key", "eq", frame_key), Q.Filter("track_id", "eq", track_id)]
        else:
            raise BadRequest("give object_key, or recording_key with frame_key and track_id")
        got = self.rows(names, flt, None, None, 0, 5)
        if not got["rows"]:
            raise NotFound("no such object in the store")
        row = dict(zip(got["columns"], got["rows"][0], strict=True))
        out = {"object_key": row[self.key], **{k: v for k, v in row.items() if k != self.key}, "matches": got["total"]}
        if out.get("frame_key") and out.get("recording_key"):
            with contextlib.suppress(NotFound):
                out["frame_time_ns"] = self.frame(out["recording_key"], out["frame_key"])["frame_time_ns"]
        return out

    def object_detail(self, object_key: str, recording_key: str | None) -> dict[str, Any]:
        """All facts of one object, group by group, with unit, meaning and (for an unknown value) the reason."""
        flt = [Q.Filter(self.key, "eq", object_key)] + ([Q.Filter("recording_key", "eq", recording_key)] if recording_key else [])
        base_cols = list(self.base.columns)
        recording = self._recording_of(flt)
        files = self._files(self.base, recording)
        if not files:
            raise NotFound("this object is not in the store")
        cur = self.con.cursor()
        try:
            brow = cur.execute(f"SELECT {', '.join(Q.quote(c) for c in base_cols)} FROM read_parquet(?, union_by_name = true) WHERE {Q.quote(self.key)} = ? LIMIT 1",
                               [files, object_key]).fetchone()
            if brow is None:
                raise NotFound("this object is not in the store")
            base_row = dict(zip(base_cols, brow, strict=True))
            groups = [self._detail_group(self.base, base_row)]
            for g in sorted(self.joined, key=lambda g: ({"object": 0, "frame": 1, "track": 2, "recording": 3}.get(g.level, 9), g.name)):
                gfiles = self._files(g, base_row.get("recording_key") or recording)
                keyval = base_row.get(g.key)
                if not gfiles or keyval is None:
                    groups.append(self._detail_group(g, {}))
                    continue
                cols = list(g.columns)
                r = cur.execute(f"SELECT {', '.join(Q.quote(c) for c in cols)} FROM read_parquet(?, union_by_name = true) WHERE {Q.quote(g.key)} = ? LIMIT 1",
                                [gfiles, keyval]).fetchone()
                groups.append(self._detail_group(g, dict(zip(cols, r, strict=True)) if r else {}))
        finally:
            cur.close()
        return {"object_key": object_key, "recording_key": base_row.get("recording_key"), "frame_key": base_row.get("frame_key"),
                "groups": groups}

    def _detail_group(self, g: Group, row: dict[str, Any]) -> dict[str, Any]:
        # a group may have several status columns (speed, path): the one that is not "ok" says why a value is missing
        stats = [c for c in g.columns if c.endswith("_status") and row.get(c) is not None]
        status = next((c for c in stats if row[c] != "ok"), stats[0] if stats else None)
        facts = []
        for name, typ in g.columns.items():
            if name in HIDE or name.endswith("_json"):
                continue
            value = _clean(row.get(name)) if row else None
            info = g.info.get(name, {})
            unit = info.get("unit") or (self.by_name[name].unit if name in self.by_name else "")
            item: dict[str, Any] = {"name": name, "type": typ, "value": value, "unit": unit,
                                    "meaning": info.get("meaning", ""), "unknown": value is None}
            if value is None:
                if not row:
                    item["reason"] = "this group has no row for this object"
                elif name in g.not_computed:
                    item["reason"] = "this store version does not compute it yet"
                elif status and status != name and row.get(status) is not None:
                    item["reason"] = f"{status} is {row[status]}"
                elif g.unknown_share.get(name) == 1.0:
                    item["reason"] = "unknown in every row of this store (the source does not give it)"
                else:
                    item["reason"] = "not recorded for this object"
            facts.append(item)
        return {"group": g.name, "level": g.level, "key": g.key, "facts": facts}

    def close(self) -> None:
        with contextlib.suppress(Exception):         # closing must never raise
            self.con.close()
