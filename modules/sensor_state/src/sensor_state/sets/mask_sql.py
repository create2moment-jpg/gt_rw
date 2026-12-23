"""The one place that turns a sensor set into SQL (SENSOR_SETS.md, sections 1 and 3; DR-36).

``sensor_view_sql`` gives one row per object with the columns of today's total groups that depend on sensors, answered for a set
from the tables per sensor (DR-34). ``sensor_lines_sql`` gives one row per object and sensor. Text only: no connection, no file.
The rules are those of the facts (`object_camera`, `object_visibility`, `object_radar`, `object_history`): a test compares every column
with a build that has only these sensors.

Two shortcuts, exact by definition: a set that is what the build used takes the totals as they are, and a set with every radar
and no age limit takes the radar totals, so the big radar table is read only when the set really chooses radar points.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from sensor_state.sets.model import ALL, SensorSet, Thresholds

PART_TABLES = ("object_camera_part", "object_radar_point", "recording_sensors")
FRAME_TABLES = ("frame_camera", "frame_radar")  # which sensor was silent in which frame; an older store can lack them
SENSOR_VIEW, SENSOR_LINES = "sensor_view", "sensor_lines"
SQL_TYPES = {"text": "VARCHAR", "int": "BIGINT", "real": "DOUBLE", "bool": "BOOLEAN"}
CAMERA_AGAIN = ("camera_again", "camera_again_s", "camera_gap_s")
_RADAR = ("radar_status", "radar_points", "radar_points_moved", "radar_scans", "radar_sensors", "radar_newest_age_ms", "radar_rcs_mean_dbsm",
          "radar_snr_mean", "radar_speed_diff_m_s")
_LIDAR = ("lidar_status", "lidar_points", "lidar_length_cover", "lidar_blocked_share")
# total group -> its columns that depend on sensors; a group that a store does not have has no columns here either
MASKED: dict[str, tuple[str, ...]] = {
    "object_camera": ("camera_status", "cameras_in_view", "best_camera", "outside_image_share"),
    "object_visibility": ("visibility_status", "hidden_by_traffic_share", "hidden_by_object_key", "confirmed_by_points", "camera_visibility"),
    "object_radar": _RADAR,
    "object_lidar": _LIDAR,
    "object_history": ("history_status", "seen_by", *CAMERA_AGAIN),
}
_FALLBACK = ("fallback_name", "fallback_position_m", "fallback_yaw_deg", "fallback_h_deg", "fallback_v_deg")
_PROJECTION = ("samples_per_axis", "near_m", *_FALLBACK)
_AGE_SLACK_MS = 1e-6  # ages are calculated from seconds: 200 ms may be stored as 200.00000000000003


def lit(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def _names(values: Sequence[Any]) -> str:
    return "[" + ", ".join(lit(str(v)) for v in values) + "]"


@dataclass(frozen=True)
class Built:
    """What the mask must know about a dataset version, read from its manifest."""

    files: Mapping[str, Any]  # manifest["files"]

    def has(self, group: str) -> bool:
        return bool(self.files.get(group, {}).get("recordings"))

    @property
    def maskable(self) -> bool:
        """The version has the tables per sensor (DR-34)."""
        return all(self.has(g) for g in PART_TABLES)

    def params(self, group: str) -> Mapping[str, Any]:
        return self.files.get(group, {}).get("params", {})

    @property
    def cameras(self) -> str | tuple[str, ...]:
        """The cameras the totals count."""
        return tuple(sorted(self.params("object_camera").get("cameras") or ())) or ALL

    def failed(self, *groups: str) -> list[str]:
        """Recordings for which one of the groups has no rows because it failed: unknown, never "saw nothing"."""
        return sorted({k for g in groups for k in self.files.get(g, {}).get("failed_recordings", ())})

    def columns(self) -> dict[str, dict[str, str]]:
        """Total group -> column -> SQL type, only what this version has."""
        return {g: {c: SQL_TYPES[self.files[g]["columns"][c]] for c in cols if c in self.files[g]["columns"]}
                for g, cols in MASKED.items() if g in self.files}

    @property
    def images_missing(self) -> int:
        """Recordings in which some frame has no image of some camera: there the mask can differ from the totals on purpose."""
        recs = self.files.get("frame_camera", {}).get("recordings", {})
        return sum((r.get("unknown_share", {}).get("offset_ms") or 0.0) > 0.0 for r in recs.values())

    def same_cameras(self, s: SensorSet) -> bool:
        """The totals count the cameras of this set, so the stored ``camera_again`` is right in every recording whose images are all there.
        For other cameras it is computed again (``_again_ctes``)."""
        part = self.params("object_camera_part")
        groups = [g for g in ("object_camera", "object_visibility") if g in self.files]
        return s.cameras == self.cameras and all(self.params(g).get(k) == part.get(k) for g in groups for k in _PROJECTION)

    def same_radars(self, s: SensorSet) -> bool:
        return (_every_radar(s) and "object_radar" in self.files
                and self.params("object_radar").get("margin_m") == self.params("object_radar_point").get("margin_m"))

    def equals(self, s: SensorSet) -> bool:
        """The totals of the build are the answer for this set."""
        vis = self.params("object_visibility")
        return (self.same_cameras(s) and not self.images_missing and self.same_radars(s) and s.lidar and s.camera_range_m is None
                and all(vis.get(k, v) == v for k, v in s.thresholds.as_dict().items()))


# what is read of each table, so that a table without files (a group that failed or is not there) can be an empty one
NEEDED: dict[str, dict[str, str]] = {
    "object": {"object_key": "text", "recording_key": "text", "frame_key": "text", "track_key": "text", "kind": "text", "x_m": "real", "y_m": "real",
               "distance_m": "real"},
    "object_motion": {"object_key": "text", "vx_m_s": "real", "vy_m_s": "real"},
    "object_lidar": {"object_key": "text", "lidar_status": "text", "lidar_points": "int", "lidar_length_cover": "real", "lidar_blocked_share": "real"},
    "object_radar": {"object_key": "text", "radar_status": "text", "radar_points": "int", "radar_points_moved": "int", "radar_scans": "int",
                     "radar_sensors": "int", "radar_newest_age_ms": "real", "radar_rcs_mean_dbsm": "real", "radar_snr_mean": "real",
                     "radar_speed_diff_m_s": "real"},
    "object_history": {"object_key": "text", "camera_again": "bool", "camera_again_s": "real", "camera_gap_s": "real"},
    "frame_camera": {"frame_key": "text", "camera": "text", "offset_ms": "real"},
    "frame_radar": {"frame_key": "text", "radar_id": "int", "newest_dt_s": "real"},
    "frame": {"frame_key": "text", "recording_key": "text", "frame_time_ns": "int", "radar_offset_ms": "real", "lidar_offset_ms": "real"},
    "recording_sensors": {"recording_key": "text", "cameras": "text", "radar_ids": "text", "has_lidar": "bool"},
    "object_camera_part": {"object_key": "text", "camera": "text", "centre_in_image": "bool", "in_lo": "int", "in_hi": "int", "hid_lo": "int",
                           "hid_hi": "int", "hidden_by_object_key": "text"},
    "object_radar_point": {"object_key": "text", "radar_id": "int", "dt_s": "real", "age_ms": "real", "rcs_dbsm": "real", "snr": "real",
                           "radial_speed_m_s": "real", "in_box": "bool", "in_box_moved": "bool"},
}


def empty_table(columns: Mapping[str, str]) -> str:
    return "SELECT " + ", ".join(f'CAST(NULL AS {SQL_TYPES[t]}) AS "{c}"' for c, t in columns.items()) + " WHERE FALSE"


def tables_read(s: SensorSet, built: Built) -> list[str]:
    """The tables ``sensor_view_sql`` reads for this set."""
    out = ["object", "object_motion", "object_lidar", "frame", "recording_sensors", "object_camera_part", "frame_camera"]
    if built.has("frame_radar") and not _every_radar(s):
        out.append("frame_radar")
    out.append("object_radar" if built.same_radars(s) else "object_radar_point")
    if built.same_cameras(s):
        out.append("object_history")
    return out


def _tables(names: Sequence[str], built: Built, given: Mapping[str, str]) -> dict[str, str]:
    return {t: given.get(t) or (t if built.has(t) else f"({empty_table(NEEDED[t])})") for t in names}


def _has_any(column: str, chosen: str | Sequence[Any]) -> str:
    return "TRUE" if isinstance(chosen, str) else f"list_has_any({_names(chosen)}, string_split({column}, ','))"


def _not_failed(column: str, failed: Sequence[str]) -> str:
    return f"{column} NOT IN ({', '.join(lit(k) for k in failed)})" if failed else "TRUE"


def _camera_filter(s: SensorSet, column: str) -> str:
    """A stand-in camera (``fov:...``) is used where a recording has no calibration; it counts in every set, as in the totals."""
    return "TRUE" if isinstance(s.cameras, str) else f"({column} IN ({', '.join(lit(c) for c in s.cameras)}) OR starts_with({column}, 'fov:'))"


def _every_radar(s: SensorSet) -> bool:
    return s.radars == ALL and s.radar_max_age_ms is None


def _radar_filter(s: SensorSet) -> str:
    parts = [] if isinstance(s.radars, str) else [f"radar_id IN ({', '.join(str(int(r)) for r in s.radars)})"]
    if s.radar_max_age_ms is not None:
        parts.append(f"age_ms <= {s.radar_max_age_ms + _AGE_SLACK_MS!r}")
    return " AND ".join(parts) or "TRUE"


def _known(aggregate: str, column: str) -> str:
    """The aggregate over the points in the box, unknown when a point has no value (as the numpy functions of the totals)."""
    return f"CASE WHEN count({column}) FILTER (in_box) = count(*) FILTER (in_box) THEN {aggregate}({column}) FILTER (in_box) END"


def _radar_ctes(s: SensorSet, built: Built, t: Mapping[str, str]) -> tuple[str, str, dict[str, str]]:
    """(CTEs, join, column -> expression) of the radar values."""
    if built.same_radars(s):
        return "", f"LEFT JOIN {t['object_radar']} r ON r.object_key = o.object_key", {c: f"r.{c}" for c in _RADAR}
    p = {"min_points_speed": 2, "radar_offset_m": 6.0, "max_view_error_m_s": 1.0, **built.params("object_radar")}
    cte = (f", r AS (SELECT object_key, count(*) FILTER (in_box) AS n, count(*) FILTER (in_box_moved) AS n_moved, "
           "count(DISTINCT (radar_id, dt_s)) FILTER (in_box) AS scans, count(DISTINCT coalesce(radar_id, -1)) FILTER (in_box) AS sensors, "
           f"{_known('min', 'age_ms')} AS newest, {_known('avg', 'rcs_dbsm')} AS rcs, {_known('avg', 'snr')} AS snr, "
           f"{_known('median', 'radial_speed_m_s')} AS speed FROM {t['object_radar_point']} WHERE {_radar_filter(s)} GROUP BY object_key)")
    on = "o.radar_on"
    view_error = f"abs(o.vx * o.y_m - o.vy * o.x_m) / o.dist * {float(p['radar_offset_m'])!r} / o.dist <= {float(p['max_view_error_m_s'])!r}"
    return cte, "LEFT JOIN r ON r.object_key = o.object_key", {
        "radar_status": f"CASE WHEN NOT o.radar_known THEN NULL WHEN NOT {on} THEN 'no_sensor' WHEN o.vx IS NULL OR o.vy IS NULL THEN 'no_track' ELSE 'ok' END",
        "radar_points": f"CASE WHEN {on} THEN coalesce(r.n, 0) END",
        "radar_points_moved": f"CASE WHEN {on} AND o.vx IS NOT NULL AND o.vy IS NOT NULL THEN coalesce(r.n_moved, 0) END",
        "radar_scans": f"CASE WHEN {on} THEN coalesce(r.scans, 0) END",
        "radar_sensors": f"CASE WHEN {on} THEN coalesce(r.sensors, 0) END",
        "radar_newest_age_ms": f"CASE WHEN {on} THEN r.newest END",
        "radar_rcs_mean_dbsm": f"CASE WHEN {on} THEN r.rcs END",
        "radar_snr_mean": f"CASE WHEN {on} THEN r.snr END",
        "radar_speed_diff_m_s": f"CASE WHEN {on} AND r.n >= {int(p['min_points_speed'])} AND o.dist > 0 AND {view_error} "
                                "THEN r.speed - (o.vx * o.x_m + o.vy * o.y_m) / o.dist END",
    }


def _visibility(s: SensorSet) -> str:
    t: Thresholds = s.thresholds
    beyond = f"WHEN dist > {s.camera_range_m!r} THEN 'outside_view' " if s.camera_range_m is not None else ""
    return (f"CASE WHEN kind <> 'object' OR NOT camera_on THEN NULL {beyond}WHEN outside >= {t.outside_view_share!r} THEN 'outside_view' "
            f"WHEN hidden IS NULL THEN CASE WHEN outside < {t.partly_share!r} THEN 'visible' ELSE 'partly_visible' END "
            f"WHEN hidden >= {t.hidden_traffic_share!r} THEN 'hidden_by_traffic' "
            f"WHEN outside + (1 - outside) * hidden >= {t.partly_share!r} THEN 'partly_visible' ELSE 'visible' END")


def _again_ctes(built: Built) -> str:
    """CTEs after ``j``: ``again`` has ``camera_again``, ``camera_again_s`` and ``camera_gap_s`` of every object with a track, for the cameras of the set.
    The rule of ``facts/object_history.py``, with its parameters: a gap runs from the first hidden frame after a seen one to the next seen frame; a frame
    between the limits, outside the image or with an unknown view changes nothing. One sort of the labels per track."""
    p = {"hidden_share": 0.8, "seen_share": 0.5, "outside_share": 0.9, **built.params("object_history")}
    inside = f"outside < {float(p['outside_share'])!r}"
    rows = "PARTITION BY track_key ORDER BY t, object_key ROWS BETWEEN UNBOUNDED PRECEDING AND"
    last = lambda when, value: f"last_value(CASE WHEN {when} THEN {value} END IGNORE NULLS) OVER ({rows} CURRENT ROW)"  # noqa: E731
    return (
        # inside: in the image (NULL: view unknown); sees: TRUE seen, FALSE hidden, NULL changes nothing
        f", h1 AS (SELECT object_key, track_key, t, CASE WHEN NOT {inside} THEN FALSE WHEN hidden IS NOT NULL THEN TRUE END AS inside, "
        f"CASE WHEN NOT {inside} THEN NULL WHEN hidden <= {float(p['seen_share'])!r} THEN TRUE WHEN hidden >= {float(p['hidden_share'])!r} THEN FALSE END AS sees "
        "FROM (SELECT * REPLACE (CASE WHEN camera_on THEN outside END AS outside) FROM j) WHERE kind = 'object' AND track_key IS NOT NULL AND images_there), "
        f"h2 AS (SELECT *, last_value(sees IGNORE NULLS) OVER ({rows} 1 PRECEDING) AS before, coalesce(bool_or(sees) OVER ({rows} 1 PRECEDING), FALSE) AS ever FROM h1), "
        f"h3 AS (SELECT *, sees AND NOT before AND ever AS back, {last('NOT sees AND before', 't')} AS hidden_at FROM h2), "
        f"h4 AS (SELECT *, CASE WHEN inside THEN coalesce({last('back OR NOT sees', 'sees')}, FALSE) ELSE inside END AS is_again, {last('back', 't')} AS back_at, "
        f"{last('back', '(t - hidden_at) / 1e9')} AS gap FROM h3), "
        "again AS (SELECT object_key, is_again AS camera_again, CASE WHEN is_again THEN (t - back_at) / 1e9 END AS camera_again_s, "
        "CASE WHEN is_again THEN gap END AS camera_gap_s FROM h4) ")


def sensor_view_sql(s: SensorSet, built: Built, tables: Mapping[str, str] | None = None) -> str:
    """The SELECT of ``sensor_view`` for a set. ``tables``: table name -> what to read instead of the view of that name (the files of
    a few recordings, say); a group without files is an empty table."""
    t = _tables(tables_read(s, built), built, tables or {})
    n_samples = int(built.params("object_camera_part").get("samples_per_axis", 5)) ** 3
    need = int(built.params("object_history").get("min_points", 1))
    radar_cte, radar_join, radar = _radar_ctes(s, built, t)
    lidar = {c: f"l.{c}" if s.lidar else "'no_sensor'" if c == "lidar_status" else "NULL" for c in _LIDAR}
    again = built.same_cameras(s)
    compute_again = not again and "object_history" in built.files
    camera_known = _not_failed("o.recording_key", built.failed("object_camera_part", "recording_sensors", "frame_camera"))
    radar_known = _not_failed("o.recording_key", built.failed("object_radar_point", "recording_sensors", "frame_radar"))
    heard = _has_any("s.radar_ids", s.radars)
    if "frame_radar" in t:  # known only where a radar of the set measured something, young enough, anywhere in the frame
        chosen = [] if isinstance(s.radars, str) else [f"w.radar_id IN ({', '.join(str(int(r)) for r in s.radars)})"]
        if s.radar_max_age_ms is not None:
            chosen.append(f"-(g.radar_offset_ms + w.newest_dt_s * 1000.0) <= {s.radar_max_age_ms + _AGE_SLACK_MS!r}")
        heard = f"o.frame_key IN (SELECT w.frame_key FROM {t['frame_radar']} w JOIN {t['frame']} g ON g.frame_key = w.frame_key WHERE {' AND '.join(chosen)})"
    th = s.thresholds
    ctes = (
        # the cameras of the set per frame: those of the recording, without one whose image is missing in this frame (a row without an offset)
        "WITH cams AS (SELECT a.frame_key, a.camera FROM (SELECT f.frame_key, unnest(string_split(s.cameras, ',')) AS camera "
        f"FROM {t['frame']} f JOIN {t['recording_sensors']} s ON s.recording_key = f.recording_key WHERE s.cameras IS NOT NULL) a "
        f"LEFT JOIN {t['frame_camera']} i ON i.frame_key = a.frame_key AND i.camera = a.camera "
        f"WHERE {_camera_filter(s, 'a.camera')} AND (i.frame_key IS NULL OR i.offset_ms IS NOT NULL)), "
        f"blind AS (SELECT DISTINCT f.recording_key FROM {t['frame_camera']} i JOIN {t['frame']} f ON f.frame_key = i.frame_key "
        f"WHERE i.offset_ms IS NULL AND {_camera_filter(s, 'i.camera')}), "
        "o AS (SELECT o.object_key, o.frame_key, o.kind, o.track_key, f.frame_time_ns AS t, o.recording_key NOT IN (SELECT recording_key FROM blind) AS images_there, o.x_m, o.y_m, o.distance_m AS dist, m.vx_m_s AS vx, m.vy_m_s AS vy, "
        + ", ".join(f"{e} AS {c}" for c, e in lidar.items()) + ", "
        # a state over the frames of a track: one missing image makes it unknown in the whole recording
        + "".join(f"CASE WHEN o.recording_key NOT IN (SELECT recording_key FROM blind) THEN h.{c} END AS {c}, " for c in CAMERA_AGAIN if again) +
        f"{camera_known} AS camera_known, {radar_known} AS radar_known, "
        f"({camera_known} AND o.frame_key IN (SELECT frame_key FROM cams)) AS camera_on, "
        f"coalesce({radar_known} AND f.radar_offset_ms IS NOT NULL AND s.radar_ids IS NOT NULL AND {heard}, FALSE) AS radar_on "
        f"FROM {t['object']} o LEFT JOIN {t['object_motion']} m ON m.object_key = o.object_key "
        f"LEFT JOIN {t['object_lidar']} l ON l.object_key = o.object_key LEFT JOIN {t['frame']} f ON f.frame_key = o.frame_key "
        f"LEFT JOIN {t['recording_sensors']} s ON s.recording_key = o.recording_key"
        + (f" LEFT JOIN {t['object_history']} h ON h.object_key = o.object_key" if again else "") + "), "
        "c AS (SELECT p.*, bit_count(in_lo)::INTEGER + bit_count(in_hi)::INTEGER AS n_in, bit_count(hid_lo)::INTEGER + bit_count(hid_hi)::INTEGER AS n_hid "
        f"FROM {t['object_camera_part']} p JOIN o ON o.object_key = p.object_key JOIN cams ON cams.frame_key = o.frame_key AND cams.camera = p.camera), "
        "seen AS (SELECT object_key, count(*) FILTER (centre_in_image) AS centres, bit_count(bit_or(in_lo))::INTEGER + bit_count(bit_or(in_hi))::INTEGER AS n_union "
        "FROM c GROUP BY object_key), "
        "best AS (SELECT object_key, camera, n_in, n_hid, hidden_by_object_key FROM c WHERE n_in > 0 "
        "QUALIFY row_number() OVER (PARTITION BY object_key ORDER BY n_in DESC, camera) = 1)" + radar_cte +
        f", j AS {'MATERIALIZED ' if compute_again else ''}(SELECT o.object_key, o.kind, o.track_key, o.t, o.images_there, o.dist, o.camera_known, o.camera_on, "
        + ", ".join(f"o.{c}" for c in (*_LIDAR, *(CAMERA_AGAIN if again else ()))) + ", best.camera AS best, coalesce(seen.centres, 0) AS centres, "
        f"1.0::DOUBLE - coalesce(seen.n_union, 0) / {float(n_samples)!r}::DOUBLE AS outside, "
        "CASE WHEN o.kind = 'object' AND o.camera_on THEN best.n_hid / best.n_in::DOUBLE END AS hidden, best.hidden_by_object_key AS hider, "
        + ", ".join(f"{e} AS {c}" for c, e in radar.items()) +
        f" FROM o LEFT JOIN seen ON seen.object_key = o.object_key LEFT JOIN best ON best.object_key = o.object_key {radar_join}) " + (_again_ctes(built) if compute_again else ""))
    evidence = f"(greatest(radar_points, coalesce(radar_points_moved, 0)) >= {need})", f"(lidar_points >= {need})"
    seen_by = (f"CASE WHEN radar_points IS NULL OR lidar_points IS NULL THEN NULL WHEN {evidence[0]} AND {evidence[1]} THEN 'radar+lidar' "
               f"WHEN {evidence[0]} THEN 'radar' WHEN {evidence[1]} THEN 'lidar' ELSE 'none' END")
    values = {
        "camera_status": "CASE WHEN camera_on THEN 'ok' WHEN camera_known THEN 'no_sensor' END",
        "cameras_in_view": "CASE WHEN camera_on THEN centres END",
        "best_camera": "CASE WHEN camera_on THEN best END",
        "outside_image_share": "CASE WHEN camera_on THEN outside END",
        "visibility_status": "CASE WHEN kind <> 'object' THEN 'no_track' WHEN camera_on THEN 'ok' WHEN camera_known THEN 'no_sensor' END",
        "hidden_by_traffic_share": "hidden",
        "hidden_by_object_key": "CASE WHEN hidden IS NOT NULL THEN hider END",
        "confirmed_by_points": "CASE WHEN kind = 'object' AND (lidar_points IS NOT NULL OR radar_points_moved IS NOT NULL) "
                               f"THEN coalesce(lidar_points, 0) >= {th.min_lidar_points} OR coalesce(radar_points_moved, 0) >= {th.min_radar_points} END",
        "camera_visibility": _visibility(s),
        "history_status": "CASE WHEN track_key IS NULL THEN 'no_track' WHEN radar_points IS NULL OR lidar_points IS NULL THEN 'no_sensor' ELSE 'ok' END",
        "seen_by": seen_by,
        **{c: c for c in (*_RADAR, *_LIDAR, *CAMERA_AGAIN)},
    }
    shown = [f"CAST({values[c]} AS {typ}) AS {c}" for cols in built.columns().values() for c, typ in cols.items()]
    return f"{ctes}SELECT {', '.join(['object_key', *shown])} FROM j{' LEFT JOIN again USING (object_key)' if compute_again else ''}"


def as_built_sql(built: Built) -> str:
    """``sensor_view`` with the totals of the build."""
    groups = {g: cols for g, cols in built.columns().items() if built.has(g)}
    joins = "".join(f" LEFT JOIN {g} ON {g}.object_key = o.object_key" for g in groups)
    shown = [f"{g}.{c}" if g in groups else f"CAST(NULL AS {typ}) AS {c}" for g, cols in built.columns().items() for c, typ in cols.items()]
    return f"SELECT {', '.join(['o.object_key', *shown])} FROM object o{joins}"


def not_ready_sql(built: Built, message: str) -> str:
    """``sensor_view`` before the mask is computed: the right names and types, and an error as soon as a value is read. So a
    question that needs no sensor costs nothing, and one that was not announced fails instead of answering with something else."""
    shown = [f"CAST(error({lit(message)} || object_key) AS {typ}) AS {c}" for cols in built.columns().values() for c, typ in cols.items()]
    return f"SELECT {', '.join(['object_key', *shown])} FROM object"


def sensor_lines_sql(s: SensorSet | None, built: Built) -> str:
    """The SELECT of ``sensor_lines``: one row per object and sensor of its recording (``None``: as built, every sensor counts)."""
    t = _tables(("object", "frame", "frame_camera", "frame_radar", "recording_sensors", "object_camera_part", "object_radar_point", "object_lidar"), built, {})
    if s is None:
        cam_in, rad_in, lid_in, counts = _camera_filter(_every(built.cameras), "b.sensor"), "TRUE", "TRUE", "TRUE"
    else:
        cam_in = _camera_filter(s, "b.sensor")
        rad_in = "TRUE" if isinstance(s.radars, str) else f"b.sensor IN ({', '.join(lit(str(r)) for r in s.radars)})"
        lid_in, counts = "TRUE" if s.lidar else "FALSE", _radar_filter(s)
    n = float(int(built.params("object_camera_part").get("samples_per_axis", 5)) ** 3)
    count_in = "(bit_count(p.in_lo)::INTEGER + bit_count(p.in_hi)::INTEGER)"
    ok = "(f.radar_offset_ms IS NOT NULL" + (" AND w.frame_key IS NOT NULL)" if built.has("frame_radar") else ")")
    image = "(i.frame_key IS NULL OR i.offset_ms IS NOT NULL)"
    base = f"FROM {t['object']} o JOIN {t['recording_sensors']} s ON s.recording_key = o.recording_key"
    null = lambda typ, name: f"CAST(NULL AS {typ}) AS {name}"  # noqa: E731
    no_camera = ", ".join([null("BOOLEAN", "centre_in_image"), null("DOUBLE", "image_share"), null("DOUBLE", "hidden_share"), null("VARCHAR", "hidden_by_object_key")])
    camera_there = _not_failed("o.recording_key", built.failed("object_camera_part"))
    radar_there = _not_failed("o.recording_key", built.failed("object_radar_point"))
    return (
        f"WITH cams AS (SELECT o.object_key, o.frame_key, o.kind, unnest(string_split(s.cameras, ',')) AS sensor {base} WHERE s.cameras IS NOT NULL AND {camera_there}), "
        f"rads AS (SELECT o.object_key, o.frame_key, unnest(string_split(s.radar_ids, ',')) AS sensor {base} WHERE s.radar_ids <> '' AND {radar_there}), "
        "pts AS (SELECT object_key, CAST(radar_id AS VARCHAR) AS sensor, count(*) FILTER (in_box) AS points, count(*) FILTER (in_box_moved) AS moved, "
        f"min(age_ms) FILTER (in_box) AS newest, count(*) FILTER (in_box AND {counts}) AS used FROM {t['object_radar_point']} GROUP BY ALL) "
        f"SELECT b.object_key, 'camera' AS sensor_kind, b.sensor, {cam_in} AS in_set, CASE WHEN {image} THEN 'ok' ELSE 'no_sensor' END AS status, "
        f"CASE WHEN {image} THEN coalesce(p.centre_in_image, FALSE) END AS centre_in_image, "
        f"CASE WHEN {image} THEN coalesce({count_in} / {n!r}::DOUBLE, 0.0) END AS image_share, "
        f"CASE WHEN b.kind = 'object' AND {image} THEN (bit_count(p.hid_lo)::INTEGER + bit_count(p.hid_hi)::INTEGER) / nullif({count_in}, 0)::DOUBLE END AS hidden_share, "
        f"CASE WHEN {image} THEN p.hidden_by_object_key END AS hidden_by_object_key, {null('BIGINT', 'points')}, {null('BIGINT', 'points_moved')}, {null('DOUBLE', 'newest_age_ms')}, {null('BIGINT', 'points_in_set')} "
        f"FROM cams b LEFT JOIN {t['object_camera_part']} p ON p.object_key = b.object_key AND p.camera = b.sensor "
        f"LEFT JOIN {t['frame_camera']} i ON i.frame_key = b.frame_key AND i.camera = b.sensor "
        f"UNION ALL SELECT b.object_key, 'radar', b.sensor, {rad_in}, CASE WHEN {ok} THEN 'ok' ELSE 'no_sensor' END, {no_camera}, "
        f"CASE WHEN {ok} THEN coalesce(p.points, 0) END, CASE WHEN {ok} THEN coalesce(p.moved, 0) END, p.newest, "
        f"CASE WHEN {ok} THEN CASE WHEN {rad_in} THEN coalesce(p.used, 0) ELSE 0 END END "
        f"FROM rads b LEFT JOIN {t['frame']} f ON f.frame_key = b.frame_key "
        f"LEFT JOIN {t['frame_radar']} w ON w.frame_key = b.frame_key AND CAST(w.radar_id AS VARCHAR) = b.sensor LEFT JOIN pts p ON p.object_key = b.object_key AND p.sensor = b.sensor "
        f"UNION ALL SELECT o.object_key, 'lidar', 'lidar', {lid_in}, CASE WHEN f.lidar_offset_ms IS NOT NULL THEN 'ok' ELSE 'no_sensor' END, {no_camera}, "
        f"l.lidar_points, {null('BIGINT', 'points_moved')}, {null('DOUBLE', 'newest_age_ms')}, {null('BIGINT', 'points_in_set')} "
        f"{base} LEFT JOIN {t['frame']} f ON f.frame_key = o.frame_key LEFT JOIN {t['object_lidar']} l ON l.object_key = o.object_key WHERE s.has_lidar")


def _every(cameras: str | tuple[str, ...]) -> SensorSet:
    return SensorSet(name="as_built_cameras", cameras=cameras, radars=ALL, lidar=True)
