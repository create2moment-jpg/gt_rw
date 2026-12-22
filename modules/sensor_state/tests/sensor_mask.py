"""The reference sensor mask of the tests (DR-34): the totals of today's groups, answered from the tables per sensor for a chosen set.

Written once more on purpose, straight from the documented meaning of the columns, so that the frozen format is proven to be enough.
It is not the product's mask (that is step 3 of docs/architecture/SENSOR_SETS.md). Values of the build parameters are the packaged ones.
Uses nothing but the module's public functions, so the tests of a dataset plug-in can use it too."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import duckdb

import sensor_state

CAMERA = ("camera_status", "cameras_in_view", "best_camera", "outside_image_share")
VISIBILITY = ("visibility_status", "hidden_by_traffic_share", "hidden_by_object_key", "confirmed_by_points", "camera_visibility")
RADAR = ("radar_status", "radar_points", "radar_points_moved", "radar_scans", "radar_sensors", "radar_newest_age_ms", "radar_rcs_mean_dbsm",
         "radar_snr_mean", "radar_speed_diff_m_s")
TABLES = ("object", "object_motion", "object_lidar", "frame", "object_camera_part", "object_radar_point", "frame_radar", "frame_camera", "recording_sensors")

SQL = """
WITH usable AS (  -- the cameras of the set that a frame has: calibrated, and not known to be without an image
  SELECT frame_key, camera FROM (SELECT f.frame_key, unnest(string_split(s.cameras, ',')) AS camera FROM frame f JOIN recording_sensors s USING (recording_key))
  WHERE ($cameras IS NULL OR camera[:4] = 'fov:' OR list_contains($cameras, camera))
    AND (frame_key, camera) NOT IN (SELECT (frame_key, camera) FROM frame_camera WHERE offset_ms IS NULL)),
o AS (
  SELECT o.*, m.vx_m_s, m.vy_m_s, l.lidar_points, o.frame_key IN (SELECT frame_key FROM usable) AS camera_on,
         CASE WHEN $radars IS NULL THEN f.radar_offset_ms IS NOT NULL
              ELSE o.frame_key IN (SELECT frame_key FROM frame_radar WHERE list_contains($radars, radar_id)) END AS radar_on
  FROM object o JOIN object_motion m USING (object_key) JOIN object_lidar l USING (object_key) JOIN frame f USING (frame_key)),
c AS (
  SELECT p.*, bit_count(in_lo)::INT + bit_count(in_hi)::INT AS n_in, bit_count(hid_lo)::INT + bit_count(hid_hi)::INT AS n_hid
  FROM object_camera_part p JOIN object USING (object_key) JOIN usable u USING (frame_key, camera)),
seen AS (SELECT object_key, count(*) FILTER (centre_in_image) AS centres, bit_count(bit_or(in_lo))::INT + bit_count(bit_or(in_hi))::INT AS n_union FROM c GROUP BY 1),
best AS (SELECT * FROM c WHERE n_in > 0 QUALIFY row_number() OVER (PARTITION BY object_key ORDER BY n_in DESC, camera) = 1),
p AS (SELECT * FROM object_radar_point WHERE $radars IS NULL OR list_contains($radars, radar_id)),
r AS (
  SELECT object_key, count(*) FILTER (in_box) AS n, count(*) FILTER (in_box_moved) AS n_moved, count(DISTINCT (radar_id, dt_s)) FILTER (in_box) AS scans,
         count(DISTINCT radar_id) FILTER (in_box) AS sensors, min(age_ms) FILTER (in_box) AS newest, avg(rcs_dbsm) FILTER (in_box) AS rcs,
         avg(snr) FILTER (in_box) AS snr, median(radial_speed_m_s) FILTER (in_box) AS speed
  FROM p GROUP BY 1),
j AS (
  SELECT o.*, distance_m AS dist, best.camera AS best_camera, best.hidden_by_object_key AS hider, coalesce(centres, 0) AS centres,
         1.0 - coalesce(n_union, 0) / $samples::DOUBLE AS outside, CASE WHEN o.kind = 'object' THEN n_hid / n_in::DOUBLE END AS hidden,
         coalesce(r.n, 0) AS n, coalesce(r.n_moved, 0) AS n_moved, coalesce(scans, 0) AS scans, coalesce(sensors, 0) AS sensors, newest, rcs, snr, speed,
         CASE WHEN radar_on AND vx_m_s IS NOT NULL THEN coalesce(r.n_moved, 0) END AS moved_known
  FROM o LEFT JOIN seen USING (object_key) LEFT JOIN best USING (object_key) LEFT JOIN r USING (object_key))
SELECT object_key,
  CASE WHEN camera_on THEN 'ok' ELSE 'no_sensor' END AS camera_status,
  CASE WHEN camera_on THEN centres END AS cameras_in_view,
  CASE WHEN camera_on THEN best_camera END AS best_camera,
  CASE WHEN camera_on THEN outside END AS outside_image_share,
  CASE WHEN kind <> 'object' THEN 'no_track' WHEN camera_on THEN 'ok' ELSE 'no_sensor' END AS visibility_status,
  hidden AS hidden_by_traffic_share,
  CASE WHEN hidden IS NOT NULL THEN hider END AS hidden_by_object_key,
  CASE WHEN kind = 'object' AND ((lidar_points IS NOT NULL AND $lidar) OR moved_known IS NOT NULL)
       THEN ($lidar AND coalesce(lidar_points, 0) >= 5) OR coalesce(moved_known, 0) >= 3 END AS confirmed_by_points,
  CASE WHEN kind <> 'object' OR NOT camera_on THEN NULL WHEN outside >= 0.9 THEN 'outside_view'
       WHEN hidden IS NULL THEN CASE WHEN outside < 0.2 THEN 'visible' ELSE 'partly_visible' END
       WHEN hidden >= 0.8 THEN 'hidden_by_traffic' WHEN outside + (1 - outside) * hidden >= 0.2 THEN 'partly_visible' ELSE 'visible' END AS camera_visibility,
  CASE WHEN NOT radar_on THEN 'no_sensor' WHEN vx_m_s IS NULL THEN 'no_track' ELSE 'ok' END AS radar_status,
  CASE WHEN radar_on THEN n END AS radar_points,
  moved_known AS radar_points_moved,
  CASE WHEN radar_on THEN scans END AS radar_scans,
  CASE WHEN radar_on THEN sensors END AS radar_sensors,
  newest AS radar_newest_age_ms, rcs AS radar_rcs_mean_dbsm, snr AS radar_snr_mean,
  CASE WHEN n >= 2 AND dist > 0 AND abs(vx_m_s * y_m - vy_m_s * x_m) / dist * 6.0 / dist <= 1.0
       THEN speed - (vx_m_s * x_m + vy_m_s * y_m) / dist END AS radar_speed_diff_m_s
FROM j
"""


def masked(store: Any, *, cameras: Sequence[str] | None = None, radars: Sequence[int] | None = None, lidar: bool = True,
           samples: int = 125, version: str | None = None) -> dict[str, dict[str, Any]]:
    """Object key -> the total columns for this sensor set. ``None``: every camera or radar; an empty list: none."""
    con = duckdb.connect()
    for t in TABLES:
        con.register(t, sensor_state.read_table(str(store), t, version))
    args = {"cameras": None if cameras is None else list(cameras), "radars": None if radars is None else list(radars),
            "lidar": lidar, "samples": samples}
    cur = con.execute(SQL.replace("$cameras", "$cameras::VARCHAR[]").replace("$radars", "$radars::BIGINT[]"), args)
    names = [d[0] for d in cur.description]
    return {row[0]: dict(zip(names, row, strict=True)) for row in cur.fetchall()}


def missing(store: Any, *, cameras: Sequence[str] = (), radars: Sequence[int] = ()) -> dict[str, int]:
    """Listed sensors that whole recordings do not have -> in how many recordings. They change no value; an answer must name them."""
    t = sensor_state.read_table(str(store), "recording_sensors").to_pydict()
    out = {f"camera {c}": sum(c not in (x or "").split(",") for x in t["cameras"]) for c in cameras}
    out.update({f"radar {r}": sum(str(r) not in (x or "").split(",") for x in t["radar_ids"]) for r in radars})
    return {k: n for k, n in out.items() if n}


def differences(store: Any, got: dict[str, dict[str, Any]], group: str, columns: Sequence[str]) -> list[str]:
    """Where ``got`` is not the table ``group`` of ``store``: whole numbers, words and yes / no must be identical, reals within 1e-9."""
    t = sensor_state.read_table(str(store), group).to_pydict()
    assert set(t["object_key"]) == set(got) and t["object_key"]
    out = []
    for i, key in enumerate(t["object_key"]):
        for c in columns:
            want, have = t[c][i], got[key][c]
            same = math.isclose(want, have, rel_tol=1e-9, abs_tol=1e-9) if isinstance(want, float) and have is not None else want == have
            if not same:
                out.append(f"{key[:8]} {c}: build {want!r}, mask {have!r}")
    return out
