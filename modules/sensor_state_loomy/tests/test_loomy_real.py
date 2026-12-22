"""Real Loomy sample (folder from SENSOR_STATE_LOOMY_SAMPLE, split train); skipped when the variable is not set.

The numbers are those of the trial in the sensor state catalogue (section 8): objects faster than 5 m/s and slower
than 0.5 m/s, without ignore regions.
"""

from __future__ import annotations

import os
import shutil

import pytest
import sensor_state
from helpers import PLUGIN, joined, table

SAMPLE = os.environ.get("SENSOR_STATE_LOOMY_SAMPLE")
pytestmark = pytest.mark.skipif(not SAMPLE, reason="SENSOR_STATE_LOOMY_SAMPLE is not set")


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    out = tmp_path_factory.mktemp("real") / "store"
    res = sensor_state.build(out=str(out), reader="loomy", data=SAMPLE, plugins=[PLUGIN])
    assert res.exit_code == 0, res.problems
    return out


def test_counts(store):
    assert table(store, "recording")["n_frames"] == [10, 10]
    assert len(table(store, "frame")["frame_key"]) == 20
    kinds = table(store, "object")["kind"]
    assert kinds.count("object") == 237 and kinds.count("ignore") == 11
    keys = table(store, "object")["object_key"]
    assert len(keys) == len(set(keys))
    assert sensor_state.validate(store=str(store)).exit_code == 0


def test_metadata_and_offsets(store):
    rec = table(store, "recording")
    assert sorted(rec["radar_generation"]) == ["gen5", "gen7"]
    assert rec["atmosphere"].count(None) == 1  # NotSet is unknown
    assert all(k is not None for k in rec["label_kind"])
    fr = table(store, "frame")
    assert all(-20 < v < 0 for v in fr["camera_offset_ms"])  # labels are some ms later than the camera
    assert fr["ego_x_m"][0] == 0.0


def _sum(rows, gen, lo=None, hi=None):
    pick = [r for r in rows if r["kind"] == "object" and r["radar_generation"] == gen and r["speed_m_s"] is not None
            and (lo is None or r["speed_m_s"] > lo) and (hi is None or r["speed_m_s"] < hi)]
    return len(pick), sum(r["radar_points"] for r in pick), sum(r["radar_points_moved"] for r in pick)


def test_matches_the_trial(store):
    rec = table(store, "recording")
    gen = dict(zip(rec["recording_key"], rec["radar_generation"], strict=True))
    rows = [{**r, "radar_generation": gen[r["recording_key"]]} for r in joined(store, "object_motion")]
    radar = {r["object_key"]: r for r in joined(store, "object_radar")}
    rows = [{**r, **radar[r["object_key"]]} for r in rows]
    # Counts as in the trial. The moved counts were 4260, 2834, 1635 and 11374 until object_radar version 2, which measures
    # the shift and the age from the radar sample time and compensates the ego motion up to the label time (+0.7 % in total).
    assert _sum(rows, "gen5", lo=5) == (61, 2119, 4313)
    assert _sum(rows, "gen7", lo=5) == (20, 1245, 2830)
    assert _sum(rows, "gen5", hi=0.5) == (23, 1633, 1649)
    assert _sum(rows, "gen7", hi=0.5) == (86, 11295, 11265)


def test_cameras_and_visibility(store):
    """Every object has a camera answer; an object straight ahead is in the front image, one behind the car is not."""
    cam = joined(store, "object_camera")
    assert {r["camera_status"] for r in cam} == {"ok"}
    ahead = [r for r in cam if r["x_m"] > 10 and abs(r["y_m"]) < 0.5 * r["x_m"]]
    assert ahead and all(r["cameras_in_view"] >= 1 for r in ahead)
    vis = [r for r in joined(store, "object_visibility") if r["kind"] == "object"]
    assert all(r["camera_visibility"] is not None for r in vis)
    assert any(r["camera_visibility"] == "hidden_by_traffic" and r["hidden_by_object_key"] for r in vis)
    assert "hidden_by_other" not in {r["camera_visibility"] for r in vis}  # removed in object_visibility v2


def test_path_rows_driven_extended_and_out_of_path(store):
    """The driven rows are those of the version without extension (58), the extension adds 49, 130 stay unknown."""
    rows = [r for r in joined(store, "object_path") if r["kind"] == "object"]
    assert len(rows) == 237
    driven = [r for r in rows if r["path_status"] == "ok" and r["path_beyond_m"] == 0.0]
    extended = [r for r in rows if r["path_status"] == "ok" and r["path_beyond_m"] > 0.0]
    out = [r for r in rows if r["path_status"] == "out_of_path"]
    assert (len(driven), len(extended), len(out)) == (58, 49, 130)
    assert all(r["path_offset_m"] is None and r["path_distance_m"] is None and r["path_beyond_m"] is None for r in out)
    assert all(r["path_distance_m"] is not None and r["path_offset_m"] is not None for r in extended)
    assert all(r["entered_ego_lane"] is None for r in extended)  # the state follows the driven path only


def test_a_lane_width_recomputes_only_the_path_group(store, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(store, copy)
    res = sensor_state.build(out=str(copy), reader="loomy", data=SAMPLE, plugins=[PLUGIN],
                             overrides=["facts.object_path.lane_width_m=3.0"])
    assert res.exit_code == 0, res.problems
    assert res.result["recomputed"] == ["object_path"]


def test_only_the_front_camera_counts_for_1v5r(store, tmp_path):
    res = sensor_state.build(out=str(tmp_path / "s"), reader="loomy", data=SAMPLE, plugins=[PLUGIN], profile="1v5r",
                             overrides=['build.facts=["object_camera"]'])
    assert res.exit_code == 0, res.problems
    cam = joined(tmp_path / "s", "object_camera")
    assert {r["best_camera"] for r in cam} == {"fc1", None}
    assert all(r["outside_image_share"] == 1.0 for r in cam if r["x_m"] < -10)


def test_facts_per_sensor_give_the_totals_for_any_sensor_set(store, tmp_path):
    """DR-34 on real data: all sensors = the totals as built; one camera = a build with this camera; two radars = the recording with only these."""
    import sys
    from pathlib import Path

    from sensor_state.core.model import PointSet
    from sensor_state.core.spec import LinkConfig

    from sensor_state_loomy.reader import LoomyReader

    sys.path.append(str(Path(__file__).resolve().parents[2] / "sensor_state" / "tests"))  # last: `helpers` stays the one of this package
    mask = pytest.importorskip("sensor_mask")
    totals = (("object_camera", mask.CAMERA), ("object_visibility", mask.VISIBILITY), ("object_radar", mask.RADAR))
    everything = mask.masked(store)
    assert [d for g, c in totals for d in mask.differences(store, everything, g, c)] == []

    fast = 'build.facts=["object_radar", "object_camera", "object_visibility"]'
    one = tmp_path / "fc1"
    assert sensor_state.build(out=str(one), reader="loomy", data=SAMPLE, plugins=[PLUGIN],
                              overrides=[fast, 'facts.object_camera.cameras=["fc1"]']).exit_code == 0
    got = mask.masked(store, cameras=["fc1"])
    assert [d for g, c in totals for d in mask.differences(one, got, g, c)] == []
    assert got != everything

    class FewRadars(LoomyReader):
        def points(self, recording_key, frame_index, sensor):
            ps = super().points(recording_key, frame_index, sensor)
            if sensor != "radar" or ps is None:
                return ps
            keep = [v in (183.0, 184.0) for v in ps.columns["sensor_id"].tolist()]
            return PointSet({k: v[keep] for k, v in ps.columns.items()}) if any(keep) else None

    few = tmp_path / "radars"
    assert sensor_state.build(out=str(few), reader=FewRadars(SAMPLE, "train", LinkConfig()), overrides=['build.facts=["object_radar"]']).exit_code == 0
    assert mask.differences(few, mask.masked(store, radars=[183, 184]), "object_radar", mask.RADAR) == []


def test_images_and_radars_per_frame(store):
    """Five cameras in every frame of the sample; the front image is the one `frame.camera_offset_ms` is about (or another stream of it)."""
    t, frames = table(store, "frame_camera"), table(store, "frame")
    assert len(t["camera"]) == 5 * len(frames["frame_key"]) and {"fc1", "tv_front", "tv_left", "tv_rear", "tv_right"} == set(t["camera"])
    assert all(v is None or abs(v) <= 50 for v in t["offset_ms"]) and any(v is not None for v in t["offset_ms"])
    r = table(store, "frame_radar")
    total = dict(zip(frames["frame_key"], frames["radar_points_total"], strict=True))
    assert sum(r["n_points"]) == sum(v or 0 for v in total.values()) and all(o <= n for o, n in zip(r["oldest_dt_s"], r["newest_dt_s"], strict=True))
