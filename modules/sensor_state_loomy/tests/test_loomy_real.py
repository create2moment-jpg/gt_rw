"""Real Loomy sample (folder from SENSOR_STATE_LOOMY_SAMPLE, split train); skipped when the variable is not set.

The numbers are those of the trial in the sensor state catalogue (section 8): objects faster than 5 m/s and slower
than 0.5 m/s, without ignore regions.
"""

from __future__ import annotations

import os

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
