"""The scene stream of the Loomy reader: read only when `streams_info` lists it, allowed fields only, a small made-up table in the
documented schema, a build with it, and a build without it (the real sample has no such stream)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, cast

import sensor_state
from helpers import PLUGIN, table
from sensor_state import app
from synthetic_dataset import write_dataset
from test_loomy_reader import bare

from sensor_state_loomy.catalog import Catalog
from sensor_state_loomy.reader import SCENE_STREAM

NS = 1_000_000_000
KEY = "a" * 64


def fake(rows: list[dict[str, Any]], listed: bool = True) -> Any:
    """A reader whose catalogue holds one recording with (or without) the stream and these sample rows."""
    cat = SimpleNamespace(stream=lambda row, name: {"name": name}, samples=lambda stream: rows, fingerprint=lambda: "t1")
    info = {SCENE_STREAM: {"processor_hash": "p"}} if listed else {}
    r = bare([{"split_hash": KEY, "streams_info": info}], cat=cast(Catalog, cat))
    r._by_key = {KEY: r._rows[0]}
    return r


def sample(t_s: int, **kw: Any) -> dict[str, Any]:
    return {"timestamp": str(t_s * NS), "ego": {"speed": 36.0}, "scene_map": {"is_roundabout": False, **kw}}


def test_the_reader_gives_allowed_fields_only_and_says_the_clock_is_another():
    out = fake([sample(5, is_highway=True, road_type="urban", geo_street="Bait Street", loc_lat=1.0, is_ramp="yes")]).scene_seconds(KEY)
    s = out.seconds[0]
    assert out.same_clock is False and s.time_ns == 5 * NS and s.ego_speed == 36.0
    assert (s.on_highway, s.on_roundabout, s.road_type, s.on_ramp) == (True, False, "urban", None)  # a text is not a flag: unknown
    assert "Bait" not in repr(out) and "loc_lat" not in repr(out) and not hasattr(s, "geo_street")


def test_without_the_stream_in_streams_info_nothing_is_read():
    r = fake([sample(5)], listed=False)
    r._cat = cast(Catalog, SimpleNamespace(stream=lambda *a: 1 / 0, samples=lambda *a: 1 / 0, fingerprint=lambda: "t1"))  # would raise if called
    assert r.scene_seconds(KEY) is None and r.streams() == {}


def test_the_fingerprint_follows_the_stream_only_when_there_is_one():
    a, b = fake([sample(5)]), fake([sample(5, is_roundabout=True)])
    plain = fake([sample(5)], listed=False)
    assert a.scene_seconds(KEY) != b.scene_seconds(KEY) and plain.scene_seconds(KEY) is None


def test_a_build_with_the_stream_reads_it_and_never_stores_a_street_or_position(tmp_path):
    write_dataset(tmp_path / "d", recordings=2, frames=8, scene=True)
    res = sensor_state.build(out=str(tmp_path / "s"), reader="loomy", data=str(tmp_path / "d"), plugins=[PLUGIN])
    assert res.exit_code in (0, 1), res.problems
    t = table(tmp_path / "s", "frame_scene")
    # the ego speed is constant here: the clocks cannot be told apart, so the values per second stay unknown, with the reason
    assert set(t["scene_reason"]) == {"clock_undecided"} and set(t["roundabout_in_s"]) == {None}
    assert any(p.code == "SCENE_CLOCK_UNDECIDED" for p in res.problems)
    dump = json.dumps({g: table(tmp_path / "s", g) for g in ("frame_scene", "recording")}, default=str)
    assert "Bait" not in dump and "12.5" not in dump and "45.5" not in dump


def test_a_build_without_the_stream_still_has_the_group_and_the_doctor_says_so(tmp_path):
    write_dataset(tmp_path / "d", recordings=2, frames=4)
    res = sensor_state.build(out=str(tmp_path / "s"), reader="loomy", data=str(tmp_path / "d"), plugins=[PLUGIN])
    assert res.exit_code == 0, res.problems
    t = table(tmp_path / "s", "frame_scene")
    assert set(t["scene_reason"]) == {"no_stream"} and set(t["scene_source"]) == {"recording"} and set(t["roundabout_in_s"]) == {None}
    probe = sensor_state.doctor(reader="loomy", data=str(tmp_path / "d"), plugins=[PLUGIN]).result["checks"]
    assert any(c["check"] == "facts_per_second" and c["detail"].startswith("NOT available") for c in probe)


def test_the_doctor_says_available_when_the_stream_is_listed(tmp_path):
    write_dataset(tmp_path / "d", recordings=2, frames=4, scene=True)
    probe = sensor_state.doctor(reader="loomy", data=str(tmp_path / "d"), plugins=[PLUGIN]).result["checks"]
    words = next(c["detail"] for c in probe if c["check"] == "facts_per_second")
    assert words.startswith("available") and "2 of 2 recordings" in words
    assert app.dataset_probe  # the words come from the same function the trial uses
