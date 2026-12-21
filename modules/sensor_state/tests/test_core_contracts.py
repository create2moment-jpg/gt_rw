"""Levels, keys and scopes of the fact contract (DR-04..07): the core is open for new levels, closed for the rest."""

from __future__ import annotations

import dataclasses
import re

import pytest
from helpers import lidar_scene, moving_scene, reader_of, table

import sensor_state
from sensor_state import facts
from sensor_state.core import keys, planner
from sensor_state.core.errors import PlanError
from sensor_state.core.levels import Level, get_level, levels, register_level, unregister_level
from sensor_state.core.spec import Column, FactSpec


def build(out, reader=None, **kw):
    return sensor_state.build(out=str(out), reader=reader or reader_of(moving_scene(), lidar_scene()), **kw)


def col(name, type_="text"):
    return Column(name, type_, "", name, "never empty", "derived")


# -- keys ----------------------------------------------------------------------------------------------------------
def test_keys_are_128_bit_and_depend_on_every_part():
    k = keys.frame_key("r" * 64, "labels", 10)
    assert re.fullmatch(r"[0-9a-f]{32}", k)
    assert len({k, keys.frame_key("r" * 64, "camera", 10), keys.frame_key("r" * 64, "labels", 11),
                keys.frame_key("s" * 64, "labels", 10)}) == 4
    assert keys.object_key(k, "A", "object", 1) != keys.object_key(k, "B", "object", 1)
    assert keys.track_key("r" * 64, "A", 1) != keys.track_key("r" * 64, "B", 1)


def test_two_label_sets_never_share_a_key(tmp_path):
    """The same recording, the same times and the same track ids, built under two label sets: no key is in both."""
    a = build(tmp_path / "a", reader_of(moving_scene(), label_set="set_a"))
    b = build(tmp_path / "b", reader_of(moving_scene(), label_set="set_b"))
    assert a.exit_code == b.exit_code == 0
    for group, column in (("object", "object_key"), ("track", "track_key")):
        ta, tb = table(tmp_path / "a", group), table(tmp_path / "b", group)
        assert ta[column] and not set(ta[column]) & set(tb[column]), group
    assert set(table(tmp_path / "a", "object")["label_set"]) == {"set_a"}
    assert set(table(tmp_path / "b", "track")["label_set"]) == {"set_b"}
    # and the natural parts are columns, so a key can be checked
    t = table(tmp_path / "a", "object")
    i = 0
    assert t["object_key"][i] == keys.object_key(t["frame_key"][i], t["label_set"][i], t["kind"][i], t["track_id"][i])


def test_frame_clock_and_label_set_are_columns_of_the_tables(tmp_path):
    build(tmp_path / "s", reader_of(moving_scene(), frame_clock="lidar"))
    t = table(tmp_path / "s", "frame")
    assert set(t["frame_clock"]) == {"lidar"} and len(t["frame_key"]) == len(set(t["frame_key"])) == 3


# -- levels --------------------------------------------------------------------------------------------------------
def test_levels_are_a_registry_and_a_new_level_needs_no_change_in_the_core(tmp_path):
    assert {"recording", "frame", "object", "track"} <= set(levels())
    register_level(Level("second", "second_key", ("recording_key", "second"), "recording"))
    try:
        def compute(ctx):
            rec = ctx.recording
            secs = sorted({f.frame_time_ns // 10**9 for f in rec.frames})
            return {"second_key": [keys._h("second", rec.recording_key, s) for s in secs],
                    "recording_key": [rec.recording_key] * len(secs), "second": secs,
                    "n_frames": [sum(1 for f in rec.frames if f.frame_time_ns // 10**9 == s) for s in secs]}

        spec = FactSpec(name="second_frames", version=1, level="second", description="frames per second", compute=compute,
                        key="second_key", columns=(col("second_key"), col("recording_key"), col("second", "int"),
                                                   col("n_frames", "int")))
        res = build(tmp_path / "s", fact_specs={**facts.discover(), "second_frames": spec},
                    overrides=['build.facts=["second_frames"]'])
        assert res.exit_code == 0, res.problems
        t = table(tmp_path / "s", "second_frames")
        assert sum(t["n_frames"]) == 4 and len(set(t["second_key"])) == len(t["second_key"])
        assert sensor_state.validate(store=str(tmp_path / "s")).exit_code == 0
        assert sensor_state.schema(fact_specs={"second_frames": spec}).result["tables"]["second_frames"]["level"] == "second"
    finally:
        unregister_level("second")
    with pytest.raises(ValueError, match="unknown level 'second'"):
        get_level("second")


def test_unknown_level_and_missing_parent_are_clear_errors(tmp_path):
    spec = FactSpec(name="x", version=1, level="nowhere", description="x", compute=lambda ctx: {}, columns=(col("x_key"),))
    res = build(tmp_path / "s", fact_specs={**facts.discover(), "x": spec}, overrides=['build.facts=["x"]'])
    assert res.exit_code == 2 and "unknown level 'nowhere'" in res.problems[0].text and not (tmp_path / "s").exists()
    with pytest.raises(ValueError, match="unknown parent"):
        register_level(Level("orphan", "orphan_key", (), "missing"))


def test_a_fact_on_the_object_level_must_list_the_spine_in_needs(tmp_path):
    ok = facts.discover()["object_radar"]
    bad = dataclasses.replace(ok, name="object_radar_b", needs=())
    with pytest.raises(PlanError, match="list 'object' in needs"):
        planner.check_specs({**facts.discover(), "object_radar_b": bad, "object": _spine("object")}, 1)


def _spine(name):
    from sensor_state.core import spine

    return spine.SPECS[name]


# -- scopes and plug-in API ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("scope", ["run", "dataset"])
def test_run_and_dataset_scopes_are_refused_with_a_clear_message(tmp_path, scope):
    spec = dataclasses.replace(facts.discover()["object_radar"], name="object_wide", scope=scope)
    res = build(tmp_path / "s", fact_specs={**facts.discover(), "object_wide": spec}, overrides=['build.facts=["object_wide"]'])
    assert res.exit_code == 2 and f"scope '{scope}'" in res.problems[0].text and "not built yet" in res.problems[0].text
    assert not (tmp_path / "s").exists()


def test_an_unknown_scope_lists_the_known_ones(tmp_path):
    spec = dataclasses.replace(facts.discover()["object_radar"], name="object_wide", scope="galaxy")
    res = build(tmp_path / "s", fact_specs={**facts.discover(), "object_wide": spec}, overrides=['build.facts=["object_wide"]'])
    assert res.exit_code == 2 and "recording, dataset, run" in res.problems[0].text


def test_a_fact_for_another_plugin_api_is_refused(tmp_path):
    spec = dataclasses.replace(facts.discover()["object_radar"], name="object_future", plugin_api=(2, 3))
    res = build(tmp_path / "s", fact_specs={**facts.discover(), "object_future": spec}, overrides=['build.facts=["object_future"]'])
    assert res.exit_code == 2 and "plug-in API 2..3" in res.problems[0].text


def test_the_spine_is_made_by_the_core_and_facts_cannot_take_its_names(tmp_path):
    from sensor_state.core import spine

    assert all(s.spine for s in spine.SPECS.values()) and not any(s.spine for s in facts.discover().values())
    assert not set(spine.SPECS) & set(facts.discover())
    res = build(tmp_path / "s", overrides=['build.facts=["object_radar"]'])  # the spine comes without being asked for
    assert {"recording", "frame", "object", "track"} <= set(res.result["rows"])


def test_a_missing_row_is_not_computed_and_an_extra_key_is_a_group_error(tmp_path):
    def short(ctx):
        return {"object_key": ctx.keys[:2], "v": [1.0, 2.0], "v_status": ["ok", "ok"]}

    def extra(ctx):
        return {"object_key": [*ctx.keys, "f" * 32], "v": [1.0] * (len(ctx.keys) + 1),
                "v_status": ["ok"] * (len(ctx.keys) + 1)}

    def spec(name, fn):
        return FactSpec(name=name, version=1, level="object", description="t", needs=("object",), compute=fn,
                        columns=(col("object_key"), Column("v", "real", "", "v", "never", "t"),
                                 Column("v_status", "text", "", "status", "never", "t")))

    specs = {**facts.discover(), "object_short": spec("object_short", short), "object_extra": spec("object_extra", extra)}
    res = build(tmp_path / "s", fact_specs=specs, overrides=['build.facts=["object_short", "object_extra"]'])
    t = table(tmp_path / "s", "object_short")
    assert t["v_status"].count("not_computed") == 2 and t["v_status"].count("ok") == 4 and len(t["object_key"]) == 6  # per recording: 2 rows given
    assert any(p.code == "GROUP_FAILED" and "object_extra" in p.where for p in res.problems)
