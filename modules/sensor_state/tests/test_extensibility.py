"""Adding a fact group or a reader needs no change in the core."""

from __future__ import annotations

import dataclasses
import sys
import textwrap
from dataclasses import dataclass

import pytest
from helpers import all_specs, moving_scene, reader_of, table

import sensor_state
from sensor_state import facts, readers
from sensor_state.core import planner
from sensor_state.core.errors import PlanError
from sensor_state.core.spec import Column, FactSpec, ReaderSpec

FACTS = 'build.facts=["object_double"]'


@dataclass(frozen=True)
class Params:
    factor: float = 2.0


def _compute(ctx):
    obj = ctx.input("object")
    return {"object_key": obj["object_key"], "double_x_m": [x * ctx.params.factor for x in obj["x_m"]]}


EXTRA = FactSpec(
    name="object_double",
    version=1,
    level="object",
    description="test fact",
    needs=("object",),
    params=Params,
    compute=_compute,
    columns=(
        Column("object_key", "text", "", "key", "never empty", "derived"),
        Column("double_x_m", "real", "m", "x times a factor", "never empty", "test"),
    ),
)


@pytest.fixture
def extra_registered():
    facts.register(EXTRA)
    yield
    facts.unregister(EXTRA.name)


def test_registered_fact_runs_end_to_end_with_its_own_params(tmp_path, extra_registered):
    res = sensor_state.build(out=str(tmp_path / "s"), reader=reader_of(moving_scene()), overrides=["facts.object_double.factor=3", FACTS])
    assert res.exit_code == 0 and "object_double" in res.result["recomputed"]
    assert table(tmp_path / "s", "object_double")["double_x_m"][0] == pytest.approx(60.0)
    again = sensor_state.build(out=str(tmp_path / "s"), reader=reader_of(moving_scene()), overrides=["facts.object_double.factor=3", FACTS])
    assert again.result["status"] == "nothing_to_do"
    changed = sensor_state.build(out=str(tmp_path / "s"), reader=reader_of(moving_scene()), overrides=["facts.object_double.factor=4", FACTS])
    assert changed.result["recomputed"] == ["object_double"]  # nothing else needs it
    assert sensor_state.validate(store=str(tmp_path / "s")).exit_code == 0


def test_a_new_file_in_the_facts_package_is_found(tmp_path, monkeypatch):
    (tmp_path / "plug_in_fact.py").write_text(textwrap.dedent('''
        from sensor_state.core.spec import Column, FactSpec

        def compute(ctx):
            return {"object_key": ctx.keys, "one": [1] * len(ctx.keys)}

        SPEC = FactSpec(name="object_one", version=1, level="object", description="x", needs=("object",), compute=compute,
                        columns=(Column("object_key", "text", "", "key", "never", "derived"),
                                 Column("one", "int", "", "one", "never", "test")))
    '''), encoding="utf-8")
    monkeypatch.setattr(facts, "__path__", [*facts.__path__, str(tmp_path)])
    monkeypatch.delitem(sys.modules, "sensor_state.facts.plug_in_fact", raising=False)
    assert "object_one" in facts.discover()
    res = sensor_state.build(out=str(tmp_path / "s"), reader=reader_of(moving_scene()),
                             overrides=['build.facts=["object_one"]'])
    assert res.exit_code == 0 and table(tmp_path / "s", "object_one")["one"] == [1] * 4
    sys.modules.pop("sensor_state.facts.plug_in_fact", None)


def test_entry_point_plugins_run_only_when_enabled(monkeypatch):
    import importlib.metadata

    from sensor_state import plugins

    class EP:
        name = "extra"

        def load(self):
            return EXTRA

    monkeypatch.setattr(importlib.metadata, "entry_points", lambda group: [EP()] if group == "sensor_state.facts" else [])
    assert "object_double" not in facts.discover()  # installed is not enabled
    plugins.load(["extra"])
    try:
        assert "object_double" in facts.discover() and "extra" in plugins.loaded()
    finally:
        facts.unregister("object_double")
        plugins._LOADED.remove("extra")


def test_order_follows_needs_and_adds_missing_needs():
    specs = all_specs()
    names = [s.name for s in planner.order(specs, ["object_radar"])]
    assert names == ["object", "object_motion", "object_radar"]
    assert planner.order(specs, ["object_radar"]) == planner.order(specs, ["object_radar"])


def test_unknown_group_unknown_need_and_cycle_are_clear_errors():
    specs = facts.discover()
    with pytest.raises(PlanError, match=r"unknown fact group 'object_radr'.*closest: 'object_radar'"):
        planner.order(specs, ["object_radr"])
    bad = {**specs, "x": dataclasses.replace(EXTRA, name="x", needs=("missing_one",))}
    with pytest.raises(PlanError, match="fact group 'x' needs 'missing_one', which does not exist"):
        planner.order(bad, ["x"])
    cyc = {"a": dataclasses.replace(EXTRA, name="a", needs=("b",)), "b": dataclasses.replace(EXTRA, name="b", needs=("a",))}
    with pytest.raises(PlanError, match="a -> b -> a"):
        planner.order(cyc, ["a"])


def test_cycle_gives_exit_2_from_build(tmp_path):
    specs = {"a": dataclasses.replace(EXTRA, name="a", needs=("b",)), "b": dataclasses.replace(EXTRA, name="b", needs=("a",))}
    res = sensor_state.build(out=str(tmp_path / "s"), reader=reader_of(moving_scene()), fact_specs=specs)
    assert res.exit_code == 2 and res.problems[0].code == "PLAN" and not (tmp_path / "s").exists()


def test_readers_are_chosen_by_name():
    assert {"synthetic"} <= set(readers.discover())
    res = sensor_state.build(out="unused", reader="synthetik", data="x")
    assert res.exit_code == 2 and "closest: 'synthetic'" in res.problems[0].text
    assert sensor_state.build(out="unused").problems[0].text.startswith("no reader chosen")


def test_a_reader_given_as_spec_works_without_core_change(tmp_path):
    spec = ReaderSpec("mine", "1", "test", lambda data, params, link: reader_of(moving_scene()))
    res = sensor_state.build(out=str(tmp_path / "s"), reader="mine", data="whatever", reader_specs={"mine": spec})
    assert res.exit_code == 0 and res.result["rows"]["object"] == 4
