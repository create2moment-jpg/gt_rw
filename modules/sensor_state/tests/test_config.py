"""Layered configuration."""

from __future__ import annotations

import pytest

import sensor_state
from sensor_state import config, facts, readers
from sensor_state.core.errors import UsageError


def params():
    p = {f"facts.{n}": s.params for n, s in facts.discover().items()}
    p.update({f"reader.{n}": s.params for n, s in readers.discover().items()})
    return p


def test_default_toml_lists_every_parameter_of_the_code():
    """default.toml must name every parameter, so that the packaged layer is the whole truth."""
    import tomllib
    from importlib import resources

    doc = tomllib.loads(resources.files("sensor_state.config").joinpath("default.toml").read_text(encoding="utf-8"))
    for section, cls in params().items():
        kind, name = section.split(".", 1)
        import dataclasses

        keys = {f.name for f in dataclasses.fields(cls)}
        assert set(doc.get(kind, {}).get(name, {})) == keys, section
    assert set(doc["link"]) == {"max_offset_ms"} and set(doc["build"]) == {"reader", "facts", "workers", "recording_timeout_s", "recycle_after", "isolate"}


def test_layers_and_origins(tmp_path):
    user = tmp_path / "mine.toml"
    user.write_text("[facts.object_radar]\nmargin_m = 0.4\n[link]\nmax_offset_ms = 20\n", encoding="utf-8")
    eff = config.load(params(), profile="gt", user_file=user, sets=["facts.object_radar.margin_m=0.5"])
    assert eff.values["facts.object_radar"]["margin_m"] == 0.5
    assert eff.origins["facts.object_radar"]["margin_m"] == "command line"
    assert eff.values["link"]["max_offset_ms"] == 20.0 and eff.origins["link"]["max_offset_ms"] == "file:mine.toml"
    assert eff.origins["facts.object_radar"]["min_points_speed"] == "default.toml"
    assert eff.origins["profile"]["description"] == "profile:gt"
    other = config.load(params(), profile="gt", user_file=user, sets=["facts.object_radar.margin_m=0.6"])
    assert other.hash() != eff.hash()


def test_profiles_exist():
    assert config.packaged_profiles() == ["1v5r", "gt"]
    for p in config.packaged_profiles():
        config.load(params(), profile=p)


def test_unknown_key_names_layer_and_closest_key(tmp_path):
    user = tmp_path / "mine.toml"
    user.write_text("[facts.object_radar]\nmargin = 0.4\n", encoding="utf-8")
    with pytest.raises(config.ConfigError) as e:
        config.load(params(), user_file=user)
    msg = str(e.value)
    assert "file:mine.toml" in msg and "facts.object_radar.margin" in msg and "closest: 'facts.object_radar.margin_m'" in msg


def test_unknown_section_and_profile_and_set_syntax():
    with pytest.raises(config.ConfigError, match=r"closest: 'facts.object_radar'"):
        config.load(params(), sets=["facts.object_radr.margin_m=1"])
    with pytest.raises(config.ConfigError, match=r"unknown profile 'gtt'.*closest: 'gt'"):
        config.load(params(), profile="gtt")
    with pytest.raises(config.ConfigError, match=r"section.key=value"):
        config.load(params(), sets=["margin"])


def test_wrong_types_name_the_key():
    with pytest.raises(config.ConfigError, match=r"command line: 'facts.object_radar.margin_m': expected float"):
        config.load(params(), sets=['facts.object_radar.margin_m="wide"'])
    with pytest.raises(config.ConfigError, match="expected int"):
        config.load(params(), sets=["facts.object_radar.min_points_speed=2.5"])
    with pytest.raises(config.ConfigError, match="expected a list"):
        config.load(params(), sets=["build.facts=3"])
    assert isinstance(config.ConfigError("x"), UsageError)


def test_bare_word_is_a_string():
    assert config.load(params(), sets=["build.reader=synthetic"]).values["build"]["reader"] == "synthetic"


def test_config_command_shows_values_and_origins():
    res = sensor_state.show_config(profile="1v5r", overrides=["link.max_offset_ms=30"])
    assert res.exit_code == 0
    assert res.result["values"]["link"]["max_offset_ms"] == 30.0
    assert res.result["origins"]["link"]["max_offset_ms"] == "command line"
    assert res.result["origins"]["profile"]["description"] == "profile:1v5r"
    assert sensor_state.show_config(profile="nope").exit_code == 2


def test_config_is_stored_in_the_manifest(tmp_path):
    from helpers import manifest, moving_scene, reader_of

    sensor_state.build(out=str(tmp_path / "s"), reader=reader_of(moving_scene()), overrides=["link.max_offset_ms=30"])
    m = manifest(tmp_path / "s")
    assert m["config"]["link"]["max_offset_ms"] == 30.0 and len(m["config_hash"]) == 16
