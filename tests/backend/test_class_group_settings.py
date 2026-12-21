"""P1.5: the class groups of the AEB relevance filter and of the negative-effect report are settings (defaults = the former
constants, read at call time, invalid values never reach the code, the AEB core stays registry-free)."""
from __future__ import annotations

import ast
import os

import helpers
import negative_effects_helpers as H
import pytest
from gtdebug_backend.aeb import params as PM
from gtdebug_backend.aeb import settings as AS
from gtdebug_backend.jobs.kinds import run_signature
from gtdebug_backend.negative_effects import job as JOB
from gtdebug_backend.negative_effects import scan as SC
from gtdebug_backend.negative_effects import settings as NS
from gtdebug_backend.resources import persist as PS
from gtdebug_backend.settings import registry as R
from gtdebug_backend.store import Store

WS = helpers.WS
AEB_KEYS = ("aeb.vehicle_classes", "aeb.pedestrian_classes", "aeb.cyclist_classes")


@pytest.fixture()
def reg(tmp_path):
    prev = R.set_registry(R.SettingsRegistry(WS, env={}, user_file=str(tmp_path / "u.toml")))
    yield R.registry()
    R.set_registry(prev)


def test_defaults_are_the_former_constants():
    rel = PM.RelevanceCfg()
    assert {d["key"]: tuple(d["default"]) for d in AS.SETTINGS} == {
        "aeb.vehicle_classes": rel.vehicle_names, "aeb.pedestrian_classes": rel.pedestrian_names, "aeb.cyclist_classes": rel.cyclist_names}
    assert rel.vehicle_names == ("car", "truck", "bus", "van", "vehicle", "trailer", "motorcycle")
    ne = next(d for d in NS.SETTINGS if d["key"] == "negative_effects.vehicle_classes")
    assert tuple(ne["default"]) == SC.DEFAULT_VEHICLES and frozenset(SC.DEFAULT_VEHICLES) == SC.VEHICLES
    base = PM.load_profile("default")
    assert AS.apply_settings(base, lambda k, d=None: d) is base          # defaults leave the profile (and its key) untouched


def test_the_settings_are_listed_with_their_defaults(reg):
    rows = {r["key"]: r for r in reg.describe(None, {})["settings"]}
    for k in (*AEB_KEYS, "negative_effects.vehicle_classes"):
        assert rows[k]["type"] == "list" and rows[k]["value"] == rows[k]["default"] and rows[k]["source"] == "default", k
    assert rows["aeb.vehicle_classes"]["default"] != rows["negative_effects.vehicle_classes"]["default"]      # two separate concerns


def test_an_aeb_override_changes_classification_and_the_profile_key(reg):
    base = PM.load_profile("default")
    assert PM.class_kind("scooter", base.relevance) == "other"
    reg.set_values({"aeb.vehicle_classes": ["Scooter", "car", "scooter"]})
    p = AS.apply_settings(base)
    assert p.relevance.vehicle_names == ("scooter", "car")                # lower-cased, de-duplicated, order kept
    assert PM.class_kind("Scooter", p.relevance) == "vehicle" and PM.class_kind("truck", p.relevance) == "other"
    assert p.relevance.pedestrian_names == base.relevance.pedestrian_names
    assert p.key8() != base.key8()
    reg.set_values({"aeb.vehicle_classes": list(PM.DEFAULT_VEHICLE_NAMES)})
    assert AS.apply_settings(base).key8() == base.key8()


@pytest.mark.parametrize("bad", [[], [""], ["car", "  "]])
def test_invalid_values_are_refused_on_write_and_ignored_on_read(reg, bad):
    with pytest.raises(R.SettingError):
        reg.set_values({"aeb.cyclist_classes": bad})
    with pytest.raises(R.SettingError):
        reg.set_values({"negative_effects.vehicle_classes": bad})
    base = PM.load_profile("default")
    assert AS.apply_settings(base, lambda k, d=None: bad) is base                        # a stored invalid value falls back to the default
    assert JOB.vehicle_classes(bad) == sorted(SC.DEFAULT_VEHICLES)


def test_the_aeb_core_does_not_import_the_registry():
    with open(os.path.join(WS, "backend", "gtdebug_backend", "aeb", "params.py"), encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    mods = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)] + [a.name for n in ast.walk(tree)
                                                                                         if isinstance(n, ast.Import) for a in n.names]
    assert not [m for m in mods if "settings" in m or "registry" in m]


# ------------------------------------------------------------------------------------------------ negative effects
@pytest.fixture(scope="module")
def store() -> Store:
    return Store(H.ne_runs())


def test_group_of_uses_the_given_vehicle_classes():
    assert SC.group_of("truck", True, 0.0, 0.5) == SC.PRIORITY_VEH
    assert SC.group_of("truck", True, 0.0, 0.5, frozenset({"van"})) == SC.OTHER
    assert SC.group_of("van", True, 0.0, 0.5, frozenset({"van"})) == SC.PRIORITY_VEH
    assert SC.group_of("pedestrian", False, 2.0, 0.5, frozenset({"van"})) == SC.PRIORITY_PED


def test_the_unit_config_and_keys_change_only_for_a_changed_list(store):
    ra, rb = store.get("ne_v_a"), store.get("ne_v_b")
    opts, s = {"dist_thr": 2.0, "score_thr": 0.3}, JOB.settings_values()
    assert "vehicle_classes" not in JOB.unit_config(ra, opts, s)                  # default: the config is the pre-change one
    assert "vehicle_classes" not in JOB.unit_config(ra, opts, {**s, "vehicle_classes": ["VAN", "car", "bus", "truck", "trailer", "vehicle",
                                                                                         "suv", "lorry"]})
    assert JOB.unit_config(ra, opts, {**s, "vehicle_classes": ["Truck", "van"]})["vehicle_classes"] == ["truck", "van"]
    info = JOB.comparability(ra, rb)
    sigs = (run_signature(ra), run_signature(rb))

    def spec(**o):
        return JOB.NegativeEffectsSpec(ra, rb, opts, [], sigs, info, {**s, **o})
    base = spec()
    pre_cfg = {k: v for k, v in base.cfg.items() if k != "vehicle_classes"}
    assert base.unit_key == PS.content_key(JOB.P_NEG, [sigs[0], sigs[1], pre_cfg], ["units", JOB.RESULT_VERSION])   # the pre-change key
    assert base.key == PS.content_key(JOB.P_NEG, [sigs[0], sigs[1], pre_cfg],
                                      [{"control": [], "merge": {k: v for k, v in s.items() if k != "vehicle_classes"}}, JOB.RESULT_VERSION])
    other = spec(vehicle_classes=["van"])
    assert other.unit_key != base.unit_key and other.key != base.key


def test_the_report_follows_the_setting(store):
    from gtdebug_backend.negative_effects import report as RP
    def row(**s):
        ra, rb = store.get("ne_v_a"), store.get("ne_v_b")
        info = JOB.comparability(ra, rb)
        spec = JOB.NegativeEffectsSpec(ra, rb, {"dist_thr": 2.0, "score_thr": 0.3}, [], (run_signature(ra), run_signature(rb)), info,
                                       {**JOB.settings_values(), **s})
        doc = RP.merge_units(spec.info, spec.s, [JOB.scan_one(ra, rb, q, spec.cfg) for q in info["sequences"]], [])
        return next((r for r in doc["recall"]["rows"] if r["level"] == "group" and r["class"] == "stopped in-lane vehicle"), None)
    default = row()
    assert default is not None and default["n"] == 6 * H.N_FRAMES
    other = row(vehicle_classes=["bus"])
    assert other is None or other["n"] == 0


def test_describe_overrides_names_only_the_changed_groups(reg):
    from gtdebug_backend.aeb import settings as AS
    base = PM.load_profile("default")
    assert AS.describe_overrides(base, AS.apply_settings(base)) == ""
    reg.set_values({"aeb.vehicle_classes": ["car"]})
    assert AS.describe_overrides(base, AS.apply_settings(base)) == "aeb.vehicle_classes=car"


@pytest.mark.parametrize("tool", ["aeb_report", "aeb_screen"])
def test_the_aeb_clis_apply_the_settings(tool):
    with open(os.path.join(WS, "tools", "aeb", f"{tool}.py"), encoding="utf-8") as fh:
        assert "AS.apply_settings(" in fh.read()


def test_the_server_registers_the_run_store_factory():
    import gtdebug_backend.server  # noqa: F401
    from gtdebug_backend.resources import api as RA
    assert RA._store_factory is not None
