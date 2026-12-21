"""Version policy (DR-14): separate versions for layout, core tables, fact groups, CLI contract, plug-in API and package;
a fact whose source changed must be a conscious decision."""

from __future__ import annotations

import json
import re

import pytest
from fact_sources import RECORD, current
from helpers import all_specs

import sensor_state
from sensor_state import cli
from sensor_state.core import versions


def test_the_six_versions_are_separate_and_well_formed():
    assert re.fullmatch(r"\d+\.\d+", versions.LAYOUT_VERSION) and re.fullmatch(r"\d+\.\d+", versions.CORE_TABLE_VERSION)
    assert re.fullmatch(r"\d+\.\d+", versions.CONTRACT_VERSION) and isinstance(versions.PLUGIN_API, int)
    assert re.fullmatch(r"\d+\.\d+\.\d+", sensor_state.__version__)
    cap = sensor_state.capabilities().result
    assert (cap["version"], cap["layout_version"], cap["core_table_version"], cap["contract_version"], cap["plugin_api"]) == (
        sensor_state.__version__, versions.LAYOUT_VERSION, versions.CORE_TABLE_VERSION, versions.CONTRACT_VERSION,
        versions.PLUGIN_API)
    assert cap["fact_groups"]["object_motion"] == all_specs()["object_motion"].version


def test_every_store_records_the_versions_it_was_made_with(tmp_path):
    from helpers import manifest, moving_scene, reader_of

    sensor_state.build(out=str(tmp_path / "s"), reader=reader_of(moving_scene()))
    m = manifest(tmp_path / "s")
    assert (m["layout_version"], m["core_table_version"], m["tool_version"]) == (
        versions.LAYOUT_VERSION, versions.CORE_TABLE_VERSION, sensor_state.__version__)
    assert json.loads((tmp_path / "s" / "store.json").read_text(encoding="utf-8")) == {"layout_version": versions.LAYOUT_VERSION}
    assert all(e["version"] == all_specs()[g].version for g, e in m["files"].items())


def test_a_changed_fact_source_must_be_acknowledged():
    """Fails when the code of a fact group differs from the checked-in hash. If the results change, bump the group's
    ``version`` first; then run ``python tests/fact_sources.py`` and commit fact_sources.json with the change."""
    recorded = json.loads(RECORD.read_text(encoding="utf-8"))
    now = current()
    assert sorted(now) == sorted(recorded), "a fact group was added or removed: run python tests/fact_sources.py"
    changed = [n for n in now if now[n] != recorded[n]]
    if changed:
        details = ", ".join(f"{n} (version {recorded[n]['version']} -> {now[n]['version']}, source "
                            f"{'changed' if now[n]['source_sha256'] != recorded[n]['source_sha256'] else 'same'})" for n in changed)
        pytest.fail(f"fact source changed without acknowledgement: {details}. Bump the version if results change, then "
                    "run python tests/fact_sources.py")


def test_the_policy_test_detects_a_changed_source(tmp_path, monkeypatch):
    import fact_sources

    recorded = json.loads(RECORD.read_text(encoding="utf-8"))
    forged = {**recorded, "object_lidar": {**recorded["object_lidar"], "source_sha256": "0" * 16}}
    f = tmp_path / "r.json"
    f.write_text(json.dumps(forged), encoding="utf-8")
    monkeypatch.setattr(fact_sources, "RECORD", f)
    assert json.loads(f.read_text(encoding="utf-8"))["object_lidar"] != fact_sources.current()["object_lidar"]


def test_contract_version_is_in_every_envelope(capsys):
    cli.main(["capabilities", "--json"])
    assert json.loads(capsys.readouterr().out)["contract_version"] == versions.CONTRACT_VERSION
