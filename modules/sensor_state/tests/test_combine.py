"""`combine` and `build --append` (DR-25): the union of versions is one new manifest over shared files, equal to a build
of everything at once, in every order, with nothing recomputed."""

from __future__ import annotations

import json

import duckdb
from helpers import manifest, numbered_scene, reader_of, table, tree

import sensor_state
from sensor_state import cli
from sensor_state.contract import check, schema
from sensor_state.readers.synthetic import SyntheticReader


def build(out, *scenes, **kw):
    res = sensor_state.build(out=str(out), reader=reader_of(*scenes), **kw)
    assert res.exit_code == 0, res.problems
    return res.result["dataset_version"]


def tables(out, version, groups=("object", "object_motion", "object_path", "object_radar", "object_lidar", "object_camera", "object_visibility", "object_history")):
    return {g: table(out, g, version) for g in groups}


def test_combine_equals_one_build_of_everything_in_any_order(tmp_path):
    a, b = build(tmp_path / "s", numbered_scene("1"), numbered_scene("2")), build(tmp_path / "s", numbered_scene("3"), numbered_scene("4"))
    full = build(tmp_path / "full", numbered_scene("1"), numbered_scene("2"), numbered_scene("3"), numbered_scene("4"))
    before = tree(tmp_path / "s")
    res = sensor_state.combine(store=str(tmp_path / "s"), versions=[a, b])
    assert res.exit_code == 0 and res.result["status"] == "combined" and res.result["recordings"] == 4
    ab = res.result["dataset_version"]
    assert ab == full  # the id a build of all four at once would get
    assert tables(tmp_path / "s", ab) == tables(tmp_path / "full", full)
    after = tree(tmp_path / "s")
    assert {p for p in after if p.startswith("s/objects/")} == {p for p in before if p.startswith("s/objects/")}  # no file written
    m = manifest(tmp_path / "s", ab)
    assert m["combined_from"] == sorted([a, b]) and m["recordings"]["n"] == 4
    again = sensor_state.combine(store=str(tmp_path / "s"), versions=[b, a])  # other order: same version, nothing new
    assert again.result["status"] == "nothing_to_do" and again.result["dataset_version"] == ab
    assert sensor_state.validate(store=str(tmp_path / "s"), version=ab).exit_code == 0
    assert sensor_state.gc(store=str(tmp_path / "s"), dry_run=True).result["unused"] == []  # the sources keep their files


def test_list_shows_recordings_and_sources(tmp_path):
    a, b = build(tmp_path / "s", numbered_scene("1")), build(tmp_path / "s", numbered_scene("2"))
    ab = sensor_state.combine(store=str(tmp_path / "s"), versions=[a, b]).result["dataset_version"]
    lines = {v["id"]: v for v in sensor_state.list_contents(store=str(tmp_path / "s")).result["dataset_versions"]}
    assert (lines[a]["recordings"], lines[b]["recordings"], lines[ab]["recordings"]) == (1, 1, 2)
    assert lines[ab]["combined_from"] == sorted([a, b]) and lines[a]["combined_from"] == []


def test_a_recording_in_both_is_taken_once(tmp_path):
    a, b = build(tmp_path / "s", numbered_scene("1"), numbered_scene("2")), build(tmp_path / "s", numbered_scene("2"), numbered_scene("3"))
    ab = sensor_state.combine(store=str(tmp_path / "s"), versions=[a, b]).result["dataset_version"]
    keys = table(tmp_path / "s", "object", ab)["object_key"]
    assert len(keys) == len(set(keys)) and len(set(table(tmp_path / "s", "object", ab)["recording_key"])) == 3


def test_refuses_what_is_not_alike_and_names_the_difference(tmp_path):
    a = build(tmp_path / "s", numbered_scene("1"))
    b = build(tmp_path / "s", numbered_scene("2"), overrides=["facts.object_radar.margin_m=0.5", "facts.object_radar_point.margin_m=0.5"])
    res = sensor_state.combine(store=str(tmp_path / "s"), versions=[a, b])
    assert res.exit_code == 2 and "params of fact group 'object_radar'" in res.problems[0].text and "--set facts.object_radar" in res.problems[0].text
    c = build(tmp_path / "s", numbered_scene("3"), overrides=['build.facts=["object_radar"]'])
    res = sensor_state.combine(store=str(tmp_path / "s"), versions=[a, c])
    assert res.exit_code == 2 and "fact group 'frame_camera'" in res.problems[0].text and "same full list of fact groups" in res.problems[0].text
    other = SyntheticReader([numbered_scene("5")], label_set="other_labels")
    e = sensor_state.build(out=str(tmp_path / "s"), reader=other).result["dataset_version"]
    res = sensor_state.combine(store=str(tmp_path / "s"), versions=[a, e])
    assert res.exit_code == 2 and "label_set" in res.problems[0].text


def test_corrected_recording_needs_prefer(tmp_path):
    a, b = build(tmp_path / "s", numbered_scene("1"), numbered_scene("2")), build(tmp_path / "s", numbered_scene("1", shift=1.0), numbered_scene("3"))
    res = sensor_state.combine(store=str(tmp_path / "s"), versions=[a, b])
    assert res.exit_code == 2 and "1111111111" in res.problems[0].text and "--prefer" in res.problems[0].text
    ok = sensor_state.combine(store=str(tmp_path / "s"), versions=[a, b], prefer=b)
    assert ok.exit_code == 0
    both = ok.result["dataset_version"]
    objs = table(tmp_path / "s", "object", both)
    assert 21.0 in objs["x_m"] and len(objs["object_key"]) == len(set(objs["object_key"]))  # the corrected box, once
    assert sensor_state.combine(store=str(tmp_path / "s"), versions=[a, b], prefer="nope").exit_code == 2


class _Failing(SyntheticReader):
    def fingerprint(self, recording_key):
        if recording_key == "2" * 64:
            raise OSError("cannot read")
        return super().fingerprint(recording_key)


def test_failed_recordings_are_carried_over_and_repaired_by_the_other_version(tmp_path):
    s = tmp_path / "s"
    a = sensor_state.build(out=str(s), reader=_Failing([numbered_scene("1"), numbered_scene("2")])).result["dataset_version"]
    b = sensor_state.build(out=str(s), reader=_Failing([numbered_scene("2"), numbered_scene("3")])).result["dataset_version"]
    assert manifest(s, a)["skipped_recordings"] == ["2" * 64]
    both_fail = sensor_state.combine(store=str(s), versions=[a, b])
    full = sensor_state.build(out=str(tmp_path / "f"), reader=_Failing([numbered_scene("1"), numbered_scene("2"), numbered_scene("3")])).result["dataset_version"]
    assert both_fail.result["dataset_version"] == full  # even the failure is the same as in one build
    m, mf = manifest(s, full), manifest(tmp_path / "f", full)
    assert m["skipped_recordings"] == ["2" * 64] and m["files"]["object"]["failed_recordings"] == ["2" * 64]
    assert m["files"]["object"]["unknown_share"] == mf["files"]["object"]["unknown_share"]
    assert {p["code"] for p in m["problems"]} == {p["code"] for p in mf["problems"]}
    c = sensor_state.build(out=str(s), reader=reader_of(numbered_scene("2"))).result["dataset_version"]  # the repaired recording
    fixed = sensor_state.combine(store=str(s), versions=[a, b, c])
    assert fixed.exit_code == 0 and manifest(s, fixed.result["dataset_version"])["skipped_recordings"] == []
    assert manifest(s, fixed.result["dataset_version"])["files"]["object"]["complete"] is True


def test_from_store_copies_missing_files_checks_hashes_and_survives_a_stop(tmp_path, monkeypatch):
    mine, theirs = tmp_path / "mine", tmp_path / "theirs"
    a, b = build(mine, numbered_scene("1"), numbered_scene("2")), build(theirs, numbered_scene("3"), numbered_scene("4"))
    full = build(tmp_path / "full", numbered_scene("1"), numbered_scene("2"), numbered_scene("3"), numbered_scene("4"))
    from sensor_state.store.store import FsStore

    real = FsStore.commit

    def stop(self, *args, **kw):
        raise KeyboardInterrupt

    monkeypatch.setattr(FsStore, "commit", stop)
    res = sensor_state.combine(store=str(mine), versions=[a, b], from_store=str(theirs))
    assert res.exit_code == 4  # stopped after the files were copied, before the manifest
    monkeypatch.setattr(FsStore, "commit", real)
    assert [v["id"] for v in sensor_state.list_contents(store=str(mine)).result["dataset_versions"]] == [a]  # nothing visible
    done = sensor_state.combine(store=str(mine), versions=[a, b], from_store=str(theirs))
    assert done.exit_code == 0 and done.result["copied_files"] == 0  # the second run continues: nothing copied twice
    assert done.result["dataset_version"] == full and tables(mine, full) == tables(tmp_path / "full", full)
    assert sensor_state.validate(store=str(mine), version=full).exit_code == 0


def test_damaged_source_file_is_refused_and_nothing_becomes_visible(tmp_path):
    mine, theirs = tmp_path / "mine", tmp_path / "theirs"
    a, b = build(mine, numbered_scene("1")), build(theirs, numbered_scene("3"))
    victim = theirs / manifest(theirs, b)["files"]["object_lidar"]["recordings"]["3" * 64]["file"]
    data = bytearray(victim.read_bytes())
    data[len(data) // 2] ^= 0xFF  # same size, other content
    victim.write_bytes(bytes(data))
    res = sensor_state.combine(store=str(mine), versions=[a, b], from_store=str(theirs))
    assert res.exit_code == 2 and "damaged" in res.problems[0].text
    assert [v["id"] for v in sensor_state.list_contents(store=str(mine)).result["dataset_versions"]] == [a]
    assert not (mine / victim.relative_to(theirs)).exists()  # the bad copy was removed, so it is not "finished" either


def test_views_over_a_combined_version_work_in_duckdb(tmp_path):
    a, b = build(tmp_path / "s", numbered_scene("1")), build(tmp_path / "s", numbered_scene("2"))
    ab = sensor_state.combine(store=str(tmp_path / "s"), versions=[a, b]).result["dataset_version"]
    res = sensor_state.views(store=str(tmp_path / "s"), version=ab)
    con = duckdb.connect()
    for stmt in res.result["statements"].values():
        con.execute(stmt)
    assert con.sql("SELECT count(*) FROM object").fetchall()[0][0] == len(table(tmp_path / "s", "object", ab)["object_key"]) == 6


def test_build_append_adds_to_the_latest_version(tmp_path):
    s = tmp_path / "s"
    first = sensor_state.build(out=str(s), reader=reader_of(numbered_scene("1"), numbered_scene("2")), append="latest")
    assert first.result["append"]["status"] == "nothing_to_append_to"  # nothing to append to: an ordinary build
    second = sensor_state.build(out=str(s), reader=reader_of(numbered_scene("3"), numbered_scene("4")), append="latest")
    full = build(tmp_path / "full", numbered_scene("1"), numbered_scene("2"), numbered_scene("3"), numbered_scene("4"))
    assert second.exit_code == 0 and second.result["dataset_version"] == full and second.result["built_version"] != full
    third = sensor_state.build(out=str(s), reader=reader_of(numbered_scene("5")), append=second.result["dataset_version"])
    assert third.result["append"]["recordings"] == 5
    bad = sensor_state.build(out=str(s), reader=reader_of(numbered_scene("6")), append="0" * 32)
    assert bad.exit_code == 2 and "no such dataset version" in bad.problems[0].text


def test_cli_combine_matches_the_contract(tmp_path, capsys):
    a, b = build(tmp_path / "s", numbered_scene("1")), build(tmp_path / "s", numbered_scene("2"))
    code = cli.main(["combine", "--store", str(tmp_path / "s"), "--versions", a, b, "--json"])
    env = json.loads(capsys.readouterr().out)
    assert code == 0 and env["command"] == "combine" and check(env["result"], schema("combine")) == []
    assert cli.main(["combine", "--store", str(tmp_path / "s"), "--versions", a, "x" * 32, "--json"]) == 2
    capsys.readouterr()
    cli.main(["capabilities", "--json"])
    assert "combine" in json.loads(capsys.readouterr().out)["result"]["commands"]
