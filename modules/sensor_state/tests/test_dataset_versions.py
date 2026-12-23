"""`versions`: which dataset versions hold other data, and what changed between two, with counts made by hand."""

from __future__ import annotations

import dataclasses
import json
import time

from helpers import NS

import sensor_state
from sensor_state import cli, facts
from sensor_state.contract import check, schema
from sensor_state.readers.synthetic import SceneFrame, SceneRecording, SyntheticReader, box, ego_at

GROUPS = ['build.facts=["object_motion", "recording_sensors"]']


def scene(key: str, *labels, kind: str = "manual", speed: float = 0.0, day: str = "Day") -> SceneRecording:
    return SceneRecording(key=key * 64, label_kind=kind, fields={"time_of_day": [day]},
                          frames=[SceneFrame(NS + i * NS // 2, list(labels), ego_at(speed=speed)) for i in range(2)])


def build(out, *scenes, name="d", **kw):
    res = sensor_state.build(out=str(out), reader=SyntheticReader(list(scenes), name=name), overrides=GROUPS, **kw)
    assert res.exit_code == 0, res.problems
    return res.result["dataset_version"]


def changes(out, *ids):
    res = sensor_state.versions(store=str(out), compare=ids)
    assert res.exit_code == 0, res.problems
    assert check(res.result, schema("versions")) == []
    return res.result["changes"]


CAR, FAR = box(1, (20.0, 0.0, 0.75)), box(2, (40.0, 5.0, 0.75))


def test_labels_new_gone_moved_renumbered_and_too_little_to_matter(tmp_path):
    a = build(tmp_path, scene("1", CAR, FAR), scene("2", CAR), scene("3", CAR), scene("4", CAR, FAR), scene("5", CAR), scene("6", CAR))
    b = build(tmp_path, scene("1", box(1, (20.0, 0.5, 0.75)), box(3, (60.0, 0.0, 0.75))),  # moved 0.5 m, FAR gone, another one new
              scene("2", box(1, (20.05, 0.0, 0.75))),  # 5 cm
              scene("3", box(9, (20.0, 0.0, 0.75))),  # the same car with another number
              scene("4", CAR, FAR), scene("5", CAR, day="Night"), scene("7", CAR))
    c = changes(tmp_path, a, b)
    assert c["sequences"] == {"new": 1, "gone": 1, "changed": 4, "same": 1, "not_compared": 0}
    (_, car), = c["labels"].items()  # two frames each, so everything counts twice
    assert car == {"new": 2, "gone": 2, "moved": 2, "class_changed": 0, "renumbered": 2, "slightly": 2, "before": 10, "after": 10}
    assert c["same_labels"] == 1 and c["not_compared"] == []
    text = "\n".join(c["words"])
    assert "Sequences: 1 new, 1 gone, 4 changed, 1 the same." in text and "2 new, 2 gone, 2 moved, 2 with another track number (10 before, 10 now)" in text
    assert not any(k * 12 in json.dumps(c) for k in "1234567")  # no name of a sequence
    back = changes(tmp_path, b, a)
    assert back["sequences"]["new"] == 1 and next(iter(back["labels"].values()))["moved"] == 2


def test_label_kind_class_and_heading(tmp_path):
    turned = dataclasses.replace(CAR, yaw_rad=3.13)
    a = build(tmp_path, scene("1", CAR, kind="auto"), scene("2", dataclasses.replace(CAR, yaw_rad=-3.13)), scene("3", CAR))
    b = build(tmp_path, scene("1", CAR), scene("2", turned), scene("3", dataclasses.replace(CAR, label_class="Truck")))
    c = changes(tmp_path, a, b)
    assert c["label_kinds"] == [{"before": "auto", "after": "manual", "sequences": 1}] and "1 sequence went from auto to manual labels." in c["words"]
    assert c["labels"]["Truck"]["class_changed"] == 2 and sum(v["moved"] for v in c["labels"].values()) == 0  # -179.3 to 179.3 degrees is 1.3 degrees
    assert sum(v["slightly"] for v in c["labels"].values()) == 2


def test_builds_with_the_same_data_are_one_version(tmp_path):
    part = build(tmp_path, scene("1", CAR))
    full = build(tmp_path, scene("1", CAR), scene("2", CAR))
    rows = sensor_state.versions(store=str(tmp_path)).result
    assert check(rows, schema("versions")) == []
    (v,) = rows["versions"]
    assert v["id"] == full and set(v["ids"]) == {part, full} and v["sequences"] == 2
    assert sensor_state.versions(store=str(tmp_path), compare=()).exit_code == 2  # nothing to compare
    new = build(tmp_path, scene("1", CAR), scene("2", FAR))
    assert [v["id"] for v in sensor_state.versions(store=str(tmp_path)).result["versions"]] == [new, full]
    assert changes(tmp_path)["sequences"] == {"new": 0, "gone": 0, "changed": 1, "same": 1, "not_compared": 0}  # none named: the two newest


def test_another_version_of_a_fact_group_is_said_and_is_no_change(tmp_path):
    a = build(tmp_path, scene("1", CAR), scene("2", CAR))
    specs = facts.discover()
    specs["object_motion"] = dataclasses.replace(specs["object_motion"], version=99)
    b = build(tmp_path, scene("1", CAR), scene("2", FAR), fact_specs=specs)
    c = changes(tmp_path, a, b)
    assert c["sequences"]["changed"] == 1 and c["sequences"]["same"] == 1 and c["not_compared"] == ["object_motion"]
    assert any("object_motion" in w and "another way" in w for w in c["words"])


def _numbered(store, ident, number, split="test"):
    """Give a dataset version the number and split of a catalogued dataset (the synthetic reader has none)."""
    p = store / "datasets" / ident / "manifest.json"
    m = json.loads(p.read_text(encoding="utf-8"))
    m["reader"]["params"] = {"catalog_name": "set", "catalog_version": number, "split": split}
    p.write_text(json.dumps(m), encoding="utf-8")


def test_the_same_data_under_a_new_number_is_not_other_data(tmp_path):
    part = build(tmp_path, scene("1", CAR))
    one = build(tmp_path, scene("1", CAR), scene("2", CAR))
    two = build(tmp_path, scene("1", CAR), scene("2", CAR), name="again")
    for ident, number in ((part, 1), (one, 1), (two, 2)):
        _numbered(tmp_path, ident, number)
    (v,) = sensor_state.versions(store=str(tmp_path)).result["versions"]
    assert v["id"] == two and v["number"] == 2 and set(v["ids"]) == {part, one, two}
    three = build(tmp_path, scene("1", CAR), name="third")  # fewer sequences under a new number: that is a change
    _numbered(tmp_path, three, 3)
    assert [x["number"] for x in sensor_state.versions(store=str(tmp_path)).result["versions"]] == [3, 2]


def test_only_versions_of_one_name_and_split_are_compared(tmp_path):
    a = build(tmp_path, scene("1", CAR))
    b = build(tmp_path, scene("1", FAR))
    c = build(tmp_path, scene("3", CAR))
    for ident, split in ((a, "test"), (b, "test"), (c, "val")):
        _numbered(tmp_path, ident, 1, split)
    got = changes(tmp_path)  # the newest, val, has no older version: the two of test
    assert (got["old"]["id"], got["new"]["id"]) == (a, b)
    res = sensor_state.versions(store=str(tmp_path), compare=(a, c))
    assert res.exit_code == 2 and "not versions of one dataset" in res.problems[0].text


def test_a_complete_version_is_made_the_newest_again(tmp_path):
    class Broken(SyntheticReader):
        def frames(self, recording_key):
            raise OSError("not there now")

    good = build(tmp_path, scene("1", CAR))
    objects = sorted(p.name for p in (tmp_path / "objects").iterdir())
    for p in (tmp_path / "objects").iterdir():
        p.rename(tmp_path / p.name)
    bad = sensor_state.build(out=str(tmp_path), reader=Broken([scene("1", CAR)], name="d"), overrides=GROUPS)
    assert bad.exit_code == 1
    for n in objects:
        (tmp_path / "objects").mkdir(exist_ok=True)
        (tmp_path / n).rename(tmp_path / "objects" / n)
    kw = {"out": str(tmp_path), "reader": SyntheticReader([scene("1", CAR)], name="d"), "overrides": GROUPS}
    res = sensor_state.build(**kw).result
    assert res["status"] == "nothing_to_do" and res["made_newest"] and check(res, schema("build")) == []
    rows = sensor_state.list_contents(store=str(tmp_path)).result["dataset_versions"]
    assert [r["id"] for r in rows] == [bad.result["dataset_version"], good]  # each once
    assert "made_newest" not in sensor_state.build(**kw).result


def test_command_line_and_wrong_names(tmp_path, capsys):
    a = build(tmp_path, scene("1", CAR))
    b = build(tmp_path, scene("1", FAR))
    assert cli.main(["versions", "--store", str(tmp_path)]) == 0 and "Versions with different data: 2" in capsys.readouterr().out
    assert cli.main(["versions", "--store", str(tmp_path), "--changes", a[:8], b[:8]]) == 0 and "Sequences: 0 new" in capsys.readouterr().out
    assert cli.main(["versions", "--store", str(tmp_path), "--changes", a]) == 2
    assert cli.main(["versions", "--store", str(tmp_path), "--changes", a, "nope"]) == 2


def test_many_sequences_that_all_changed_take_seconds(tmp_path):
    keys = [f"{i:064x}" for i in range(40)]

    def many(shift):
        labels = [box(n, (10.0 + n, shift, 0.75)) for n in range(20)]
        return [dataclasses.replace(scene("0", *labels), key=k) for k in keys]

    a, b = build(tmp_path, *many(0.0)), build(tmp_path, *many(1.0))
    t0 = time.perf_counter()
    c = changes(tmp_path, a, b)
    seconds = time.perf_counter() - t0
    assert c["sequences"]["changed"] == 40 and next(iter(c["labels"].values()))["moved"] == 40 * 2 * 20 and seconds < 20  # 350: 7 s here
