"""Build behaviour on the object store: no-op, one group recomputed, stop and resume, failures, versions, workers."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
from helpers import lidar_scene, manifest, moving_scene, reader_of, table, tree

import sensor_state
from sensor_state import facts
from sensor_state.core import spine
from sensor_state.core.errors import Result
from sensor_state.readers.synthetic import SceneFrame, SceneRecording, SyntheticReader, box

ALL = ["recording", "frame", "object", "track", "frame_scene", "object_motion", "object_path", "object_radar", "object_radar_point", "frame_radar", "recording_sensors",
       "object_lidar", "object_camera", "object_camera_part", "frame_camera", "object_visibility", "object_history"]  # in the order of the build


def scenes():
    return [moving_scene(), lidar_scene()]


def build(out: Path, reader=None, **kw) -> Result:
    return sensor_state.build(out=str(out), reader=reader or reader_of(*scenes()), **kw)


def specs_with(**changes):
    out = {**facts.discover()}
    for name, change in changes.items():
        out[name] = dataclasses.replace(out[name], **change)
    return out


def objects(root: Path) -> set[str]:
    return {p.name for p in (root / "objects").iterdir()}


class Interrupting(SyntheticReader):
    """Raises on the n-th call of frames() to imitate a stop (Ctrl-C) or a crash in the middle of a build."""

    def __init__(self, inner: SyntheticReader, at: int, exc: BaseException) -> None:
        self.__dict__.update(inner.__dict__)
        self._at, self._exc, self._n = at, exc, 0

    def frames(self, recording_key):
        self._n += 1
        if self._n == self._at:
            raise self._exc
        return super().frames(recording_key)


def test_first_build_writes_objects_manifest_and_catalog(tmp_path):
    out = tmp_path / "s"
    res = build(out)
    assert res.exit_code == 0 and res.result["status"] == "built"
    m = manifest(out)
    assert m["layout_version"] == "2.0" and sorted(m["files"]) == sorted(ALL)
    assert m["files"]["object"]["rows"] == 6 and m["config_hash"] == res.result["config_hash"]
    assert m["dataset_version"] == res.result["dataset_version"]
    assert set(m["files"]["object"]["recordings"]) == {"1" * 64, "2" * 64}
    assert m["files"]["object_path"]["unknown_share"]["direction"] == 1.0
    assert m["files"]["object_motion"]["not_computed_columns"] == [] and m["files"]["object_path"]["not_computed_columns"] == []
    assert m["reader"]["name"] == "synthetic" and m["store"]["format"] == "parquet"
    assert "path" not in json.dumps(m["config"]).lower().replace("object_path", "")  # no folder or file path in the stored settings
    assert not (out / "facts").exists() and (out / "store.json").exists() and len(list((out / "catalog").iterdir())) == 1
    # one object per (group, recording), each with its small "finished" file
    assert len([n for n in objects(out) if n.endswith(".parquet")]) == len(ALL) * 2
    assert sensor_state.validate(store=str(out)).exit_code == 0


def test_second_identical_build_does_nothing_and_writes_nothing(tmp_path):
    out = tmp_path / "s"
    build(out)
    before = tree(out)
    stamps = {p: p.stat().st_mtime_ns for p in out.rglob("*") if p.is_file()}
    res = build(out)
    assert res.result["status"] == "nothing_to_do" and res.result["recomputed"] == []
    assert tree(out) == before and {p: p.stat().st_mtime_ns for p in out.rglob("*") if p.is_file()} == stamps


def test_version_bump_of_one_group_recomputes_only_that_group(tmp_path):
    out = tmp_path / "s"
    first = build(out)
    before = objects(out)
    res = build(out, fact_specs=specs_with(object_lidar={"version": 2}))
    assert res.result["recomputed"] == ["object_lidar", "object_visibility", "object_history"]
    assert sorted(res.result["reused"]) == sorted(set(ALL) - {"object_lidar", "object_history", "object_visibility"})
    new = objects(out) - before
    assert len(new) == 12  # lidar and history, two recordings, a data file and a small file each
    assert before <= objects(out)  # nothing was deleted or rewritten
    assert manifest(out)["files"]["object_lidar"]["version"] == 2
    old = manifest(out, first.result["dataset_version"])  # the earlier version is still there and still valid
    assert old["files"]["object_lidar"]["version"] == 1
    assert sensor_state.validate(store=str(out), version=first.result["dataset_version"]).exit_code == 0


def test_changed_parameter_recomputes_the_group_and_those_that_need_it(tmp_path):
    build(tmp_path / "s")
    res = build(tmp_path / "s", overrides=["facts.object_radar.margin_m=0.5", "facts.object_radar_point.margin_m=0.5"])
    assert res.result["recomputed"] == ["object_radar", "object_radar_point", "object_visibility", "object_history"]
    res = build(tmp_path / "s", overrides=["facts.object_radar.margin_m=0.5", "facts.object_radar_point.margin_m=0.5", 'spine.object.light_values=["On"]'])
    assert set(res.result["recomputed"]) == {"object", "object_motion", "object_path", "object_radar", "object_lidar",
                                             "object_camera", "object_history", "object_visibility", "object_radar_point", "object_camera_part"}


def test_a_lane_rule_recomputes_only_the_path_group(tmp_path):
    """object_radar needs the speed, not the lane: changing the lane width computes object_path and nothing else."""
    build(tmp_path / "s")
    res = build(tmp_path / "s", overrides=["facts.object_path.lane_width_m=3.0"])
    assert res.result["recomputed"] == ["object_path"]
    assert sorted(res.result["reused"]) == sorted(set(ALL) - {"object_path"})
    res = build(tmp_path / "s", overrides=["facts.object_path.lane_width_m=3.0", "facts.object_motion.max_gap_s=1.0"])
    assert res.result["recomputed"] == ["object_motion", "object_path", "object_radar", "object_radar_point", "object_visibility", "object_history"]


def test_partial_rebuild_equals_a_fresh_build(tmp_path):
    build(tmp_path / "a")
    build(tmp_path / "a", overrides=["facts.object_radar.margin_m=0.05", "facts.object_radar_point.margin_m=0.05"])
    build(tmp_path / "b", overrides=["facts.object_radar.margin_m=0.05", "facts.object_radar_point.margin_m=0.05"])
    assert table(tmp_path / "a", "object_radar") == table(tmp_path / "b", "object_radar")
    assert manifest(tmp_path / "a")["dataset_version"] == manifest(tmp_path / "b")["dataset_version"]


def test_build_of_some_groups_makes_a_new_version_and_keeps_the_earlier_one(tmp_path):
    out = tmp_path / "s"
    first = build(out)
    res = build(out, overrides=['build.facts=["object_radar"]'])
    assert res.exit_code == 0 and res.result["status"] == "built" and res.result["recomputed"] == []
    assert sorted(manifest(out)["files"]) == ["frame", "object", "object_motion", "object_radar", "recording", "track"]
    assert sorted(manifest(out, first.result["dataset_version"])["files"]) == sorted(ALL)
    assert len(sensor_state.list_contents(store=str(out)).result["dataset_versions"]) == 2


def test_one_added_recording_computes_only_that_recording(tmp_path):
    out = tmp_path / "s"
    build(out, reader_of(moving_scene()))
    seen = []
    res = build(out, reader_of(*scenes()), progress=seen.append)
    assert [e["computed"] for e in seen] == [[], ALL] and res.result["status"] == "built"
    assert len(table(out, "object")["object_key"]) == 6
    assert build(out, reader_of(*scenes())).result["status"] == "nothing_to_do"


def test_a_changed_recording_recomputes_only_that_recording(tmp_path):
    out = tmp_path / "s"
    build(out)
    changed = lidar_scene()
    changed.frames[0].labels[0] = box(1, (10.5, 0.0, 0.75))
    seen = []
    build(out, reader_of(moving_scene(), changed), progress=seen.append)
    assert [e["computed"] == [] for e in seen] == [True, False]


def test_stopped_build_continues_where_it_stopped_and_gives_the_same_result(tmp_path):
    for exc in (KeyboardInterrupt(), OSError("disk gone")):
        out = tmp_path / type(exc).__name__
        res = build(out, Interrupting(reader_of(*scenes()), 2, exc))  # the second recording is not reached
        if isinstance(exc, KeyboardInterrupt):
            assert res.exit_code == 4 and not (out / "catalog").exists()  # stopped: nothing is visible
        else:
            assert res.exit_code == 1  # a recording that cannot be read is reported; the version is marked incomplete
        done = objects(out)
        assert done  # the first recording's objects are kept
        seen = []
        res = build(out, progress=seen.append)
        assert res.exit_code == 0 and next(e["computed"] for e in seen) == []  # not computed again
        assert done <= objects(out)
        build(tmp_path / ("fresh" + type(exc).__name__))
        assert manifest(out)["dataset_version"] == manifest(tmp_path / ("fresh" + type(exc).__name__))["dataset_version"]
        for g in ALL:
            assert table(out, g) == table(tmp_path / ("fresh" + type(exc).__name__), g)
        assert sensor_state.validate(store=str(out)).exit_code == 0


def test_crash_before_the_manifest_leaves_no_visible_version_and_resumes(tmp_path, monkeypatch):
    out = tmp_path / "s"
    build(out)
    first = tree(out)

    def crash(self, kind, unit_id, manifest_, summary):
        raise OSError("disk full")

    monkeypatch.setattr("sensor_state.store.store.FsStore.commit", crash)
    res = build(out, overrides=["facts.object_radar.margin_m=0.5", "facts.object_radar_point.margin_m=0.5"])
    assert res.exit_code == 4 and res.problems[0].code == "FAILED"
    monkeypatch.undo()
    assert {k: v for k, v in tree(out).items() if k in first} == first  # nothing written before was changed
    assert manifest(out)["files"]["object_radar"]["params"]["margin_m"] == 0.3  # the old version is still the newest
    res = build(out, overrides=["facts.object_radar.margin_m=0.5", "facts.object_radar_point.margin_m=0.5"])
    assert res.exit_code == 0 and res.result["recomputed"] == []  # the objects were finished before the crash
    assert manifest(out)["files"]["object_radar"]["params"]["margin_m"] == 0.5


def test_failing_recording_is_reported_and_does_not_stop_the_rest(tmp_path):
    class Broken(SyntheticReader):
        def labels(self, recording_key, frame_index):
            if recording_key == "2" * 64:
                raise ValueError("bad label file")
            return super().labels(recording_key, frame_index)

    broken = Broken(reader_of(*scenes())._list)
    res = build(tmp_path / "s", broken)
    assert res.exit_code == 1
    assert next(p.code for p in res.problems) == "LOAD_FAILED" and "2" * 12 in res.problems[0].where
    m = manifest(tmp_path / "s")
    assert m["skipped_recordings"] == ["2" * 64]
    assert table(tmp_path / "s", "recording")["recording_key"] == ["1" * 64]
    assert m["files"]["object_radar"]["complete"] is False
    assert build(tmp_path / "s", broken).exit_code == 1  # incomplete groups are tried again, and still fail the same way


def test_failing_group_is_reported_and_dependants_are_skipped(tmp_path):
    def boom(ctx):
        raise ZeroDivisionError("x")

    res = build(tmp_path / "s", fact_specs=specs_with(object_motion={"compute": boom}))
    assert res.exit_code == 1
    codes = {p.code for p in res.problems}
    assert {"GROUP_FAILED", "SKIPPED", "GROUP_INCOMPLETE"} <= codes
    assert table(tmp_path / "s", "object_lidar")["object_key"]  # independent groups are done
    assert table(tmp_path / "s", "object_radar")["object_key"] == []


def test_duplicate_recording_key_stops_the_build(tmp_path):
    res = build(tmp_path / "s", reader_of(moving_scene(), moving_scene()))
    assert res.exit_code == 2 and res.problems[0].code == "DUPLICATE_KEY"
    assert not (tmp_path / "s").exists()


def test_duplicate_object_key_stops_the_build(tmp_path):
    f = SceneFrame(10**9, [box(7, (10, 0, 0.7)), box(7, (20, 0, 0.7))])
    res = build(tmp_path / "s", reader_of(SceneRecording(key="9" * 64, frames=[f])))
    assert res.exit_code == 2 and res.problems[0].code == "DUPLICATE_KEY"
    assert not (tmp_path / "s" / "catalog").exists()


def test_a_store_of_part_1_or_of_another_layout_is_refused_with_exit_3(tmp_path):
    old = tmp_path / "old"
    old.mkdir()
    (old / "manifest.json").write_text(json.dumps({"schema_version": "1.1", "files": {}}), encoding="utf-8")
    for call in (lambda: build(old), lambda: sensor_state.validate(store=str(old)),
                 lambda: sensor_state.list_contents(store=str(old))):
        res = call()
        assert res.exit_code == 3 and "build it again" in res.problems[0].text, res.problems
    assert {p.name for p in old.iterdir()} == {"manifest.json"}  # nothing changed
    build(tmp_path / "s")
    (tmp_path / "s" / "store.json").write_text(json.dumps({"layout_version": "3.0"}), encoding="utf-8")
    assert sensor_state.validate(store=str(tmp_path / "s")).exit_code == 3
    (tmp_path / "s" / "store.json").write_text(json.dumps({"layout_version": "2.7"}), encoding="utf-8")
    assert sensor_state.validate(store=str(tmp_path / "s")).exit_code == 0  # a newer minor step is read


def test_validate_finds_damage(tmp_path):
    build(tmp_path / "s")
    f = tmp_path / "s" / manifest(tmp_path / "s")["files"]["object_lidar"]["recordings"]["2" * 64]["file"]
    f.write_bytes(f.read_bytes()[:-5])
    res = sensor_state.validate(store=str(tmp_path / "s"))
    assert res.exit_code == 1 and res.problems[0].code == "HASH_MISMATCH"
    for c in (tmp_path / "s" / "catalog").iterdir():
        c.unlink()
    assert sensor_state.validate(store=str(tmp_path / "s")).problems[0].code == "UNFINISHED_STORE"


def test_damaged_object_is_computed_again(tmp_path):
    build(tmp_path / "s")
    f = tmp_path / "s" / manifest(tmp_path / "s")["files"]["object_lidar"]["recordings"]["2" * 64]["file"]
    f.write_bytes(b"junk")
    res = build(tmp_path / "s")
    assert res.result["recomputed"] == ["object_lidar"]
    assert sensor_state.validate(store=str(tmp_path / "s")).exit_code == 0


@pytest.mark.parametrize("bad", [["facts.nope.x=1"], ["build.reader=1"], ["build.facts=[]"], ['build.facts=["nope"]']])
def test_bad_config_is_exit_2_and_writes_nothing(tmp_path, bad):
    res = build(tmp_path / "s", overrides=bad)
    assert res.exit_code == 2 and not (tmp_path / "s").exists()


def test_dry_run_shows_the_plan_and_changes_nothing(tmp_path):
    out = tmp_path / "s"
    res = build(out, dry_run=True)
    assert res.exit_code == 0 and res.result["status"] == "dry_run" and res.result["recordings"] == 2
    assert not out.exists()
    groups = {g["name"]: g for g in res.result["groups"]}
    assert all(g["action"] == "compute" and g["reason"] == "not in the store yet" for g in groups.values())
    assert groups["object"]["estimated_rows"] == 6 and groups["frame"]["estimated_rows"] == 4
    assert groups["recording"]["estimated_rows"] == 2 and groups["track"]["estimated_rows"] == 3

    build(out)
    before = tree(out)
    stamps = {p: p.stat().st_mtime_ns for p in out.rglob("*") if p.is_file()}
    same = build(out, dry_run=True)
    assert {g["action"] for g in same.result["groups"]} == {"up_to_date"}
    bumped = build(out, dry_run=True, fact_specs=specs_with(object_lidar={"version": 2}),
                   overrides=["facts.object_radar.margin_m=0.5", "facts.object_radar_point.margin_m=0.5"])
    why = {g["name"]: g["reason"] for g in bumped.result["groups"] if g["action"] == "compute"}
    assert why == {"object_lidar": "group version changed (1 -> 2)", "object_radar": "parameters changed: margin_m", "object_radar_point": "parameters changed: margin_m",
                   "object_visibility": "needs object_lidar, object_radar, which is computed again",
                   "object_history": "needs object_radar, object_lidar, object_visibility, which is computed again"}
    assert tree(out) == before and {p: p.stat().st_mtime_ns for p in out.rglob("*") if p.is_file()} == stamps


def test_same_result_with_one_and_four_workers(tmp_path):
    one = sensor_state.build(out=str(tmp_path / "a"), reader="synthetic", data="basic")
    four = sensor_state.build(out=str(tmp_path / "b"), reader="synthetic", data="basic", overrides=["build.workers=4"])
    assert one.exit_code == four.exit_code == 0 and four.result["workers"] == 4
    assert one.result["dataset_version"] == four.result["dataset_version"]
    for g in ALL:
        assert table(tmp_path / "a", g) == table(tmp_path / "b", g)
    assert sorted(objects(tmp_path / "a")) == sorted(objects(tmp_path / "b"))
    bad = build(tmp_path / "c", overrides=["build.workers=2"])
    assert bad.exit_code == 2 and "workers" in bad.problems[0].text


def test_each_sensor_is_decoded_once_per_frame_and_only_for_groups_that_declare_it(tmp_path):
    calls = []

    class Counting(SyntheticReader):
        def points(self, recording_key, frame_index, sensor):
            calls.append((recording_key, frame_index, sensor))
            return super().points(recording_key, frame_index, sensor)

    def second(ctx):
        n = len(ctx.keys)
        for fi in range(len(ctx.recording.frames)):
            ctx.recording.points(fi, "radar")
        return {"object_key": ctx.keys, "n": [1] * n}

    from sensor_state.core.spec import Column, FactSpec

    extra = FactSpec(name="object_radar2", version=1, level="object", description="t", needs=("object",), compute=second,
                     sensors=("radar",), columns=(Column("object_key", "text", "", "k", "never", "derived"),
                                                  Column("n", "int", "", "n", "never", "test")))
    inner = reader_of(moving_scene())
    res = build(tmp_path / "s", Counting(inner._list), fact_specs={**facts.discover(), "object_radar2": extra},
                overrides=['build.facts=["object_radar", "object_radar2"]'])
    assert res.exit_code == 0
    radar = [c for c in calls if c[2] == "radar"]
    assert len(radar) == len(set(radar)) == 3  # two groups read it, the reader decoded each frame once
    assert not [c for c in calls if c[2] == "lidar"]  # no selected group declares lidar


def test_a_group_cannot_read_a_sensor_it_does_not_declare(tmp_path):
    def sneaky(ctx):
        ctx.recording.points(0, "radar")
        return {"object_key": ctx.keys, "n": [1] * len(ctx.keys)}

    from sensor_state.core.spec import Column, FactSpec

    extra = FactSpec(name="object_sneaky", version=1, level="object", description="t", needs=("object",), compute=sneaky,
                     columns=(Column("object_key", "text", "", "k", "never", "derived"), Column("n", "int", "", "n", "never", "t")))
    res = build(tmp_path / "s", fact_specs={**facts.discover(), "object_sneaky": extra},
                overrides=['build.facts=["object_sneaky"]'])
    assert res.exit_code == 1 and any(p.code == "GROUP_FAILED" and "declares sensors" in p.text for p in res.problems)


def test_spine_groups_come_from_the_core():
    assert set(spine.SPECS) == {"recording", "frame", "object", "track"} and all(s.spine for s in spine.SPECS.values())
