"""Build behaviour: no-op, one group recomputed, interrupted builds, failures, duplicates, versions."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
from helpers import lidar_scene, moving_scene, reader_of, table

import sensor_state
from sensor_state import facts
from sensor_state.core.errors import Result
from sensor_state.readers.synthetic import SceneFrame, SceneRecording, SyntheticReader, box

ALL = ["recording", "frame", "object", "track", "object_motion", "object_radar", "object_lidar", "object_camera",
       "object_history"]


def scenes():
    return [moving_scene(), lidar_scene()]


def build(out: Path, reader=None, **kw) -> Result:
    return sensor_state.build(out=str(out), reader=reader or reader_of(*scenes()), **kw)


def snapshot(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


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


def test_first_build_writes_manifest_and_tables(tmp_path):
    res = build(tmp_path / "s")
    assert res.exit_code == 0 and res.result["status"] == "built"
    m = json.loads((tmp_path / "s" / "manifest.json").read_text())
    assert m["schema_version"] == "1.0" and sorted(m["files"]) == sorted(ALL)
    assert m["files"]["object"]["rows"] == 6 and m["config_hash"] == res.result["config_hash"]
    assert m["files"]["object_motion"]["unknown_share"]["direction"] == 1.0
    assert "entered_ego_lane_s" in m["files"]["object_motion"]["not_computed_columns"]
    assert m["reader"]["name"] == "synthetic" and "path" not in json.dumps(m["config"]).lower()
    assert not (tmp_path / "s.building").exists()
    assert sensor_state.validate(store=str(tmp_path / "s")).exit_code == 0


def test_second_identical_build_does_nothing(tmp_path):
    build(tmp_path / "s")
    before = snapshot(tmp_path / "s")
    mtimes = {p: p.stat().st_mtime_ns for p in (tmp_path / "s").rglob("*") if p.is_file()}
    res = build(tmp_path / "s")
    assert res.result["status"] == "nothing_to_do" and res.result["recomputed"] == []
    assert snapshot(tmp_path / "s") == before
    assert {p: p.stat().st_mtime_ns for p in (tmp_path / "s").rglob("*") if p.is_file()} == mtimes


def test_version_bump_of_one_group_recomputes_only_that_group(tmp_path):
    build(tmp_path / "s")
    before = snapshot(tmp_path / "s")
    specs = facts.discover()
    specs["object_lidar"] = dataclasses.replace(specs["object_lidar"], version=2)
    res = build(tmp_path / "s", fact_specs=specs)
    assert res.result["recomputed"] == ["object_lidar"]
    assert sorted(res.result["reused"]) == sorted(set(ALL) - {"object_lidar"})
    after = snapshot(tmp_path / "s")
    assert all(before[f"facts/{g}.parquet"] == after[f"facts/{g}.parquet"] for g in ALL if g != "object_lidar")
    assert json.loads((tmp_path / "s" / "manifest.json").read_text())["files"]["object_lidar"]["group_version"] == 2


def test_changed_parameter_recomputes_the_group_and_those_that_need_it(tmp_path):
    build(tmp_path / "s")
    res = build(tmp_path / "s", overrides=["facts.object_radar.margin_m=0.5"])
    assert res.result["recomputed"] == ["object_radar"]
    res = build(tmp_path / "s", overrides=["facts.object_radar.margin_m=0.5", "facts.object.light_values=[\"On\"]"])
    assert set(res.result["recomputed"]) == {"object", "object_motion", "object_radar", "object_lidar", "object_camera",
                                             "object_history"}


def test_partial_rebuild_equals_a_fresh_build(tmp_path):
    """object_radar needs the stored object_motion: the result must equal a build from scratch."""
    build(tmp_path / "a")
    build(tmp_path / "a", overrides=["facts.object_radar.margin_m=0.05"])
    build(tmp_path / "b", overrides=["facts.object_radar.margin_m=0.05"])
    assert table(tmp_path / "a", "object_radar") == table(tmp_path / "b", "object_radar")


def test_interrupt_on_first_build_leaves_nothing_that_looks_complete(tmp_path):
    out = tmp_path / "s"
    res = build(out, Interrupting(reader_of(*scenes()), 2, KeyboardInterrupt()))
    assert res.exit_code == 4 and res.problems[0].code == "STOPPED"
    assert not (out / "manifest.json").exists() and not (tmp_path / "s.building").exists()
    if out.exists():
        assert sensor_state.validate(store=str(out)).problems[0].code == "UNFINISHED_STORE"
    assert build(out).exit_code == 0  # can be continued by running again


def test_interrupt_of_a_rebuild_keeps_the_old_store(tmp_path):
    out = tmp_path / "s"
    build(out)
    before = snapshot(out)
    specs = facts.discover()
    specs["object_lidar"] = dataclasses.replace(specs["object_lidar"], version=2)
    res = build(out, Interrupting(reader_of(*scenes()), 2, KeyboardInterrupt()), fact_specs=specs)
    assert res.exit_code == 4 and snapshot(out) == before


def test_crash_while_writing_keeps_the_old_store(tmp_path, monkeypatch):
    out = tmp_path / "s"
    build(out)
    before = snapshot(out)

    def crash(self, manifest):
        raise OSError("disk full")

    monkeypatch.setattr("sensor_state.store.parquet_store._Session.commit", crash)
    res = build(out, overrides=["facts.object_radar.margin_m=0.5"])
    assert res.exit_code == 4 and res.problems[0].code == "FAILED"
    assert snapshot(out) == before and not (tmp_path / "s.building").exists()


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
    m = json.loads((tmp_path / "s" / "manifest.json").read_text())
    assert m["skipped_recordings"] == ["2" * 64]
    assert table(tmp_path / "s", "recording")["recording_key"] == ["1" * 64]
    assert m["files"]["object_radar"]["complete"] is False
    assert build(tmp_path / "s", broken).exit_code == 1  # incomplete groups are tried again, and still fail the same way


def test_failing_group_is_reported_and_dependants_are_skipped(tmp_path):
    specs = facts.discover()

    def boom(data, inputs, params):
        raise ZeroDivisionError("x")

    specs["object_motion"] = dataclasses.replace(specs["object_motion"], compute=boom)
    res = build(tmp_path / "s", fact_specs=specs)
    assert res.exit_code == 1
    codes = {p.code for p in res.problems}
    assert {"GROUP_FAILED", "SKIPPED", "GROUP_INCOMPLETE"} <= codes
    assert table(tmp_path / "s", "object_lidar")["object_key"]  # independent groups are done
    assert table(tmp_path / "s", "object_radar")["object_key"] == []


def test_duplicate_recording_key_stops_the_build(tmp_path):
    a, b = moving_scene(), moving_scene()
    res = build(tmp_path / "s", reader_of(a, b))
    assert res.exit_code == 2 and res.problems[0].code == "DUPLICATE_KEY"
    assert not (tmp_path / "s").exists() and not (tmp_path / "s.building").exists()


def test_duplicate_object_key_stops_the_build(tmp_path):
    f = SceneFrame(10**9, [box(7, (10, 0, 0.7)), box(7, (20, 0, 0.7))])
    res = build(tmp_path / "s", reader_of(SceneRecording(key="9" * 64, frames=[f])))
    assert res.exit_code == 2 and res.problems[0].code == "DUPLICATE_KEY"
    assert not (tmp_path / "s").exists()


def test_unknown_big_version_in_store_stops_with_exit_3(tmp_path):
    build(tmp_path / "s")
    p = tmp_path / "s" / "manifest.json"
    m = json.loads(p.read_text())
    m["schema_version"] = "2.0"
    p.write_text(json.dumps(m))
    before = snapshot(tmp_path / "s")
    assert build(tmp_path / "s").exit_code == 3
    assert snapshot(tmp_path / "s") == before
    assert sensor_state.validate(store=str(tmp_path / "s")).exit_code == 3


def test_newer_small_version_is_accepted(tmp_path):
    build(tmp_path / "s")
    p = tmp_path / "s" / "manifest.json"
    m = json.loads(p.read_text())
    m["schema_version"] = "1.7"
    p.write_text(json.dumps(m))
    assert sensor_state.validate(store=str(tmp_path / "s")).exit_code == 0


def test_validate_finds_damage(tmp_path):
    build(tmp_path / "s")
    f = tmp_path / "s" / "facts" / "object_lidar.parquet"
    f.write_bytes(f.read_bytes()[:-5])
    res = sensor_state.validate(store=str(tmp_path / "s"))
    assert res.exit_code == 1 and res.problems[0].code == "HASH_MISMATCH"
    (tmp_path / "s" / "manifest.json").unlink()
    assert sensor_state.validate(store=str(tmp_path / "s")).problems[0].code == "UNFINISHED_STORE"


def test_damaged_file_is_recomputed(tmp_path):
    build(tmp_path / "s")
    f = tmp_path / "s" / "facts" / "object_lidar.parquet"
    f.write_bytes(b"junk")
    res = build(tmp_path / "s")
    assert res.result["recomputed"] == ["object_lidar"]
    assert sensor_state.validate(store=str(tmp_path / "s")).exit_code == 0


@pytest.mark.parametrize("bad", [["facts.nope.x=1"], ["build.reader=1"]])
def test_bad_config_is_exit_2_and_writes_nothing(tmp_path, bad):
    res = build(tmp_path / "s", overrides=bad)
    assert res.exit_code == 2 and not (tmp_path / "s").exists()


def test_dry_run_shows_the_plan_and_changes_nothing(tmp_path):
    out = tmp_path / "s"
    res = build(out, dry_run=True)
    assert res.exit_code == 0 and res.result["status"] == "dry_run" and res.result["recordings"] == 2
    assert not out.exists() and not (tmp_path / "s.building").exists()
    groups = {g["name"]: g for g in res.result["groups"]}
    assert all(g["action"] == "compute" and g["reason"] == "not in the store yet" for g in groups.values())
    assert groups["object"]["estimated_rows"] == 6 and groups["frame"]["estimated_rows"] == 4
    assert groups["recording"]["estimated_rows"] == 2 and groups["track"]["estimated_rows"] == 3 == len(table(build_ref(tmp_path), "track")["track_key"])

    build(out)
    before = snapshot(out)
    stamps = {p: p.stat().st_mtime_ns for p in out.rglob("*") if p.is_file()}
    same = build(out, dry_run=True)
    assert {g["action"] for g in same.result["groups"]} == {"up_to_date"}
    specs = facts.discover()
    specs["object_lidar"] = dataclasses.replace(specs["object_lidar"], version=2)
    bumped = build(out, dry_run=True, fact_specs=specs, overrides=["facts.object_radar.margin_m=0.5"])
    why = {g["name"]: g["reason"] for g in bumped.result["groups"] if g["action"] == "compute"}
    assert why == {"object_lidar": "group version changed (1 -> 2)", "object_radar": "parameters changed: margin_m"}
    assert snapshot(out) == before and {p: p.stat().st_mtime_ns for p in out.rglob("*") if p.is_file()} == stamps


def build_ref(tmp_path: Path) -> Path:
    build(tmp_path / "ref")
    return tmp_path / "ref"
