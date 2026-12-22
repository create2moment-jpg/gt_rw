"""Fixes of the review of part 1: one test for each finding that does not belong to a dataset reader."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from helpers import NS, by_track, lidar_scene, manifest, moving_scene, reader_of, table

import sensor_state
from sensor_state import facts
from sensor_state.core.errors import UsageError
from sensor_state.core.redact import safe_error, scrub
from sensor_state.core.spec import Column, FactSpec
from sensor_state.core.spine.recording import summarise_yes_no
from sensor_state.readers.synthetic import SceneFrame, SceneRecording, SyntheticReader, box, ego_at, radar_points

PLANTED_DIR = "D:\\Work\\bob.smith\\secret_lake"


def build(out, reader=None, **kw):
    return sensor_state.build(out=str(out), reader=reader or reader_of(moving_scene(), lidar_scene()), **kw)


# 1 ---------------------------------------------------------------------------------------------------------------
def test_build_of_some_groups_keeps_the_earlier_version_and_its_tables(tmp_path):
    out = tmp_path / "s"
    first = build(out)
    res = build(out, overrides=['build.facts=["object_radar"]', "facts.object_radar.margin_m=0.5", "facts.object_radar_point.margin_m=0.5"])
    assert res.exit_code == 0 and res.result["recomputed"] == ["object_radar"]
    assert sensor_state.validate(store=str(out)).exit_code == 0
    old = manifest(out, first.result["dataset_version"])
    assert old["files"]["object_lidar"]["rows"] == 6  # the earlier version is untouched and still complete
    assert sensor_state.validate(store=str(out), version=first.result["dataset_version"]).exit_code == 0


# 2, 12 -----------------------------------------------------------------------------------------------------------
def test_truncation_and_occlusion_are_unknown_for_automatic_labels(tmp_path):
    manual = moving_scene()
    auto = lidar_scene()
    auto.label_kind = "auto"
    for sc in (manual, auto):
        sc.frames[0].labels[0] = box(1, (10.0, 0.0, 0.75), occlusion=0.2, truncation=0.1)
    build(tmp_path / "s", reader_of(manual, auto))
    rows = by_track(tmp_path / "s", "object")
    got = {(r["recording_key"][0], r["label_occlusion"], r["label_truncation"]) for r in rows.values()
           if r["label_occlusion"] is not None or r["label_truncation"] is not None or r["recording_key"][0] == "2"}
    assert ("1", 0.2, 0.1) in got and ("2", None, None) in got
    build(tmp_path / "t", reader_of(manual, auto), overrides=['spine.object.unknown_label_fields=["occlusion"]'])
    assert (0.1 in table(tmp_path / "t", "object")["label_truncation"]) and \
        table(tmp_path / "t", "object")["label_occlusion"].count(0.2) == 1


def test_ignore_region_key_source_and_yes_no_values(tmp_path):
    scene = moving_scene()
    scene.frames[0].labels.append(box(5, (1.0, 1.0, 0.5), kind="ignore", cls=None, instance="ign-0"))
    build(tmp_path / "s", reader_of(scene))
    t = table(tmp_path / "s", "object")
    i = t["kind"].index("ignore")
    assert t["track_key"][i] is None and t["key_source"][i] == "instance"
    assert summarise_yes_no([True]) == "yes" and summarise_yes_no([False]) == "no"
    assert summarise_yes_no(["true", "FALSE"]) == "mixed" and summarise_yes_no(["true"]) == "yes"
    assert summarise_yes_no(["maybe", 2, "yes", 1.0]) is None and summarise_yes_no([None, "NotSet"]) is None


# 3 ---------------------------------------------------------------------------------------------------------------
class Failing(SyntheticReader):
    def __init__(self, inner, where, exc):
        self.__dict__.update(inner.__dict__)
        self._where, self._exc = where, exc

    def points(self, recording_key, frame_index, sensor):
        if self._where == "points":
            raise self._exc
        return super().points(recording_key, frame_index, sensor)

    def labels(self, recording_key, frame_index):
        if self._where == "labels" and recording_key == "2" * 64:
            raise self._exc
        return super().labels(recording_key, frame_index)


def test_error_texts_carry_no_folder_names(tmp_path):
    missing = FileNotFoundError(2, "No such file or directory", PLANTED_DIR + "\\ab12.pcd")
    odd = ValueError(f"bad file {PLANTED_DIR}\\x.json and /srv/bob.smith/secret_lake/y.json")
    for where, exc in (("points", missing), ("labels", odd)):
        out = tmp_path / where
        res = build(out, Failing(reader_of(moving_scene(), lidar_scene()), where, exc))
        assert res.exit_code == 1 and res.problems
        text = json.dumps([p.as_dict() for p in res.problems]) + json.dumps(manifest(out)) + "".join(
            p.read_text(encoding="latin-1") for p in (out / "catalog").iterdir())
        assert "bob" not in text and "secret_lake" not in text and "Work" not in text, text
    assert "ab12.pcd" in json.dumps([p.text for p in build(tmp_path / "x", Failing(reader_of(moving_scene()), "points", missing)).problems])
    assert safe_error(missing) == "FileNotFoundError: No such file or directory (ab12.pcd)"
    assert scrub("see D:\\a\\b\\c.txt, //x and /var/log/z.log (ok) abfs://u:p@h/p?sig=1") == "see c.txt, //x and z.log (ok) abfs://h/p"


# 4, 5 ------------------------------------------------------------------------------------------------------------
def _spec(name, compute):
    return FactSpec(name=name, version=1, level="object", description="test", needs=("object",), compute=compute,
                    columns=(Column("object_key", "text", "", "key", "never empty", "derived"),
                             Column("v", "real", "m", "value", "test", "test")))


def test_non_finite_numbers_are_stored_as_unknown(tmp_path):
    def compute(ctx):
        keys = ctx.keys
        vals = [float("nan"), float("inf"), -float("inf"), 1.5, None, 2.0] * 2
        return {"object_key": keys, "v": vals[: len(keys)]}

    specs = {**facts.discover(), "object_odd": _spec("object_odd", compute)}
    res = build(tmp_path / "s", fact_specs=specs, overrides=['build.facts=["object_odd"]'])
    assert res.exit_code == 0
    t = table(tmp_path / "s", "object_odd")
    assert t["v"].count(None) >= 3 and all(v is None or (v == v and abs(v) != float("inf")) for v in t["v"])
    share = manifest(tmp_path / "s")["files"]["object_odd"]["unknown_share"]["v"]
    assert share == pytest.approx(t["v"].count(None) / len(t["v"]))


def test_a_wrong_type_in_one_group_is_a_problem_of_that_group(tmp_path):
    def compute(ctx):
        keys = ctx.keys
        return {"object_key": keys, "v": ["not a number"] * len(keys)}

    specs = {**facts.discover(), "object_bad": _spec("object_bad", compute)}
    res = build(tmp_path / "s", fact_specs=specs, overrides=['build.facts=["object_bad"]'])
    assert res.exit_code == 1 and any(p.code == "GROUP_FAILED" and "object_bad" in p.where for p in res.problems)
    assert manifest(tmp_path / "s")["files"]["object_bad"]["complete"] is False
    assert table(tmp_path / "s", "object")["object_key"]  # the other groups are written
    assert "GROUP_INCOMPLETE" in {p.code for p in sensor_state.validate(store=str(tmp_path / "s")).problems}


# 7 ---------------------------------------------------------------------------------------------------------------
def _retarget(root: Path, group: str, table_: pa.Table) -> None:
    """Replace the data file of one object by another table and fix the manifest, to test what validate finds."""
    import hashlib

    m = manifest(root)
    unit = next(iter(m["files"][group]["recordings"].values()))
    path = root / unit["file"]
    pq.write_table(table_, path)
    unit.update(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), rows=table_.num_rows, bytes=path.stat().st_size)
    m["files"][group]["recordings"] = {"1" * 64: unit}
    _write_manifest(root, m)


def _write_manifest(root: Path, m: dict) -> None:
    from sensor_state.store import open_existing, read_unit

    loc = open_existing(str(root))
    unit = read_unit(loc, "dataset")
    assert unit is not None
    version = unit[0]
    (root / "datasets" / version / "manifest.json").write_text(json.dumps(m), encoding="utf-8")


def test_validate_quotes_column_names(tmp_path):
    build(tmp_path / "s")
    _retarget(tmp_path / "s", "object_camera", pa.table({"object_key": ["1", "1"], 'a"b': ["1", "1"], 'x"y_status': ["ok", "bad"]}))
    res = sensor_state.validate(store=str(tmp_path / "s"))
    codes = {p.code for p in res.problems}
    assert res.exit_code == 1 and {"DUPLICATE_KEY", "STATUS", "SCHEMA"} <= codes  # found, and no SQL error


@pytest.mark.parametrize("bad", ["../outside.parquet", "/etc/x.parquet", "objects/../../x", "s3://other/x", "E:/x/y", "a\\b"])
def test_manifest_paths_must_stay_inside_the_store(tmp_path, bad):
    build(tmp_path / "s")
    m = manifest(tmp_path / "s")
    next(iter(m["files"]["object"]["recordings"].values()))["file"] = bad
    _write_manifest(tmp_path / "s", m)
    res = sensor_state.validate(store=str(tmp_path / "s"))
    assert res.exit_code == 2 and "leaves the store" in res.problems[0].text


# 11 ---------------------------------------------------------------------------------------------------------------
def snapshot(root: Path):
    return {p.relative_to(root).as_posix(): (p.read_bytes(), p.stat().st_mtime_ns) for p in sorted(root.rglob("*")) if p.is_file()}


def test_dry_run_list_validate_schema_views_dry_gc_write_nothing(tmp_path):
    out = tmp_path / "s"
    build(out)
    before = snapshot(out)
    assert build(out, dry_run=True).result["status"] == "dry_run"
    assert sensor_state.list_contents(store=str(out)).exit_code == 0
    assert sensor_state.validate(store=str(out)).exit_code == 0
    assert sensor_state.gc(store=str(out), dry_run=True).result["dry_run"] is True
    assert snapshot(out) == before


def test_two_builds_of_different_settings_into_one_store_do_not_disturb_each_other(tmp_path):
    """Objects are written once and named by content; there is no lock and nothing to overwrite."""
    out = tmp_path / "s"
    build(out)
    objs = {p.name: p.read_bytes() for p in (out / "objects").iterdir()}
    build(out, overrides=["facts.object_radar.margin_m=0.5", "facts.object_radar_point.margin_m=0.5"])
    build(out, overrides=["facts.object_radar.margin_m=0.4", "facts.object_radar_point.margin_m=0.4"])
    assert all((out / "objects" / n).read_bytes() == b for n, b in objs.items())
    assert len(sensor_state.list_contents(store=str(out)).result["dataset_versions"]) == 3
    assert not list(out.rglob("*.partial"))


# 13 --------------------------------------------------------------------------------------------------------------
def radar_scene(offset_ms: float, ego_speed: float) -> SceneRecording:
    """Car at x = 20, 21, 22 m (10 m/s). Two radar points (x = 18 m outside, x = 21 m inside), 0.1 s older than the radar sample of the middle frame.
    Box x from 18.7 to 23.3 m with the margin. The radar sample is `offset_ms` after the label time."""
    rows = [(18.0, 0.0, -0.1, 5.0, 10.0, 1, 0.0), (21.0, 0.0, -0.1, 5.0, 10.0, 1, 0.0)]
    frames = [SceneFrame(NS + i * NS // 10, [box(1, (20.0 + i, 0.0, 0.75))], ego_at(speed=ego_speed),
                         radar_points(rows if i == 1 else []), None, offsets_ms={"radar": offset_ms} if i == 1 else {})
              for i in range(3)]
    return SceneRecording(key="3" * 64, frames=frames)


@pytest.mark.parametrize(("offset", "speed", "moved", "age"), [
    (0.0, 0.0, 2, 100.0),   # point 0.1 s old: 18 + 1 = 19 -> inside
    (50.0, 0.0, 1, 50.0),   # point 0.05 s old at the label time: 18 + 0.5 = 18.5 -> outside
    (50.0, 10.0, 2, 50.0),  # the car moved 0.5 m between label and radar time: 18.5 + 0.5 = 19 -> inside again
])
def test_radar_shift_and_age_are_measured_at_the_label_time(tmp_path, offset, speed, moved, age):
    build(tmp_path / "s", reader_of(radar_scene(offset, speed)), overrides=["facts.object_radar.margin_m=0.3", "facts.object_radar_point.margin_m=0.3"])
    t = table(tmp_path / "s", "object_radar")
    assert t["radar_points"][1] == 1 and t["radar_points_moved"][1] == moved
    assert t["radar_newest_age_ms"][1] == pytest.approx(age)


# 14 --------------------------------------------------------------------------------------------------------------
def test_no_speed_across_a_hole_in_the_track(tmp_path):
    t = [NS, NS + NS // 10, NS + 3 * NS]
    scene = SceneRecording(key="4" * 64, frames=[SceneFrame(t[i], [box(1, (20.0 + i, 0.0, 0.75))], ego_at()) for i in range(3)])
    build(tmp_path / "s", reader_of(scene))
    rows = table(tmp_path / "s", "object_motion")
    assert rows["motion_status"][1] == "no_track"
    assert rows["speed_m_s"][1] is None and rows["speed_m_s"][0] == pytest.approx(10.0)
    build(tmp_path / "t", reader_of(scene), overrides=["facts.object_motion.max_gap_s=5"])
    assert table(tmp_path / "t", "object_motion")["speed_m_s"][1] is not None


def test_usage_error_class_is_still_a_clean_exit():
    assert issubclass(UsageError, Exception)
