"""The Loomy reader as a plug-in: registration, settings, label set and clock, fingerprints, review findings 8, 9 and 10."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, cast

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import sensor_state
from helpers import PLUGIN
from sensor_state import plugins, readers

from sensor_state_loomy import PROFILES, READER, Params
from sensor_state_loomy.catalog import Catalog
from sensor_state_loomy.reader import LoomyReader


def bare(rows=None, cat=None, **kw) -> LoomyReader:
    """A reader without a data folder: only the parts a test sets."""
    r = LoomyReader.__new__(LoomyReader)
    r._issues = {}
    r._rows = rows or []
    r._cat = cat or cast(Catalog, SimpleNamespace(fingerprint=lambda: "tables-1"))
    r._label_stream, r._task, r._split = kw.get("label_stream", "label_stream_a"), kw.get("task", "task_a"), "train"
    r._dataset_name = kw.get("dataset_name") or f"{r._task}_{r._split}"
    return r


# -- plug-in registration ----------------------------------------------------------------------------------------------
def test_the_reader_is_only_there_when_the_plugin_is_enabled():
    assert "loomy" not in sensor_state.capabilities().result["readers"] or PLUGIN in plugins.loaded()
    cap = sensor_state.capabilities(plugins=[PLUGIN]).result
    assert cap["readers"]["loomy"] == READER.version and PLUGIN in cap["plugins"]["loaded"] and not cap["plugins"]["failed"]
    assert "loomy" in PROFILES and "loomy" in sensor_state.show_config(plugins=[PLUGIN]).result["profiles"]
    assert READER.plugin_api == (1, 1) and "loomy" in readers.discover()


def test_a_wrong_data_folder_is_a_clean_usage_error(tmp_path):
    res = sensor_state.build(out=str(tmp_path / "s"), reader="loomy", data=str(tmp_path), plugins=[PLUGIN])
    assert res.exit_code == 2 and "cannot open the data" in res.problems[0].text and str(tmp_path.name) not in res.problems[0].text
    assert not (tmp_path / "s").exists()


# -- settings: label stream, task, dataset name ---------------------------------------------------------------------------
def test_reader_settings_are_in_the_config_and_have_no_gt_task_hard_coded():
    values = sensor_state.show_config(plugins=[PLUGIN]).result["values"]["reader.loomy"]
    assert set(values) == {"split", "catalog_name", "catalog_version", "label_stream", "task", "dataset_name", "lake_dir", "path_map"} == set(Params.__dataclass_fields__)
    other = sensor_state.show_config(plugins=[PLUGIN], overrides=["reader.loomy.task=other_task"]).result["values"]
    assert other["reader.loomy"]["task"] == "other_task"


def test_a_recording_counts_as_labelled_only_when_the_task_of_the_stream_owns_it():
    def row(key, tasks, stream="label_dyo"):
        return {"split_hash": key * 64, "streams_info": {stream: {}}, **({} if tasks is None else {"tasks": tasks})}
    rows = [row("a", ["dyo", "occ"]), row("b", ["occ"]), row("c", None), row("d", ["dyo_ground_truth"], "label_dyo_ground_truth"), row("e", ["dyo"], "label_dyo_ground_truth")]
    got = bare(cat=cast(Catalog, SimpleNamespace(recordings=lambda: rows))).labelled_recordings()
    assert got == {"label_dyo": ["a" * 64, "c" * 64], "label_dyo_ground_truth": ["d" * 64]}   # "c": a dataset without the list of tasks


def test_dataset_name_label_set_and_frame_clock_follow_the_settings():
    rows = [{"split_hash": "a" * 64, "streams_info": {"label_stream_a": {"processor_hash": "deadbeefcafe"}}}]
    info = bare(rows).describe()
    assert info.name == "task_a_train" and info.frame_clock == "label_stream_a"
    assert info.label_set == "label_stream_a:deadbeef"
    assert bare(rows, dataset_name="my_name", label_stream="label_stream_b").describe().name == "my_name"
    mixed = [*rows, {"split_hash": "b" * 64, "streams_info": {"label_stream_a": {"processor_hash": "0123456789"}}}]
    assert bare(mixed).describe().label_set == "label_stream_a:mixed"
    assert bare(rows).describe().label_set != bare([{**rows[0], "streams_info": {"label_stream_a": {"processor_hash": "ffff0000"}}}]).describe().label_set


def test_the_task_setting_picks_the_label_kind_of_a_recording():
    rows = [{"split_hash": "a" * 64, "intervals": [{"task": "task_a", "task_info": "manual"}, {"task": "other", "task_info": "auto"}]}]
    assert bare(rows).recordings()[0].label_kind == "manual"
    assert bare(rows, task="other").recordings()[0].label_kind == "auto"
    assert bare(rows, task="none").recordings()[0].label_kind is None


# -- finding 8: boxes that cannot be placed or are tiny are counted, once per frame ---------------------------------------
def _box(**kw):
    base = {"iso_vehicle_T_iso_box": {"internal_matrix": [[1, 0, 0, 5], [0, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1]]},
            "dimensions": [4.0, 2.0, 1.5], "label": "car", "per_sequence_track_id": 3, "instance_id": "i-1"}
    return {**base, **kw}


def test_boxes_without_matrix_or_dimensions_are_left_out_and_tiny_sizes_are_raised_and_both_are_reported():
    r = bare()
    doc = {"common_world_annotation_object": {"boxes3d": [_box(), _box(iso_vehicle_T_iso_box=None), _box(dimensions=None),
                                                            _box(dimensions=[0.0, 2.0, 1.5], per_sequence_track_id=4)],
                                              "ignore_regions": [_box(), _box(dimensions=[])]}}
    out = r._boxes(doc, "r1", 0)
    assert len(out) == 3 and [b.kind for b in out].count("ignore") == 1
    assert min(min(b.size) for b in out) == pytest.approx(0.05)
    assert dict(r.data_issues("r1")) == {"LABELS_LEFT_OUT": "3 label(s) have no position matrix or no dimensions and are not in the tables",
                                         "LABEL_SIZE_RAISED": "1 label(s) have a side shorter than 0.05 m; it was set to 0.05 m"}
    r._boxes(doc, "r1", 0)  # reading the same frame again does not count twice
    assert "3 label(s)" in dict(r.data_issues("r1"))["LABELS_LEFT_OUT"]
    r._boxes({"common_world_annotation_object": {"boxes3d": [_box()]}}, "r1", 1)
    assert r.data_issues("r2") == [] and "3 label(s)" in dict(r.data_issues("r1"))["LABELS_LEFT_OUT"]


# -- finding 9: track id 0 is a track, not "no track" -------------------------------------------------------------------------
@pytest.mark.parametrize(("tid", "expected"), [(0, 0), (7, 7), (None, None)])
def test_track_id_zero_is_kept(tid, expected):
    b = LoomyReader._box(_box(per_sequence_track_id=tid), "object", 0)
    assert b is not None and b.track_id == expected and (b.track_id is None) == (tid is None)


# -- finding 10: new table versions change the fingerprints ------------------------------------------------------------------------
def _delta_table(root, files):
    log = root / "_delta_log"
    log.mkdir(parents=True, exist_ok=True)
    for i, (name, values) in enumerate(files):
        pq.write_table(pa.table({"v": values}), root / name)
        lines: list[dict[str, Any]] = [{"protocol": {"minReaderVersion": 1}}, {"metaData": {"partitionColumns": [], "schemaString": json.dumps({"fields": []})}}] if i == 0 else []
        lines.append({"add": {"path": name, "partitionValues": {}, "size": 10 + i, "modificationTime": 1000 + i}})
        (log / f"{i:020d}.json").write_text("\n".join(json.dumps(x) for x in lines), encoding="utf-8")


def test_catalog_fingerprint_changes_with_a_new_delta_commit_and_the_recording_fingerprint_follows(tmp_path):
    t = tmp_path / "recording_x_" / "t"
    cat = Catalog.__new__(Catalog)
    cat._tables = {("recording", "x", "0" * 64): t}
    _delta_table(t, [("a.parquet", [1])])
    first = cat.fingerprint()
    assert cat.fingerprint() == first
    _delta_table(t, [("a.parquet", [1]), ("b.parquet", [2])])  # a corrected-labels commit
    assert cat.fingerprint() != first
    r = bare(cat=cat)
    assert r.describe().version != "" and r.describe().name == "task_a_train"
    v = r.describe().version
    _delta_table(t, [("a.parquet", [1]), ("b.parquet", [2]), ("c.parquet", [3])])
    assert r.describe().version != v


def _at(x, **kw):
    return _box(iso_vehicle_T_iso_box={"internal_matrix": [[1, 0, 0, x], [0, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1]]}, **kw)


def test_labels_that_share_an_id_are_kept_with_ids_of_their_own_and_an_exact_copy_counts_once():
    r = bare()
    doc = {"common_world_annotation_object": {"boxes3d": [_at(5), _at(5, instance_id="i-2"), _at(9), _at(12, per_sequence_track_id=8)],
                                              "ignore_regions": [_at(20), _at(21), _at(22)]}}
    out = r._boxes(doc, "r1", 0)
    assert [(b.kind, b.center[0], b.track_id) for b in out] == [("object", 5, 3), ("object", 9, None), ("object", 12, 8),
                                                                ("ignore", 20, 3), ("ignore", 21, None), ("ignore", 22, None)]
    assert [b.instance_id for b in out if b.track_id is None] == ["3#2", "3#2", "3#3"]
    names = [(b.kind, b.track_id if b.track_id is not None else b.instance_id) for b in out]
    assert len(set(names)) == len(names)          # what the object key is made of
    issues = dict(r.data_issues("r1"))
    assert issues["LABEL_TWICE"].startswith("1 label(s)") and issues["LABEL_ID_SHARED"].startswith("3 label(s)")
