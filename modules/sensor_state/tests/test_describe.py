"""The description of a store (README.txt): facts from small hand-made stores, no path in the text, a foreign README is kept."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from sensor_state.core.errors import UsageError
from sensor_state.store import describe as D


def unit(root: Path, kind: str, ident: str, n: int, manifest: dict, stamp: str) -> None:
    folder = {"dataset": "datasets", "run": "runs", "match": "matches"}[kind]
    (root / folder / ident).mkdir(parents=True, exist_ok=True)
    (root / folder / ident / "manifest.json").write_text(json.dumps({"layout_version": "2.0", "kind": kind, **manifest}))
    (root / "catalog").mkdir(exist_ok=True)
    (root / "catalog" / f"20261222T{stamp}000000Z-{kind}-{ident}.json").write_text(json.dumps({"kind": kind, "id": ident}))


def table(prefix: str, sizes: list[int], rows: int = 10) -> dict:
    return {"recordings": {f"rec{i}": {"file": f"objects/{prefix}{i}.parquet", "bytes": b, "rows": rows} for i, b in enumerate(sizes)}, "rows": rows * len(sizes),
            "complete": True}


def make_store(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "store.json").write_text(json.dumps({"layout_version": "2.0"}))
    unit(root, "dataset", "d" * 32, 0, {"dataset_name": "train_set", "label_set": "labels:mixed", "created_utc": "2026-12-05T10:00:00+00:00",
                                         "recordings": {"n": 3}, "files": {"frame": table("f", [100, 200, 300]), "object": table("o", [1000, 2000, 3000])}}, "100000")
    unit(root, "dataset", "e" * 32, 0, {"dataset_name": "train_set", "created_utc": "2026-12-20T10:00:00+00:00", "recordings": {"n": 3},
                                         "failed_recordings": ["x"], "files": {"frame": table("g", [10, 10, 10])}}, "110000")
    pred = {"prediction": table("p", [5, 5]), "prediction_frame": table("q", [1, 1])}
    ck = "ab" * 32
    base = {"config_name": "config_a", "checkpoint_sha256": ck, "run_family_id": "fam1", "limits": {"score_min": 0.05, "max_boxes": 224}}
    unit(root, "run", "r1" + "0" * 30, 0, {**base, "run_name": "night", "created_utc": "2026-12-06T10:00:00+00:00", "recordings": {"n": 1},
                                           "appended_from": [], "files": {"prediction": table("p", [5]), "prediction_frame": table("q", [1])}}, "120000")
    unit(root, "run", "r2" + "0" * 30, 0, {**base, "run_name": "night", "created_utc": "2026-12-07T10:00:00+00:00", "recordings": {"n": 2},
                                           "appended_from": ["r1" + "0" * 30], "files": pred}, "120001")
    unit(root, "run", "r3" + "0" * 30, 0, {"run_name": "SYNTH", "source_kind": "synthetic", "created_utc": "2026-12-08T10:00:00+00:00", "run_family_id": "fam2",
                                           "recordings": {"n": 3}, "appended_from": [], "files": {"prediction": table("s", [7, 7, 7])}}, "120002")
    unit(root, "match", "m" * 32, 0, {"run_id": "r2" + "0" * 30, "dataset_version": "d" * 32, "recordings": {"n": 1}, "matcher": {"name": "greedy"},
                                     "rules": {"strict": {}}, "created_utc": "2026-12-09T10:00:00+00:00", "files": {"match": table("m", [50])}}, "130000")
    (root / "objects").mkdir(exist_ok=True)


@pytest.fixture
def store(tmp_path: Path) -> Path:
    make_store(tmp_path / "my_results")
    return tmp_path / "my_results"


def test_contents_sizes_equal_the_manifest_sums_and_chains_show_their_newest_import_only(store):
    doc = D.contents(str(store))
    assert [f["bytes"] for f in doc["scene_facts"]] == [6600, 30]
    assert doc["sizes"] == {"scene_facts": 6630, "model_boxes": 5 + 5 + 1 + 1 + 21, "matching": 50}   # the shared files of a chain count once
    by = {m["name"]: m for m in doc["models"]}
    assert set(by) == {"config_a + checkpoint abababab", "SYNTH"}                                        # "night" says nothing: config + checkpoint
    imports = by["config_a + checkpoint abababab"]["imports"]
    assert [i["short"] for i in imports] == ["r2000000"] and imports[0]["bytes"] == 12
    assert imports[0]["ready"] == {"matching": "mmmmmmmm", "scene_facts": "dddddddd", "sequences": 1}
    assert by["SYNTH"]["imports"][0]["ready"] is None and by["SYNTH"]["imports"][0]["synthetic"]


def test_newest_and_newest_complete_are_marked_apart(store):
    flags = [(f["short"], f["newest"], f["newest_complete"], f["complete"]) for f in D.contents(str(store))["scene_facts"]]
    assert flags == [("dddddddd", False, True, True), ("eeeeeeee", True, False, False)]
    text = D.render_text(D.contents(str(store)))
    assert "[newest]" in text and "[newest complete (used by the tool)]" in text and "NOT COMPLETE" in text


def test_text_has_no_path_no_sequence_list_and_says_not_recorded(store):
    text = D.render_text(D.contents(str(store)))
    assert str(store.parent) not in text and store.parent.as_posix() not in text and "rec0" not in text and "objects/p0" not in text
    assert text.isascii() and text.startswith(D.FIRST_LINE)
    assert "config: not recorded, checkpoint: not recorded" in text and "what changed: not recorded" in text
    assert "NOT READY to compare" in text and "ready to compare: 1 of 2 sequences (matching mmmmmmmm on facts dddddddd)" in text
    assert "my_results.night" in text and "one results store" in text


def test_a_store_with_nothing_yet_and_a_store_that_does_not_exist(tmp_path):
    (tmp_path / "empty").mkdir()
    doc = D.contents(str(tmp_path / "empty"))
    assert doc["scene_facts"] == doc["models"] == doc["matching"] == []
    assert "none yet" in D.render_text(doc)
    with pytest.raises(UsageError):
        D.contents(str(tmp_path / "missing"))


def test_a_unit_that_cannot_be_read_is_counted_not_fatal(store):
    (store / "runs" / ("r3" + "0" * 30) / "manifest.json").write_text("{half")
    doc = D.contents(str(store))
    assert doc["unreadable"] == 1 and [m["name"] for m in doc["models"]] == ["config_a + checkpoint abababab"]
    assert "could not be read just now" in D.render_text(doc)


def test_write_is_atomic_unique_and_repeatable(store, monkeypatch):
    seen: list[str] = []
    real = os.replace
    monkeypatch.setattr(os, "replace", lambda a, b: (seen.append(Path(a).name), real(a, b))[1])
    assert D.write_readme(str(store)) == "written" and D.write_readme(str(store)) == "written"
    assert (store / "README.txt").read_text(encoding="utf-8").startswith(D.FIRST_LINE)
    assert len(seen) == 2 and seen[0] != seen[1] and all(n.startswith("README.txt.") for n in seen)
    assert sorted(p.name for p in store.glob("README*")) == ["README.txt"]                               # no temporary file is left


def test_a_readme_that_is_not_ours_is_kept(store):
    (store / "README.txt").write_text("my own notes\n", encoding="utf-8")
    assert D.write_readme(str(store)) == "kept"
    assert (store / "README.txt").read_text(encoding="utf-8") == "my own notes\n"


def test_a_failed_write_leaves_no_temporary_file(store, monkeypatch):
    def boom(a, b):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="disk full"):
        D.write_readme(str(store))
    assert sorted(p.name for p in store.iterdir() if p.name.startswith("README")) == []


def test_run_as_a_module_prints_or_writes(store, capsys):
    assert D.main([str(store)]) == 0
    assert capsys.readouterr().out.startswith(D.FIRST_LINE)
    assert D.main([str(store), "--write"]) == 0
    assert json.loads(capsys.readouterr().out) == {"readme": "written"}
    assert D.main([str(store.parent / "nope")]) == 2


def test_an_import_that_grew_is_ready_with_the_matching_of_the_step_before_it(store):
    unit(store, "run", "r4" + "0" * 30, 0, {"run_name": "night", "config_name": "config_a", "checkpoint_sha256": "ab" * 32, "run_family_id": "fam1",
                                           "created_utc": "2026-12-10T10:00:00+00:00", "recordings": {"n": 3}, "appended_from": ["r2" + "0" * 30],
                                           "files": {"prediction": table("p", [5, 5, 5])}}, "140000")
    got = D.contents(str(store))["models"][0]["imports"]
    assert [(i["short"], i["sequences"], i["ready"]["sequences"]) for i in got] == [("r4000000", 3, 1)]
    assert "ready to compare: 1 of 3 sequences" in D.render_text(D.contents(str(store)))


def test_a_matching_on_older_scene_facts_does_not_make_an_import_ready_and_shared_files_count_once(store):
    unit(store, "dataset", "f" * 32, 0, {"dataset_name": "train_set", "created_utc": "2026-12-21T10:00:00+00:00", "recordings": {"n": 3},
                                         "files": {"frame": table("f", [100, 200, 300])}}, "150000")
    doc = D.contents(str(store))
    assert all(i["ready"] is None for m in doc["models"] for i in m["imports"])
    assert doc["sizes"]["scene_facts"] == 6630 and doc["scene_facts"][-1]["newest_complete"]


def test_one_item_by_the_start_of_its_id(store):
    doc = D.contents(str(store))
    assert D.item(doc, "r2")["kind"] == "import" and D.item(doc, "r2")["config"] == "config_a"
    assert D.item(doc, "dddddddd")["kind"] == "scene facts" and D.item(doc, "mmmm")["kind"] == "matching"
    for bad in ("r", "zz", ""):
        with pytest.raises(UsageError):
            D.item(doc, bad)


def test_a_note_of_the_reader_is_not_incomplete_and_a_failed_recording_of_a_group_is(store):
    for n, extra in enumerate(({"problems": [{"code": "LABELS_LEFT_OUT"}]}, {"files": {"frame": {**table("f", [100]), "failed_recordings": ["x"]}}})):
        unit(store, "dataset", str(n) * 32, 0, {"dataset_name": "t", "created_utc": f"2026-12-2{n + 1}T10:00:00+00:00", "recordings": {"n": 3}, "files": {"frame": table("f", [100])}, **extra}, f"16000{n}")
    assert [(f["short"], f["complete"], f["newest_complete"]) for f in D.contents(str(store))["scene_facts"]][-2:] == [("00000000", True, True), ("11111111", False, False)]


def test_ready_counts_only_sequences_that_have_frames_of_the_scene_facts(store):
    run_frame = table("n", [5, 5])
    run_frame["recordings"]["rec1"]["unknown_share"] = {"frame_key": 1.0}
    unit(store, "match", "c" * 32, 0, {"run_id": "r2" + "0" * 30, "dataset_version": "d" * 32, "recordings": {"n": 2}, "rules": {"strict": {}},
                                       "created_utc": "2026-12-12T10:00:00+00:00", "files": {"run_frame": run_frame}}, "170000")
    assert D.item(D.contents(str(store)), "r2")["ready"] == {"matching": "cccccccc", "scene_facts": "dddddddd", "sequences": 1}
