"""The list of runs and match sets of a store: runs that a newer run continues are not "not matched yet", the catalog is read once per
call, and what is read from a manifest is kept per id. Plain folders, no module and no server."""
from __future__ import annotations

import json
import time
from pathlib import Path

import helpers  # noqa: F401  (puts the backend on the path)
import pytest
from gtdebug_backend.sensor_state_view import results as R


def add_run(root: Path, rid: str, appended: tuple[str, ...] = (), seq: int = 0) -> None:
    (root / "runs" / rid).mkdir(parents=True, exist_ok=True)
    (root / "catalog").mkdir(parents=True, exist_ok=True)
    (root / "runs" / rid / "manifest.json").write_text(json.dumps({"limits": {"score_min": 0.05}, "appended_from": list(appended), "files": {}}))
    entry = {"kind": "run", "id": rid, "run_name": f"model_{rid}", "source_kind": "synthetic", "manifest": f"runs/{rid}/manifest.json"}
    (root / "catalog" / f"{seq:06d}-run-{rid}.json").write_text(json.dumps(entry))


def add_match(root: Path, rid: str, seq: int) -> None:
    mid = f"m_{rid}"
    (root / "matches" / mid).mkdir(parents=True, exist_ok=True)
    rules = {"strict": {"distance_m": 2.0, "same_class": True, "score_min": 0.3}}
    (root / "matches" / mid / "manifest.json").write_text(json.dumps({"run_id": rid, "dataset_version": "v1", "rules": rules}))
    entry = {"kind": "match", "id": mid, "run_id": rid, "manifest": f"matches/{mid}/manifest.json"}
    (root / "catalog" / f"{seq:06d}-match-{mid}.json").write_text(json.dumps(entry))


def unmatched(root: Path) -> list[str]:
    return [u["run_id"] for u in R.overview(root)["unmatched"]]


def test_a_chain_of_import_steps_with_the_last_matched_has_no_unmatched_line(tmp_path):
    add_run(tmp_path, "a", seq=1)
    add_run(tmp_path, "b", ("a",), seq=2)
    add_run(tmp_path, "c", ("b",), seq=3)
    add_match(tmp_path, "c", seq=4)
    out = R.overview(tmp_path)
    assert out["unmatched"] == []
    assert [s["run_id"] for s in out["match_sets"]] == ["c"]
    assert out["match_sets"][0]["lowest_score"] == 0.05


def test_a_fourth_step_is_the_one_line_and_a_separate_import_stays_listed(tmp_path):
    add_run(tmp_path, "a", seq=1)
    add_run(tmp_path, "b", ("a",), seq=2)
    add_run(tmp_path, "c", ("b",), seq=3)
    add_match(tmp_path, "c", seq=4)
    add_run(tmp_path, "d", ("c",), seq=5)
    assert unmatched(tmp_path) == ["d"]
    add_run(tmp_path, "other", seq=6)
    assert unmatched(tmp_path) == ["d", "other"]


def test_a_manifest_that_cannot_be_read_names_nobody_and_the_run_is_listed(tmp_path):
    add_run(tmp_path, "a", seq=1)
    add_run(tmp_path, "b", ("a",), seq=2)
    assert unmatched(tmp_path) == ["b"]
    add_run(tmp_path, "x", seq=3)
    (tmp_path / "runs" / "x" / "manifest.json").write_text("{not json")
    assert unmatched(tmp_path) == ["b", "x"]


def test_the_catalog_is_read_once_per_call_and_a_manifest_only_once_ever(tmp_path, monkeypatch):
    for i in range(12):
        add_run(tmp_path, f"r{i}", seq=2 * i)
        add_match(tmp_path, f"r{i}", seq=2 * i + 1)
    reads: list[str] = []
    real = R._read_json
    monkeypatch.setattr(R, "_read_json", lambda p: (reads.append(p.name), real(p))[1])
    R.overview(tmp_path)
    first = len(reads)
    assert sum(n.endswith(".json") and n != "manifest.json" for n in reads) == 24          # each catalog file once, not once per manifest
    assert first == 24 + 24
    reads.clear()
    R.overview(tmp_path)
    assert len(reads) == 24                                                              # the manifests are kept by id
    reads.clear()
    R.manifest(tmp_path, "run", "r3")
    assert len(reads) == 24 + 1


def test_a_manifest_that_could_not_be_read_is_read_again_and_a_problem_is_reported(tmp_path):
    add_run(tmp_path, "a", seq=1)
    add_match(tmp_path, "a", seq=2)
    (tmp_path / "runs" / "a" / "manifest.json").write_text("")
    row = R.overview(tmp_path)["match_sets"][0]
    assert "cannot be read" in row["problem"]
    add_run(tmp_path, "a", seq=1)
    assert "problem" not in R.overview(tmp_path)["match_sets"][0]


def test_the_old_calls_work_as_before(tmp_path):
    add_run(tmp_path, "a", seq=1)
    add_match(tmp_path, "a", seq=2)
    assert R.manifest(tmp_path, "match", "m_a")["run_id"] == "a"
    assert R.lowest_score(R.manifest(tmp_path, "run", "a")) == 0.05
    with pytest.raises(Exception, match="no run"):
        R.manifest(tmp_path, "run", "zzz")
    assert R.overview(tmp_path)["match_sets"][0]["distances"] == [2.0]


def test_four_hundred_entries_are_listed_within_a_time_limit(tmp_path, monkeypatch):
    for i in range(400):
        add_run(tmp_path, f"r{i:03d}", (f"r{i - 1:03d}",) if i % 4 else (), seq=2 * i)
        if i % 4 == 3:
            add_match(tmp_path, f"r{i:03d}", seq=2 * i + 1)
    reads: list[str] = []
    real = R._read_json
    monkeypatch.setattr(R, "_read_json", lambda p: (reads.append(p.name), real(p))[1])
    t = time.perf_counter()
    out = R.overview(tmp_path)
    cold = time.perf_counter() - t
    assert len(out["match_sets"]) == 100 and out["unmatched"] == []
    assert len(reads) == 500 + 400 + 100                  # the catalog once, each run and each match set once: no read per pair
    assert cold < 120                                      # the time is the disk (about 10 ms per file on a scanned disk), not the code
    reads.clear()
    t = time.perf_counter()
    R.overview(tmp_path)
    assert len(reads) == 500 and time.perf_counter() - t < 15


def test_a_note_of_the_reader_does_not_make_the_newest_scene_facts_incomplete(tmp_path):
    """A small clean version, then a large one with a note, then one that left a recording out: the large one is used."""
    from gtdebug_backend.sensor_state_view import catalog as C
    more = {"small": {}, "large": {"problems": [{"code": "LABEL_SIZE_RAISED", "text": "2 labels"}]}, "part": {"skipped_recordings": ["k"]}}
    for n, (vid, extra) in enumerate(more.items()):
        (tmp_path / "datasets" / vid).mkdir(parents=True)
        (tmp_path / "catalog").mkdir(exist_ok=True)
        doc = {"files": {"object": {"level": "object", "key": "object_key", "columns": {"object_key": "text"}, "recordings": {}, "complete": True}}, **extra}
        (tmp_path / "datasets" / vid / "manifest.json").write_text(json.dumps(doc))
        (tmp_path / "catalog" / f"{n}-dataset-{vid}.json").write_text(json.dumps({"kind": "dataset", "id": vid, "created_utc": f"2026-12-2{n}"}))
    assert C.default_version(tmp_path) == "large" and C.open_version(tmp_path, None).id == "large"
    assert [C.open_version(tmp_path, v).complete for v in more] == [True, True, False]
