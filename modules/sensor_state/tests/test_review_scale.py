"""Corrections after the review of scale and resume (S1 to S6): every test has values worked out by hand and fails without its fix."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pool_targets
import pytest
from question_scenes import frames_of, lead_boxes, make_store, scene, write_preds

import sensor_state
from sensor_state import app
from sensor_state.questions.ask import ask
from sensor_state.runs import match_run
from sensor_state.runtime import pool as poolmod
from sensor_state.store import open_existing, read_unit
from sensor_state.store.location import Location

HASH = "c" * 64


# ----------------------------------------------------------------------------------------------------------- S1, S2
def _grown_run(tmp_path: Path) -> tuple[str, str, str]:
    """4 recordings of 12 frames, the model evaluated frames 0-10 only (one labelled frame is not evaluated) and found all 3 cars:
    per recording 11 x 3 = 33 hits, 11 linked frames, 1 labelled frame not evaluated. The run has recordings 0-1 first, then 0-3."""
    store = make_store(tmp_path, [scene(i) for i in range(4)])
    boxes = lambda i, f: lead_boxes()  # noqa: E731
    first = {i: [boxes(i, f) for f in range(11)] + [None] for i in range(2)}
    both = {i: [boxes(i, f) for f in range(11)] + [None] for i in range(4)}
    a = app.add_run(store=store, reader="project_parquet", data=str(write_preds(tmp_path / "p1", first)), checkpoint_sha256=HASH)
    b = app.add_run(store=store, reader="project_parquet", data=str(write_preds(tmp_path / "p2", {i: both[i] for i in (2, 3)})),
                    checkpoint_sha256=HASH, append="latest")
    assert a.exit_code == 0 and b.exit_code == 0 and b.result["recordings"] == 4
    return store, a.result["run_id"], b.result["run_id"]


def _match_objects(store: str) -> list[Path]:
    out = []
    for p in sorted((Path(store) / "objects").glob("*.json")):
        if json.loads(p.read_text(encoding="utf-8")).get("group") == "match":
            out.append(p)
    return out


def test_s1_the_counts_are_written_with_the_write_that_finishes_the_match_object(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    store, run1, _ = _grown_run(tmp_path)
    writes: list[str] = []
    real = Location.put_small
    monkeypatch.setattr(Location, "put_small", lambda self, path, data: (writes.append(path), real(self, path, data))[1])
    res = app.match(store=store, run=run1, rules=["strict"])
    assert res.exit_code == 0 and res.result["results"]["strict"] == {"hit": 66}
    objects = _match_objects(store)
    assert len(objects) == 2
    for p in objects:  # one write of the small file, and the counts are in it
        assert sum(w.endswith(p.name) for w in writes) == 1
        assert json.loads(p.read_text(encoding="utf-8"))["stats"]["counts"] == {"strict": {"hit": 33}}


def test_s1_a_match_object_finished_without_counts_is_counted_again(tmp_path: Path):
    store, run1, run2 = _grown_run(tmp_path)
    assert app.match(store=store, run=run1, rules=["strict"]).exit_code == 0
    for p in _match_objects(store):  # the state a stop between the two small writes of the old version left
        doc = json.loads(p.read_text(encoding="utf-8"))
        doc.pop("stats", None)
        doc.pop("counts", None)
        p.write_text(json.dumps(doc), encoding="utf-8")
    res = app.match(store=store, run=run2, rules=["strict"])
    assert res.exit_code == 0 and res.result["recordings"] == 4
    assert res.result["results"]["strict"] == {"hit": 4 * 33}  # the two recordings that were already matched are in it
    for p in _match_objects(store):  # and the small file is complete again, the data file untouched
        assert json.loads(p.read_text(encoding="utf-8"))["stats"]["counts"] == {"strict": {"hit": 33}}


def test_s2_reused_recordings_report_their_link_statistics(tmp_path: Path):
    store, run1, run2 = _grown_run(tmp_path)
    first = app.match(store=store, run=run1, rules=["strict"]).result
    assert first["frames_linked"] == 22 and first["labelled_frames_not_evaluated"] == 2 and first["frames_not_linked"] == 0
    grown = app.match(store=store, run=run2, rules=["strict"]).result  # recordings 0 and 1 are found again, 2 and 3 are new
    assert grown["frames_linked"] == 44 and grown["labelled_frames_not_evaluated"] == 4 and grown["frames_not_linked"] == 0
    assert grown["frames_lost_to_a_nearer_frame"] == 0 and grown["results"]["strict"] == {"hit": 132}


# ---------------------------------------------------------------------------------------------------------------- S3
def test_s3_a_worker_that_dies_between_two_tasks_is_replaced(tmp_path: Path):
    got: dict[str, Any] = {}

    def on_result(key: str, value: Any, failure: Any) -> None:
        got[key] = (value, failure)
        if key == "late":
            time.sleep(1.5)  # the coordinator is busy; the worker (it ends 0.3 s after its answer) is gone when the next key is sent

    poolmod.WorkerPool(pool_targets.work, str(tmp_path), workers=1, timeout_s=60.0).run(["late", "a", "b"], on_result)
    assert got == {"late": ("LATE", None), "a": ("A", None), "b": ("B", None)}


# ------------------------------------------------------------------------------------------------------------ S4, S5
def _built(tmp_path: Path) -> tuple[Path, str]:
    res = sensor_state.build(out=str(tmp_path / "s"), reader="synthetic", data="scale:4:3:5")
    assert res.exit_code == 0
    store = tmp_path / "s"
    return store, read_unit(open_existing(str(store)), "dataset")[0]  # type: ignore[index]


def _flip(path: Path, at: int = 120) -> bytes:
    data = path.read_bytes()
    path.write_bytes(data[:at] + bytes([data[at] ^ 0x01]) + data[at + 1:])  # same size
    return data


def test_s4_validate_finds_a_copy_damaged_without_a_size_change_and_compact_repairs_it(tmp_path: Path):
    store, vid = _built(tmp_path)
    assert sensor_state.compact(store=str(store)).result["status"] == "compacted"
    assert sensor_state.validate(store=str(store)).exit_code == 0
    part = next((store / "compact" / vid).glob("object-*.parquet"))
    original = _flip(part)
    assert sensor_state.views(store=str(store)).result["compact"] is True  # sizes still fit: views would read it
    v = sensor_state.validate(store=str(store))
    assert v.exit_code == 1 and [(p.code, part.name in p.where) for p in v.problems] == [("HASH_MISMATCH", True)]
    again = sensor_state.compact(store=str(store))  # no --force needed
    assert again.result["status"] == "compacted" and part.read_bytes() == original
    assert sensor_state.validate(store=str(store)).exit_code == 0
    assert sensor_state.compact(store=str(store)).result["status"] == "nothing_to_do"
    # a copy of an older version of the program has no hashes: validate says so, compact writes it again
    manifest = store / "compact" / vid / "manifest.json"
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    for t in doc["tables"].values():
        for f in t["files"]:
            del f["sha256"]
    manifest.write_text(json.dumps(doc), encoding="utf-8")
    assert {p.code for p in sensor_state.validate(store=str(store)).problems} == {"COMPACT_UNVERIFIED"}
    assert sensor_state.compact(store=str(store)).result["status"] == "compacted"
    assert sensor_state.validate(store=str(store)).exit_code == 0


def test_s5_compact_does_not_copy_a_damaged_source_file(tmp_path: Path):
    store, _ = _built(tmp_path)
    loc = open_existing(str(store))
    manifest = read_unit(loc, "dataset")[1]  # type: ignore[index]
    rec, entry = sorted(manifest["files"]["object"]["recordings"].items())[1]
    source = store / entry["file"]
    original = _flip(source)
    assert sensor_state.validate(store=str(store)).problems[0].code == "HASH_MISMATCH"
    res = sensor_state.compact(store=str(store), force=True)
    assert res.exit_code == 2 and rec[:12] in res.problems[0].text and "differs from the manifest" in res.problems[0].text
    assert sensor_state.views(store=str(store)).result["compact"] is False  # no copy that looks complete
    source.write_bytes(original)  # repaired: the copy is made from the good file
    assert sensor_state.compact(store=str(store), force=True).result["status"] == "compacted"
    assert sensor_state.validate(store=str(store)).exit_code == 0


# ---------------------------------------------------------------------------------------------------------------- S6
def test_s6_an_answer_from_a_match_set_with_failed_recordings_says_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    store = make_store(tmp_path, [scene(i) for i in range(3)])
    app.add_run(store=store, reader="project_parquet",
                data=str(write_preds(tmp_path / "p", frames_of(3, 12, lambda i, f: lead_boxes()))))
    real = match_run.match_recording

    def flaky(s: Any, rec: str) -> Any:
        if rec == scene(2).key:
            raise OSError("disk")
        return real(s, rec)

    monkeypatch.setattr(match_run, "match_recording", flaky)
    m = app.match(store=store, rules=["strict"])
    assert m.exit_code == 1 and m.result["recordings"] == 2
    res = ask(store, "q3", rule="strict", draws=200)
    assert res["answers"][0]["n_recordings_failed"] == 1 and res["answers"][0]["n_recordings"] == 2
    assert any("1 of 3 recordings failed in match" in n for n in res["notes"])
