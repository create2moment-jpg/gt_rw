"""A new version of a dataset, another folder or name: only recordings that really changed are computed, also in a store of the time when these
settings were part of the names (``core/names.py``). On a SYNTHETIC dataset."""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import subprocess
import sys
import tempfile
import weakref
from pathlib import Path
from typing import Any

import pytest
import sensor_state
from sensor_state import facts, readers
from sensor_state.store.location import Location
from synthetic_dataset import LABEL_STREAM, ODO_STREAM, H, write_dataset, write_next_version

from sensor_state_loomy import READER
from sensor_state_loomy.reader import LoomyReader


class _Before(LoomyReader):
    """The reader without the new method, as it was."""


setattr(_Before, "content_fingerprint", None)  # noqa: B010


def _before(data, p, link):
    return _Before(data, p.split, link, p.label_stream, p.task, p.dataset_name, p.catalog_name, p.catalog_version, p.lake_dir, p.path_map)


OLD = dataclasses.replace(READER, factory=_before, place_params=(), version_params=())  # names as they were made before


@pytest.fixture()
def base():
    b = Path(tempfile.mkdtemp(prefix="ssv"))  # short: the table folders have 64-character names
    yield b
    shutil.rmtree(b, ignore_errors=True)


def run(base: Path, *sets: str, spec=READER, dry: bool = False, store: str = "store"):
    seen: list[dict] = []

    def progress(e):
        if e["event"] == "recording":
            seen.append(e)

    res = sensor_state.build(out=str(base / store), reader="loomy", data=str(base / "data"), overrides=[f"reader.loomy.{s}" for s in sets], dry_run=dry,
                             fact_specs=facts.discover(), reader_specs={**readers.discover(), "loomy": spec}, progress=progress)
    assert res.exit_code in (0, 1), res.problems
    assert not [p for p in res.problems if p.code in ("LOAD_FAILED", "GROUP_FAILED", "WORKER_ERROR")], res.problems
    return res.result, sum(bool(e["computed"]) for e in seen)


def to_compute(plan: dict) -> int:
    return max(g["recordings_to_compute"] for g in plan["groups"])


def objects(base: Path, store: str = "store") -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in (base / store / "objects").iterdir()}


def test_a_store_made_before_needs_nothing_and_none_of_its_files_changes(base):
    write_dataset(base / "data", recordings=3, frames=4, scene=True)
    old, n = run(base, "catalog_version=1", spec=OLD)
    assert n == 3 and old["status"] == "built"
    files = objects(base)
    plan, _ = run(base, "catalog_version=1", dry=True)
    assert to_compute(plan) == 0 and not (base / "store" / "names").exists()  # a plan writes nothing
    again, n = run(base, "catalog_version=1")
    assert n == 0 and again["status"] == "nothing_to_do" and again["dataset_version"] == old["dataset_version"]  # results of models stay with it
    assert objects(base) == files and len(list((base / "store" / "names").iterdir())) == 6  # two notes per recording
    assert sensor_state.validate(store=str(base / "store")).exit_code == 0


@pytest.mark.parametrize("used_between", [False, True])
def test_a_new_dataset_version_computes_only_what_changed(base, used_between):
    keys = write_dataset(base / "data", recordings=4, frames=4, scene=True)
    first, _ = run(base, "catalog_version=1", spec=OLD)
    if used_between:
        run(base, "catalog_version=1")
    write_next_version(base / "data", change={keys[2]: (0.0, 1.0)}, new="c" * 64)
    if used_between:
        shutil.rmtree(base / "data" / "train" / "dataset" / "synth_train_v1")  # noted at the build in between: the old version is not needed
    plan, _ = run(base, "catalog_version=2", dry=True)
    assert to_compute(plan) == 2  # the corrected one and the new one
    second, n = run(base, "catalog_version=2")
    assert n == 2 and second["dataset_version"] != first["dataset_version"] and second["recordings"] == 4
    assert second["taken_over"] == ({"sequences": 0, "versions_not_found": 1} if used_between else {"sequences": 2, "versions_not_found": 0})
    m = json.loads((base / "store" / "datasets" / second["dataset_version"] / "manifest.json").read_text(encoding="utf-8"))
    assert m["reader"]["params"]["catalog_version"] == 2 and m["base"]["reader_params"]["catalog_version"] == 2  # what the user sees is right
    fresh, _ = run(base, "catalog_version=2", store="fresh")  # the same as computed from nothing
    f = json.loads((base / "fresh" / "datasets" / fresh["dataset_version"] / "manifest.json").read_text(encoding="utf-8"))
    for g, e in f["files"].items():
        assert {r: x["sha256"] for r, x in e["recordings"].items()} == {r: x["sha256"] for r, x in m["files"][g]["recordings"].items()}, g
    assert run(base, "catalog_version=2")[1] == 0
    if not used_between:
        assert to_compute(run(base, "catalog_version=1", dry=True)[0]) == 0


def test_without_the_old_version_and_without_a_note_everything_is_computed_and_said(base):
    write_dataset(base / "data", recordings=2, frames=3)
    run(base, "catalog_version=1", spec=OLD)
    write_next_version(base / "data")
    shutil.rmtree(base / "data" / "train" / "dataset" / "synth_train_v1")
    res, n = run(base, "catalog_version=2")
    assert n == 2 and res["taken_over"] == {"sequences": 0, "versions_not_found": 1}


def test_another_name_or_folder_computes_nothing_other_labels_do(base):
    write_dataset(base / "data", recordings=2, frames=3)
    run(base, "catalog_version=1", spec=OLD)
    shutil.move(base / "data" / "train" / "data_lake", base / "lake")
    res, n = run(base, "catalog_version=1", "dataset_name=mine", f"lake_dir={(base / 'lake').as_posix()}")
    assert n == 0 and res["status"] == "built"
    assert run(base, "catalog_version=1", f"lake_dir={(base / 'lake').as_posix()}", "task=dyo", dry=True)[0]["groups"][0]["action"] == "compute"


def test_gc_keeps_notes_that_lead_to_a_used_file(base):
    write_dataset(base / "data", recordings=2, frames=3)
    run(base, "catalog_version=1", spec=OLD)
    run(base, "catalog_version=1")
    assert sensor_state.gc(store=str(base / "store")).result["unused"] == []
    for p in (base / "store" / "datasets").iterdir():
        shutil.rmtree(p)
    gone = sensor_state.gc(store=str(base / "store")).result["unused"]
    assert sum(x.startswith("names/") for x in gone) == 4 and not list((base / "store" / "names").iterdir())


def test_a_note_that_cannot_be_written_or_read_costs_nothing_but_time(base, monkeypatch):
    write_dataset(base / "data", recordings=2, frames=3)
    run(base, "catalog_version=1", spec=OLD)
    put, is_file = Location.put_small, Location.is_file

    def no_put(self, path, data):
        if "/names/" in path:
            raise PermissionError("in use")
        return put(self, path, data)

    def no_file(self, path):
        if "/names/" in path:
            raise PermissionError("in use")
        return is_file(self, path)

    monkeypatch.setattr(Location, "put_small", no_put)
    monkeypatch.setattr(Location, "is_file", no_file)
    res, n = run(base, "catalog_version=1")
    assert n == 0 and res["status"] == "nothing_to_do"


def test_two_builds_at_once_on_an_old_store(base):
    write_dataset(base / "data", recordings=12, frames=2)
    old, _ = run(base, "catalog_version=1", spec=OLD)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    cmd = [sys.executable, "-B", "-m", "sensor_state", "build", "--plugin", "sensor_state_loomy", "--reader", "loomy", "--data", str(base / "data"),
           "--out", str(base / "store"), "--set", "reader.loomy.catalog_version=1", "--json"]
    both = [subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE) for _ in range(2)]
    for p in both:
        out, err = p.communicate(timeout=120)
        assert p.returncode == 0, err.decode()[-500:]
        assert json.loads(out)["result"]["status"] == "nothing_to_do" and json.loads(out)["result"]["dataset_version"] == old["dataset_version"]
    assert not list((base / "store").rglob("*.partial"))


def test_an_old_result_is_not_used_for_content_corrected_in_place(base, monkeypatch):
    write_dataset(base / "data", recordings=2, frames=3)
    run(base, "catalog_version=1", spec=OLD)
    run(base, "catalog_version=1")
    monkeypatch.setattr(LoomyReader, "camera_offsets", lambda self, key: {"fc1": [1.0] * 3})  # the old fingerprint does not see this
    assert run(base, "catalog_version=1")[1] == 2


def test_older_versions_are_open_one_at_a_time_and_the_search_is_announced(base):
    keys = write_dataset(base / "data", recordings=2, frames=3)
    run(base, "catalog_version=1", spec=OLD)
    write_next_version(base / "data", change={keys[0]: (1.0, 0.0)})
    run(base, "catalog_version=2", spec=OLD)
    tables = base / "data" / "train" / "dataset"
    shutil.copytree(tables / "synth_train_v1", tables / "synth_train_v3")
    alive: weakref.WeakSet = weakref.WeakSet()
    most = []

    def factory(*args):
        rd = READER.factory(*args)
        alive.add(rd)
        most.append(len(alive))
        return rd

    events: list[dict] = []
    res = sensor_state.build(out=str(base / "store"), reader="loomy", data=str(base / "data"), overrides=["reader.loomy.catalog_version=3"],
                             fact_specs=facts.discover(), reader_specs={"loomy": dataclasses.replace(READER, factory=factory)}, progress=events.append)
    assert res.exit_code == 0 and not any(e.get("computed") for e in events)
    assert events[0] == {"event": "search", "older_versions": 2, "of": 2}
    assert max(most) == 2 and len(most) == 3  # the data of this build and one older version


class _Cat:
    """The parts of the catalogue one recording needs, to change one thing at a time."""

    def __init__(self):
        self.lidar, self.shift, self.note = 2.0, 0, "a"

    def stream(self, _row, name):
        return {"name": name, "rectified_translation": {"x": 1.0, "y": 0.0, "z": self.lidar}, "note": self.note}

    def samples(self, s):
        import numpy as np
        t = np.arange(3) * 1_000_000_000 + 5
        if s["name"] == LABEL_STREAM:
            return [{"timestamp": int(x), "annotation": {"digest": f"d{x}", "data_type": "JsonData", "storage_location": self.note}} for x in t]
        return []

    def sample_times(self, _s):
        import numpy as np
        return np.arange(3) * 1_000_000_000 + 5 + self.shift


def test_the_content_covers_lidar_position_and_image_times_and_no_bookkeeping():
    def content(**change):
        r = LoomyReader.__new__(LoomyReader)
        from collections import OrderedDict
        info = {s: {"stream_type": "S", "schema_hash": H, "processor_hash": "p"} for s in
                (LABEL_STREAM, ODO_STREAM, "lidar_motion_compensated_ref_center", "image_fc1_l1_wide_v03_a")}
        row = {"split_hash": "a" * 64, "streams_info": info, "creation_timestamp": change.pop("created", "x"), "time_of_day": change.pop("day", ["Day"])}
        cat: Any = _Cat()
        for k, v in change.items():
            setattr(cat, k, v)
        r._cat, r._by_key, r._rows, r._cache = cat, {"a" * 64: row}, [row], OrderedDict()
        r._label_stream, r._task, r._window = LABEL_STREAM, "dyo_ground_truth", 50_000_000
        return r.content_fingerprint("a" * 64)

    same = content()
    assert content(created="y") == same and content(note="b") == same
    assert len({same, content(lidar=2.1), content(shift=1_000_000), content(day=["Night"])}) == 4
