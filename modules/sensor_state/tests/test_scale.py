"""Scale features (card S1.10, DR-26): worker pool, shards, compact copy, catalog handling. Small data, hand-checkable."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import duckdb
import pool_targets
import pytest

import sensor_state
from sensor_state.core.errors import UsageError
from sensor_state.core.shard import parse_shard, shard_of
from sensor_state.runtime import pool as poolmod
from sensor_state.runtime import resources
from sensor_state.store import open_existing
from sensor_state.store.manifest import catalog_entries, catalog_ids, read_unit

DATA = "scale:6:3:5"  # 6 recordings, 3 frames, 5 objects
TABLES = ("recording", "frame", "object", "track", "frame_scene", "object_motion", "object_radar", "object_lidar", "object_camera",
          "object_history", "object_visibility")


def unit(store) -> tuple[str, dict]:
    found = read_unit(open_existing(str(store)), "dataset")
    assert found is not None
    return found


def build(tmp: Path, name: str = "s", data: str = DATA, **kw):
    return sensor_state.build(out=str(tmp / name), reader="synthetic", data=data, **kw)


def rows(store: Path, table: str, version: str | None = None) -> list[tuple]:
    t = sensor_state.read_table(str(store), table, version).to_pydict()
    return sorted(zip(*t.values(), strict=True), key=repr)


# -- shards ------------------------------------------------------------------------------------------------------
def test_parse_shard():
    assert parse_shard(None) is None and parse_shard("1/4") == (1, 4) and parse_shard("0/1") == (0, 1)
    for bad in ("4/4", "-1/3", "a/b", "1", "1/0", "1/2/3"):
        with pytest.raises(UsageError):
            parse_shard(bad)


def test_shard_depends_on_the_key_alone():
    keys = [f"k{i}" for i in range(200)]
    parts = [shard_of(k, 4) for k in keys]
    assert set(parts) == {0, 1, 2, 3} and parts == [shard_of(k, 4) for k in reversed(keys)][::-1]
    assert shard_of("x", 1) == 0


def test_shards_combined_equal_one_build(tmp_path):
    whole = build(tmp_path, "whole")
    assert whole.exit_code == 0
    ids = []
    for i in range(3):
        r = build(tmp_path, "parts", shard=f"{i}/3")
        assert r.exit_code == 0 and r.result["shard"] == {"index": i, "of": 3}
        ids.append(r.result["dataset_version"])
    assert sum(build(tmp_path, "x", shard=f"{i}/3").result["recordings"] for i in range(3)) == 6
    combined = sensor_state.combine(store=str(tmp_path / "parts"), versions=ids)
    assert combined.exit_code == 0
    assert combined.result["dataset_version"] == whole.result["dataset_version"]  # the id of one build of everything
    for t in TABLES:
        assert rows(tmp_path / "parts", t, combined.result["dataset_version"]) == rows(tmp_path / "whole", t), t
    assert sensor_state.validate(store=str(tmp_path / "parts"), version=combined.result["dataset_version"]).exit_code == 0


def test_an_empty_shard_is_not_an_error(tmp_path):
    one = "scale:1:2:3"
    mine = shard_of(hashlib.sha256(b"scale-0").hexdigest(), 50)
    r = build(tmp_path, "s", data=one, shard=f"{(mine + 1) % 50}/50")
    assert r.exit_code == 0 and r.result["recordings"] == 0


# -- compact -----------------------------------------------------------------------------------------------------
def _view_rows(store: Path, per_recording: bool, version: str | None = None) -> tuple[dict[str, list], dict]:
    res = sensor_state.views(store=str(store), version=version, per_recording=per_recording)
    con = duckdb.connect()
    for stmt in res.result["statements"].values():
        con.execute(stmt)
    out = {}
    for name in res.result["statements"]:
        out[name] = con.execute(f'SELECT * FROM "{name}" ORDER BY ALL').fetchall()
    return out, res.result


def test_compact_gives_the_same_rows_as_the_per_recording_files(tmp_path):
    b = build(tmp_path)
    store = tmp_path / "s"
    before, info = _view_rows(store, False)
    assert info["compact"] is False
    res = sensor_state.compact(store=str(store), target_mb=0.002)  # tiny files: several parts per table
    assert res.exit_code == 0 and res.result["status"] == "compacted"
    assert any(t["files"] > 1 for t in res.result["tables"].values())
    after, info = _view_rows(store, False)
    assert info["compact"] is True and all("compact/" in s for t, s in info["statements"].items() if t != "objects")
    original, info2 = _view_rows(store, True)
    assert info2["compact"] is False
    assert after == before == original and set(after) >= {"object", "object_lidar", "objects"}
    assert sum(len(v) for v in after.values()) > 0
    assert b.result["dataset_version"] in res.result["dir"]
    assert sensor_state.compact(store=str(store), target_mb=0.002).result["status"] == "nothing_to_do"
    assert sensor_state.compact(store=str(store), target_mb=0.5).result["status"] == "compacted"  # other size: again


def test_compact_is_sorted_by_recording_and_keeps_row_groups_small(tmp_path):
    import pyarrow.parquet as pq

    build(tmp_path)
    store = tmp_path / "s"
    sensor_state.compact(store=str(store), target_mb=256)
    open_existing(str(store))
    vid = unit(store)[0]
    files = sorted((tmp_path / "s" / "compact" / vid).glob("object-*.parquet"))
    assert len(files) == 1
    keys = pq.read_table(files[0]).column("recording_key").to_pylist()
    assert keys == sorted(keys) and pq.ParquetFile(files[0]).metadata.num_row_groups == 1


def test_an_incomplete_or_damaged_copy_is_not_used(tmp_path):
    build(tmp_path)
    store = tmp_path / "s"
    sensor_state.compact(store=str(store))
    vid = unit(store)[0]
    folder = store / "compact" / vid
    part = next(folder.glob("object-*.parquet"))
    part.write_bytes(part.read_bytes()[:-10])  # damaged
    assert sensor_state.views(store=str(store)).result["compact"] is False
    sensor_state.compact(store=str(store))  # the damaged copy is made again
    assert sensor_state.views(store=str(store)).result["compact"] is True
    (folder / "manifest.json").unlink()  # a copy that was stopped before its manifest
    assert sensor_state.views(store=str(store)).result["compact"] is False
    assert sensor_state.gc(store=str(store), dry_run=True).result["compact_unused"] == [f"compact/{vid}"]
    assert folder.exists()
    assert sensor_state.gc(store=str(store)).result["compact_unused"] == [f"compact/{vid}"] and not folder.exists()
    assert sensor_state.validate(store=str(store)).exit_code == 0 and sensor_state.list_contents(store=str(store)).exit_code == 0


def test_gc_keeps_a_complete_copy_unless_asked(tmp_path):
    build(tmp_path)
    store = tmp_path / "s"
    sensor_state.compact(store=str(store))
    assert sensor_state.gc(store=str(store)).result["compact_unused"] == []
    (store / "compact" / "feedface").mkdir()  # a copy of a version that does not exist
    (store / "compact" / "feedface" / "x.parquet").write_bytes(b"x")
    assert sensor_state.gc(store=str(store)).result["compact_unused"] == ["compact/feedface"]
    assert sensor_state.views(store=str(store)).result["compact"] is True
    assert len(sensor_state.gc(store=str(store), drop_compact=True).result["compact_unused"]) == 1
    assert sensor_state.views(store=str(store)).result["compact"] is False


def test_compact_of_a_combined_version_and_cli(tmp_path, capsys):
    from sensor_state import cli

    ids = [build(tmp_path, "s", shard=f"{i}/2").result["dataset_version"] for i in range(2)]
    c = sensor_state.combine(store=str(tmp_path / "s"), versions=ids).result["dataset_version"]
    assert cli.main(["compact", "--store", str(tmp_path / "s"), "--version", c, "--json"]) == 0
    env = json.loads(capsys.readouterr().out)
    assert env["command"] == "compact" and env["result"]["dataset_version"] == c
    assert cli.main(["compact", "--store", str(tmp_path / "s"), "--target-mb", "0", "--json"]) == 2
    capsys.readouterr()
    assert cli.main(["build", "--reader", "synthetic", "--data", DATA, "--out", str(tmp_path / "t"), "--shard", "9/3", "--json"]) == 2


# -- catalog -----------------------------------------------------------------------------------------------------
def test_catalog_ids_come_from_file_names(tmp_path):
    a = build(tmp_path, "s", shard="0/2").result["dataset_version"]
    b = build(tmp_path, "s", shard="1/2").result["dataset_version"]
    loc = open_existing(str(tmp_path / "s"))
    assert catalog_ids(loc, "dataset") == [e["id"] for e in catalog_entries(loc, "dataset")] and set(catalog_ids(loc, "dataset")) == {a, b}
    assert catalog_ids(loc, "run") == []
    assert unit(tmp_path / "s")[0] == b


# -- worker pool -------------------------------------------------------------------------------------------------
def _run(keys, tmp_path, **kw):
    got: dict = {}
    p = poolmod.WorkerPool(pool_targets.work, str(tmp_path), **kw)
    p.run(keys, lambda k, v, f: got.__setitem__(k, (v, f)))
    return got, p


def test_pool_ends_a_hanging_and_a_dying_task_and_goes_on(tmp_path):
    t0 = time.monotonic()
    got, _ = _run(["a", "die", "hang", "b", "flaky", "boom", "c"], tmp_path, workers=2, timeout_s=6.0)
    assert time.monotonic() - t0 < 90
    assert {k: v[0] for k, v in got.items() if v[1] is None} == {"a": "A", "b": "B", "c": "C", "flaky": "FLAKY"}
    assert got["die"][1].code == "WORKER_DIED" and got["hang"][1].code == "WORKER_TIMEOUT"
    assert got["boom"][1].code == "WORKER_ERROR" and "this one fails" in got["boom"][1].text
    assert set(got) == {"a", "die", "hang", "b", "flaky", "boom", "c"}


def test_pool_recycles_workers_and_leaves_no_process(tmp_path):
    spawned = []
    original = poolmod.WorkerPool._spawn

    def spy(self, slot):
        original(self, slot)
        spawned.append(slot.proc)

    poolmod.WorkerPool._spawn = spy  # type: ignore[method-assign]
    try:
        got, _ = _run([f"k{i}" for i in range(9)], tmp_path, workers=2, recycle_after=2)
    finally:
        poolmod.WorkerPool._spawn = original  # type: ignore[method-assign]
    assert all(v[1] is None for v in got.values()) and len(got) == 9
    assert len(spawned) >= 5  # 9 tasks, 2 per worker
    assert not any(p.is_alive() for p in spawned)


def test_pool_stops_all_workers_on_interrupt(tmp_path):
    spawned = []
    original = poolmod.WorkerPool._spawn

    def spy(self, slot):
        original(self, slot)
        spawned.append(slot.proc)

    def stop(key, value, failure):
        raise KeyboardInterrupt

    poolmod.WorkerPool._spawn = spy  # type: ignore[method-assign]
    try:
        p = poolmod.WorkerPool(pool_targets.work, str(tmp_path), workers=3)
        with pytest.raises(KeyboardInterrupt):
            p.run(["a", "hang", "hang", "hang", "b"], stop)
    finally:
        poolmod.WorkerPool._spawn = original  # type: ignore[method-assign]
    assert spawned and not any(p.is_alive() for p in spawned)


def test_auto_workers_is_conservative():
    gib = 1 << 30
    assert resources.auto_workers(cores=8, free_bytes=64 * gib) == 7
    assert resources.auto_workers(cores=8, free_bytes=5 * gib) == 2
    assert resources.auto_workers(cores=8, free_bytes=gib // 4) == 1
    assert resources.auto_workers(cores=1, free_bytes=64 * gib) == 1
    assert resources.auto_workers(cores=64, free_bytes=1024 * gib) == resources.MAX_AUTO_WORKERS
    assert 1 <= resources.auto_workers() <= resources.MAX_AUTO_WORKERS
    assert resources.thread_budget(4, cores=8) == 2 and resources.thread_budget(16, cores=8) == 1
    assert resources.thread_environment(2, cores=8)["OMP_NUM_THREADS"] == "4"


# -- the build with workers that die ---------------------------------------------------------------------------
def test_build_survives_a_recording_that_kills_or_hangs_its_worker(tmp_path, monkeypatch):
    monkeypatch.setenv("SS_TEST_DIE", "1")
    monkeypatch.setenv("SS_TEST_HANG", "2")
    monkeypatch.setenv("SS_TEST_DIE_ONCE", "3")
    (tmp_path / "marks").mkdir()
    monkeypatch.setenv("SS_TEST_MARKER", str(tmp_path / "marks"))
    res = sensor_state.build(out=str(tmp_path / "s"), reader="crashy", data="5:2:3", plugins=["crash_plugin"],
                             overrides=["build.workers=2", "build.recording_timeout_s=8"])
    codes = sorted(p.code for p in res.problems)
    assert res.exit_code == 1 and "WORKER_DIED" in codes and "WORKER_TIMEOUT" in codes
    assert not any(p.code == "WORKER_DIED" and "died-3" in p.text for p in res.problems)
    m = unit(tmp_path / "s")[1]
    assert len(m["skipped_recordings"]) == 2 and m["recordings"]["n"] == 5  # recording 3 came back on the retry
    assert m["files"]["object"]["rows"] == 3 * 2 * 3 and m["files"]["object"]["complete"] is False
    # the next run tries them again; with the faults gone everything is complete and the finished ones are reused
    monkeypatch.delenv("SS_TEST_DIE")
    monkeypatch.delenv("SS_TEST_HANG")
    again = sensor_state.build(out=str(tmp_path / "s"), reader="crashy", data="5:2:3", plugins=["crash_plugin"],
                               overrides=["build.workers=2", "build.recording_timeout_s=8"])
    assert again.exit_code == 0 and again.result["rows"]["object"] == 5 * 2 * 3


def test_isolate_runs_one_worker_process(tmp_path):
    res = build(tmp_path, overrides=["build.isolate=true"])
    assert res.exit_code == 0 and res.result["workers"] == 1 and "peak_worker_mb" in res.result
    assert rows(tmp_path / "s", "object") == rows(_other(tmp_path), "object")


def _other(tmp_path: Path) -> Path:
    build(tmp_path, "plain")
    return tmp_path / "plain"


def test_workers_auto_and_same_result_with_workers(tmp_path):
    a = build(tmp_path, "a", overrides=["build.workers=0"])
    assert a.exit_code == 0 and a.result["workers"] >= 1
    b = build(tmp_path, "b")
    assert a.result["dataset_version"] == b.result["dataset_version"]
