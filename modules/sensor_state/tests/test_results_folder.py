"""Results folders (DR-41 to DR-43): runs in a folder of their own, the scene facts in a base that is only read."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pyarrow.fs as pafs
import pyarrow.parquet as pq
import pytest
from contract_check import validate_result
from helpers import numbered_scene, reader_of
from metrics_fixtures import real_store

import sensor_state
from sensor_state import app, cli
from sensor_state.core.errors import UsageError
from sensor_state.metrics.selection import run_select
from sensor_state.runs import take_run as take_mod
from sensor_state.store import catalog_entries, link_store, open_existing, read_unit
from sensor_state.store.location import open_location
from sensor_state.store.manifest import home

SRC = str(Path(__file__).resolve().parents[1] / "src")
RUNS = (("A", "seed=1"), ("B", "seed=2"))
VOLATILE = {"seconds", "wall_seconds", "made_utc", "created_utc", "store", "bytes"}


# ------------------------------------------------------------------------------------------------------- nothing may write into the base
GUARDED: list[str] = []


def _forbid(path: Any) -> None:
    if GUARDED and isinstance(path, str | os.PathLike):
        full = os.path.normcase(os.path.realpath(os.fspath(path)))
        for root in GUARDED:
            assert full != root and not full.startswith(root + os.sep), f"write below the base: {path}"


def _audit(event: str, args: tuple[Any, ...]) -> None:
    if not GUARDED:
        return
    if event == "open":
        _, mode, flags = args
        if (isinstance(mode, str) and set(mode) & set("wax+")) or (isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT)):
            _forbid(args[0])
    elif event in ("os.mkdir", "os.remove", "os.rmdir", "os.rename", "os.utime", "os.chmod", "os.truncate", "shutil.rmtree"):
        for a in args[:2]:
            _forbid(a)


sys.addaudithook(_audit)  # Python's own file calls; the calls of pyarrow go through GuardedFs


class GuardedFs(pafs.LocalFileSystem):
    def create_dir(self, path, *, recursive=True):
        _forbid(path)
        return super().create_dir(path, recursive=recursive)

    def open_output_stream(self, path, *args, **kw):
        _forbid(path)
        return super().open_output_stream(path, *args, **kw)

    def delete_file(self, path):
        _forbid(path)
        return super().delete_file(path)

    def delete_dir(self, path):
        _forbid(path)
        return super().delete_dir(path)

    def delete_dir_contents(self, path, **kw):
        _forbid(path)
        return super().delete_dir_contents(path, **kw)


def checksums(root: Path) -> dict[str, Any]:
    return {p.relative_to(root).as_posix(): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns) if p.is_file() else None
            for p in sorted(root.rglob("*"))}


@pytest.fixture
def read_only(monkeypatch):
    """``read_only(folder, ...)``: every write below these folders fails, and at the end their files are as they were."""
    before: dict[Path, dict[str, Any]] = {}
    monkeypatch.setattr(pafs, "LocalFileSystem", GuardedFs)

    def guard(*roots: Path) -> None:
        for r in roots:
            before[r] = checksums(r)
            GUARDED.append(os.path.normcase(os.path.realpath(r)))

    yield guard
    GUARDED.clear()
    for r, was in before.items():
        assert checksums(r) == was


# ------------------------------------------------------------------------------------------------------------------------- the stores
@pytest.fixture(scope="module")
def made(tmp_path_factory) -> dict[str, Any]:
    """``base``: scene facts only; ``combined``: the same with both runs, as one store."""
    root = tmp_path_factory.mktemp("made")
    base = Path(real_store(root, runs=(), names=())["store"])
    combined = root / "combined"
    shutil.copytree(base, combined)
    ids = [add_and_match(combined, combined, n, o, root / "rules.toml") for n, o in RUNS]
    return {"root": root, "base": base, "combined": combined, "ids": ids, "rules": root / "rules.toml",
            "version": sensor_state.list_contents(store=str(base)).result["store"]["dataset_version"]}


def ok(res: Any) -> dict[str, Any]:
    assert res.exit_code == 0, res.problems
    return res.result


def add_and_match(store: Path, labels: Path, name: str, option: str, rules: Path, **kw: Any) -> tuple[str, str]:
    run = ok(app.add_run(store=str(store), reader="synthetic", data=str(labels), reader_options=[option], run_name=name, **kw))["run_id"]
    return run, ok(app.match(store=str(store), run=run, rules_file=str(rules), **kw))["match_set_id"]


def link_file(folder: Path) -> dict[str, Any]:
    return json.loads((folder / "link.json").read_text(encoding="utf-8"))


def other_version(base: Path, *keys: str) -> str:
    return ok(sensor_state.build(out=str(base), reader=reader_of(*[numbered_scene(k) for k in keys])))["dataset_version"]


def test_the_guard_of_these_tests_stops_every_way_to_write(tmp_path, read_only):
    from sensor_state.store.location import open_location

    root = tmp_path / "s"
    root.mkdir()
    (root / "a").write_bytes(b"1")
    read_only(root)
    loc = open_location(str(root))
    for write in (lambda: loc.put_small(loc.path("x"), b"1"), lambda: loc.write_bytes(loc.path("x"), b"1"), lambda: loc.fs.create_dir(loc.path("d")),
                  lambda: loc.fs.delete_file(loc.path("a")), lambda: (root / "x").write_text("1", encoding="utf-8"), lambda: (root / "d").mkdir(),
                  lambda: (root / "a").unlink(), lambda: os.replace(root / "a", tmp_path / "b")):
        with pytest.raises(AssertionError, match="below the base"):
            write()


# ------------------------------------------------------------------------------------------------------------------------------ link
def test_link_makes_a_small_store_and_only_moves_when_asked(tmp_path, made):
    base = tmp_path / "facts"
    shutil.copytree(made["base"], base)
    folder = tmp_path / "results" / "model_a"
    res = ok(app.link(store=str(folder), base=str(base)))
    assert res["status"] == "linked" and res["base"]["dataset_version"] == made["version"]
    assert sorted(p.name for p in folder.iterdir()) == ["link.json", "store.json"]
    doc = link_file(folder)
    assert doc["link_version"] == 1 and doc["base"]["path"] == "../../facts" and doc["base"]["recordings"] == 3
    assert ok(app.link(store=str(folder)))["status"] == "nothing_to_do" and link_file(folder) == doc
    assert ok(sensor_state.list_contents(store=str(folder)))["link"] == {"dataset_version": made["version"], "note": None}

    newer = other_version(base, "1", "2")  # newer scene facts: no error, the pin stays, a note says what to do
    got = ok(sensor_state.list_contents(store=str(folder)))
    assert got["store"]["dataset_version"] == made["version"] and "--dataset-version latest" in got["link"]["note"]
    assert ok(app.link(store=str(folder)))["status"] == "nothing_to_do"
    moved = ok(app.link(store=str(folder), dataset_version="latest"))
    assert (moved["status"], moved["previous_dataset_version"], moved["base"]["dataset_version"]) == ("moved", made["version"], newer)
    assert ok(sensor_state.list_contents(store=str(folder)))["store"]["dataset_version"] == newer


def test_a_moved_tree_still_works_and_the_callers_base_wins(tmp_path, made, read_only):
    tree = tmp_path / "one"
    shutil.copytree(made["base"], tree / "facts")
    ok(app.link(store=str(tree / "results" / "m"), base=str(tree / "facts")))
    (tree).rename(tmp_path / "two")
    folder = tmp_path / "two" / "results" / "m"
    assert ok(sensor_state.validate(store=str(folder)))["dataset_version"] == made["version"]
    shutil.rmtree(tmp_path / "two" / "facts")
    lost = sensor_state.validate(store=str(folder))
    assert lost.exit_code == 2 and lost.problems[0].code == "LINK" and "--base" in lost.problems[0].text
    assert Path(lost.problems[0].where) == tmp_path / "two" / "facts"  # the full path that was tried
    read_only(made["base"])
    assert ok(sensor_state.validate(store=str(folder), base=str(made["base"])))["dataset_version"] == made["version"]
    add_and_match(folder, made["base"], "A", "seed=1", made["rules"], base=str(made["base"]))
    assert ok(app.metrics(store=str(folder), base=str(made["base"])))["runs"][0]["run_name"] == "A"


BASE_OK = {"path": "../facts", "dataset_version": "0" * 32, "dataset_name": "n", "label_set": "l", "recordings": 3}


@pytest.mark.parametrize(("doc", "text"), [
    ("{", "JSON"), ("[1]", "link_version"), ({"base": BASE_OK}, "link_version"), ({"link_version": True, "base": BASE_OK}, "link_version"),
    ({"link_version": "1", "base": BASE_OK}, "link_version"), ({"link_version": 1}, "names no base"), ({"link_version": 1, "base": "x"}, "names no base"),
    ({"link_version": 1, "base": {**BASE_OK, "path": 3}}, "base.path"), ({"link_version": 1, "base": {**BASE_OK, "path": " "}}, "base.path"),
    ({"link_version": 1, "base": {**BASE_OK, "path": "s3://u:secret@h/x"}}, "base.path"), ({"link_version": 1, "base": {**BASE_OK, "path": "a\u0000b"}}, "base.path"),
    ({"link_version": 1, "base": {**BASE_OK, "dataset_version": "../../x"}}, "dataset_version"),
    ({"link_version": 1, "base": {**BASE_OK, "dataset_version": "A" * 32 + "\n"}}, "dataset_version"),
    ({"link_version": 1, "base": {**BASE_OK, "recordings": "3"}}, "recordings"), ("x" * 70_000, "64 KB")])
def test_a_link_file_that_cannot_be_trusted_is_refused_with_its_reason(tmp_path, made, doc, text):
    folder = tmp_path / "m"
    folder.mkdir()
    (folder / "link.json").write_text(doc if isinstance(doc, str) else json.dumps(doc), encoding="utf-8")
    res = sensor_state.list_contents(store=str(folder))
    assert res.exit_code == 2 and res.problems[0].code == "LINK" and text in res.problems[0].text and "secret" not in res.problems[0].text
    assert ok(app.link(store=str(folder), base=str(made["base"])))["status"] == "linked"  # the repair the message names


def test_a_newer_link_version_is_refused_and_not_overwritten(tmp_path, made):
    folder = tmp_path / "m"
    ok(app.link(store=str(folder), base=str(made["base"])))
    (folder / "link.json").write_text(json.dumps({**link_file(folder), "link_version": 2}), encoding="utf-8")
    for res in (sensor_state.validate(store=str(folder)), app.link(store=str(folder), base=str(made["base"]))):
        assert res.exit_code == 2 and "update this program" in res.problems[0].text
    assert link_file(folder)["link_version"] == 2


def test_wrong_bases_are_refused(tmp_path, made):
    base, folder = made["base"], tmp_path / "m"
    ok(app.link(store=str(folder), base=str(base)))

    def refused(res: Any, text: str) -> None:
        assert res.exit_code == 2 and text in res.problems[0].text, res.problems

    refused(app.link(store=str(base / "inside"), base=str(base)), "apart")
    refused(app.link(store=str(base.parent), base=str(base)), "apart")
    refused(app.link(store=str(made["combined"]), base=str(base)), "scene facts of its own")
    refused(app.link(store=str(tmp_path / "n"), base=str(folder)), "results folder itself")
    refused(app.link(store=str(tmp_path / "n"), base=str(made["root"])), "not a store")
    refused(app.link(store=str(tmp_path / "n"), base=""), "empty")
    refused(app.link(store=str(tmp_path / "n")), "--base")
    refused(app.link(store=str(tmp_path / "n"), base=str(base), dataset_version="f" * 32), "f" * 32)
    refused(app.metrics(store=str(made["combined"]), base=str(base)), "link.json")
    assert not (base / "inside").exists() and not (tmp_path / "n").exists()
    assert ok(app.metrics(store=str(made["combined"]), base=str(made["combined"])))["runs"]  # an ordinary store may be named as its own base
    foreign = tmp_path / "foreign"
    there = other_version(foreign, "1")
    res = sensor_state.validate(store=str(folder), base=str(foreign))  # the pinned version is not in it: both ids are named
    assert res.exit_code == 2 and made["version"] in res.problems[0].text and there in res.problems[0].text


def test_commands_that_make_scene_facts_refuse_a_results_folder_and_gc_stays_in_it(tmp_path, made, read_only):
    read_only(made["base"])
    folder = tmp_path / "m"
    ok(app.link(store=str(folder), base=str(made["base"])))
    add_and_match(folder, made["base"], "A", "seed=1", made["rules"])
    for res in (sensor_state.build(out=str(folder), reader=reader_of(numbered_scene("1"))), sensor_state.compact(store=str(folder)),
                sensor_state.combine(store=str(folder), versions=[made["version"]]),
                sensor_state.combine(store=str(tmp_path / "x"), versions=[made["version"]], from_store=str(folder))):
        assert res.exit_code == 2 and "results folder" in res.problems[0].text
    (folder / "objects" / "left_over.parquet").write_bytes(b"x")
    done = ok(sensor_state.gc(store=str(folder), drop_compact=True))
    assert done["unused"] == ["objects/left_over.parquet"] and done["kept_files"] > 0
    assert ok(app.metrics(store=str(folder)))["answers"]


# --------------------------------------------------------------------------------------------------------------- the same as one store
def plain(doc: Any) -> Any:
    if isinstance(doc, dict):
        return {k: plain(v) for k, v in doc.items() if k not in VOLATILE}
    return [plain(v) for v in doc] if isinstance(doc, list) else doc


def test_a_results_folder_gives_the_numbers_of_one_combined_store(tmp_path, made, read_only):
    read_only(made["base"], made["combined"] / "objects")
    folder = tmp_path / "results"
    ok(app.link(store=str(folder), base=str(made["base"])))
    assert [add_and_match(folder, made["base"], n, o, made["rules"]) for n, o in RUNS] == made["ids"]  # the same run and match ids
    both = {"runs": ["A", "B"]}
    for name, call in {
        "metrics": lambda s: app.metrics(store=s, by="class", relax=True, list_kind="misses"),
        "metrics of two runs": lambda s: app.metrics(store=s, by="distance", **both),
        "metrics, facts of sensors": lambda s: app.metrics(store=s, where=["radar_points >= 0"], sensor_set="1v5r"),
        "weakspots": lambda s: app.weakspots(store=s, min_labels=1, min_recordings=1, **both),
        "why": lambda s: app.why(store=s, by_class=True),
        "why of two runs": lambda s: app.why(store=s, **both),
        "report": lambda s: app.report(store=s, run="B", no_file=True),
        "ask": lambda s: app.ask(store=s, question="q3", draws=200, save=True),
        "validate": lambda s: sensor_state.validate(store=s),
        "sets": lambda s: app.sensor_sets(action="list", store=s),
    }.items():
        one, two = ok(call(str(made["combined"]))), ok(call(str(folder)))
        [r.pop(k, None) for r in (one, two) for k in ("html", "markdown")]  # they carry the time they were made
        assert plain(two) == plain(one), name
    assert ok(app.report(store=str(folder), run="B"))["file"] == "report.html" and (folder / "export" / "report.html").is_file()
    outs = [tmp_path / "e1", tmp_path / "e2"]
    for s, out in zip((made["combined"], folder), outs, strict=True):
        ok(app.export(store=str(s), out=str(out), run="B"))
    for f in ("objects", "boxes", "frames", "recordings"):
        a, b = (pq.read_table(o / f"{f}.parquet") for o in outs)
        keys = [(c, "ascending") for c in a.column_names if c.endswith("_key")]
        assert a.num_rows and a.sort_by(keys).equals(b.sort_by(keys)), f
    assert (outs[0] / "metrics.csv").read_bytes() == (outs[1] / "metrics.csv").read_bytes()
    ok(app.export(store=str(folder)))
    for res in (app.export(store=str(folder), out=str(made["base"] / "export")), app.report(store=str(folder), out=str(made["base"] / "r.html"))):
        assert res.exit_code == 2 and "--out" in res.problems[0].text
    views = ok(sensor_state.views(store=str(folder)))
    assert views["file"] is None and views["statements"]["objects"]
    assert ok(sensor_state.list_contents(store=str(folder), readme=True))["readme"] == "written"
    assert "RESULTS FOLDER" in (folder / "README.txt").read_text(encoding="utf-8")


def test_only_the_folder_and_its_base_can_be_read(tmp_path, made):
    from sensor_state.metrics.rows import open_run

    folder = tmp_path / "m"
    ok(app.link(store=str(folder), base=str(made["base"])))
    add_and_match(folder, made["base"], "A", "seed=1", made["rules"])
    con = open_run(str(folder), None).con
    inside = next((made["base"] / "objects").glob("*.parquet")).as_posix()
    outside = next((made["combined"] / "objects").glob("*.parquet")).as_posix()
    assert run_select(con, f"SELECT count(*) AS n FROM read_parquet('{inside}')")["n_rows"] == 1
    with pytest.raises(UsageError):
        run_select(con, f"SELECT count(*) AS n FROM read_parquet('{outside}')")


def test_a_manifest_without_an_id_is_not_guessed(tmp_path, made):
    folder = tmp_path / "m"
    ok(app.link(store=str(folder), base=str(made["base"])))
    loc = open_existing(str(folder))
    assert home(loc, {"kind": "match", "dataset_version": made["version"]}).root == loc.root
    assert home(loc, {"dataset_version": made["version"]}).root == loc.links[0].root
    with pytest.raises(ValueError, match="dataset_version"):
        home(loc, {"files": {}})
    assert home(open_existing(str(made["base"])), {"files": {}}).root == open_existing(str(made["base"])).root


@pytest.mark.parametrize("damage", ["stopped", "cut"])
def test_a_broken_compact_copy_of_the_base_is_said_and_never_repaired(tmp_path, made, read_only, damage):
    base, folder = tmp_path / "facts", tmp_path / "m"
    shutil.copytree(made["base"], base)
    ok(sensor_state.compact(store=str(base)))
    ok(app.link(store=str(folder), base=str(base)))
    add_and_match(folder, base, "A", "seed=1", made["rules"])
    good = ok(app.metrics(store=str(folder)))
    assert ok(sensor_state.views(store=str(folder)))["compact"] is True
    copy = base / "compact" / made["version"]
    if damage == "stopped":
        (copy / "manifest.json").unlink()
    else:
        part = next(copy.glob("object-*.parquet"))
        part.write_bytes(part.read_bytes()[:-10])
    read_only(base)
    res = ok(app.metrics(store=str(folder)))
    said = [m["text"] for m in res["messages"] if "compact" in m["text"]]
    assert len(said) == 1 and "owner" in said[0] and plain(res["answers"]) == plain(good["answers"])
    views = ok(sensor_state.views(store=str(folder)))
    assert views["compact"] is False and "owner" in views["notes"][0]


def test_runs_keep_their_own_sensor_sets(tmp_path, made, read_only):
    """Two results folders on one base: each run has its own set, also under the same name; a set of the base can be used."""
    base = tmp_path / "facts"
    shutil.copytree(made["base"], base)
    ok(app.sensor_sets(action="new", store=str(base), from_name="gt_offline", new_name="shared"))
    read_only(base)
    folders = {"radar": "1v5r", "lidar": "gt_offline"}
    for name, source in folders.items():
        s = str(tmp_path / name)
        ok(app.link(store=s, base=str(base)))
        add_and_match(tmp_path / name, base, name, "seed=1", made["rules"])
        ok(app.sensor_sets(action="new", store=s, from_name=source, new_name="mine"))
        ok(app.sensor_sets(action="assign", store=s, run=name, set_name="mine"))
    got = {n: ok(app.metrics(store=str(tmp_path / n)))["sensor_set"] for n in folders}
    assert {n: g["name"] for n, g in got.items()} == {"radar": "mine", "lidar": "mine"}
    want = {n: ok(app.sensor_sets(action="show", name=s))["set"]["values"] for n, s in folders.items()}
    assert {n: (g["cameras"], g["lidar"]) for n, g in got.items()} == {n: (w["cameras"], w["lidar"]) for n, w in want.items()}
    assert got["radar"]["fingerprint"] != got["lidar"]["fingerprint"]
    assert ok(app.sensor_sets(action="assign", store=str(tmp_path / "lidar"), run="lidar", set_name="shared"))["assigned_set"] == "shared"
    assert app.sensor_sets(action="new", store=str(tmp_path / "lidar"), from_name="all", new_name="shared").exit_code == 2
    shutil.rmtree(tmp_path / "radar")  # a deleted folder takes only its own run with it
    assert ok(app.metrics(store=str(tmp_path / "lidar")))["runs"][0]["run_name"] == "lidar"
    assert ok(sensor_state.validate(store=str(base)))["finished"]


def test_two_processes_match_two_folders_against_one_base(tmp_path, made, read_only):
    read_only(made["base"])
    runs = []
    for name, option in RUNS:
        folder = tmp_path / name
        ok(app.link(store=str(folder), base=str(made["base"])))
        runs.append((folder, ok(app.add_run(store=str(folder), reader="synthetic", data=str(made["base"]), reader_options=[option], run_name=name))["run_id"]))
    env = {**os.environ, "PYTHONPATH": SRC}
    jobs = [subprocess.Popen([sys.executable, "-B", "-m", "sensor_state", "match", "--store", str(f), "--rules", str(made["rules"]), "--workers", "2", "--json"],
                             env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for f, _ in runs]
    done = [(j, *j.communicate(timeout=300)) for j in jobs]
    for (j, out, err), (_, run_id), (want_run, want_match) in zip(done, runs, made["ids"], strict=True):
        assert j.returncode == 0, err
        got = json.loads(out)["result"]
        assert (got["run_id"], got["match_set_id"]) == (run_id, want_match) and run_id == want_run


@pytest.mark.skipif(os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0, reason="chmod does not take the right to write away here (Windows, or root)")
def test_a_base_without_write_permission(tmp_path, made):
    base, folder = tmp_path / "facts", tmp_path / "m"
    shutil.copytree(made["base"], base)
    paths = [base, *base.rglob("*")]
    for p in paths:
        p.chmod(0o555 if p.is_dir() else 0o444)
    try:
        ok(app.link(store=str(folder), base=str(base)))
        add_and_match(folder, base, "A", "seed=1", made["rules"])
        for res in (app.metrics(store=str(folder)), app.weakspots(store=str(folder)), app.why(store=str(folder)), app.report(store=str(folder)),
                    app.export(store=str(folder)), sensor_state.views(store=str(folder)), sensor_state.validate(store=str(folder))):
            ok(res)
    finally:
        for p in paths:
            p.chmod(0o755)


# -------------------------------------------------------------------------------------------------------------------------- take-run
def units(store: Path) -> dict[str, list[str]]:
    loc = open_existing(str(store), linked=False)
    return {k: [e["id"] for e in catalog_entries(loc, k)] for k in ("run", "match", "setassign")}


def test_take_run_copies_a_run_unchanged_and_only_once(tmp_path, made, read_only):
    source, folder = tmp_path / "copy", tmp_path / "m"
    shutil.copytree(made["combined"], source)
    ok(app.sensor_sets(action="new", store=str(source), from_name="1v5r", new_name="mine"))
    ok(app.sensor_sets(action="assign", store=str(source), run="B", set_name="mine"))
    read_only(source, made["base"])
    ok(app.link(store=str(folder), base=str(made["base"])))
    run_id, match_id = made["ids"][1]
    res = ok(app.take_run(from_store=str(source), run="B", store=str(folder)))
    assert (res["status"], res["run_id"], res["match_sets"], res["notes"]) == ("taken", run_id, [match_id], []) and res["copied_files"] > 0
    assert res["sensor_set"]["set"] == "mine" and units(folder) == {"run": [run_id], "match": [match_id], "setassign": [run_id]}
    for rel in (f"runs/{run_id}/manifest.json", f"matches/{match_id}/manifest.json", "sets/mine.toml"):
        assert (folder / rel).read_bytes() == (source / rel).read_bytes()
    assert plain(ok(app.metrics(store=str(folder)))) == plain(ok(app.metrics(store=str(source), runs=["B"])))
    before = checksums(folder)
    again = ok(app.take_run(from_store=str(source), run=run_id[:8], store=str(folder)))
    assert again["status"] == "nothing_to_do" and again["copied_files"] == 0 and checksums(folder) == before
    matched = ok(app.match(store=str(folder), run=run_id, rules_file=str(made["rules"])))
    assert (matched["status"], matched["match_set_id"]) == ("nothing_to_do", match_id)


def test_take_run_keeps_the_set_of_an_earlier_part_of_the_run(tmp_path, made):
    source, folder = tmp_path / "copy", tmp_path / "m"
    shutil.copytree(made["base"], source)
    model = {"store": str(source), "reader": "synthetic", "data": str(source), "reader_options": ["seed=1"], "checkpoint_sha256": "ab"}
    keys = sorted(read_unit(open_existing(str(source)), "dataset")[1]["files"]["object"]["recordings"])  # type: ignore[index]
    (tmp_path / "first.txt").write_text(keys[0], encoding="utf-8")
    first = ok(app.add_run(**model, recordings_file=str(tmp_path / "first.txt")))["run_id"]
    ok(app.sensor_sets(action="assign", store=str(source), run=first, set_name="gt_offline"))
    whole = ok(app.add_run(**model, append="latest"))["run_id"]
    assert whole != first
    ok(app.link(store=str(folder), base=str(made["base"])))
    res = ok(app.take_run(from_store=str(source), run=whole, store=str(folder)))
    assert res["match_sets"] == [] and "use match" in res["notes"][0]  # the source never matched it
    assert ok(app.sensor_sets(action="list", store=str(folder)))["runs"][0]["set"] == "gt_offline"


def test_take_run_without_the_dataset_version_leaves_the_matches_and_says_so(tmp_path, made):
    base, folder = tmp_path / "facts", tmp_path / "m"
    other_version(base, "1", "2")
    ok(app.link(store=str(folder), base=str(base)))
    res = app.take_run(from_store=str(made["combined"]), run="A", store=str(folder))
    assert res.exit_code == 1 and res.problems[0].code == "MATCH_NOT_TAKEN" and "no GPU" in res.problems[0].text
    assert res.result["dataset_versions_missing"] == [made["version"]] and units(folder)["match"] == [] and units(folder)["run"] == [made["ids"][0][0]]


def test_take_run_refuses_damage_and_shows_nothing_of_the_run(tmp_path, made):
    source, folder = tmp_path / "copy", tmp_path / "m"
    shutil.copytree(made["combined"], source)
    ok(app.link(store=str(folder), base=str(made["base"])))
    run_id, _ = made["ids"][0]
    manifest = json.loads((source / "runs" / run_id / "manifest.json").read_text(encoding="utf-8"))
    entry = next(iter(manifest["files"]["prediction"]["recordings"].values()))
    victim = source / entry["file"]
    good = victim.read_bytes()

    def refused(text: str) -> None:
        res = app.take_run(from_store=str(source), run="A", store=str(folder))
        assert res.exit_code == 2 and text in res.problems[0].text, res.problems
        assert units(folder)["run"] == [] and units(folder)["match"] == []
        assert not (folder / entry["file"]).exists()

    victim.write_bytes(good[:50] + bytes([good[50] ^ 0xFF]) + good[51:])  # the same size
    refused("damaged")
    victim.unlink()
    refused("missing")
    victim.write_bytes(good)
    rel = entry["file"]
    for bad in ("../secret.txt", "link.json", "objects/../link.json"):
        entry["file"] = bad
        (source / "runs" / run_id / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        res = app.take_run(from_store=str(source), run="A", store=str(folder))
        assert res.exit_code == 2 and "no file of objects/" in res.problems[0].text and units(folder)["run"] == []
    entry["file"] = rel
    (source / "runs" / run_id / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert ok(app.take_run(from_store=str(source), run="A", store=str(folder)))["status"] == "taken"


def test_a_take_that_was_stopped_shows_no_half_run_and_goes_on(tmp_path, made, monkeypatch):
    folder = tmp_path / "m"
    ok(app.link(store=str(folder), base=str(made["base"])))
    real_copy, real_show = take_mod.copy_object, take_mod._show
    calls = {"copy": 0, "show": 0}

    def copy(*a: Any, **kw: Any) -> bool:
        calls["copy"] += 1
        if calls["copy"] == 4:
            raise KeyboardInterrupt
        return real_copy(*a, **kw)

    def show(*a: Any) -> bool:
        calls["show"] += 1
        if calls["show"] == 2:  # the run is there, its match set not yet
            raise KeyboardInterrupt
        return real_show(*a)

    def take() -> Any:
        return app.take_run(from_store=str(made["combined"]), run="A", store=str(folder))

    monkeypatch.setattr(take_mod, "copy_object", copy)
    assert take().exit_code == 4 and units(folder)["run"] == [] and not (folder / "runs").exists()
    monkeypatch.setattr(take_mod, "_show", show)
    assert take().exit_code == 4 and units(folder) == {"run": [made["ids"][0][0]], "match": [], "setassign": []}
    done = ok(take())
    assert done["status"] == "taken" and done["copied_files"] == 0 and units(folder)["match"] == [made["ids"][0][1]]


def test_take_run_needs_a_results_folder_and_one_meaning_per_set_name(tmp_path, made):
    source, folder = tmp_path / "copy", tmp_path / "m"
    shutil.copytree(made["combined"], source)
    res = app.take_run(from_store=str(made["combined"]), run="A", store=str(source))
    assert res.exit_code == 2 and "use link first" in res.problems[0].text
    ok(app.sensor_sets(action="new", store=str(source), from_name="1v5r", new_name="mine"))
    ok(app.sensor_sets(action="assign", store=str(source), run="A", set_name="mine"))
    ok(app.link(store=str(folder), base=str(made["base"])))
    ok(app.sensor_sets(action="new", store=str(folder), from_name="gt_offline", new_name="mine"))
    res = app.take_run(from_store=str(source), run="A", store=str(folder))
    assert res.exit_code == 2 and "another sensor set 'mine'" in res.problems[0].text and units(folder)["run"] == []


def test_take_run_from_a_results_folder_whose_base_is_gone(tmp_path, made):
    first, second = tmp_path / "first", tmp_path / "second"
    ok(app.link(store=str(first), base=str(made["base"])))
    run_id, match_id = add_and_match(first, made["base"], "A", "seed=1", made["rules"])
    doc = link_file(first)
    doc["base"]["path"] = "../not_here"
    (first / "link.json").write_text(json.dumps(doc), encoding="utf-8")
    ok(app.link(store=str(second), base=str(made["base"])))
    res = ok(app.take_run(from_store=str(first), run="A", store=str(second)))
    assert (res["run_id"], res["match_sets"]) == (run_id, [match_id])


def test_the_command_line_matches_the_contract(tmp_path, made, capsys):
    folder = str(tmp_path / "m")

    def call(*args: str) -> dict[str, Any]:
        code = cli.main([*args, "--json"])
        env = json.loads(capsys.readouterr().out)
        assert code == 0 and validate_result(env) == [], env
        return env["result"]

    assert call("link", "--store", folder, "--base", str(made["base"]), "--dataset-version", made["version"])["status"] == "linked"
    assert call("take-run", "--from", str(made["combined"]), "--run", "A", "--store", folder, "--base", str(made["base"]))["status"] == "taken"
    for args in (["metrics"], ["why"], ["weakspots"], ["report", "--no-file"], ["export"], ["views"], ["validate"], ["list"], ["versions"], ["match"],
                 ["ask", "--question", "q3"], ["sets", "list"]):
        call(*args, "--store", folder, "--base", str(made["base"]))
    assert {"link", "take-run"} <= set(sensor_state.capabilities().result["commands"])


def test_the_link_is_written_before_anything_else_and_whole(tmp_path, made, monkeypatch):
    from sensor_state.store.location import Location

    order: list[str] = []
    real = Location.put_small
    monkeypatch.setattr(Location, "put_small", lambda self, path, data: (order.append(Path(path).name), real(self, path, data))[1])
    link_store(str(tmp_path / "m"), base=str(made["base"]))
    assert order == ["link.json", "store.json"]


# ------------------------------------------------------------------------------------------------- folders that lead out of the store
def folder_link(link: Path, target: Path) -> None:
    if os.name == "nt":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)
    else:
        link.symlink_to(target, target_is_directory=True)


@pytest.mark.parametrize("name", ["objects", "matches", "compact/copy"])
def test_a_folder_that_leads_out_of_the_store_stops_gc_and_every_write(tmp_path, made, read_only, name):
    """gc on a results folder whose objects/ is a link to the base would empty the base."""
    base, folder, plain_store = tmp_path / "facts", tmp_path / "m", tmp_path / "plain"
    shutil.copytree(made["base"], base)
    (base / name).mkdir(parents=True, exist_ok=True)
    ok(app.link(store=str(folder), base=str(base)))
    shutil.copytree(made["base"], plain_store)
    for store in (folder, plain_store):
        if (store / name).exists():
            shutil.rmtree(store / name)
        (store / name).parent.mkdir(exist_ok=True)
        folder_link(store / name, base / name)
    read_only(base)
    add = {"reader": "synthetic", "data": str(made["base"]), "reader_options": ["seed=1"], "run_name": "A"}
    for res in (sensor_state.gc(store=str(folder), drop_compact=True), sensor_state.gc(store=str(plain_store), drop_compact=True),
                app.add_run(store=str(folder), **add), app.link(store=str(folder), base=str(base)), sensor_state.validate(store=str(folder))):
        assert res.exit_code == 2 and name in res.problems[0].text and "outside" in res.problems[0].text, res
        assert os.path.samefile(res.problems[0].where, base / name)
    shutil.rmtree(folder / "link.json", ignore_errors=True)
    (folder / "link.json").unlink()  # also without a link that can be read: gc needs no base
    assert sensor_state.gc(store=str(folder), drop_compact=True).exit_code == 2


def test_a_folder_with_two_names_is_still_the_base(tmp_path, made, monkeypatch):
    """Two mounts of one folder have two real paths; a junction stands for that here."""
    from sensor_state.store import link as link_mod

    folder_link(tmp_path / "again", made["base"])
    monkeypatch.setattr(link_mod, "_real", lambda p: os.path.normcase(os.path.abspath(p)))
    assert link_mod.is_below(str(tmp_path / "again" / "new" / "x"), str(made["base"]))
    assert not link_mod.is_below(str(tmp_path / "new"), str(made["base"]))
    res = app.link(store=str(tmp_path / "again" / "inside"), base=str(made["base"]))
    assert res.exit_code == 2 and "apart" in res.problems[0].text and not (made["base"] / "inside").exists()


# ------------------------------------------------------------------------------------------------------------- the version of an answer
@pytest.fixture
def two_versions(tmp_path, made) -> dict[str, Any]:
    """``base`` with two dataset versions; run A in it is matched to both, the newer one last."""
    base = tmp_path / "facts"
    shutil.copytree(made["base"], base)
    run, old = add_and_match(base, base, "A", "seed=1", made["rules"])
    newer = ok(sensor_state.combine(store=str(base), versions=[made["version"], other_version(base, "1", "2")]))["dataset_version"]
    new = ok(app.match(store=str(base), run=run, rules_file=str(made["rules"]), dataset_version=newer))["match_set_id"]
    return {"base": base, "run": run, "versions": (made["version"], newer), "matches": (old, new)}


def answers(folder: Path, **kw: Any) -> dict[str, tuple[str, list[str]]]:
    """(match set, texts of the notes) of every command that answers with numbers."""
    s, runs = str(folder), {"runs": [kw["run"]]} if "run" in kw else {}
    out = {}
    for name, call in {"metrics": lambda: app.metrics(store=s, **runs), "weakspots": lambda: app.weakspots(store=s, min_labels=1, min_recordings=1, **runs),
                       "why": lambda: app.why(store=s, **runs)}.items():
        res = ok(call())
        out[name] = (res["runs"][0]["match_set_id"], [m["text"] for m in res["messages"]])
    asked = ok(app.ask(store=s, question="q3", draws=100))
    exported = ok(app.export(store=s, **kw))
    page = ok(app.report(store=s, no_file=True, **kw))
    return {**out, "ask": (asked["answers"][0]["match_set_id"], asked["notes"]), "export": (exported["match_set_id"], exported["notes"]),
            "report": ("", [n["text"] for n in page["data"]["notes"]])}


def test_numbers_come_from_the_pinned_version_and_another_one_is_said(tmp_path, made, two_versions):
    (v1, v2), (old, new) = two_versions["versions"], two_versions["matches"]
    folder = tmp_path / "m"
    ok(app.link(store=str(folder), base=str(two_versions["base"]), dataset_version=v1))
    assert ok(app.take_run(from_store=str(two_versions["base"]), run="A", store=str(folder)))["match_sets"] == sorted((old, new))
    for kw in ({}, {"run": "A"}, {"run": two_versions["run"]}):  # the newer match set is on the version the folder does not work on
        for name, (match_set, notes) in answers(folder, **kw).items():
            assert match_set in ("", old) and not any("dataset version" in n and "works on" in n for n in notes), name
    exact = ok(app.metrics(store=str(folder), runs=[new]))  # an id stays as asked, and is said
    assert exact["runs"][0]["match_set_id"] == new and any(v2[:8] in m["text"] and v1[:8] in m["text"] for m in exact["messages"])

    moved = tmp_path / "moved"  # no match set on the pin: the newest one, with a note that names both versions
    ok(app.link(store=str(moved), base=str(two_versions["base"]), dataset_version=v1))
    add_and_match(moved, made["base"], "A", "seed=1", made["rules"])
    assert ok(app.link(store=str(moved), dataset_version="latest"))["match_again"] is True
    for name, (match_set, notes) in answers(moved).items():
        assert match_set in ("", old)
        said = [n for n in notes if "works on" in n]
        assert len(said) == 1 and (name == "report" or (v1[:8] in said[0] and v2[:8] in said[0])), (name, notes)


# ------------------------------------------------------------------------------------------------------------------ more about the link
@pytest.mark.parametrize("path", ["//localhost/no_share/x", "\\\\localhost\\no_share\\x", "\\\\?\\C:\\x", "//./pipe/x"])
def test_a_link_file_cannot_send_the_program_to_another_machine(tmp_path, made, monkeypatch, path):
    if os.name != "nt" and "\\" in path:
        pytest.skip("a backslash is part of a name here")
    from sensor_state.store import link as link_mod

    folder = tmp_path / "m"
    ok(app.link(store=str(folder), base=str(made["base"])))
    doc = link_file(folder)
    doc["base"]["path"] = path
    (folder / "link.json").write_text(json.dumps(doc), encoding="utf-8")
    opened: list[str] = []
    real = link_mod.open_location
    monkeypatch.setattr(link_mod, "open_location", lambda p: (opened.append(p), real(p))[1])
    for res in (sensor_state.validate(store=str(folder)), app.link(store=str(folder))):
        assert res.exit_code == 2 and res.problems[0].code == "LINK" and "--base" in res.problems[0].text
    assert opened == [str(folder)]  # link opens the folder itself; the address was never touched
    assert ok(sensor_state.validate(store=str(folder), base=str(made["base"])))["finished"]
    share = link_mod._share(path.replace("\\", "/"))
    assert os.name != "nt" or link_mod._share(share + "/results/m") == share  # a folder on the same share may name it


def test_a_base_that_cannot_be_read_is_an_error_of_the_link(tmp_path, made, monkeypatch):
    from sensor_state.store import link as link_mod

    folder = tmp_path / "m"
    ok(app.link(store=str(folder), base=str(made["base"])))
    good = link_file(folder)
    (folder / "link.json").write_text(json.dumps({**good, "base": {**good["base"], "path": "a\ud800b"}}), encoding="utf-8")
    res = sensor_state.validate(store=str(folder))
    assert res.exit_code == 2 and res.problems[0].code == "LINK"
    (res.problems[0].where + res.problems[0].text).encode("utf-8")  # can be printed
    (folder / "link.json").write_text(json.dumps(good), encoding="utf-8")

    def broken(loc: Any) -> bool:
        raise PermissionError("no")

    monkeypatch.setattr(link_mod, "check_layout", broken)
    res = sensor_state.validate(store=str(folder))
    assert res.exit_code == 2 and res.problems[0].code == "LINK" and "PermissionError" in res.problems[0].text


def test_a_repaired_link_keeps_the_version_or_says_that_it_is_lost(tmp_path, made, two_versions):
    v1, v2 = two_versions["versions"]
    base, folder = str(two_versions["base"]), tmp_path / "m"
    ok(app.link(store=str(folder), base=base, dataset_version=v1))
    run = ok(app.add_run(store=str(folder), reader="synthetic", data=str(made["base"]), reader_options=["seed=1"], run_name="A"))["run_id"]
    (folder / "link.json").write_text("{", encoding="utf-8")
    lost = ok(app.link(store=str(folder), base=base))  # a run that was never matched: nothing tells the version
    assert lost["base"]["dataset_version"] == v2 and lost["match_again"] is True and "lost" in lost["note"]
    ok(app.link(store=str(folder), dataset_version=v1))
    ok(app.match(store=str(folder), run=run, rules_file=str(made["rules"])))
    for damage in (lambda: (folder / "link.json").write_text("{", encoding="utf-8"), (folder / "link.json").unlink):
        damage()
        back = ok(app.link(store=str(folder), base=base))
        assert back["base"]["dataset_version"] == v1 and back["match_again"] is False and v1[:8] in back["note"]
    assert ok(app.link(store=str(folder)))["note"] is None
    other = tmp_path / "other"
    there = other_version(other, "1")
    (folder / "link.json").write_text("{", encoding="utf-8")
    gone = ok(app.link(store=str(folder), base=str(other)))  # this base does not have the version of the match set
    assert gone["base"]["dataset_version"] == there and gone["match_again"] is True and "lost" in gone["note"]


def test_base_and_result_file_are_checked_before_anything_is_written(tmp_path, made, read_only, capsys):
    folder, typo = tmp_path / "m", tmp_path / "typo"
    ok(app.link(store=str(folder), base=str(made["base"])))
    read_only(made["base"])
    res = app.add_run(store=str(typo), base=str(made["base"]), reader="synthetic", data=str(made["base"]), run_name="A")
    assert res.exit_code == 2 and "use link first" in res.problems[0].text and not typo.exists()
    target = str(made["base"] / "r.json")
    for args in (["list", "--store", str(folder)], ["gc", "--store", str(folder)], ["link", "--store", str(tmp_path / "n"), "--base", str(made["base"])]):
        assert cli.main([*args, "--result-file", target, "--json"]) == 2
        env = json.loads(capsys.readouterr().out)
        assert env["problems"][0]["code"] == "LINK" and "--result-file" in env["problems"][0]["text"]
    assert not (tmp_path / "n").exists()
    assert cli.main(["list", "--store", str(folder), "--result-file", str(folder / "r.json"), "--json"]) == 0 and (folder / "r.json").is_file()


def test_duckdb_spills_into_a_folder_of_its_own_in_the_temp_folder(tmp_path, made, monkeypatch):
    import tempfile

    from sensor_state.metrics.rows import open_run
    from sensor_state.store.duckdb_compat import connect

    ok(app.link(store=str(tmp_path / "m"), base=str(made["base"])))
    add_and_match(tmp_path / "m", made["base"], "A", "seed=1", made["rules"])
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "temp"))
    (tmp_path / "temp").mkdir()
    cons = [open_run(str(tmp_path / "m"), None).con, connect(threads=1)]
    places = [Path(c.execute("SELECT current_setting('temp_directory')").fetchone()[0]) for c in cons]  # type: ignore[index]
    assert places[0] != places[1] and {p.parent for p in places} == {tmp_path / "temp"}
    cons[1].execute("SET memory_limit='60MB'")
    cons[1].execute("CREATE TEMP TABLE t AS SELECT i, hash(i) AS h, repeat(chr(65 + (i % 20)::INT), 200) || i AS s FROM range(1000000) r(i)")
    assert any(places[1].iterdir())
    for c in cons:
        c.close()
    assert not places[1].exists()


def test_the_repair_command_keeps_the_base_of_the_caller(tmp_path, made):
    from sensor_state.metrics.engine import match_command
    from sensor_state.metrics.rows import open_run

    folder = str(tmp_path / "m")
    ok(app.link(store=folder, base=str(made["base"])))
    add_and_match(tmp_path / "m", made["base"], "A", "seed=1", made["rules"])
    with_base = open_existing(folder, base=str(made["base"]))
    assert f"--store {folder} --base {made['base'].as_posix()} --run" in match_command(with_base, open_run(with_base, None))
    assert "--base" not in match_command(folder, open_run(folder, None))


# -------------------------------------------------------------------------------------------------------------- take-run, harder cases
def first_file(store: Path, kind: str, ident: str, table: str) -> Path:
    manifest = json.loads((store / kind / ident / "manifest.json").read_text(encoding="utf-8"))
    return store / next(iter(manifest["files"][table]["recordings"].values()))["file"]


def flip(path: Path) -> None:
    data = path.read_bytes()
    path.write_bytes(data[:50] + bytes([data[50] ^ 0xFF]) + data[51:])


def test_a_damaged_source_never_touches_a_file_that_is_there(tmp_path, made, monkeypatch):
    """Two takes at once: this one listed the folder before the other one finished, and its source is damaged."""
    bad, folder = tmp_path / "bad", tmp_path / "m"
    shutil.copytree(made["combined"], bad)
    run_id, _ = made["ids"][0]
    victim = first_file(bad, "runs", run_id, "prediction")
    flip(victim)
    ok(app.link(store=str(folder), base=str(made["base"])))
    real = take_mod.Objects

    def late(loc: Any) -> Any:
        seen = real(loc)
        monkeypatch.setattr(take_mod, "Objects", real)
        ok(app.take_run(from_store=str(made["combined"]), run="A", store=str(folder)))
        return seen

    monkeypatch.setattr(take_mod, "Objects", late)
    res = app.take_run(from_store=str(bad), run="A", store=str(folder))
    assert res.exit_code == 2 and "damaged" in res.problems[0].text
    assert first_file(folder, "runs", run_id, "prediction").read_bytes() == first_file(made["combined"], "runs", run_id, "prediction").read_bytes()
    assert not list((folder / "objects").glob("*.partial")) and ok(app.metrics(store=str(folder)))["answers"]


@pytest.mark.parametrize("damage", ["file", "missing", "manifest"])
def test_a_damaged_match_set_does_not_keep_the_run_back(tmp_path, made, damage):
    source, folder = tmp_path / "copy", tmp_path / "m"
    shutil.copytree(made["combined"], source)
    run_id, match_id = made["ids"][0]
    if damage == "manifest":
        (source / "matches" / match_id / "manifest.json").write_text("{", encoding="utf-8")
    elif damage == "missing":
        first_file(source, "matches", match_id, "match").unlink()
    else:
        flip(first_file(source, "matches", match_id, "match"))
    ok(app.link(store=str(folder), base=str(made["base"])))
    res = app.take_run(from_store=str(source), run="A", store=str(folder))
    assert res.exit_code == 1 and [p.code for p in res.problems] == ["MATCH_NOT_TAKEN"] and match_id[:8] in res.problems[0].text
    assert units(folder) == {"run": [run_id], "match": [], "setassign": []} and res.result["status"] == "taken"
    assert ok(app.match(store=str(folder), run=run_id, rules_file=str(made["rules"])))["match_set_id"] == match_id  # no GPU
    assert app.take_run(from_store=str(source), run="A", store=str(folder)).exit_code == 0  # it is here now, whatever the source has


def test_a_match_set_on_the_pin_is_enough(tmp_path, made, two_versions):
    """The base lacks the second dataset version of the source: a note, no problem. The same for a damaged match set beside a good one."""
    old, new = two_versions["matches"]
    folder, second = tmp_path / "m", tmp_path / "n"
    ok(app.link(store=str(folder), base=str(made["base"])))
    res = ok(app.take_run(from_store=str(two_versions["base"]), run="A", store=str(folder)))
    assert res["match_sets"] == [old] and res["dataset_versions_missing"] == [two_versions["versions"][1]] and "stay behind" in res["notes"][0]
    source = tmp_path / "copy"
    shutil.copytree(two_versions["base"], source)
    (source / "matches" / new / "manifest.json").write_text("{", encoding="utf-8")
    ok(app.link(store=str(second), base=str(two_versions["base"]), dataset_version=two_versions["versions"][0]))
    res = ok(app.take_run(from_store=str(source), run="A", store=str(second)))
    assert res["match_sets"] == [old] and new[:8] in res["notes"][0]


def test_take_run_does_not_change_the_set_of_another_run(tmp_path, made):
    """The base has a set `mine` that run A uses; the source of run B has another one of that name."""
    base, source, folder = tmp_path / "facts", tmp_path / "copy", tmp_path / "m"
    shutil.copytree(made["base"], base)
    shutil.copytree(made["combined"], source)
    ok(app.sensor_sets(action="new", store=str(base), from_name="gt_offline", new_name="mine"))
    ok(app.link(store=str(folder), base=str(base)))
    add_and_match(folder, base, "A", "seed=1", made["rules"])
    ok(app.sensor_sets(action="assign", store=str(folder), run="A", set_name="mine"))
    ok(app.sensor_sets(action="new", store=str(source), from_name="1v5r", new_name="mine"))
    ok(app.sensor_sets(action="assign", store=str(source), run="B", set_name="mine"))
    before = ok(app.metrics(store=str(folder), runs=["A"]))["sensor_set"]
    res = app.take_run(from_store=str(source), run="B", store=str(folder))
    assert res.exit_code == 2 and "sets new --from mine" in res.problems[0].text and len(units(folder)["run"]) == 1
    assert not (folder / "sets").exists() and ok(app.metrics(store=str(folder), runs=["A"]))["sensor_set"] == before
    ok(app.sensor_sets(action="new", store=str(source), from_name="mine", new_name="mine_b"))  # the way out that the text names
    ok(app.sensor_sets(action="assign", store=str(source), run="B", set_name="mine_b"))
    assert ok(app.take_run(from_store=str(source), run="B", store=str(folder)))["sensor_set"]["set"] == "mine_b"
    ok(app.sensor_sets(action="assign", store=str(folder), run="B", set_name="gt_offline"))
    again = ok(app.take_run(from_store=str(source), run="B", store=str(folder)))  # the set the folder uses, not the one of the source
    assert again["status"] == "nothing_to_do" and again["sensor_set"]["set"] == "gt_offline"


def test_nothing_of_the_set_is_left_when_the_run_is_refused(tmp_path, made):
    source, folder = tmp_path / "copy", tmp_path / "m"
    shutil.copytree(made["combined"], source)
    ok(app.sensor_sets(action="new", store=str(source), from_name="1v5r", new_name="mine"))
    ok(app.sensor_sets(action="assign", store=str(source), run="A", set_name="mine"))
    flip(first_file(source, "runs", made["ids"][0][0], "prediction"))
    ok(app.link(store=str(folder), base=str(made["base"])))
    assert app.take_run(from_store=str(source), run="A", store=str(folder)).exit_code == 2
    assert units(folder) == {"run": [], "match": [], "setassign": []} and not (folder / "sets").exists()


def test_an_older_run_taken_later_is_said(tmp_path, made):
    source, folder = tmp_path / "copy", tmp_path / "m"
    shutil.copytree(made["combined"], source)
    for (run_id, _), day in zip(made["ids"], ("01", "02"), strict=True):
        path = source / "runs" / run_id / "manifest.json"
        path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), "created_utc": f"2026-01-{day}T00:00:00+00:00"}), encoding="utf-8")
    ok(app.link(store=str(folder), base=str(made["base"])))
    assert ok(app.take_run(from_store=str(source), run="B", store=str(folder)))["notes"] == []
    res = ok(app.take_run(from_store=str(source), run="A", store=str(folder)))
    assert "older" in res["notes"][0] and made["ids"][1][0][:8] in res["notes"][0]
    assert ok(app.take_run(from_store=str(source), run="A", store=str(folder)))["notes"] == []


def test_a_source_of_a_newer_program_is_refused(tmp_path, made):
    source, folder = tmp_path / "first", tmp_path / "m"
    ok(app.link(store=str(source), base=str(made["base"])))
    add_and_match(source, made["base"], "A", "seed=1", made["rules"])
    (source / "link.json").write_text(json.dumps({**link_file(source), "link_version": 2}), encoding="utf-8")
    ok(app.link(store=str(folder), base=str(made["base"])))
    res = app.take_run(from_store=str(source), run="A", store=str(folder))
    assert res.exit_code == 2 and "update this program" in res.problems[0].text and units(folder)["run"] == []


def test_two_takes_at_once_show_the_run_once(tmp_path, made):
    folder = tmp_path / "m"
    ok(app.link(store=str(folder), base=str(made["base"])))
    args = [sys.executable, "-B", "-m", "sensor_state", "take-run", "--from", str(made["combined"]), "--run", "A", "--store", str(folder), "--json"]
    jobs = [subprocess.Popen(args, env={**os.environ, "PYTHONPATH": SRC}, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(2)]
    for j in jobs:
        out, err = j.communicate(timeout=300)
        assert j.returncode == 0, (out, err)
    run_id, match_id = made["ids"][0]
    for f in list((folder / "catalog").iterdir()):  # the worst case, whatever the two did: both saw that the run was not there
        shutil.copy(f, f.with_name("2099" + f.name[4:]))
    assert units(folder) == {"run": [run_id], "match": [match_id], "setassign": []}
    contents = ok(sensor_state.list_contents(store=str(folder)))["contents"]
    assert len(contents["models"][0]["imports"]) == 1 and len(contents["matching"]) == 1
    assert ok(app.metrics(store=str(folder), runs=["A"]))["answers"] and not list((folder / "objects").glob("*.partial"))


def test_a_table_is_read_from_the_base_that_is_given_not_from_the_place_in_the_link(tmp_path, made):
    folder, moved = tmp_path / "m", tmp_path / "moved"
    shutil.copytree(made["base"], tmp_path / "base")
    ok(app.link(store=str(folder), base=str(tmp_path / "base")))
    (tmp_path / "base").rename(moved)
    with pytest.raises(UsageError):
        sensor_state.read_table(str(folder), "frame")
    assert sensor_state.read_table(str(folder), "frame", base=str(moved)).num_rows == sensor_state.read_table(str(made["base"]), "frame").num_rows


@pytest.mark.parametrize(("there", "fails"), [(b"same", False), (b"other", True), (None, True)])
def test_a_denied_rename_counts_only_when_the_very_same_file_is_there(tmp_path, monkeypatch, there, fails):
    """Windows denies a rename while another process puts the same file."""
    loc, target = open_location(str(tmp_path)), tmp_path / "x.json"
    if there is not None:
        target.write_bytes(there)

    def denied(*_a: Any) -> None:
        raise PermissionError("denied")

    monkeypatch.setattr("sensor_state.store.location.os.replace", denied)
    if fails:
        with pytest.raises(PermissionError):
            loc.put_small(loc.path("x.json"), b"same")
    else:
        loc.put_small(loc.path("x.json"), b"same")
    assert not list(tmp_path.glob("*.partial")) and (target.read_bytes() if there is not None else None) == there


@pytest.mark.parametrize("error", [PermissionError("the target cannot be read"), OSError("disk full")])
def test_every_other_failure_of_a_put_is_still_an_error(tmp_path, monkeypatch, error):
    loc = open_location(str(tmp_path))
    (tmp_path / "x.json").write_bytes(b"same")

    def denied(*_a: Any) -> None:
        raise PermissionError("denied") if isinstance(error, PermissionError) else error

    def unreadable(*_a: Any) -> bytes:
        raise error

    monkeypatch.setattr("sensor_state.store.location.os.replace", denied)
    monkeypatch.setattr(type(loc), "read_bytes", unreadable)
    with pytest.raises(OSError, match=str(error)):
        loc.put_small(loc.path("x.json"), b"same")
