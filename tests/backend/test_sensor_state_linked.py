"""Results folders (one model per folder, the scene facts in a store that is only read): the workbench reads one like a store with both, takes the
scene facts only from the settings, and a run of a shared store gets a folder of its own (tools/sensor_state/take_run.py)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import helpers
import pytest
from gtdebug_backend.api.errors import BadRequest, NotFound
from gtdebug_backend.ext import paths as XP
from gtdebug_backend.paths_page import rows as PATHS
from gtdebug_backend.result_layers import catalogue as CAT
from gtdebug_backend.result_layers import import_job as IMPORT
from gtdebug_backend.sensor_state_view import linked as LK
from gtdebug_backend.sensor_state_view import results as R
from gtdebug_backend.sensor_state_view.service import View
from gtdebug_backend.settings import registry as REG

for need in ("duckdb", "numpy", "pyarrow"):
    pytest.importorskip(need)
WS = Path(helpers.WS)
SRC = WS / "modules" / "sensor_state" / "src"
TAKE = WS / "tools" / "sensor_state" / "take_run.py"
if not SRC.is_dir():
    pytest.skip("the sensor_state module is not in this checkout", allow_module_level=True)


def cli(*args: str) -> None:
    env = {**os.environ, "PYTHONPATH": str(SRC), "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    p = subprocess.run([sys.executable, "-B", "-m", "sensor_state", *args], env=env, capture_output=True, text=True, timeout=120, check=False)
    assert p.returncode == 0, p.stderr[-800:] + p.stdout[-800:]


def take(mode: str, source: Path | str, run: str, store: Path, base: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-I", "-B", str(TAKE), "--mode", mode, "--from", str(source), "--run", run, "--store", str(store), "--base", str(base)],
                          capture_output=True, text=True, timeout=300, check=False)


def listing(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "folder" for p in sorted(root.rglob("*"))}


@pytest.fixture(scope="module")
def made(tmp_path_factory) -> dict[str, Path]:
    """``shared``: scene facts and two matched models in one store. ``other``: the same data built apart, with one more recording (another version).
    ``results``: model_a taken out of ``shared``."""
    tmp = tmp_path_factory.mktemp("linked")
    shared, other, results = tmp / "shared", tmp / "other", tmp / "shared_results" / "model_a"
    build = ["build", "--reader", "synthetic", "--data", "basic", "--workers", "1"]
    cli(*build, "--out", str(shared), "--limit-recordings", "1")
    cli(*build, "--out", str(other))
    for n, name in enumerate(("model_a", "model_b")):
        cli("add-run", "--store", str(shared), "--data", str(shared), "--reader", "synthetic", "--option", "miss_rate=0.2", "--option", f"seed={n + 1}", "--run-name", name)
        cli("match", "--store", str(shared), "--workers", "1")
    before = listing(shared)
    r = take("take", shared, "model_a", results, shared)
    assert r.returncode == 0 and "TAKE_RUN_USE" in r.stdout, r.stdout + r.stderr
    assert listing(shared) == before, "the store the run comes from is only read"
    return {"tmp": tmp, "shared": shared, "other": other, "results": results}


@pytest.fixture()
def view(tmp_path):
    """A view with these folders in its settings."""
    prev = REG.set_registry(None)

    def make(store: Path | str, results: Path | str = "") -> View:
        REG.set_registry(REG.SettingsRegistry(str(WS), env={"GTWB_SENSOR_STATE_ENABLED": "1", "GTWB_SENSOR_STATE_STORE_FOLDER": str(store),
                                                            "GTWB_SENSOR_STATE_RESULTS_FOLDER": str(results)}, user_file=str(tmp_path / "u.toml")))
        CAT._cache.clear()
        return View()
    yield make
    REG.set_registry(prev)


def stub(models):
    return {k: {"name": n, "slot": i, "line": "solid", "role": "", "saved": False} for i, (k, n) in enumerate(models)}


def test_a_results_folder_is_read_like_a_store_with_both(made, view):
    v = view(made["shared"])
    want = v.rows({"limit": ["5"]})
    whole = CAT.catalogue(v, stub)
    v = view(made["shared"], made["results"])
    assert v.store_root() == made["results"] and v.status()["store"]["state"] == "ok"
    assert v.rows({"limit": ["5"]}) == want
    assert len(v.versions()["versions"]) == 1
    doc = CAT.catalogue(v, stub)
    assert [m["name"] for m in doc["models"]] == ["model_a"] and doc["store"]["facts"] == whole["store"]["facts"] and doc["store"]["facts_path"] == str(made["shared"])
    a = next(m for m in whole["models"] if m["name"] == "model_a")
    assert {k: x for k, x in doc["models"][0].items() if k not in ("slot",)} == {k: x for k, x in a.items() if k not in ("slot",)}
    assert "facts_path" not in whole["store"]
    assert [s["run_name"] for s in R.overview(made["results"])["match_sets"]] == ["model_a"]
    facts = IMPORT.read_store(made["results"], [])
    assert facts is not None and facts.frame_files and facts.has_times


def test_commands_get_the_store_of_the_scene_facts_from_the_settings(made, view):
    view(made["shared"], made["results"])
    assert LK.store_args(made["results"]) == [f"--store={made['results']}", f"--base={made['shared']}"]
    assert LK.store_args(made["shared"]) == [f"--store={made['shared']}"]


def test_the_path_in_the_link_is_never_followed(made, view, tmp_path):
    own = tmp_path / "model_x"
    shutil.copytree(made["results"], own)
    link = json.loads((own / "link.json").read_text(encoding="utf-8"))
    link["base"]["path"] = str(made["other"])
    (own / "link.json").write_text(json.dumps(link), encoding="utf-8")
    v = view(made["shared"], own)
    assert v.reader(None).v.groups["object"].all_files()[0].is_relative_to(made["shared"])
    v = view(own)                                                      # the results folder alone, as the store: its hint would lead to `other`
    assert v.status()["store"]["state"] == "problem"
    with pytest.raises(BadRequest) as e:
        v.versions()
    assert "scene facts" in e.value.message and "Show results" in e.value.message


def test_every_wrong_folder_says_how_to_correct_it(made, view, tmp_path):
    for store, results, words in ((made["other"], made["results"], "belongs to other scene facts"), (made["shared"], made["other"], "is no results folder")):
        with pytest.raises(BadRequest) as e:
            view(store, results).versions()
        assert words in e.value.message
    with pytest.raises(NotFound) as gone:
        view(made["shared"], tmp_path / "deleted").versions()
    assert "Show results" in gone.value.message and "Results folder" in gone.value.message
    own = tmp_path / "model_y"
    shutil.copytree(made["results"], own)
    for text in ("{", "[]", '{"base": {"dataset_version": "../../x"}}', '{"base": {"dataset_version": "' + "0" * 70000 + '"}}'):
        (own / "link.json").write_text(text, encoding="utf-8")
        with pytest.raises(BadRequest) as e:
            view(made["shared"], own).versions()
        assert "damaged" in e.value.message
    assert PATHS.check_store(str(made["results"]))["state"] == "wrong" and PATHS.check_store(str(made["shared"]))["state"] == "found"


def test_the_paths_page_says_whether_the_open_results_folder_belongs_to_the_store(made, view, tmp_path):
    app = type("A", (), {"bind_host": "127.0.0.1", "ext_state": {}, "workspace_root": str(WS)})()
    for store, results, said in ((made["shared"], made["results"], "same"), (made["other"], made["results"], "other"), (made["shared"], "", ""), ("", made["results"], "other"),
                                 (made["shared"], tmp_path / "gone", "other"), (tmp_path / "typing mistake", made["results"], "unknown")):
        view(store, results)
        assert XP.handle(app, "GET", ["status"], {}, None)["store"]["results"] == said, (store, results)


def test_a_run_of_other_scene_facts_is_taken_and_then_matched_again(made, tmp_path):
    before, folder = listing(made["other"]), tmp_path / "model_b"
    r = take("take", made["shared"], "model_b", folder, made["other"])
    assert r.returncode == 1 and "Match again" in r.stdout, r.stdout + r.stderr
    assert list(folder.glob("runs/*/manifest.json")) and not list(folder.glob("matches/*"))
    r = take("match", "", "model_b", folder, made["other"])
    assert r.returncode == 0 and "TAKE_RUN_USE" in r.stdout and list(folder.glob("matches/*/manifest.json")), r.stdout + r.stderr
    assert listing(made["other"]) == before
    assert take("take", made["shared"], "model_b", folder, made["other"]).returncode == 0      # again: nothing is lost


def test_wrong_choices_are_refused_before_anything_is_written(made, tmp_path):
    shared, new = made["shared"], tmp_path / "x"
    for args, words in ((("take", shared, "--version", new, shared), "Run:"), (("take", shared, "model_a", shared / "x", shared), "must be apart"),
                        (("take", shared, "model_a", made["tmp"], shared), "must be apart"), (("take", tmp_path, "model_a", new, shared), "choose the store that has the run"),
                        (("take", shared, "model_a", new, tmp_path), "no scene facts in"), (("take", shared, "model_a", made["other"], shared), "scene facts of its own"),
                        (("match", "", "model_a", new, shared), "Take the run over")):
        r = subprocess.run([sys.executable, "-I", "-B", str(TAKE), "--mode", args[0], "--from", str(args[1]), f"--run={args[2]}", "--store", str(args[3]), "--base", str(args[4])],
                           capture_output=True, text=True, timeout=60, check=False)
        assert r.returncode == 2 and words in r.stdout, (args, r.stdout, r.stderr)
    assert not new.exists()
    r = take("take", shared, "no_such_run", new, shared)
    assert r.returncode == 2 and "no_such_run" in r.stdout, r.stdout + r.stderr
