"""The versions of the data for the card "Results store": the module is asked only when there are several dataset versions, an answer is kept until
the store changes, a result says which version it was matched with, and the routes have the gate of the other routes of the card."""
from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import helpers
import pytest
from gtdebug_backend.api.errors import StoreError
from gtdebug_backend.ext import result_layers as EXT
from gtdebug_backend.result_layers import catalogue as CAT
from gtdebug_backend.result_layers import versions as V
from gtdebug_backend.sensor_state_view import linked as LK

pytest.importorskip("duckdb")
pytest.importorskip("pyarrow")
SRC = Path(helpers.WS) / "modules" / "sensor_state" / "src"
if not SRC.is_dir():
    pytest.skip("the sensor_state module is not in this checkout", allow_module_level=True)


def cli(*args: str) -> dict:
    env = {**os.environ, "PYTHONPATH": str(SRC), "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    p = subprocess.run([sys.executable, "-B", "-m", "sensor_state", *args, "--json"], env=env, capture_output=True, text=True, timeout=120, check=False)
    assert p.returncode == 0, p.stderr[-800:] + p.stdout[-800:]
    return json.loads(p.stdout)["result"]


def test_versions_changes_and_the_version_of_a_result(tmp_path, monkeypatch):
    root = tmp_path / "store"
    view: Any = SimpleNamespace(store_root=lambda: root)
    calls: list[tuple] = []
    run = V._runner.run
    monkeypatch.setattr(V._runner, "run", lambda *a, **k: calls.append(a) or run(*a, **k))
    build = ("build", "--reader", "synthetic", "--out", str(root), "--set", 'build.facts=["object_motion"]')

    def one_name() -> None:                                                             # the synthetic reader puts the size into the name
        for p in (root / "datasets").glob("*/manifest.json"):
            p.write_text(json.dumps({**json.loads(p.read_text(encoding="utf-8")), "dataset_name": "d"}), encoding="utf-8")

    old = cli(*build, "--data", "scale:2:3:5")["dataset_version"]
    assert V.versions(view) == {"versions": []} and calls == []                         # one version: no process
    cli("add-run", "--store", str(root), "--data", str(root), "--reader", "synthetic", "--run-name", "m")
    cli("match", "--store", str(root))
    part = cli(*build, "--data", "scale:2:3:5", "--limit-recordings", "1")["dataset_version"]
    assert V.versions(view) == {"versions": []} and len(calls) == 1                     # two builds of the same data
    new = cli(*build, "--data", "scale:3:3:6")["dataset_version"]
    one_name()
    rows = V.versions(view)["versions"]
    assert [r["id"] for r in rows] == [new, old] and set(rows[1]["ids"]) == {old, part}
    n = len(calls)
    assert V.versions(view)["versions"] == rows and len(calls) == n                     # kept until the store changes
    words = V.changes(view)["changes"]["words"]
    assert words[0].startswith("Sequences: ") and len(calls) == n + 1
    (model,) = CAT.build(root)[0]["models"]
    assert model["state"] == "not_matched" and model["matched_version"] == old          # it says to which data its scores belong
    cli("match", "--store", str(root))
    (model,) = CAT.build(root)[0]["models"]
    assert model["state"] == "ready" and model["matched_version"] == new


def test_a_results_folder_shows_the_versions_of_its_base_store(tmp_path, monkeypatch):
    base, folder = tmp_path / "base", tmp_path / "model"
    view: Any = SimpleNamespace(store_root=lambda: folder)
    monkeypatch.setattr(LK, "value", lambda key: str(base) if key == "sensor_state.store_folder" else None)
    limits: list[float] = []
    run = V._runner.run
    monkeypatch.setattr(V, "value", lambda key: {"sensor_state.metrics_timeout_s": 77}[key])
    monkeypatch.setattr(V._runner, "run", lambda client, argv, timeout: limits.append(timeout) or run(client, argv, 120.0))

    def build(data: str) -> str:
        ident = cli("build", "--reader", "synthetic", "--out", str(base), "--set", 'build.facts=["object_motion"]', "--data", data)["dataset_version"]
        p = base / "datasets" / ident / "manifest.json"
        p.write_text(json.dumps({**json.loads(p.read_text(encoding="utf-8")), "dataset_name": "d"}), encoding="utf-8")
        return ident

    old = build("scale:2:3:5")
    cli("link", "--store", str(folder), "--base", str(base))
    assert V.versions(view) == {"versions": []} and limits == []                        # the base has one: no process
    new = build("scale:3:3:6")                                                          # only the base changes, not the results folder
    assert [r["id"] for r in V.versions(view)["versions"]] == [new, old]
    got = V.changes(view)["changes"]
    assert (got["old"]["id"], got["new"]["id"]) == (old, new) and limits == [77.0, 77.0]    # the time limit of the settings
    third = build("scale:4:3:6")
    rows = V.versions(view)["versions"]                                                 # a kept answer does not outlive a new build in the base
    assert [r["id"] for r in rows] == [third, old] and set(rows[0]["ids"]) == {third, new}


def test_a_version_is_used_by_every_part_from_then_on(tmp_path, monkeypatch):
    root, folder = tmp_path / "store", tmp_path / "model"
    build = ("build", "--reader", "synthetic", "--out", str(root), "--set", 'build.facts=["object_motion"]', "--data")
    old, new = (cli(*build, f"scale:{n}:3:5")["dataset_version"] for n in (2, 3))
    user: list[str | None] = [None]
    app = SimpleNamespace(ext_state={EXT.NAME: {"view": SimpleNamespace(store_root=lambda: root), "import": SimpleNamespace(state=lambda: {"state": "idle"})}})
    monkeypatch.setattr(EXT.SV, "enabled", lambda: True)
    monkeypatch.setattr(EXT.LAUNCHER, "get", lambda app: SimpleNamespace(store_user=lambda folder: user[0]))

    def post(doc: Any) -> dict:
        return EXT.handle(app, "POST", ["versions", "use"], {}, json.dumps(doc).encode())

    assert CAT.default_version(root) == new
    user[0] = "the night"
    with pytest.raises(StoreError, match="the night is writing"):
        post({"id": old})
    user[0] = None
    for bad in ({}, {"id": 3}, {"id": "--json"}, {"id": "gone"}, {"id": old, "x": 1}):
        with pytest.raises(StoreError):
            post(bad)
    assert CAT.default_version(root) == new
    assert post({"id": old})["used"]["status"] == "in_use"
    assert CAT.default_version(root) == old
    cli("add-run", "--store", str(root), "--data", str(root), "--reader", "synthetic", "--run-name", "m")
    assert cli("match", "--store", str(root))["dataset_version"] == old                 # the module works on the same one
    cli("link", "--store", str(folder), "--base", str(root))
    with pytest.raises(StoreError, match="results folder"):
        V.use(folder, new)


def test_the_routes_are_behind_the_switch_and_read_only(monkeypatch):
    app = SimpleNamespace(ext_state={})
    monkeypatch.setattr(EXT.SV, "enabled", lambda: False)
    for route in ("versions", "changes"):
        with pytest.raises(StoreError):
            EXT.handle(app, "GET", [route], {}, None)
    monkeypatch.setattr(EXT.SV, "enabled", lambda: True)
    for route in ("versions", "changes"):
        with pytest.raises(StoreError):
            EXT.handle(app, "POST", [route], {}, b"{}")
    assert "strict_guard" in inspect.getsource(EXT.request_guard)
