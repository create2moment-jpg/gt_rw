"""What is noted beside a run (``label``): read from the catalog, shown with the model, never a guess."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import helpers  # sets the path to the backend
import pytest
from gtdebug_backend.result_layers import catalogue as CAT
from gtdebug_backend.result_layers import labels as L
from gtdebug_backend.sensor_state_view.service import View
from gtdebug_backend.settings import registry as REG

WS = Path(helpers.WS)
SRC = WS / "modules" / "sensor_state" / "src"
A, B, C = "a" * 32, "b" * 32, "c" * 32


def entry(run: str, **fields) -> dict:
    return {"kind": "label", "id": run, "run_id": run, **fields}


def test_the_newest_note_counts_and_a_longer_run_keeps_the_one_of_its_start():
    runs = {A: {"id": A, "checkpoint_sha256": "1" * 64}, B: {"id": B, "checkpoint_sha256": "1" * 64, "appended_from": [A]}, C: {"id": C}}
    got = L.notes([entry(A, training_run="r1", checkpoint_name="a.ckpt"), entry(A, training_run="r1", checkpoint_name="last.ckpt", tags=["x", "y"], remark="n\x00ote")], runs)
    assert got[A] == got[B] == {"training_run": "r1", "checkpoint_name": "last.ckpt", "tags": "x, y", "remark": "note", "other_file": False}
    assert got[C] == L.NOTHING


def test_two_files_with_one_name_are_told_apart():
    same = {"training_run": "team:r1", "checkpoint_name": "last.ckpt"}
    runs = {A: {"checkpoint_sha256": "1" * 64}, B: {"checkpoint_sha256": "2" * 64}, C: {"checkpoint_sha256": "2" * 64}}
    got = L.notes([entry(A, **same), entry(B, training_run="r1", checkpoint_name="last.ckpt"), entry(C, training_run="r2", checkpoint_name="last.ckpt")], runs)
    assert (got[A]["other_file"], got[B]["other_file"], got[C]["other_file"]) == (True, True, False)


@pytest.mark.parametrize("bad", [None, 3, {"a": 1}, "", "  "])
def test_a_note_that_is_no_text_is_nothing(bad):
    got = L.notes([entry(A, training_run=bad, checkpoint_name=bad, tags=bad, remark=bad)], {A: {"checkpoint_sha256": "1" * 64}})
    assert got[A] == L.NOTHING


@pytest.mark.skipif(not SRC.is_dir(), reason="the sensor_state module is not in this checkout")
def test_a_label_of_the_module_is_in_the_catalogue_and_in_the_player(tmp_path):
    pytest.importorskip("duckdb")
    root = tmp_path / "store"
    env = {**os.environ, "PYTHONPATH": str(SRC), "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}

    def cli(*args: str) -> None:
        p = subprocess.run([sys.executable, "-B", "-m", "sensor_state", *args], env=env, capture_output=True, text=True, timeout=120, check=False)
        assert p.returncode == 0, p.stderr[-800:] + p.stdout[-800:]

    cli("build", "--reader", "synthetic", "--data", "basic", "--out", str(root), "--workers", "1")
    cli("add-run", "--store", str(root), "--data", str(root), "--reader", "synthetic", "--run-name", "m", "--checkpoint-sha256", "ab" * 32)
    cli("match", "--store", str(root), "--workers", "1")
    prev = REG.set_registry(REG.SettingsRegistry(str(WS), env={"GTWB_SENSOR_STATE_ENABLED": "1", "GTWB_SENSOR_STATE_STORE_FOLDER": str(root)},
                                                 user_file=str(tmp_path / "u.toml")))
    try:
        view = View()
        stub = lambda models: {k: {"name": n, "slot": 0, "line": "solid", "role": "", "saved": False} for k, n in models}   # noqa: E731
        assert CAT.catalogue(view, stub)["models"][0]["meta"]["training_run"] is None
        cli("label", "--store", str(root), "--run", "m", "--training-run", "team:run_7", "--checkpoint-name", "last.ckpt")
        doc = CAT.catalogue(view, stub)                                      # the new entry is seen without a restart
        meta = doc["models"][0]["meta"]
        assert (meta["training_run"], meta["checkpoint_name"], meta["other_file"]) == ("team:run_7", "last.ckpt", False)
        from gtdebug_backend.result_layers.store_provider import StoreLayers
        rk = doc["recordings"][0]["recording_key"]
        assert StoreLayers(view).layers(rk)[1][0].meta["training_run"] == "team:run_7"
    finally:
        REG.set_registry(prev)
