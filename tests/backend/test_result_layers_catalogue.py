"""Result layers catalogue: which models exist for which recordings. A small store of the module (synthetic reader): one model on every
recording, one on the first recording only (with metadata), one imported and not matched, and a model matched twice (one row, the newest set)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import helpers
import pytest
from gtdebug_backend.result_layers import catalogue as CAT
from gtdebug_backend.result_layers.store_provider import StoreLayers
from gtdebug_backend.sensor_state_view import results as R
from gtdebug_backend.sensor_state_view.service import View
from gtdebug_backend.settings import registry as REG

pytest.importorskip("duckdb")
pytest.importorskip("numpy")
pytest.importorskip("pyarrow")
WS = Path(helpers.WS)
SRC = WS / "modules" / "sensor_state" / "src"
if not SRC.is_dir():
    pytest.skip("the sensor_state module is not in this checkout", allow_module_level=True)
RULES = "[rule.strict]\ndistance_m = 2.0\nsame_class = true\nscore_min = {s}\n"


def cli(*args: str) -> None:
    env = {**os.environ, "PYTHONPATH": str(SRC), "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    p = subprocess.run([sys.executable, "-B", "-m", "sensor_state", *args], env=env, capture_output=True, text=True, timeout=120, check=False)
    assert p.returncode == 0, p.stderr[-800:] + p.stdout[-800:]


def recordings(root: Path) -> list[str]:
    m = json.loads(next((root / "datasets").glob("*/manifest.json")).read_text(encoding="utf-8"))
    return sorted(m["files"]["object"]["recordings"])


@pytest.fixture(scope="module")
def store(tmp_path_factory) -> Path:
    tmp = tmp_path_factory.mktemp("catalogue")
    root = tmp / "store"
    cli("build", "--reader", "synthetic", "--data", "basic", "--out", str(root), "--workers", "1")
    keys = recordings(root)
    assert len(keys) >= 2, "the synthetic store needs two recordings"
    first = tmp / "first.txt"
    first.write_text(keys[0] + "\n", encoding="utf-8")
    add = ["add-run", "--store", str(root), "--data", str(root), "--reader", "synthetic", "--option", "miss_rate=0.2", "--option", "score_hit=0.5"]
    for n, s in enumerate((0.3, 0.5)):                                    # model A, matched twice: the second set is the newest
        (tmp / f"r{n}.txt").write_text(RULES.format(s=s), encoding="utf-8")
    cli(*add, "--run-name", "model_a", "--option", "seed=1")
    cli("match", "--store", str(root), "--rules", str(tmp / "r0.txt"), "--workers", "1")
    cli("match", "--store", str(root), "--rules", str(tmp / "r1.txt"), "--workers", "1")
    cli(*add, "--run-name", "model_b", "--option", "seed=2", "--recordings", str(first), "--model-family", "bevfusion", "--config-name", "cfg_b",
        "--checkpoint-sha256", "ab" * 32, "--change-note", "wider range")
    cli("match", "--store", str(root), "--rules", str(tmp / "r0.txt"), "--workers", "1")
    cli(*add, "--run-name", "model_c", "--option", "seed=3")              # imported, never matched
    second = tmp / "second.txt"
    second.write_text(keys[1] + "\n", encoding="utf-8")
    chain = [*add, "--run-name", "model_d", "--option", "seed=4"]       # a chain of two runs (append per chunk); only the first is matched
    cli(*chain, "--recordings", str(first))
    cli("match", "--store", str(root), "--rules", str(tmp / "r0.txt"), "--workers", "1")
    cli(*chain, "--recordings", str(second), "--append", "latest")
    chain = [*add, "--run-name", "model_e", "--option", "seed=5"]       # a chain of two that was never matched
    for n in range(2):
        cli(*chain, "--recordings", str((first, second)[n % 2]), *(["--append", "latest"] if n else []))
    return root


def stub(models):
    return {k: {"name": n, "slot": i, "line": "solid", "role": "", "saved": False} for i, (k, n) in enumerate(models)}


@pytest.fixture()
def doc(tmp_path, store):
    prev = REG.set_registry(REG.SettingsRegistry(str(WS), env={"GTWB_SENSOR_STATE_ENABLED": "1", "GTWB_SENSOR_STATE_STORE_FOLDER": str(store)},
                                                 user_file=str(tmp_path / "u.toml")))
    CAT._cache.clear()
    try:
        yield CAT.catalogue(View(), stub)
    finally:
        REG.set_registry(prev)


def by_name(doc, name):
    return next(m for m in doc["models"] if m["name"] == name)


def test_one_row_per_model_with_the_newest_match_set(doc, store):
    assert [m["name"] for m in doc["models"]] == ["model_a", "model_b", "model_c", "model_d", "model_e"]
    newest = [e["id"] for e in R._entries(store, "match") if R.manifest(store, "match", e["id"])["run_id"] == by_name(doc, "model_a")["run_id"]][-1]
    a = by_name(doc, "model_a")
    assert a["id"] == newest and a["state"] == "ready" and a["release_limit"] == 0.5 and a["release_limit_per_class"] is False and a["distances"] == [2.0]


def test_models_see_different_sequences(doc, store):
    keys = recordings(store)
    a, b = by_name(doc, "model_a"), by_name(doc, "model_b")
    assert a["n_recordings"] == len(keys) and b["n_recordings"] == 1
    rows = {r["recording_key"]: r for r in doc["recordings"]}
    assert set(rows) == set(keys)
    assert {a["id"], b["id"]} <= set(rows[keys[0]]["layers"])
    assert a["id"] in rows[keys[1]]["layers"] and b["id"] not in rows[keys[1]]["layers"]
    assert all(isinstance(r["frames"], int) and r["frames"] > 0 and r["labelled"] for r in rows.values())
    assert all(n <= rows[k]["frames"] for k, r in rows.items() for n in r["layers"].values())


def test_unmatched_run_is_listed_not_hidden(doc):
    c = by_name(doc, "model_c")
    assert c["state"] == "not_matched" and c["note"] == "not matched yet" and c["id"] == c["run_id"] and c["n_recordings"] > 0
    assert all(c["id"] not in r["layers"] for r in doc["recordings"])


def test_metadata_is_what_the_manifest_holds_and_missing_is_none(doc):
    b, a = by_name(doc, "model_b")["meta"], by_name(doc, "model_a")["meta"]
    assert (b["model_family"], b["config_name"], b["change_note"], b["max_boxes"]) == ("bevfusion", "cfg_b", "wider range", 224)
    assert b["checkpoint_sha256"] == "ab" * 6 and b["created_utc"] and b["source_kind"]
    assert a["model_family"] is None and a["checkpoint_sha256"] is None and a["change_note"] is None
    assert a["sensors"] is None and a["training_step"] is None and a["training_data"] is None


def test_meta_of_unit():
    m = CAT.meta_of({"checkpoint_sha256": "f" * 64, "sensors": ["lidar", "radar", ""], "change_note": "  ", "limits": {"score_min": 0.1, "max_boxes": True},
                     "model": {"training_step": 120000}, "config_name": "x\ny"})
    assert m["checkpoint_sha256"] == "f" * 12 and m["sensors"] == "lidar, radar" and m["change_note"] is None
    assert m["max_boxes"] is None and m["training_step"] == "120000" and m["config_name"] == "xy" and m["lowest_score"] == 0.1


def test_second_call_is_cached_and_follows_the_look(tmp_path, store):
    prev = REG.set_registry(REG.SettingsRegistry(str(WS), env={"GTWB_SENSOR_STATE_ENABLED": "1", "GTWB_SENSOR_STATE_STORE_FOLDER": str(store)},
                                                 user_file=str(tmp_path / "u.toml")))
    CAT._cache.clear()
    try:
        v = View()
        first = CAT.catalogue(v, stub)
        again = CAT.catalogue(v, lambda ms: {k: {**d, "role": "offline"} for k, d in stub(ms).items()})
        assert again["recordings"] is first["recordings"] and all(m["role"] == "offline" for m in again["models"]) and len(CAT._cache) == 1
    finally:
        REG.set_registry(prev)


def test_append_chain_is_one_model_not_one_per_chunk(doc, store):
    runs = [e for e in R._entries(store, "run")]
    assert len(runs) == 7                                               # a, b, c and the four chunks of the two chains
    d, e = by_name(doc, "model_d"), by_name(doc, "model_e")
    assert d["state"] == "ready" and d["note"] == "newer sequences are not matched yet"
    assert e["state"] == "not_matched" and e["note"] == "not matched yet"
    assert len(doc["models"]) == 5                                     # no intermediate run is listed
    superseded = {x for r in runs for x in R.manifest(store, "run", r["id"]).get("appended_from") or []}
    assert len(superseded) == 2 and not superseded & {m["run_id"] for m in doc["models"]}
    assert d["id"] not in {m["run_id"] for m in doc["models"]}        # the model is listed by its match set, from the first chunk's match


def test_chain_of_three_with_a_monkeypatched_store(monkeypatch):
    """r1 <- r2 <- r3 (r1 matched, newest later): one model with the older match; r4 <- r5 <- r6 never matched: one "not matched yet"."""
    ids = {n: f"run{n}" for n in range(1, 7)}
    runs = {ids[n]: {"run_family_id": "fam" if n < 4 else "fam2", "run_name": f"m{n}", "appended_from": [ids[n - 1]] if n not in (1, 4) else [],
                     "created_utc": f"2026-01-0{n}"} for n in ids}
    runs["run3"]["appended_from"] = ["run2"]                      # the chain is followed: run3 names only run2
    match = {"id": "ms1", "run_id": "run1", "rules": {"strict": {"same_class": True, "score_min": 0.4, "distance_m": 2.0}}, "files": {}}
    entries = {"run": [{"id": i} for i in runs], "match": [{"id": "ms1", "dataset_version": "V"}]}
    monkeypatch.setattr(CAT.R, "_entries", lambda root, kind: entries[kind])
    monkeypatch.setattr(CAT.R, "manifest", lambda root, kind, i: match if kind == "match" else runs[i])
    monkeypatch.setattr(CAT, "_paths", lambda root, manifest, table: ["x.parquet"])
    reader = type("Rd", (), {"v": type("V", (), {"root": Path("."), "id": "V"})()})()
    rows = CAT._models(reader)
    assert [(r["run"]["id"], r["match"] and r["match"]["id"], r["newer"]) for r in rows] == [("run3", "ms1", True), ("run6", None, False)]


def test_matching_an_older_run_again_loses_no_recording(tmp_path):
    """M1 of run R1, R1 grows to R2 with M2, then R1 is matched again (M3, the newest set): both routes stay with M2."""
    root = tmp_path / "store"
    cli("build", "--reader", "synthetic", "--data", "basic", "--out", str(root), "--workers", "1")
    keys = recordings(root)
    for n, k in enumerate(keys[:2]):
        (tmp_path / f"k{n}.txt").write_text(k + "\n", encoding="utf-8")
        (tmp_path / f"r{n}.toml").write_text(RULES.format(s=0.3 + 0.2 * n), encoding="utf-8")
    add = ["add-run", "--store", str(root), "--data", str(root), "--reader", "synthetic", "--run-name", "m"]
    cli(*add, "--recordings", str(tmp_path / "k0.txt"))
    first = R._entries(root, "run")[0]["id"]
    cli("match", "--store", str(root), "--rules", str(tmp_path / "r0.toml"), "--workers", "1")
    cli(*add, "--recordings", str(tmp_path / "k1.txt"), "--append", "latest")
    cli("match", "--store", str(root), "--rules", str(tmp_path / "r0.toml"), "--workers", "1")
    cli("match", "--store", str(root), "--run", first, "--rules", str(tmp_path / "r1.toml"), "--workers", "1")
    ids = [e["id"] for e in R._entries(root, "match")]
    assert len(ids) == 3
    prev = REG.set_registry(REG.SettingsRegistry(str(WS), env={"GTWB_SENSOR_STATE_ENABLED": "1", "GTWB_SENSOR_STATE_STORE_FOLDER": str(root)}, user_file=str(tmp_path / "u.toml")))
    CAT._cache.clear()
    try:
        got = CAT.catalogue(View(), stub)
        assert [(m["id"], m["n_recordings"], m["note"]) for m in got["models"]] == [(ids[1], 2, None)]
        layers = StoreLayers(View())
        assert [[x.id for x in layers.layers(k)[1]] for k in keys[:2]] == [[ids[1]], [ids[1]]]
    finally:
        REG.set_registry(prev)
