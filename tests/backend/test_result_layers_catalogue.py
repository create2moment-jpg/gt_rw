"""Result layers catalogue: which models exist for which recordings. A small store of the module (synthetic reader): one model on every
recording, one on the first recording only (with metadata), one imported and not matched, and a model matched twice (one row, the newest set)."""
from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import helpers
import pytest
from gtdebug_backend.result_layers import catalogue as CAT
from gtdebug_backend.result_layers import sequence_facts as FACTS
from gtdebug_backend.result_layers import sequence_words as WORDS
from gtdebug_backend.result_layers.catalogue import facts_of as CATALOGUE_FACTS
from gtdebug_backend.result_layers.store_provider import StoreLayers
from gtdebug_backend.sensor_state_view import metrics_run as RUN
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
        assert again["recordings"] == first["recordings"] and all(m["role"] == "offline" for m in again["models"]) and len(CAT._cache) == 1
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
    monkeypatch.setattr(CAT.R, "_catalog", lambda root: [])
    monkeypatch.setattr(CAT.R, "_entries", lambda root, kind, catalog=None: entries[kind])
    monkeypatch.setattr(CAT.R, "brief", lambda root, e, kind: match if kind == "match" else {**runs[e["id"]], "id": e["id"]})
    monkeypatch.setattr(CAT.R, "parts", lambda root, e, kind: {"run_frame": {"k": []}})
    rows = CAT._models(Path("."), "V")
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


# ---------------------------------------------------------------------------------------------------- what the store holds (STORAGE.md)
def catalogue_of(tmp_path, root: Path) -> dict:
    prev = REG.set_registry(REG.SettingsRegistry(str(WS), env={"GTWB_SENSOR_STATE_ENABLED": "1", "GTWB_SENSOR_STATE_STORE_FOLDER": str(root)}, user_file=str(tmp_path / "u.toml")))
    CAT._cache.clear()
    try:
        return CAT.catalogue(View(), stub)
    finally:
        REG.set_registry(prev)


def test_the_catalogue_and_the_list_command_say_the_same(tmp_path, store):
    """Same imports, same state, same number of sequences, same bytes: the screen and README.txt are two views of one description."""
    env = {**os.environ, "PYTHONPATH": str(SRC), "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    p = subprocess.run([sys.executable, "-B", "-m", "sensor_state", "list", "--store", str(store), "--json"], env=env, capture_output=True, text=True, timeout=120, check=True)
    told, doc = json.loads(p.stdout)["result"]["contents"], catalogue_of(tmp_path, store)
    mine = {m["run_id"]: (m["imported"], m["bytes"], m["n_recordings"] if m["state"] == "ready" else None) for m in doc["models"]}
    assert mine == {i["id"]: (i["sequences"], i["bytes"], i["ready"] and i["ready"]["sequences"]) for m in told["models"] for i in m["imports"]} and len(mine) == 5
    facts = next(f for f in told["scene_facts"] if f["newest_complete"])
    mine_facts = doc["store"]["facts"]
    assert (mine_facts["id"], mine_facts["recordings"], mine_facts["frames"], mine_facts["bytes"]) == (facts["id"], facts["sequences"], facts["frames"], facts["bytes"])
    assert doc["store"]["bytes"]["boxes"] == told["sizes"]["model_boxes"] and 0 < doc["store"]["bytes"]["matching"] <= told["sizes"]["matching"]


def test_a_sequence_says_what_it_is_and_which_models_wait_for_matching(tmp_path, store):
    doc = catalogue_of(tmp_path, store)
    rows = {r["recording_key"]: r for r in doc["recordings"]}
    keys = recordings(store)
    assert doc["words"] == "ready" and all({"day", "changing daylight"} & set(r["words"]) and r["labelled_frames"] > 0 for r in rows.values())
    c, d, e = (by_name(doc, n)["id"] for n in ("model_c", "model_d", "model_e"))
    assert rows[keys[0]]["waiting"] == [c, e] and rows[keys[1]]["waiting"] == [c, d, e]


def test_find_says_what_is_in_every_sequence(tmp_path, store):
    doc = FACTS.answer(store, *CATALOGUE_FACTS(store))
    assert doc["state"] == "ready" and sorted(doc["recordings"]) == recordings(store)
    ids = {f["id"]: f for f in doc["fields"]}
    assert ids["light"]["kind"] == "tags" and any(f.startswith("objects.") for f in ids)
    for row in doc["recordings"].values():
        assert set(row) <= set(ids) and row["light"] and row["seconds"] > 0
        assert all(isinstance(v, int) and v > 0 for k, v in row.items() if k.startswith("objects."))
    assert not {"meta_json", "start_ns", "recording_key"} & {k for row in doc["recordings"].values() for k in row}
    assert FACTS.answer(store, None, {}, {})["state"] == "none"


def test_find_counts_the_gt_objects_at_once_and_in_total(store):
    """Counted here by hand from the label boxes: the four scored classes, no ignore region."""
    import pyarrow.parquet as pq
    version, files, columns = CATALOGUE_FACTS(store)
    doc = FACTS.answer(store, version, files, columns)
    for rk, parts in files["object"].items():
        rows = [r for p in parts for r in pq.ParquetFile(store / p.file).read(columns=["frame_key", "track_id", "kind", "class"]).to_pylist() if r["kind"] == "object" and r["class"] in FACTS.MAIN]
        frames = [r["frame_key"] for r in rows]
        assert doc["recordings"][rk]["gt.once"] == max((frames.count(f) for f in set(frames)), default=0)
        assert doc["recordings"][rk]["gt.all"] == len({r["track_id"] for r in rows})
    assert max(r["gt.once"] for r in doc["recordings"].values()) > 0


def test_what_our_car_does_in_a_sequence():
    def drive(turn_deg_s: float, v: float = 10.0, start: float = 170.0) -> list[str]:
        return FACTS.driving([(i * 0.5, (start + turn_deg_s * i * 0.5 + 180) % 360 - 180, v) for i in range(40)])
    assert drive(0) == ["straight"] and drive(2) == ["straight"]                    # a bend of a highway: 10 degrees in 5 s
    assert drive(12) == ["turns left"] and drive(-12) == ["turns right"]            # also over the jump from 180 to -180
    assert drive(0, 0.0) == ["stands"]
    assert FACTS.driving([(0, 0, 5), (5, 50, 5), (10, 50, 0), (20, 50, 5), (25, 0, 5)]) == ["stands", "turns left", "turns right"]
    assert FACTS.driving([(0, 0, 5)]) == []


def test_models_are_listed_before_there_are_scene_facts(tmp_path, store):
    root = tmp_path / "bare_rehearsal"
    for d in ("catalog", "runs"):
        shutil.copytree(store / d, root / d)
    for p in (root / "catalog").glob("*.json"):
        if json.loads(p.read_text(encoding="utf-8"))["kind"] != "run":
            p.unlink()
    doc = catalogue_of(tmp_path, root)
    assert doc["dataset_version"] is None and doc["store"]["facts"] is None and doc["store"]["rehearsal"] and doc["words"] == "none" and doc["recordings"] == []
    assert len(doc["models"]) == 5 and {m["state"] for m in doc["models"]} == {"not_matched"}
    (tmp_path / "empty").mkdir()
    assert catalogue_of(tmp_path, tmp_path / "empty")["models"] == []


def test_two_separate_imports_of_one_model_are_two_rows_and_the_newest_counts_per_sequence(tmp_path):
    root = tmp_path / "store"
    cli("build", "--reader", "synthetic", "--data", "basic", "--out", str(root), "--workers", "1")
    keys = recordings(root)[:2]
    for n, k in enumerate(keys):
        (tmp_path / f"k{n}.txt").write_text(k + "\n", encoding="utf-8")
    (tmp_path / "r.toml").write_text(RULES.format(s=0.3), encoding="utf-8")
    for n in range(2):                                                    # no --append: the same model, two imports beside each other
        cli("add-run", "--store", str(root), "--data", str(root), "--reader", "synthetic", "--run-name", "m", "--recordings", str(tmp_path / f"k{n}.txt"))
        cli("match", "--store", str(root), "--rules", str(tmp_path / "r.toml"), "--workers", "1")
    doc = catalogue_of(tmp_path, root)
    assert len(doc["models"]) == 2 and len({m["family"] for m in doc["models"]}) == 1
    rows = {r["recording_key"]: r["layers"] for r in doc["recordings"]}
    assert [list(rows[k]) for k in keys] == [[m["id"]] for m in doc["models"]]
    (tmp_path / "both.txt").write_text("\n".join(keys) + "\n", encoding="utf-8")
    cli("add-run", "--store", str(root), "--data", str(root), "--reader", "synthetic", "--run-name", "m", "--recordings", str(tmp_path / "both.txt"))
    cli("match", "--store", str(root), "--rules", str(tmp_path / "r.toml"), "--workers", "1")
    doc = catalogue_of(tmp_path, root)
    ids, rows = [m["id"] for m in doc["models"]], {r["recording_key"]: r for r in doc["recordings"]}
    assert len(ids) == 3 and [(list(rows[k]["layers"]), rows[k]["replaced"]) for k in keys] == [([ids[2]], [ids[0]]), ([ids[2]], [ids[1]])]


def test_no_page_request_opens_a_data_file_or_reads_a_manifest_twice(tmp_path, store, monkeypatch):
    doc = catalogue_of(tmp_path, store)
    monkeypatch.setattr(CAT.R, "_manifest_of", lambda *a: pytest.fail("a manifest was read again"))
    assert catalogue_of(tmp_path, store)["models"] == doc["models"]


@pytest.mark.parametrize(("row", "roads", "words"), [
    ({"road_type": "urban", "time_of_day": "Day", "precipitation": "None", "sky": "Overcast", "atmosphere": None}, None, ["urban", "day", "overcast"]),
    ({"road_type": "mixed", "time_of_day": "Night", "precipitation": "Rain", "sky": "NotSet", "atmosphere": "Clear"}, ["rural", "Highway"], ["highway", "rural", "night", "rain"]),
    ({"road_type": "mixed", "time_of_day": "mixed", "precipitation": "mixed", "sky": "mixed"}, None, ["several road types", "changing daylight", "changing weather"]),
    ({"precipitation": "None", "sky": "Clear"}, None, ["clear"]), ({"precipitation": "None"}, None, ["dry"]), ({"road_type": "", "time_of_day": 3}, None, []),
])
def test_words_of_a_sequence(row, roads, words):
    assert WORDS.words_of(row, roads)["words"] == words


def test_the_tool_and_the_readme_explain_the_store_with_the_same_words():
    """The page cannot import the module: its text is a copy, and this keeps the two the same."""
    js = (WS / "frontend" / "js" / "tabs" / "ext" / "result_layers_model.js").read_text(encoding="utf-8")
    block = js[js.index("export const ONE_MINUTE = ["):]
    shown = re.findall(r"^  '(.*)',$", block[:block.index("];")], flags=re.MULTILINE)
    tree = ast.parse((SRC / "sensor_state" / "store" / "describe.py").read_text(encoding="utf-8"))
    told = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "ONE_MINUTE")
    assert [t.replace(" \u2013 ", " - ") for t in shown] == list(told)


def test_boxes_of_a_sequence_without_scene_facts_do_not_wait_for_ever(tmp_path):
    """An import of two sequences, facts of one: after the matching (which ends with 1) nothing waits, one is told as not in the facts."""
    big, root = tmp_path / "big", tmp_path / "store"
    cli("build", "--reader", "synthetic", "--data", "basic", "--out", str(big), "--workers", "1")
    keys = recordings(big)[:2]
    (tmp_path / "one.txt").write_text(keys[0] + "\n", encoding="utf-8")
    (tmp_path / "two.txt").write_text("\n".join(keys) + "\n", encoding="utf-8")
    cli("build", "--reader", "synthetic", "--data", "basic", "--out", str(root), "--workers", "1", "--recordings", str(tmp_path / "one.txt"))
    cli("add-run", "--store", str(root), "--data", str(big), "--reader", "synthetic", "--run-name", "m", "--recordings", str(tmp_path / "two.txt"))
    m = catalogue_of(tmp_path, root)["models"][0]
    assert (m["state"], m["imported"], m["waiting"], m["not_in_facts"]) == ("not_matched", 2, 1, 1)
    env = {**os.environ, "PYTHONPATH": str(SRC), "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    p = subprocess.run([sys.executable, "-B", "-m", "sensor_state", "match", "--store", str(root), "--workers", "1", "--json"], env=env, capture_output=True, text=True, timeout=120, check=False)
    assert p.returncode == 1 and RUN.parse_match(1, p.stdout.encode(), b"")["note"]
    m = catalogue_of(tmp_path, root)["models"][0]
    assert (m["state"], m["n_recordings"], m["waiting"], m["not_in_facts"]) == ("ready", 1, 0, 1)
    p = subprocess.run([sys.executable, "-B", "-m", "sensor_state", "list", "--store", str(root), "--json"], env=env, capture_output=True, text=True, timeout=120, check=True)
    assert json.loads(p.stdout)["result"]["contents"]["models"][0]["imports"][0]["ready"]["sequences"] == 1


def test_a_failed_read_of_the_words_is_tried_again_after_a_while(tmp_path, monkeypatch):
    answers = [OSError("busy"), {"k": {"words": ["urban"]}}]

    def read(*a):
        x = answers.pop(0)
        if isinstance(x, Exception):
            raise x
        return x
    monkeypatch.setattr(WORDS, "read", read)
    w = WORDS.Words(wait_s=5.0)
    assert [w.get(tmp_path, "v", {}, {})[1] for _ in range(2)] == ["failed", "failed"] and len(answers) == 1
    monkeypatch.setattr(WORDS, "RETRY_S", 0.0)
    assert w.get(tmp_path, "v", {}, {}) == ({"k": {"words": ["urban"]}}, "ready")
