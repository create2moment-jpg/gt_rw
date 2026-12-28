"""The evaluation range in the night: read from the settings the evaluator resolved, by hand when unknown, and set after a finished night without the GPU."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_overnight import SAMPLE, WS, drive
from test_overnight_base import BIG, build, listing

sys.path.insert(0, str(WS / "tools" / "sensor_state"))
import eval_range as ER  # pyrefly: ignore[missing-import]
import overnight as OV  # pyrefly: ignore[missing-import]

BLOCK = """run_mode: test
task_configs:
  sparse_detection:
    metric_configs:
      detection_kpis:
        map_detection_ranges:
          PassengerCar: 100
          Pedestrian: {ped}
        other: 5
  lane_task:
    map_detection_ranges: {{Lane: 30}}
"""


def _config(tmp: Path, text: str) -> Path:
    f = tmp / "composed_config.yaml"
    f.write_text(text, encoding="utf-8")
    return f


def test_the_range_is_read_from_the_resolved_settings(tmp_path):
    assert ER.from_config(_config(tmp_path, BLOCK.format(ped=100))) == (["100"], "")
    assert ER.from_config(_config(tmp_path, BLOCK.format(ped=60))) == (["100", "Pedestrian=60"], "")
    assert ER.from_config(_config(tmp_path, "sparse_detection:\n  map_detection_ranges: {Car: 80, 'Pedestrian': 40}\n")) == (["80", "Pedestrian=40"], "")
    assert ER.words(["100", "Pedestrian=60"]) == "100 m (Pedestrian 60 m)"


@pytest.mark.parametrize("text", ["run_mode: test\n", BLOCK.format(ped="null"), BLOCK.format(ped="${x}"), BLOCK.format(ped=0), "sparse_detection:\n  map_detection_ranges: null\n",
                                  BLOCK.format(ped=60) + "again:\n  sparse_detection:\n    map_detection_ranges:\n      PassengerCar: 50\n"])
def test_what_is_not_said_clearly_is_unknown_and_never_guessed(tmp_path, text):
    found, why = ER.from_config(_config(tmp_path, text))
    assert found == [] and "map_detection_ranges" in why
    assert ER.from_config(tmp_path / "nothing.yaml")[0] == []


LOADER = """    - batch_key: boxes
      data_loader_config:
        dataset_name: dummy
        bev_layout:
          x_min: -96.0
          x_max: 192.0
          x_res: 0.125
          y_min: {y}
          y_max: 48.0
        max_box_count: 250
"""
ENCODER = "    radar_encoder_params:\n      bev_layout:\n        x_min: -16.0\n        x_max: 80.0\n        y_min: -16.0\n        y_max: 16.0\n"
STREAM, CONFIG = "loomy_data_config:\n  sparse_detection:\n", "task_configs:\n  sparse_detection:\n    loader:\n"


def test_the_grid_is_the_one_of_the_box_label_loader(tmp_path):
    read = lambda text: ER.grid_from_config(_config(tmp_path, text))  # noqa: E731
    box = LOADER.format(y=-48.0)
    whole = STREAM + box + CONFIG + box + ENCODER + "    fusion_bev_layout: null\n"
    assert read(whole) == (["-96", "192", "-48", "48"], "")
    other = whole + "  lane_task:\n    loader:\n" + LOADER.format(y=-10.0)
    assert read(other) == (["-96", "192", "-48", "48"], ""), "another task has a loader of its own"
    for text, why in ((STREAM + box + CONFIG + LOADER.format(y=-64.0), "2 different bev_layout"), (CONFIG + ENCODER, "no loader of box labels"),
                      (STREAM + LOADER.format(y="null"), "no number for y_min"), (STREAM + LOADER.format(y=50), "no rectangle"),
                      (whole.replace("fusion_bev_layout: null", "fusion_bev_layout:\n      x_min: 2.0"), "fusion_bev_layout")):
        found, said = read(text)
        assert found == [] and why in said
    assert ER.grid_from_config(tmp_path / "nothing.yaml")[0] == []
    assert ER.grid_words(["-96", "192", "-48", "48"], ["100"]) == ", x -96 to 192 m, 48 m to each side" and ER.grid_words(["-96", "192", "-48", "48"], ["40"]) == ""


def test_a_finished_night_gets_the_grid_and_an_unknown_one_is_said(tmp_path):
    n = _night(tmp_path, {"c000": RANGE % 100 + STREAM + LOADER.format(y=-48)})
    _run(tmp_path / "store", "r2", metres=100)  # imported before the grid was kept
    assert OV.range_of_model(n, MODEL)[0] == [] and OV.grid_of_model(n, MODEL, []) == ["-96", "192", "-48", "48"]
    _run(tmp_path / "store", "r3")
    assert OV.grid_of_model(n, {**MODEL, "run_id": "r3"}, []) == [], "a grid alone would be refused"
    doc = {"all_m": 100.0, "by_class": {}, "grid": {"x_min": -96.0, "x_max": 192.0, "y_min": -32.0, "y_max": 32.0}}
    (tmp_path / "store" / "catalog" / "20260101T000000Z-evalrange-r2.json").write_text(json.dumps({"evaluation_range": doc}), encoding="utf-8")
    assert OV.grid_of_model(n, MODEL, []) == [], "a grid somebody set stays"
    assert OV.say_range(n, MODEL, {"evaluation_range": doc}, "x") == "100 m, x -96 to 192 m, 32 m to each side, x" and not n.told[-1][1]
    two = _night(tmp_path / "b", {"c000": STREAM + LOADER.format(y=-48), "c001": STREAM + LOADER.format(y=-32)})
    assert OV.say_range(two, MODEL, {"evaluation_range": {"all_m": 100.0, "by_class": {}}}, "x") == "100 m, grid not known, x"
    text, warn = two.told[-1]
    assert warn and "different grids" in text and "c000" in text and "c001" in text and "--evaluation-grid" in text


def test_by_hand():
    assert ER.by_hand("") == [] and ER.by_hand("100") == ["100"] and ER.by_hand("100, Pedestrian=60") == ["100", "Pedestrian=60"]
    for bad in ("far", "0", "100 60", "100 Pedestrian=", "Pedestrian=60"):
        with pytest.raises(ValueError, match="evaluation range"):
            ER.by_hand(bad)


def test_the_same_range_in_other_words_is_no_difference():
    assert not ER.differ(["100"], ["100.0", "Pedestrian=100"]) and ER.differ(["100"], ["100", "Pedestrian=60"]) and ER.differ(["100"], ["80"])


def _night(tmp: Path, chunks: dict[str, str], by_hand: tuple[str, ...] = ()) -> Any:
    """As much of a night as the range needs: settings, state and the settings the evaluator left per chunk."""
    for cid, text in chunks.items():
        (tmp / "work" / "chunks" / cid / "outputs").mkdir(parents=True)
        (tmp / "work" / "chunks" / cid / "outputs" / "composed_config.yaml").write_text(text, encoding="utf-8")
    told: list[tuple[str, bool]] = []
    return SimpleNamespace(s=SimpleNamespace(eval_range=list(by_hand), store=str(tmp / "store")), work=tmp / "work", told=told,
                           state={"chunks": {c: {"model": "m"} for c in chunks}}, say=lambda text, warn=False: told.append((text, warn)))


def _run(store: Path, run: str, before: str = "", metres: float | None = None, noted: float | None = None) -> None:
    (store / "runs" / run).mkdir(parents=True)
    (store / "catalog").mkdir(exist_ok=True)
    doc = {"appended_from": [before] if before else [], "evaluation_range": None if metres is None else {"all_m": metres, "by_class": {}}}
    (store / "runs" / run / "manifest.json").write_text(json.dumps(doc), encoding="utf-8")
    if noted is not None:
        (store / "catalog" / f"20260101T000000Z-evalrange-{run}.json").write_text(json.dumps({"run_id": run, "evaluation_range": {"all_m": noted, "by_class": {}}}), encoding="utf-8")


MODEL = {"name": "m", "run_name": "model_a", "run_id": "r2"}
RANGE = "sparse_detection:\n  map_detection_ranges: {Car: %s}\n"


def test_a_range_somebody_set_before_the_night_went_on_stays(tmp_path):
    n = _night(tmp_path, {"c000": RANGE % 100, "c001": RANGE % 100})
    _run(tmp_path / "store", "r1", metres=100, noted=40)
    _run(tmp_path / "store", "r2", before="r1", metres=100)
    assert OV.range_of_model(n, MODEL) == ([], "as noted for the run")
    n.s.eval_range = ["80"]
    assert OV.range_of_model(n, MODEL) == (["80"], "set by hand")


def test_chunks_with_different_ranges_are_not_known_and_the_warning_names_both(tmp_path):
    n = _night(tmp_path, {"c000": RANGE % 100, "c001": RANGE % 150, "c002": RANGE % 150})
    options, why = OV.evaluator_range(n, ["c000", "c001", "c002"])
    assert options == [] and "100 m (c000) and 150 m (c001)" in why
    _run(tmp_path / "store", "r1", metres=100)
    _run(tmp_path / "store", "r2", before="r1", metres=150)
    options, why = OV.range_of_model(n, MODEL)
    assert options == [] and "100 m and 150 m" in why
    assert OV.say_range(n, MODEL, {"evaluation_range": None}, why) == "unknown"
    text, warn = n.told[-1]
    assert warn and "100 m and 150 m" in text and "NIGHT_EVAL_RANGE" in text


def test_the_range_of_the_import_and_an_old_run_without_one(tmp_path):
    n = _night(tmp_path, {"c000": RANGE % 100})
    _run(tmp_path / "store", "r2", metres=100)
    assert OV.range_of_model(n, MODEL) == ([], "from the settings of the evaluator")
    _run(tmp_path / "store", "r3")
    assert OV.range_of_model(n, {**MODEL, "run_id": "r3"}) == (["100"], "from the settings of the evaluator")
    _run(tmp_path / "store", "r4", metres=80)
    assert OV.range_of_model(n, {**MODEL, "run_id": "r4"}) == ([], "as imported with its boxes")


def _json(root: Path, pattern: str) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(root.glob(pattern), key=lambda p: p.stat().st_mtime_ns)]


@pytest.mark.skipif(not (SAMPLE / "train").is_dir(), reason="the small Loomy sample is not here")
def test_an_unknown_range_warns_and_is_set_after_the_night_without_the_gpu(tmp_path):
    base, results = build(tmp_path), tmp_path / "model_a"
    facts = listing(base)
    named = {"NIGHT_BASE": str(base), "NIGHT_STORE": str(results), "FAKE_RANGE": "", **BIG}
    r = drive(tmp_path, **named)
    assert r.returncode == 1 and "evaluation range unknown" in r.stdout and "NIGHT_EVAL_RANGE" in r.stdout, r.stdout + r.stderr
    assert "WARNING model_a: evaluation range unknown" in (results / "night" / "summary.txt").read_text(encoding="utf-8")
    boxes = {p.name: p.read_bytes() for p in results.glob("runs/*/manifest.json")}
    r = drive(tmp_path, "--check", **named)
    assert "check evaluation range: unknown" in r.stdout, r.stdout
    r = drive(tmp_path, **named, NIGHT_EVAL_RANGE="far")
    assert r.returncode == 1 and r.stdout == "" and "NIGHT_EVAL_RANGE" in r.stderr, "refused before anything is started, as every other setting"

    r = drive(tmp_path, **named, NIGHT_EVAL_RANGE="15")
    assert r.returncode in (0, 1) and "done in" not in r.stdout and "judged within 15 m of the car (set by hand)" in r.stdout, r.stdout + r.stderr
    assert "evaluation range unknown" not in r.stdout
    assert [m["evaluation_range"] for m in _json(results, "matches/*/manifest.json")] == [None, {"all_m": 15.0, "by_class": {}, "grid": {"x_min": -500.0, "x_max": 500.0, "y_min": -500.0, "y_max": 500.0}}]
    assert listing(base) == facts and {p.name: p.read_bytes() for p in results.glob("runs/*/manifest.json")} == boxes
    r = drive(tmp_path, **named)  # without the field again: what was noted for the run stays
    assert "judged within 15 m of the car (as noted for the run)" in r.stdout and "matching was already done" in r.stdout, r.stdout


@pytest.mark.skipif(not (SAMPLE / "train").is_dir(), reason="the small Loomy sample is not here")
def test_the_range_of_the_evaluator_is_stored_with_the_run(tmp_path):
    base, results = build(tmp_path), tmp_path / "model_a"
    named = {"NIGHT_BASE": str(base), "NIGHT_STORE": str(results), "FAKE_RANGE": "PassengerCar=100,Pedestrian=60", "FAKE_GRID": "-96 192 -48 48", **BIG}
    r = drive(tmp_path, "--check", **named)
    assert r.returncode == 0 and "it is read from the evaluator's settings" in r.stdout, r.stdout + r.stderr
    r = drive(tmp_path, **named)
    assert "judged within 100 m (Pedestrian 60 m), x -96 to 192 m, 48 m to each side of the car (from the settings of the evaluator)" in r.stdout, r.stdout + r.stderr
    want = {"all_m": 100.0, "by_class": {"Pedestrian": 60.0}, "grid": {"x_min": -96.0, "x_max": 192.0, "y_min": -48.0, "y_max": 48.0}}
    assert [m["evaluation_range"] for m in _json(results, "runs/*/manifest.json") + _json(results, "matches/*/manifest.json")] == [want, want]
    assert not list(results.glob("catalog/*-evalrange-*")), "it is in the run itself"
    r = drive(tmp_path, "--check", **named, NIGHT_EVAL_RANGE="80")
    assert "80 m, 48 m to each side, set by hand; note: the evaluator itself uses 100 m (Pedestrian 60 m)" in r.stdout, r.stdout
    r = drive(tmp_path, **named, NIGHT_EVAL_RANGE="80")  # a number the form still had from another model
    assert r.returncode == 1 and "the evaluator itself uses 100 m (Pedestrian 60 m), not the 80 m set by hand" in r.stdout and "done in" not in r.stdout, r.stdout
