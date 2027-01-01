"""Our AP against the project's mAP: what is read from its files, what is said when something does not fit, and the whole command with the stand-in evaluator."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_overnight import SAMPLE, WS, env_for

sys.path.insert(0, str(WS / "tools" / "sensor_state"))
import eval_range as ER  # pyrefly: ignore[missing-import]
import project_ap as PA  # pyrefly: ignore[missing-import]

PRE = "torch_sparse_detection_nuscenes_detection"
DISTANCES = ("0_5", "1_0", "2_0", "4_0")


def columns(ap: dict[str, float], *, labels: int = 100, group: str = "data/all", pre: str = PRE) -> dict[str, float]:
    out = {f"{pre}.{group}.all.mAP": sum(ap.values()) / len(ap), f"{pre}.{group}.all.num_samples": labels}
    for c, v in ap.items():
        out |= {f"{pre}.{group}.{c}.AP": v, f"{pre}.{group}.{c}.num_samples": labels, **{f"{pre}.{group}.{c}.AP_per_distance_{d}": v for d in DISTANCES}}
    return out


def csv_of(folder: Path, *rows: dict[str, float]) -> Path:
    """As the logger writes: one header, and every row has only the values of its step."""
    names = ["epoch", "step", *dict.fromkeys(k for r in rows for k in r)]
    f = folder / "csv" / "monitoring" / "version_0" / "metrics.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("\n".join([",".join(names), *(",".join(["0", str(i), *(str(r.get(k, "")) for k in names[2:])]) for i, r in enumerate(rows))]) + "\n", encoding="utf-8")
    return f


def doc(ap: dict[str, float], *, labels: int = 50, areas: str = "off") -> dict[str, Any]:
    def table(shift: float) -> dict[str, Any]:
        return {"classes": {c: {"labels": labels, "ap": {d: v + shift for d in ("0.5", "1", "2", "4")}} for c, v in ap.items()}, "recordings": 3, "frames": 9,
                "labels": labels * len(ap), "score_min": 0.05}
    return {"as_project": table(0.0), "own": table(0.02), "distances": [0.5, 1.0, 2.0, 4.0], "areas": areas}


def test_the_numbers_are_read_from_the_right_columns(tmp_path):
    csv_of(tmp_path, {"loss": 1.0}, columns({"PassengerCar": 0.8, "Pedestrian": 0.4}), columns({"PassengerCar": 0.1, "Pedestrian": 0.1}, pre=PRE + "_fov_30_-30"),
           {f"{PRE.replace('nuscenes', 'elliptic')}.data/all.PassengerCar.AP_per_distance_0_5": 0.2})
    p = PA.read(tmp_path)
    assert p.ap == {"PassengerCar": dict.fromkeys(("0.5", "1", "2", "4"), 0.8), "Pedestrian": dict.fromkeys(("0.5", "1", "2", "4"), 0.4)}
    assert (p.group, p.map, p.labels, p.other_groups) == ("data/all", pytest.approx(0.6), 100, [])


def test_no_file_and_no_column_are_said(tmp_path):
    with pytest.raises(PA.NoNumbers, match=r"left no metrics\.csv"):
        PA.read(tmp_path)
    csv_of(tmp_path, {"val_loss": 1.0})
    with pytest.raises(PA.NoNumbers, match="has no detection AP"):
        PA.read(tmp_path)


def test_the_same_and_different_numbers(tmp_path):
    csv_of(tmp_path, columns({"PassengerCar": 0.8, "Pedestrian": 0.4}))
    same = PA.compare(PA.read(tmp_path), doc({"PassengerCar": 0.805, "Pedestrian": 0.4}))
    assert same["same"] and "THE SAME" in PA.text(same) and same["notes"] == []
    other = PA.compare(PA.read(tmp_path), doc({"PassengerCar": 0.8, "Pedestrian": 0.3}))
    assert not other["same"] and "DIFFERENT: up to 0.100 AP (Pedestrian" in PA.text(other)
    json.dumps(PA.as_doc(other))


def test_what_does_not_fit_is_never_called_the_same(tmp_path):
    csv_of(tmp_path, columns({"PassengerCar": 0.8, "Pedestrian": 0.0}, labels=70), columns({"PassengerCar": 0.1}, labels=5, group="data/small"))
    c = PA.compare(PA.read(tmp_path), doc({"PassengerCar": 0.8, "LargeVehicle": 0.5}))
    said = PA.text(c)
    assert not c["same"] and "THE SAME" not in said
    for words in ("the project counted 70, here are 100", "Not in the project's file: LargeVehicle", "No labels in these recordings: Pedestrian", "2 groups of recordings"):
        assert words in said
    assert c["map"]["project"] == pytest.approx(0.8), "the mean is over the classes that are in both"
    with pytest.raises(PA.NoNumbers, match="no class is in both"):
        PA.compare(PA.read(tmp_path), doc({"Tram": 0.8}))



def test_missing_recordings_and_no_common_distance_are_no_success(tmp_path):
    csv_of(tmp_path, columns({"PassengerCar": 0.8}, labels=50))
    theirs, ours = PA.read(tmp_path), doc({"PassengerCar": 0.8})
    n = ours["as_project"]["recordings"]
    c = PA.compare(theirs, ours, n + 3)
    assert not c["same"] and c["missed_recordings"] == 3 and f"Only {n} of {n + 3} recordings" in PA.text(c)
    assert PA.compare(theirs, ours, n)["same"] and PA.compare(theirs, ours)["same"]
    theirs.ap = {"PassengerCar": {"7": 0.8}}
    with pytest.raises(PA.NoNumbers, match="no value is on both sides"):
        PA.compare(theirs, ours)


def test_the_step_fails_when_recordings_are_missing(tmp_path, monkeypatch):
    import overnight as O  # pyrefly: ignore[missing-import]

    said: list[str] = []
    night = type("N", (), {"status": lambda s, t: said.append(t), "say": lambda s, t, warn=False: said.append(t), "save": lambda s: None, "work": tmp_path})()
    monkeypatch.setattr(O, "write_summary", lambda n, extra: None)
    monkeypatch.setattr(O.PA, "text", lambda c: "table")
    monkeypatch.delenv("RUN_DIR", raising=False)
    for missed, code in ((0, 0), (2, 1)):
        monkeypatch.setattr(O, "compare_ap", lambda n, mdl, wanted, m=missed: {"missed_recordings": m})
        assert O.ap_check_step(night, [{}], {}, 5) == code
    assert said[1] == "finished" and said[-1] == "finished WITH PROBLEMS: 2 of 5 recordings are not in the comparison"


KPIS = """task_configs:
  sparse_detection:
    metric_configs:
      detection_kpis:
        filter_predictions_in_ignore_regions: {boxes}
        filter_ground_truth_in_ignore_regions: {labels}
      tracking:
        filter_predictions_in_ignore_regions: true
"""


@pytest.mark.parametrize(("boxes", "labels", "mode"), [("false", "false", "off"), ("true", "false", "boxes"), ("false", "true", "labels"), ("true", "true", "boxes_and_labels"), ("${x}", "true", "")])
def test_the_ignore_switches_of_the_detection_metric(tmp_path, boxes, labels, mode):
    f = tmp_path / "c.yaml"
    f.write_text(KPIS.format(boxes=boxes, labels=labels), encoding="utf-8")
    assert ER.ignore_areas(f)[0] == mode and bool(ER.ignore_areas(f)[1]) is (mode == "")


def test_an_older_project_without_the_switches_takes_nothing_out(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("task_configs:\n  sparse_detection:\n    x: 1\n", encoding="utf-8")
    assert ER.ignore_areas(f) == ("off", "") and ER.ignore_areas(tmp_path / "none.yaml")[0] == ""


# ------------------------------------------------------------------------------------------------------------------------- the command
def run(tmp: Path, **extra: str) -> subprocess.CompletedProcess[str]:
    sh = shutil.which("sh") or "C:/Program Files/Git/usr/bin/sh.exe"
    if not Path(sh).exists():
        pytest.skip("no sh here")
    (tmp / "ck.ckpt").write_bytes(b"checkpoint")
    env = env_for(tmp, COMMAND_RUNS_ROOT=str(tmp / "runs"), GTWB_DETACH="0", NIGHT_COUNT="2", GTVAL_PYTHON=sys.executable, **extra)
    return subprocess.run([sh, (WS / "commands" / "67_compare_ap.sh").as_posix()], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900, check=False)


@pytest.mark.skipif(not (SAMPLE / "train").is_dir(), reason="the small Loomy sample is not here")
def test_the_command_from_start_to_table(tmp_path):
    numbers = tmp_path / "given.csv"
    shutil.copy(csv_of(tmp_path / "x", columns({"PassengerCar": 1.0, "LargeVehicle": 1.0, "RidableVehicle": 1.0, "Pedestrian": 1.0})), numbers)
    r = run(tmp_path, FAKE_METRICS=str(numbers), NIGHT_RUNS="resume")
    out = r.stdout + r.stderr
    assert r.returncode == 0, out[-4000:]
    assert "OUR AP AGAINST THE PROJECT'S" in out and "2 recordings" in out and "mean of these" in out
    work = tmp_path / "store with space_ap_check_rehearsal.night"
    found = [p for p in tmp_path.rglob("ap_check.json")]
    assert len(found) == 1 and "_ap_check" in str(found[0]), (work, found)
    got = json.loads(found[0].read_text(encoding="utf-8"))
    assert got["recordings"] == 2 and got["low_score"] == pytest.approx(0.00005) and got["page_score"] == pytest.approx(0.05)
    assert all(x["ours"] == pytest.approx(1.0) for x in got["lines"]), "the stand-in finds every labelled object"
    assert list((tmp_path / "runs").glob("*67_compare_ap/report/ap_check.txt")), "Run Control shows it with the run"
    assert not (tmp_path / "store with space").exists(), "the folder of the nights is not touched"
    again = run(tmp_path, FAKE_METRICS=str(numbers))
    assert again.returncode == 0 and "OUR AP AGAINST" in again.stdout and "done in" not in again.stdout, "nothing is evaluated twice"


@pytest.mark.skipif(not (SAMPLE / "train").is_dir(), reason="the small Loomy sample is not here")
def test_without_the_projects_numbers_there_is_no_false_success(tmp_path):
    r = run(tmp_path)
    assert r.returncode == 1 and "no comparison: the evaluator left no metrics.csv" in r.stdout and "WITHOUT a comparison" in r.stdout
    assert "OUR AP AGAINST" not in r.stdout and os.path.isdir(tmp_path)
