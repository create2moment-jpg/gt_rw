"""The command "Data quality: what would we lose?": its result for the page in every case, and the whole script on a made-up dataset. No real data."""

from __future__ import annotations

import importlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools" / "dataset_checks"), str(ROOT / "integrations"), str(ROOT / "backend")]
tool: Any = importlib.import_module("_data_quality")
run: Any = importlib.import_module("run")
RULES = importlib.import_module("label_quality").RULES
STREAM = "label_dyo_ground_truth"
POLICY = """schema = "split_quality.policy/1"
name = "made_up"
mode = "select"
cannot_judge = "keep"
min_measured = {measured}
[[rule]]
check = "label_quality"
count = "jump"
max_share = 0.05
min_checked = 50
action = "leave_out"
"""


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> NS:
    """200 splits with 100 cases of each rule; the first ten have 30 jumps, the others none. Split 199 is missing."""
    w = NS(results=tmp_path / "label_quality", run=tmp_path / "run", data=tmp_path / "data", digest=run.text_digest(Path(importlib.import_module("label_quality").RULES_FILE)))
    for d in (w.results, w.run, w.data):
        d.mkdir()
    keys = [f"made_up_split_{i:03}" for i in range(200)]
    w.lines = [json.dumps({"id": run.tag(k), "labels": "auto", "count": 100, "without_track": 0, "rules": {n: [[100, 30 if n == "jump" and i < 10 else 0]] for n in RULES}}) for i, k in enumerate(keys[:199])]
    reader = NS(recordings=lambda: [NS(recording_key=k, label_kind="auto") for k in keys], labelled_recordings=lambda: {STREAM: keys}, metadata=lambda k: NS(fields={"time_of_day": ["night"]} if k < "made_up_split_050" else {}))
    monkeypatch.setattr(run, "open_reader", lambda _p: reader)
    (w.results / "report.json").write_text('{"recordings_chosen": 200}')

    def go(*more: str, policy: str = "") -> tuple[int, str]:
        settings = {"data": str(w.data), "split": "train", "label_stream": STREAM, "dataset_name": "made_up", "dataset_version": 3, "check": "label_quality", "version": 1}
        (w.results / "settings.json").write_text(json.dumps({**settings, **({"rules_sha256": w.digest} if w.digest else {})}))
        (w.results / "results.jsonl").write_text("\n".join(w.lines) + "\n")
        if policy:
            (tmp_path / "policy.toml").write_text(policy)
            more = (*more, "--policy", str(tmp_path / "policy.toml"))
        return tool.main(["--results", str(w.results), "--run-dir", str(w.run), *more]), capsys.readouterr().out

    w.go = go
    w.page = lambda: json.loads((w.run / "report" / "data_quality.json").read_text(encoding="utf-8"))
    w.outcome = lambda: json.loads((w.run / "outcome.json").read_text(encoding="utf-8"))
    return w


def test_report_only_and_partial(world: NS) -> None:
    code, log = world.go()
    page = world.page()
    assert code == 0 and page["schema"] == "gtwb.data_quality/1" and (page["rules"], page["rules_note"]) == ("today", "") and page["list"] == ""
    assert page["headline"].startswith("PARTIAL, 1 missing of 200 splits. REPORT ONLY") and world.outcome() == {"kind": "ok", "headline": page["headline"]}
    jump = next(r for r in page["report"]["usages"]["train"]["spread"] if r["count"] == "jump")
    assert jump["verdict"] == "piles up" and jump["real"][0] == pytest.approx(0.995)   # 5 % of 199 splits is not quite ten
    assert {(r["group"], r["value"]) for r in page["report"]["usages"]["train"]["limits"][0]["rows"]} >= {("time_of_day", "night"), ("time_of_day", "unknown")}
    assert "next: python" not in log and log.count("step ") == 2
    shown = log + "".join(f.read_text(encoding="utf-8") for f in (world.run / "report").iterdir()) + (world.run / "outcome.json").read_text()
    assert "made_up_split" not in shown   # no split id leaves the two folders that only this machine reads


def test_a_list_is_written_and_named(world: NS) -> None:
    code, log = world.go(policy=POLICY.format(measured=0.9))
    page = world.page()
    assert code == 0 and page["list"] == "decision/selection.txt" and "LIST WRITTEN: 190 train splits" in page["headline"]
    assert len((world.run / page["list"]).read_text().splitlines()) == 190 and "selection.txt" in log and "made_up_split" not in log


def test_a_refused_list_says_why_and_is_no_success(world: NS) -> None:
    code, log = world.go(policy=POLICY.format(measured=1.0))
    page = world.page()
    assert code == 3 and page["list"] == "" and not (world.run / "decision" / "selection.txt").exists()
    assert "the policy asks for 100.0%" in page["report"]["blocked"][0] and world.outcome()["kind"] == "warning" and "list:" not in log


@pytest.mark.parametrize(("more", "policy", "words"), [
    (("--dataset-version", "4"), "", "has read dataset version 3, asked for is 4"), (("--dataset-name", "other"), "", "has read dataset made_up"),
    ((), 'schema = "split_quality.policy/1"\nname = "x"\nmode = "all"\n', "mode must be report or select"), (("--policy", "not_there.toml"), "", "cannot read the policy")])
def test_wrong_input_stops_with_the_reason(world: NS, more: tuple[str, ...], policy: str, words: str) -> None:
    code, log = world.go(*more, policy=policy)
    assert code == 2 and words in log and words in world.outcome()["headline"] and world.outcome()["kind"] == "failed"
    assert not (world.run / "report").exists() and not (world.run / "decision").exists()


def test_a_run_without_the_digest_is_used_and_it_is_said(world: NS) -> None:
    world.digest = ""
    code, log = world.go("--dataset-name", "made_up", "--dataset-version", "3")
    assert code == 0 and world.page()["rules"] == "not_recorded"
    note = world.page()["rules_note"]
    assert "If it was continued after an update, it may hold results of two versions" in note and note in log and note in (world.run / "report" / "data_quality.txt").read_text(encoding="utf-8")


def test_results_of_older_rules_are_used_and_it_is_said(world: NS) -> None:
    world.digest = "0" * 64
    code, log = world.go()
    note = world.page()["rules_note"]
    assert code == 0 and world.page()["rules"] == "older" and "older version of the rules. Run the label check again in a new folder" in note
    assert note in log and note in (world.run / "report" / "data_quality.txt").read_text(encoding="utf-8")
    assert "next: run the check again in a new folder" in log   # one split is missing, and here it cannot continue


def sh() -> str:
    found = shutil.which("sh") or "C:/Program Files/Git/usr/bin/sh.exe"
    if not Path(found).is_file():
        pytest.skip("no sh here")
    return found


def script(name: str, runs: Path, **env: str) -> subprocess.CompletedProcess[str]:
    """One of commands/ as Run Control starts it: the values of the form win over env.local.sh."""
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("DQ_", "DCHECK_", "GTWB_", "GTVAL_")) and k != "RUN_DIR"}
    own = {**env, "GTVAL_PYTHON": Path(sys.executable).as_posix(), "COMMAND_RUNS_ROOT": runs.as_posix(), "HEARTBEAT_S": "0"}
    return subprocess.run([sh(), (ROOT / "commands" / name).as_posix()], env={**clean, **own, "GTWB_LAUNCH_VARS": " ".join(own)}, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300, check=False)


def test_both_scripts_one_after_the_other_and_what_the_form_offers(tmp_path: Path) -> None:
    sys.path.append(str(ROOT / "modules" / "sensor_state_loomy" / "tests"))
    data, out, runs = tmp_path / "data set", tmp_path / "checks", tmp_path / "runs"
    keys = importlib.import_module("synthetic_dataset").write_dataset(data, recordings=3, frames=8)
    name, version = next(p.name for p in (data / "train" / "dataset").iterdir()).rsplit("_train_v", 1)
    check = {"DCHECK_NAME": "label_quality", "DCHECK_DATA": data.as_posix(), "DCHECK_OUT": out.as_posix(), "DCHECK_DATASET_NAME": name, "DCHECK_DATASET_VERSION": version, "DCHECK_WORKERS": "1"}
    first = script("66_dataset_check.sh", runs, DCHECK_MODE="run", **check)
    assert first.returncode == 0, first.stdout + first.stderr

    L, LC = importlib.import_module("gtdebug_backend.launcher"), importlib.import_module("gtwb_integ_ref.launch_commands")
    row = next(p for p in runs.iterdir() if p.name.endswith("66_dataset_check"))
    facts = LC.RUN_FACTS_LINE["dataset_check"].search((row / "command.txt").read_text(encoding="utf-8")).groupdict()
    assert facts == {"check": "label_quality", "mode": "run", "out": out.as_posix(), "split": "TRAIN", "labels": "all", "recordings": ""}
    [(folder, words)] = LC.label_results([{"name": row.name, "path": str(row), "facts": facts, "status": "ok", "started": 1.0}])
    assert "TRAIN, 3 of 3 recordings" in words and L.RUN_NAME_RE.match(row.name)

    second = script("68_data_quality.sh", runs, DQ_RESULTS=Path(folder).as_posix())
    mine = next(p for p in runs.iterdir() if p.name.endswith("68_data_quality"))
    assert second.returncode == 0, second.stdout + second.stderr
    assert json.loads((mine / "report" / "data_quality.json").read_text(encoding="utf-8"))["rules"] == "today"
    assert LC.RUN_FACTS_LINE["data_quality"].search((mine / "command.txt").read_text(encoding="utf-8")).groupdict() == {"results": Path(folder).as_posix(), "policy": ""}
    log = (mine / "log.txt").read_text(encoding="utf-8")
    assert "REPORT ONLY" in log and not any(k in log for k in keys)


def test_the_script_names_the_missing_setting(tmp_path: Path) -> None:
    got = script("68_data_quality.sh", tmp_path)
    assert got.returncode == 2 and "DQ_RESULTS" in got.stderr and not list(tmp_path.iterdir())
