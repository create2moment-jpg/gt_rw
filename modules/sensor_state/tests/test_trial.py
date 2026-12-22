"""The trial: steps, resume, version, and a report without names, keys or paths. Synthetic data only."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from contract_check import validate_result

from sensor_state import app
from sensor_state.trial import report as rep
from sensor_state.trial.run import source_versions

KEY = re.compile(r"(?<![0-9A-Za-z.])(?=[0-9a-f]*[a-f])[0-9a-f]{12,}")


def run(work: Path, data: Path, **kw):
    return app.trial(work=str(work), reader="synthetic", data="basic", n_recordings=3, **kw)


def test_facts_only_trial_runs_resumes_and_repeats_one_step(tmp_path: Path):
    work = tmp_path / "w"
    res = run(work, tmp_path)
    assert res.exit_code == 0, res.problems
    text = (work / "report.txt").read_text(encoding="utf-8")
    assert "VERDICT: everything ran" in text and "SOURCES" in text and "no predictions were given" in text
    first = json.loads((work / "state.json").read_text(encoding="utf-8"))
    assert [first[s]["status"] for s in ("doctor", "build", "validate")] == ["done"] * 3 and first.get("run", {}).get("status") != "done"
    again = run(work, tmp_path)
    assert again.exit_code == 0
    second = json.loads((work / "state.json").read_text(encoding="utf-8"))
    assert second["build"] == first["build"]  # not built again: the same state, with the same timings
    assert run(work, tmp_path, only="validate").exit_code == 0
    env = {"tool": "sensor_state", "version": "x", "contract_version": "1.3", "command": "trial", "ok": True, "exit_code": 0,
           "result": res.result, "problems": []}
    assert not [e for e in validate_result(env) if "version" not in e]


def test_trial_with_synthetic_predictions_has_metrics_and_says_synthetic(tmp_path: Path):
    work = tmp_path / "w"
    res = run(work, tmp_path, prediction_reader="synthetic", predictions="@store", filters=["near"])
    assert res.exit_code == 0, res.problems
    text = (work / "report.txt").read_text(encoding="utf-8")
    assert "METRICS" in text and "SYNTHETIC predictions" in text and "MATCH DISTANCE" in text
    data = json.loads((work / "report.json").read_text(encoding="utf-8"))
    assert {m["filter"] for m in data["metrics"]} == {"all", "near"}


def test_the_report_names_the_version_and_a_content_hash_that_follows_the_code():
    v = source_versions()
    assert "sensor_state" in v and re.fullmatch(r"[0-9a-f]{10}", v["sensor_state"]["content"]) and v["sensor_state"]["version"]
    assert v == source_versions()  # the same code gives the same hash


def test_the_report_holds_no_key_and_no_path(tmp_path: Path):
    work = tmp_path / "some_secret_folder_name" / "w"
    run(work, tmp_path)
    text = (work / "report.txt").read_text(encoding="utf-8") + (work / "report.json").read_text(encoding="utf-8")
    assert not KEY.search(text) and "some_secret_folder_name" not in text and str(tmp_path) not in text


def test_clean_and_leaks_hide_paths_keys_uris_and_given_strings():
    forbidden = ["my_private_folder"]
    dirty = "failed in " + "C" + ":" + "\\Us" + "ers\\a\\x.parquet and /ho" + "me/u/data and abfss://c@acct.dfs.core.windows.net/p, key " + "ab12" * 16 + " my_private_folder"
    cleaned = rep.clean(dirty, forbidden)
    assert not rep.leaks(cleaned, forbidden) and "my_private_folder" not in cleaned and "Us" + "ers" not in cleaned and "abfss" not in cleaned
    assert rep.leaks(dirty, forbidden)
    assert not rep.leaks("0.123456789012 s per frame, 12345678901234 labels", [])  # digits are no key


def test_a_leak_withholds_the_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(rep, "text", lambda r: "see " + str(tmp_path) + " for details")
    work = tmp_path / "w"
    run(work, tmp_path)
    withheld = (work / "report.txt").read_text(encoding="utf-8")
    assert "withheld" in withheld.lower() and str(tmp_path) not in withheld


def test_wrong_use_is_refused(tmp_path: Path):
    assert app.trial(work=str(tmp_path / "w"), reader="synthetic", data="basic", n_recordings=0).exit_code == 2
    assert app.trial(work=str(tmp_path / "w"), reader="synthetic").exit_code == 2
