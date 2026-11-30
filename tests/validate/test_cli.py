"""validate_gpu.py command line with fake stages: stage selection, exit codes, report + zip, dry-run plan output,
the real stage list (ids, estimates), output-folder rules."""
from __future__ import annotations

import json
import uuid
import zipfile
from pathlib import Path

import pytest
from gpuval import cli  # pyrefly: ignore[missing-import]
from gpuval import core as C  # pyrefly: ignore[missing-import]
from gpuval.env import WS  # pyrefly: ignore[missing-import]
from gpuval.stages import build, estimate  # pyrefly: ignore[missing-import]
from val_helpers import stage  # pyrefly: ignore[missing-import]


def _fake_stages(record: list):
    def s0(sc):
        record.append("S0")
        sc.runner.caps.update({"torch": False, "torch_why": "fake: no torch"})
        sc.check("env", "env", C.PASS)

    return [stage("S0", s0, dry_ok=True),
            stage("S2", lambda sc: record.append("S2"), needs=("torch",), plan=lambda r: ["python -m equivalence"]),
            stage("S8", lambda sc: (record.append("S8"), sc.check("smoke", "smoke", C.PASS)), dry_ok=True),
            stage("S9", lambda sc: (record.append("S9"), sc.check("final", "final", C.PASS)), final=True,
                  dry_ok=True)]


@pytest.fixture
def work_dir():
    p = WS / "artifacts" / "runs" / "_tmp_tests" / f"gpuval_{uuid.uuid4().hex[:8]}"
    yield p
    if p.is_dir() and not any(p.iterdir()):
        p.rmdir()


def test_dry_run_prints_plan_and_writes_the_report(tmp_path, monkeypatch, capsys, work_dir):
    rec: list = []
    monkeypatch.setattr(cli, "build", lambda: _fake_stages(rec))
    rc = cli.main(["--dry-run", "--out", str(tmp_path / "rep"), "--work-dir", str(work_dir), "--bundle-report"])
    out = capsys.readouterr().out
    assert rc == 0 and rec == ["S0", "S8", "S9"]
    assert "== DRY-RUN" in out and "would run: python -m equivalence" in out and "fake: no torch" not in out
    doc = json.loads((tmp_path / "rep" / "report.json").read_text())
    s2 = next(s for s in doc["stages"] if s["id"] == "S2")
    assert s2["status"] == "SKIP" and "dry-run" in s2["reason"] and "torch" in s2["reason"]
    zips = list((tmp_path / "rep").glob("*_report.zip"))
    assert zips and "report.md" in zipfile.ZipFile(zips[0]).namelist()
    assert not work_dir.exists()                         # nothing model-side ran: the empty work dir is removed


def test_stage_selection_skip_and_exit_codes(tmp_path, monkeypatch, work_dir):
    rec: list = []
    stages = _fake_stages(rec)
    stages[2] = stage("S8", lambda sc: (rec.append("S8"), sc.check("x", "fails", C.FAIL, blocks=True)), dry_ok=True)
    monkeypatch.setattr(cli, "build", lambda: stages)
    rc = cli.main(["--stages", "8", "--out", str(tmp_path / "rep"), "--work-dir", str(work_dir)])
    assert rc == 1 and rec == ["S8", "S9"]                # S0 only when a model stage is selected; S9 always
    doc = json.loads((tmp_path / "rep" / "report.json").read_text())
    assert doc["verdict"].startswith("BLOCKED") and doc["blocking"][0]["stage"] == "S8"
    rec.clear()
    rc = cli.main(["--skip", "S8", "--out", str(tmp_path / "rep2"), "--work-dir", str(work_dir)])
    assert rec == ["S0", "S9"] and rc == 0              # S2 skipped (missing torch) is not a failure
    with pytest.raises(SystemExit):
        cli.main(["--stages", "S42", "--out", str(tmp_path / "rep3"), "--work-dir", str(work_dir)])


def test_work_dir_must_be_inside_the_workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "build", lambda: _fake_stages([]))
    with pytest.raises(SystemExit, match="inside the workspace"):
        cli.main(["--dry-run", "--out", str(tmp_path / "rep"), "--work-dir", str(tmp_path / "w")])


def test_bundle_report_from_existing_folder(tmp_path, capsys):
    (tmp_path / "report.json").write_text("{}")
    (tmp_path / "report.md").write_text("# x")
    assert cli.main(["--bundle-report-from", str(tmp_path), "--no-images"]) == 0
    assert "report zip:" in capsys.readouterr().out


def test_list_and_real_stage_table(capsys):
    assert cli.main(["--list"]) == 0
    out = capsys.readouterr().out
    stages = build()
    assert [s.id for s in stages] == ["S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9"]
    assert all(s.id in out for s in stages) and "total estimate on the A6000" in out
    assert [s.id for s in stages if s.dry_ok] == ["S0", "S8", "S9"] and [s.id for s in stages if s.final] == ["S9"]
    assert 90 <= estimate(stages, False) <= 180 and estimate(stages, True) < estimate(stages, False)
    for s in stages:                                     # every stage can explain itself in a dry-run
        assert s.describe and (s.plan is not None)
        assert s.budget_min >= 2 * s.estimate_min


def test_norm_ids_and_store_python_detection():
    assert cli.norm_ids("0, S2,s5", ["S0", "S2", "S5"]) == {"S0", "S2", "S5"}
    assert cli.norm_ids(None, ["S0"]) is None
    lad = r"C:\Users\u\AppData\Local"
    store = r"C:\Users\u\AppData\Local\Microsoft\WindowsApps\PythonSoftwareFoundation.Python.3.12_x\python.exe"
    assert cli.store_python_virtualises(Path(lad) / "gt_workbench" / "cache", store, {"LOCALAPPDATA": lad})
    assert not cli.store_python_virtualises(Path(lad) / "gt_workbench", r"C:\venv\Scripts\python.exe",
                                            {"LOCALAPPDATA": lad})
    assert not cli.store_python_virtualises(Path("/home/u/.cache/gt_workbench"), "/usr/bin/python3", {})
