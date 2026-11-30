"""report.json / report.md format, verdicts, the --bundle-report zip."""
from __future__ import annotations

import json
import zipfile

from gpuval import core as C  # pyrefly: ignore[missing-import]
from gpuval import report as REP  # pyrefly: ignore[missing-import]
from val_helpers import runner, stage  # pyrefly: ignore[missing-import]


def _run(tmp_path, stages, **kw):
    r = runner(tmp_path, **kw)
    r.run_all(stages)
    return r, REP.write(r, {"started": "t0", "command": "validate_gpu.py --x", "out_dir": r.out_dir,
                            "environment": {"git": {"commit": "abc"}}, "writes": {"report": r.out_dir}})


def test_markdown_summary_table_first_then_details(tmp_path):
    def s1(sc):
        sc.number("frames", 20)
        sc.number("rate_hz", 2.14)
        sc.check("ok", "a passing check", C.PASS, 1, "== 1")
        sc.check("bad", "a blocking failure", C.FAIL, 7, "== 0", "details | with a pipe", blocks=True)

    def s2(sc):
        sc.check("look", "look at the contact sheet", C.MANUAL, "/x/sheet.png", detail="open it")

    _r, _doc = _run(tmp_path, [stage("S1", s1), stage("S2", s2), stage("S3", lambda sc: None, needs=("torch",),
                                                                      plan=lambda rr: ["python -m thing"])])
    md = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    lines = md.splitlines()
    assert lines[0].startswith("# GPU validation report: BLOCKED: 1 pilot-blocking failure")
    table = md.index("| Stage | Status | Key numbers | Time |")
    assert table < md.index("## Pilot blockers") < md.index("## Manual checks") < md.index("## Details")
    assert "| S1 stage S1 | **FAIL** | frames=20; rate_hz=2.14 |" in md
    assert "`bad` a blocking failure | **FAIL** (blocks pilot)" in md and "details / with a pipe" in md
    assert "- S2 `look`: look at the contact sheet. open it" in md
    assert "Would run:" in md and "`python -m thing`" in md
    js = json.loads((tmp_path / "out" / "report.json").read_text(encoding="utf-8"))
    assert js["schema"] == "gtwb.gpu_validation/1" and js["blocking"][0]["check"] == "bad"
    assert [s["status"] for s in js["stages"]] == [C.FAIL, C.MANUAL, C.SKIP]
    assert js["manual"][0]["value"] == "/x/sheet.png"
    assert (tmp_path / "out" / "validator.log").is_file()


def test_verdicts():
    def res(*sts, blocks=False, reason=""):
        out = []
        for i, s in enumerate(sts):
            sr = C.StageResult(f"S{i}", "t", s, reason=reason)
            if s == C.FAIL:
                sr.checks.append(C.Check("c", "t", C.FAIL, blocks_pilot=blocks))
            out.append(sr)
        return out

    assert REP.verdict(res(C.PASS, C.PASS), False)["verdict"] == "READY FOR PILOT"
    assert REP.verdict(res(C.PASS, C.SKIP), False)["verdict"].startswith("READY FOR PILOT (skipped: S1")
    assert REP.verdict(res(C.PASS, C.FAIL), False)["verdict"].startswith("READY WITH ISSUES")
    assert REP.verdict(res(C.PASS, C.FAIL, blocks=True), False)["verdict"].startswith("BLOCKED")
    assert REP.verdict(res(C.PASS, C.NOT_RUN, reason="interrupted (Ctrl-C) before start"), False)["verdict"] \
        .startswith("INCOMPLETE")
    assert REP.verdict(res(C.FAIL, blocks=True), True)["verdict"].startswith("DRY-RUN")


def test_bundle_report_contains_only_the_report(tmp_path):
    def s1(sc):
        sc.run("child", ["x"])

    _r, _doc = _run(tmp_path, [stage("S1", s1)])
    out = tmp_path / "out"
    (out / "probes").mkdir()
    (out / "probes" / "s1.json").write_text("{}")
    (out / "contact_sheet_patches.png").write_bytes(b"\x89PNG fake")
    (out / "backend" / "cache").mkdir(parents=True)
    (out / "backend" / "cache" / "x.json").write_text("{}")         # S8 backend data: never zipped
    (out / "integrity" / "integrity" / "manifests").mkdir(parents=True)
    (out / "integrity" / "integrity" / "manifests" / "baseline_1.tsv.gz").write_bytes(b"data")
    (out / "logs" / "big.log").write_bytes(b"x" * (REP.LOG_CAP + 1000) + b"END")
    info = REP.bundle_report(out)
    names = set(zipfile.ZipFile(info["zip"]).namelist())
    assert {"report.json", "report.md", "validator.log", "probes/s1.json", "contact_sheet_patches.png",
            "logs/S1_child.log", "logs/big.log"} <= names
    assert not any(n.startswith("backend/") or n.endswith(".gz") for n in names)
    big = zipfile.ZipFile(info["zip"]).read("logs/big.log")
    assert big.startswith(b"[... truncated") and big.endswith(b"END") and len(big) < REP.LOG_CAP + 100
    info2 = REP.bundle_report(out, images=False, zip_path=tmp_path / "noimg.zip")
    assert "contact_sheet_patches.png" not in zipfile.ZipFile(info2["zip"]).namelist()
    assert info["zip"] not in zipfile.ZipFile(info2["zip"]).namelist()


def test_bundle_report_needs_a_report(tmp_path):
    import pytest

    with pytest.raises(FileNotFoundError):
        REP.bundle_report(tmp_path)
