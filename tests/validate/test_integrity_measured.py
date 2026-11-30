"""Integrity before / after (real tools/integrity/integrity.py on a fake reference tree) and the measured values
(tools/validate -> config JSON -> backend hardware policy)."""
from __future__ import annotations

import os
import time

from gpuval import core as C  # pyrefly: ignore[missing-import]
from gpuval import measured as M  # pyrefly: ignore[missing-import]
from gpuval import proc  # pyrefly: ignore[missing-import]
from gpuval.stages import host  # pyrefly: ignore[missing-import]
from gtdebug_backend.hardware import policy as P  # pyrefly: ignore[missing-import]
from val_helpers import runner, stage  # pyrefly: ignore[missing-import]


def _fake_reference(tmp_path):
    ref = tmp_path / "reference"
    (ref / "pkg").mkdir(parents=True)
    (ref / "pkg" / "a.py").write_text("x = 1\n")
    (ref / "README.md").write_text("ref\n")
    return ref


def _snapshot_stage(sc):
    snap = host.integrity_snapshot(sc)
    sc.runner.shared["integrity_snapshot"] = str(snap) if snap else None
    v = host.integrity_verify(sc, "integrity_before", snap)
    sc.check("integrity_before", "before", C.PASS if v["status"] == "UNCHANGED" else C.FAIL, v["status"])


def _run(tmp_path, middle):
    ref = _fake_reference(tmp_path)
    r = runner(tmp_path, children=proc.run)
    r.shared["integrity_reference"] = str(ref)
    res = r.run_all([stage("S0", _snapshot_stage), stage("S1", lambda sc: middle(ref)),
                     stage("S9", host.s9_final, final=True)])
    return {x.id: x for x in res}


def test_integrity_unchanged_before_and_after(tmp_path):
    res = _run(tmp_path, lambda ref: None)
    assert res["S0"].status == C.PASS
    after = {c.id: c for c in res["S9"].checks}["integrity_after"]
    assert after.status == C.PASS and after.value == "UNCHANGED"
    assert all(os.path.commonpath([p, str(tmp_path / "out")]) == str(tmp_path / "out") for p in res["S9"].logs)


def test_integrity_detects_a_write_into_the_reference(tmp_path):
    def write_into(ref):
        time.sleep(0.05)
        (ref / "pkg" / "__pycache__").mkdir()
        (ref / "pkg" / "__pycache__" / "a.cpython-312.pyc").write_bytes(b"pyc")

    res = _run(tmp_path, write_into)
    after = {c.id: c for c in res["S9"].checks}["integrity_after"]
    assert after.status == C.FAIL and after.blocks_pilot and after.value == "CHANGED"
    assert "a.cpython-312.pyc" in after.detail


def test_checkpoint_fingerprint_before_after(tmp_path):
    ck = tmp_path / "m.ckpt"
    ck.write_bytes(b"weights")
    r = runner(tmp_path, checkpoint=str(ck))
    r.shared["checkpoint_sha256"] = __import__("hashlib").sha256(b"weights").hexdigest()
    ok = r.run_stage(stage("S9", host.s9_final, final=True), None, final=True)
    assert {c.id: c.status for c in ok.checks}["checkpoint_unchanged"] == C.PASS
    ck.write_bytes(b"weights changed")
    bad = r.run_stage(stage("S9", host.s9_final, final=True), None, final=True)
    c = {c.id: c for c in bad.checks}["checkpoint_unchanged"]
    assert c.status == C.FAIL and c.blocks_pilot


def test_parse_integrity_output():
    out = host.parse_integrity("Comparing ...\nstatus=CHANGED added=1 removed=0 modified=2 mtime_only=3  report=x\n"
                               "  ADDED: a/b.pyc\n  MODIFIED: c.py\n")
    assert out["status"] == "CHANGED" and out["added"] == 1 and out["mtime_only"] == 3
    assert out["lines"] == ["  ADDED: a/b.pyc", "  MODIFIED: c.py"]
    assert host.parse_integrity("garbage")["status"] is None


def test_measured_values_reach_the_hardware_policy(tmp_path, monkeypatch):
    monkeypatch.delenv("GTWB_HARDWARE_MEASURED", raising=False)
    per = {"gt": {"head_input": {"fp32_mb": 80.0, "fp16_mb": 40.0}, "vram_per_frame_mb": {"mean": 82.5},
                  "replay": {"fp32": {"mb_per_row": 900.0}, "bf16": {"mb_per_row": 410.0},
                             "fp16": {"mb_per_row": 400.0}}},
           "1v5r": {"head_input": {"fp32_mb": 20.0}, "replay": {"bf16": {"mb_per_row": 120.0}}}}
    doc = M.build(per, gpu={"name": "A6000"}, workspace_commit="abc")
    assert doc["estimates"] == {"head_input_mb_per_frame": 82.5, "replay_mb_per_row": 410.0}
    toml = tmp_path / "hardware.toml"
    toml.write_text("")
    M.write(doc, tmp_path / M.FILE_NAME)
    pol = P.load_policy(toml)
    assert pol["estimates"]["head_input_mb_per_frame"] == 82.5 and pol["estimates"]["replay_mb_per_row"] == 410.0
    assert sorted(pol["_measured"]["keys"]) == ["head_input_mb_per_frame", "replay_mb_per_row"]
    assert M.SCHEMA == P.MEASURED_SCHEMA and M.FILE_NAME == P.MEASURED_FILE


def test_measured_build_without_numbers():
    assert M.build({"gt": {"replay": {"fp32": {"rows_per_s": {"1": 3}}}}})["estimates"] == {}
