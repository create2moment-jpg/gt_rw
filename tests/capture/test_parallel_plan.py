"""--parallel auto sizing and merging of parallel capture parts (parallel_plan.py, run_parallel.py; 2026-12-04)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from gtdebug_capture import parallel_plan as PP

ADAPTERS = os.path.join(os.path.dirname(__file__), "..", "..", "adapters", "capture")


def test_auto_parallel_takes_the_config_batch_and_the_machine_limits():
    assert PP.auto_parallel(8)[0] == 8
    assert PP.auto_parallel(None)[0] == 1
    assert PP.auto_parallel(64)[0] == PP.MAX_PARALLEL
    n, why = PP.auto_parallel(8, free_vram_mb=10000, vram_per_mb=3000)
    assert n == 3 and "free GPU memory" in why[-1]
    n, why = PP.auto_parallel(8, avail_ram_mb=20000, ram_per_mb=6000)
    assert n == 3 and "RAM" in why[-1]
    assert PP.auto_parallel(8, sequences=2)[0] == 1                    # few sequences: one capture, no split
    assert PP.auto_parallel(8, sequences=8)[0] == 2                    # at least 4 sequences per capture
    assert PP.auto_parallel(8, sequences=40)[0] == 8
    assert PP.auto_parallel(8, free_vram_mb=100, vram_per_mb=3000)[0] == 1
    assert PP.auto_parallel(8, free_vram_mb=46000, avail_ram_mb=200000)[0] == 8   # A6000: the batch fits


def test_machine_value_parsers():
    assert PP.parse_nvidia_free("45123\n") == 45123.0
    assert PP.parse_nvidia_free("45123, 1\n") == 45123.0
    assert PP.parse_nvidia_free("N/A\n") is None
    assert PP.parse_meminfo("MemTotal: 100 kB\nMemAvailable:   2048000 kB\n") == 2000.0
    assert PP.parse_meminfo("MemTotal: 100 kB\n") is None


def _part(root: Path, run: str, seqs: dict[str, int], shard: str, *, head: bool = False, state="finished") -> Path:
    d = root / run
    for sid, n in seqs.items():
        (d / "frames" / sid).mkdir(parents=True)
        (d / "tensors" / sid).mkdir(parents=True)
        for i in range(n):
            (d / "frames" / sid / f"{i:06d}.json").write_text(json.dumps(
                {"seq_id": sid, "index": i, "tensors": f"tensors/{sid}/{i:06d}.bin",
                 "cameras": [{"id": "c", "image": f"images/{sid}/{i:06d}/c.jpeg"}]}), encoding="utf-8")
            (d / "tensors" / sid / f"{i:06d}.bin").write_bytes(b"x")
        if head:
            (d / "head_inputs" / sid).mkdir(parents=True)
            (d / "head_inputs" / sid / "000000.pt").write_bytes(b"pt")
    if head:
        (d / "head_inputs" / "head_inputs.json").write_text(json.dumps({"frames": sum(seqs.values()), "bytes": 10}))
    (d / "_env").mkdir()
    (d / "_env" / "timing.json").write_text("{}")
    (d / "progress.json").write_text(json.dumps({"state": state}))
    (d / "manifest.json").write_text(json.dumps({
        "schema": "gtdebug.artifact", "run_id": run,
        "model": {"classes": ["a", "b"] if shard == "0/2" else ["a", "b", "id_2"],
                  "notes": [{"id": "N1", "level": "info", "text": "same in every part"}]},
        "source": {"kind": "capture", "shard": shard, "notes": f"note {shard}"},
        "sequences": [{"id": s, "name": f"rec_{s}", "frames": [{"index": i, "timestamp_ns": i} for i in range(n)]}
                      for s, n in seqs.items()]}), encoding="utf-8")
    return d


def test_merge_parts_joins_sequences_and_removes_the_parts(tmp_path):
    p0 = _part(tmp_path, "r_p0", {"s1": 2}, "0/2", head=True)
    p1 = _part(tmp_path, "r_p1", {"s2": 3, "s1": 1}, "1/2", head=True)   # s1 clashes: renamed s1_p1
    res = PP.merge_parts([p0, p1], tmp_path / "r", "r")
    assert res == {"run_dir": str(tmp_path / "r"), "parts": 2, "missing": [], "sequences": 3, "frames": 6,
                   "state": "finished"}
    m = json.loads((tmp_path / "r" / "manifest.json").read_text())
    assert m["run_id"] == "r"
    assert [s["id"] for s in m["sequences"]] == ["s1", "s2", "s1_p1"]
    assert m["model"]["classes"] == ["a", "b", "id_2"]                       # the widest class list
    assert m["model"]["notes"][0]["id"] == "PARALLEL" and all(isinstance(n, dict) for n in m["model"]["notes"])
    assert "[p1] note 1/2" in m["source"]["notes"]
    assert m["source"]["parallel"]["parts"][1]["shard"] == "1/2" and m["source"]["shard"] is None
    renamed = json.loads((tmp_path / "r" / "frames" / "s1_p1" / "000000.json").read_text())
    assert renamed["seq_id"] == "s1_p1" and renamed["tensors"] == "tensors/s1_p1/000000.bin"
    assert renamed["cameras"][0]["image"] == "images/s1_p1/000000/c.jpeg"
    assert (tmp_path / "r" / "tensors" / "s2" / "000002.bin").is_file()
    assert (tmp_path / "r" / "head_inputs" / "s2" / "000000.pt").is_file()
    assert json.loads((tmp_path / "r" / "head_inputs" / "head_inputs.json").read_text())["frames"] == 6
    assert (tmp_path / "r" / "_env" / "p1" / "timing.json").is_file()
    assert not p0.exists() and not p1.exists()
    with pytest.raises(FileExistsError):
        PP.merge_parts([p0], tmp_path / "r", "r")


def test_merge_marks_a_missing_or_failed_part(tmp_path):
    p0 = _part(tmp_path, "r_p0", {"s1": 1}, "0/2", state="failed")
    res = PP.merge_parts([p0, tmp_path / "r_p1"], tmp_path / "r", "r", remove_parts=False)
    assert res["state"] == "failed" and res["missing"] == [str(tmp_path / "r_p1")]
    assert p0.exists()


def test_run_parallel_auto_probes_the_batch_and_merges(tmp_path):
    """auto: the stand-in answers the probe with batch 4; 2 sequences asked -> 2 processes; parts merged."""
    root = tmp_path / "artifacts" / "runs"
    root.mkdir(parents=True)
    (tmp_path / "fake_capture.py").write_text(
        "import json, os, sys\nfrom pathlib import Path\nargs = sys.argv[1:]\n"
        "if '--print-eval-batch' in args:\n"
        "    print('GTDEBUG_EVAL_BATCH ' + json.dumps({'batch_size_val': 4})); sys.exit(0)\n"
        "shard = args[args.index('--shard') + 1]; rid = args[args.index('--run_id') + 1]\n"
        "d = Path(os.environ['GTDEBUG_RUNS_ROOT']) / rid; sid = 'seq' + shard[0]\n"
        "(d / 'frames' / sid).mkdir(parents=True)\n"
        "(d / 'frames' / sid / '000000.json').write_text(json.dumps({'seq_id': sid}))\n"
        "(d / 'manifest.json').write_text(json.dumps({'run_id': rid, 'source': {'shard': shard}, 'model': {},"
        " 'sequences': [{'id': sid, 'frames': [{'index': 0}]}]}))\n"
        "print('captured', shard)\n", encoding="utf-8")
    env = dict(os.environ, GTDEBUG_PARALLEL_CHILD="fake_capture", GTDEBUG_RUNS_ROOT=str(root),
               PYTHONPATH=os.pathsep.join([str(tmp_path), ADAPTERS]))
    r = subprocess.run([sys.executable, "-B", "-m", "gtdebug_capture.run_parallel", "--parallel", "auto", "--mode",
                        "processes", "--ram-per-capture-mb", "100", "--", "--run_id", "ev", "--sequences", "8"], capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "auto: 2 capture(s): config eval batch_size_val = 4" in r.stdout
    assert "merged 2 parts into artifacts/runs/ev: 2 sequences, 2 frames" in r.stdout
    m = json.loads((root / "ev" / "manifest.json").read_text())
    assert sorted(s["id"] for s in m["sequences"]) == ["seq0", "seq1"]
    assert not (root / "ev_p0").exists()
    assert not [p for p in (tmp_path / "artifacts").iterdir() if p.name.startswith("eval_batch_probe_")]


def test_head_input_layout_helpers(tmp_path):
    from gtdebug_capture import head_inputs as HI

    assert HI.read_manifest(tmp_path) is None and HI.saved_frames(tmp_path) == {}
    for sid, idx in (("s1", 0), ("s1", 2), ("s1", 1), ("s2", 0)):
        p = HI.frame_path(tmp_path, sid, idx)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"pt")
    (tmp_path / "head_inputs" / "s1" / "000003.pt.part").write_bytes(b"half")   # unfinished write: ignored
    (tmp_path / "head_inputs" / HI.MANIFEST).write_text(json.dumps({"frames": 4, "checkpoint_sha256": "ab"}))
    assert HI.saved_frames(tmp_path) == {"s1": [0, 1, 2], "s2": [0]}
    assert (HI.read_manifest(tmp_path) or {}).get("frames") == 4
    assert HI.frame_path(tmp_path, "s1", 7).name == "000007.pt"


def test_run_parallel_merges_what_finished_when_a_capture_fails(tmp_path):
    """A failed part no longer loses the others: they are merged, the run is marked failed, the exit code says so."""
    root = tmp_path / "artifacts" / "runs"
    root.mkdir(parents=True)
    (tmp_path / "fake_capture.py").write_text(
        "import json, os, sys\nfrom pathlib import Path\nargs = sys.argv[1:]\n"
        "shard = args[args.index('--shard') + 1]; rid = args[args.index('--run_id') + 1]\n"
        "if shard.startswith('1/'):\n    print('no recordings in this shard'); sys.exit(3)\n"
        "d = Path(os.environ['GTDEBUG_RUNS_ROOT']) / rid; sid = 'seq' + shard[0]\n"
        "(d / 'frames' / sid).mkdir(parents=True)\n"
        "(d / 'frames' / sid / '000000.json').write_text(json.dumps({'seq_id': sid}))\n"
        "(d / 'manifest.json').write_text(json.dumps({'run_id': rid, 'source': {'shard': shard}, 'model': {'notes': []},"
        " 'sequences': [{'id': sid, 'frames': [{'index': 0}]}]}))\n", encoding="utf-8")
    env = dict(os.environ, GTDEBUG_PARALLEL_CHILD="fake_capture", GTDEBUG_RUNS_ROOT=str(root),
               PYTHONPATH=os.pathsep.join([str(tmp_path), ADAPTERS]))
    r = subprocess.run([sys.executable, "-B", "-m", "gtdebug_capture.run_parallel", "--parallel", "2", "--mode",
                        "processes", "--", "--run_id", "ev", "--sequences", "8"], capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 3, r.stdout + r.stderr
    assert "1 of 2 capture(s) failed: ev_p1" in r.stdout and "(incomplete: a capture failed)" in r.stdout
    m = json.loads((root / "ev" / "manifest.json").read_text())
    assert [s["id"] for s in m["sequences"]] == ["seq0"]
    assert m["model"]["notes"][0]["text"].startswith("Incomplete: failed parallel captures ev_p1")
    assert json.loads((root / "ev" / "progress.json").read_text())["state"] == "failed"


def _failing_part_run(tmp_path, extra_env):
    root = tmp_path / "artifacts" / "runs"
    root.mkdir(parents=True)
    (tmp_path / "fake_capture.py").write_text(
        "import json, os, sys\nfrom pathlib import Path\nargs = sys.argv[1:]\n"
        "shard = args[args.index('--shard') + 1]; rid = args[args.index('--run_id') + 1]\n"
        "if shard.startswith('0/'):\n    print('no recordings in this shard'); sys.exit(3)\n"
        "d = Path(os.environ['GTDEBUG_RUNS_ROOT']) / rid; sid = 'seq' + shard[0]\n"
        "(d / 'frames' / sid).mkdir(parents=True)\n"
        "(d / 'manifest.json').write_text(json.dumps({'run_id': rid, 'source': {'shard': shard}, 'model': {'notes': []},"
        " 'sequences': [{'id': sid, 'frames': [{'index': 0}]}]}))\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GTDEBUG_PROFILE")}
    env.update(GTDEBUG_PARALLEL_CHILD="fake_capture", GTDEBUG_RUNS_ROOT=str(root),
               PYTHONPATH=os.pathsep.join([str(tmp_path), ADAPTERS, os.path.join(ADAPTERS, "..", "perfkit")]), **extra_env)
    r = subprocess.run([sys.executable, "-B", "-m", "gtdebug_capture.run_parallel", "--parallel", "2", "--mode",
                        "processes", "--", "--run_id", "ev", "--sequences", "8"], capture_output=True, text=True, env=env, timeout=120)
    return root, r


def test_off_mode_merge_with_a_failed_part_creates_no_profile_folder(tmp_path):
    root, r = _failing_part_run(tmp_path, {})
    assert r.returncode == 3, r.stdout + r.stderr
    assert "merge failed" not in r.stdout and "(incomplete: a capture failed)" in r.stdout
    assert not (root / "ev" / "profile").exists() and not (root / "ev_p0" / "profile").exists()
    assert json.loads((root / "ev" / "progress.json").read_text())["state"] == "failed"


def test_profiled_merge_keeps_a_stub_for_the_failed_part_under_its_shard_label(tmp_path):
    root, r = _failing_part_run(tmp_path, {"GTDEBUG_PROFILE": "L0"})
    assert r.returncode == 3, r.stdout + r.stderr
    stub = json.loads((root / "ev" / "profile" / "parts" / "p0" / "meta.json").read_text())
    assert stub["state"] == "failed" and stub["part"] == "p0"
    assert (root / "ev" / "profile" / "report.html").is_file()
    m = json.loads((root / "ev" / "manifest.json").read_text())
    assert any(n.get("id") == "PERF" for n in m["model"]["notes"])


def test_one_part_label_everywhere_is_the_shard_number(tmp_path):
    p1 = _part(tmp_path, "r_p1", {"s1": 1}, "1/3")   # parts 0 and 2 failed: only the ok part is merged, label 1
    PP.merge_parts([p1], tmp_path / "r", "r", labels=[1])
    assert (tmp_path / "r" / "_env" / "p1" / "timing.json").is_file()
    m = json.loads((tmp_path / "r" / "manifest.json").read_text())
    assert "[p1] note 1/3" in m["source"]["notes"] and m["source"]["parallel"]["parts"][0]["part"] == 1


def _echo_child(tmp_path):
    (tmp_path / "fake_capture.py").write_text(
        "import json, sys\nargs = sys.argv[1:]\n"
        "if '--print-eval-batch' in args:\n"
        "    print('GTDEBUG_EVAL_BATCH ' + json.dumps({'batch_size_val': 8})); sys.exit(0)\n"
        "print('ARGS ' + json.dumps(args))\n", encoding="utf-8")
    root = tmp_path / "artifacts" / "runs"
    root.mkdir(parents=True)
    return dict(os.environ, GTDEBUG_PARALLEL_CHILD="fake_capture", GTDEBUG_RUNS_ROOT=str(root),
                PYTHONPATH=os.pathsep.join([str(tmp_path), ADAPTERS]))


def _child_args(out):
    line = next(ln for ln in out.splitlines() if ln.startswith("ARGS "))
    return json.loads(line[5:])


def test_model_batch_one_capture_for_batchable_levels(tmp_path):
    """auto, level detailed: ONE capture with --batch = the config batch, capped at the sequences asked for."""
    env = _echo_child(tmp_path)
    r = subprocess.run([sys.executable, "-B", "-m", "gtdebug_capture.run_parallel", "--parallel", "auto", "--",
                        "--checkpoint", "x.ckpt", "--level", "detailed", "--run_id", "ev", "--sequences", "5"],
                       capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "model batch: 5 sequence(s) per forward in one capture" in r.stdout
    a = _child_args(r.stdout)
    assert a[a.index("--batch") + 1] == "5" and "--shard" not in a


def test_explain_falls_back_to_captures_side_by_side(tmp_path):
    env = _echo_child(tmp_path)
    r = subprocess.run([sys.executable, "-B", "-m", "gtdebug_capture.run_parallel", "--parallel", "1", "--mode",
                        "model", "--", "--checkpoint", "x.ckpt", "--level", "explain"],
                       capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 0 and "--batch" not in _child_args(r.stdout)   # 1 = plain capture, nothing to batch
    r = subprocess.run([sys.executable, "-B", "-m", "gtdebug_capture.run_parallel", "--parallel", "4", "--mode",
                        "model", "--", "--checkpoint", "x.ckpt", "--level", "explain"],
                       capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode != 0 and "--mode model: explain" in r.stdout + r.stderr
