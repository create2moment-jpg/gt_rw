"""tools/dev/bundle_diff.py (P0.4): the exact bit-identity diff of two bundles. The synthetic capture is the real
``BundleWriter`` (adapters/capture, on the capture suite's path, no torch, milliseconds), so a change of the writer's
output shows up here; tests/backend would need the heavier fixture cache."""
from __future__ import annotations

import importlib.util
import json
import shutil
import struct
import sys
import time
from pathlib import Path

import pytest
from gtdebug_capture.bundle_writer import BundleWriter

WS = Path(__file__).resolve().parents[2]
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
SEQ = "seq_0001"


def _load():
    spec = importlib.util.spec_from_file_location("bundle_diff_under_test", WS / "tools" / "dev" / "bundle_diff.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


BD = _load()


def make_capture(run_dir: Path, live: bool = False) -> Path:
    """The same synthetic run every time: 3 frames, detections, two tensors per frame, one image per frame."""
    w = BundleWriter(run_dir, run_id="synthetic", live=live, source={"config_name": "cfg", "capture_level": "standard"},
                     model={"classes": ["car", "truck"]})
    for i in range(3):
        w.write_image(SEQ, i, "cam", PNG)
        dets = [{"id": k, "query": k, "cls": k % 2, "score": 0.25 * (k + 1) + i * 0.01, "center": [1.0 + k, 2.0, 0.5],
                 "size": [4.0, 2.0, 1.5], "yaw": 0.1 * k, "velocity": [0.0, 0.0], "track_id": -1} for k in range(5)]
        w.write_frame(SEQ, i, timestamp_ns=i * 1000, frame={"detections": dets, "note": "n"},
                      tensors={"q.score": ("f32", [0.5 + i, 1.0, 2.0, 3.0], (2, 2)), "q.slot": ("u8", [1, 2, 3, 4, 5])})
    w.finalize()
    return run_dir


@pytest.fixture(scope="module")
def _template(tmp_path_factory):
    root = tmp_path_factory.mktemp("bundle_diff_template")
    a = make_capture(root / "a")
    time.sleep(1.05)   # the writer stamps `created` to the second: the two runs must differ there
    return root, a, make_capture(root / "b")


@pytest.fixture
def pair(_template, tmp_path):
    """A fresh private copy of two captures of the same run (tests modify them)."""
    root, _a, _b = _template
    shutil.copytree(root, tmp_path / "p")
    return tmp_path / "p" / "a", tmp_path / "p" / "b"


def kinds(diffs):
    return sorted((d.kind, d.path) for d in diffs)


def edit_json(path: Path, fn) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    fn(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_two_captures_of_the_same_run_are_identical(pair):
    a, b = pair
    assert json.loads((a / "manifest.json").read_text())["created"] != "" and BD.diff_bundles(a, b) == []
    assert BD.main([str(a), str(b)]) == 0


def test_live_capture_volatile_fields_are_ignored(tmp_path):
    a = make_capture(tmp_path / "a", live=True)
    time.sleep(1.05)
    b = make_capture(tmp_path / "b", live=True)
    assert (a / "progress.json").exists() and (a / "frames.jsonl").exists()
    assert BD.diff_bundles(a, b) == []


def test_every_volatile_entry_has_a_reason():
    assert BD.VOLATILE and all(v.reason.strip() and v.file for v in BD.VOLATILE)


def test_without_the_allowlist_created_differs(pair, monkeypatch):
    monkeypatch.setattr(BD, "VOLATILE", ())
    assert ("manifest", "manifest.json:$.created") in kinds(BD.diff_bundles(*pair))


def test_one_tensor_byte(pair):
    a, b = pair
    blob = b / "tensors" / SEQ / "000001.bin"
    raw = bytearray(blob.read_bytes())
    raw[0] ^= 0x01
    blob.write_bytes(bytes(raw))
    [d] = BD.diff_bundles(a, b)
    assert (d.kind, d.path) == ("tensor", f"tensors/{SEQ}/000001.bin")
    assert "offset 0" in d.detail and "q.score" in d.detail


def test_tensor_blob_size(pair):
    a, b = pair
    blob = b / "tensors" / SEQ / "000000.bin"
    blob.write_bytes(blob.read_bytes() + b"\x00")
    [d] = BD.diff_bundles(a, b)
    assert d.kind == "tensor" and "size" in d.detail


def test_index_dtype_and_shape(pair):
    a, b = pair
    idx = b / "tensors" / SEQ / "000002.idx.json"
    edit_json(idx, lambda j: j["tensors"]["q.score"].update(dtype="i32", shape=[4]))
    got = kinds(BD.diff_bundles(a, b))
    base = f"tensors/{SEQ}/000002.idx.json:$.tensors.q.score"
    assert ("tensor", f"{base}.dtype") in got
    assert ("tensor", f"{base}.shape") in got


def test_one_detection_value(pair):
    a, b = pair
    edit_json(b / "frames" / SEQ / "000001.json", lambda j: j["detections"][3].update(score=j["detections"][3]["score"] + 1e-12))
    [d] = BD.diff_bundles(a, b)
    assert (d.kind, d.path) == ("frame", f"frames/{SEQ}/000001.json:$.detections[3].score")


def test_one_frame_field_and_extra_and_missing_key(pair):
    a, b = pair
    edit_json(b / "frames" / SEQ / "000000.json", lambda j: (j.update(note="changed", extra=1), j.pop("dn")))
    got = kinds(BD.diff_bundles(a, b))
    p = f"frames/{SEQ}/000000.json"
    assert got == sorted([("frame", f"{p}:$.note"), ("frame", f"{p}:$.extra"), ("frame", f"{p}:$.dn")])


def test_float_comparison_is_exact_bitwise(tmp_path):
    for name, text in (("a", '{"x":0.0,"y":1,"z":NaN}'), ("b", '{"x":-0.0,"y":1.0,"z":NaN}')):
        (tmp_path / name).mkdir()
        (tmp_path / name / "manifest.json").write_text(text, encoding="utf-8")
    got = {d.path: d.detail for d in BD.diff_bundles(tmp_path / "a", tmp_path / "b")}
    assert set(got) == {"manifest.json:$.x", "manifest.json:$.y"}   # -0.0 != 0.0, int != float, NaN == NaN (same bits)
    nan2 = struct.unpack("<d", struct.pack("<Q", 0x7FF8000000000001))[0]
    assert BD._bits(float("nan")) != BD._bits(nan2)


def test_missing_and_extra_files(pair):
    a, b = pair
    (b / "frames" / SEQ / "000002.json").unlink()
    (b / "notes.txt").write_text("x", encoding="utf-8")
    assert kinds(BD.diff_bundles(a, b)) == [("files", f"frames/{SEQ}/000002.json"), ("files", "notes.txt")]


def test_image_change(pair):
    a, b = pair
    (b / "images" / SEQ / "000001" / "cam.png").write_bytes(PNG + b"\x01")
    assert kinds(BD.diff_bundles(a, b)) == [("image", f"images/{SEQ}/000001/cam.png")]


def test_other_file_by_hash(pair):
    a, b = pair
    (a / "extra.bin").write_bytes(b"1")
    (b / "extra.bin").write_bytes(b"2")
    assert kinds(BD.diff_bundles(a, b)) == [("other", "extra.bin")]


def test_ignore_field(pair):
    a, b = pair
    edit_json(b / "frames" / SEQ / "000001.json", lambda j: j["detections"][3].update(score=9.0))
    edit_json(b / "manifest.json", lambda j: j["source"].update(notes="x", capture_level="full"))
    assert BD.diff_bundles(a, b, ["detections.*.score", "source.**"]) == []
    # a file glob limits the scope
    got = kinds(BD.diff_bundles(a, b, ["manifest.json:source.**"]))
    assert got == [("frame", f"frames/{SEQ}/000001.json:$.detections[3].score")]


def test_ignored_field_that_exists_on_one_side_only(pair):
    a, b = pair
    edit_json(b / "manifest.json", lambda j: j.update(perf={"t": 1}))
    assert BD.diff_bundles(a, b, ["perf.**"]) == []
    assert kinds(BD.diff_bundles(a, b)) == [("manifest", "manifest.json:$.perf")]


def test_profile_dir_is_volatile(pair):
    a, b = pair
    (a / "profile").mkdir()
    (a / "profile" / "records.jsonl").write_text("{}\n", encoding="utf-8")
    assert BD.diff_bundles(a, b) == []


# -- CLI --------------------------------------------------------------------------------------------------------------
def test_cli_exit_codes_and_report(pair, capsys, tmp_path):
    a, b = pair
    assert BD.main([str(a), str(b)]) == 0
    assert "identical" in capsys.readouterr().out
    for i in range(3):
        edit_json(b / "frames" / SEQ / f"{i:06d}.json", lambda j: j.update(note="changed"))
    report = tmp_path / "r.json"
    assert BD.main([str(a), str(b), "--max", "2", "--json", str(report)]) == 1
    out = capsys.readouterr().out
    assert "[frame] 3" in out and "1 more" in out and out.count("$.note") == 2
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["identical"] is False and len(data["differences"]) == 3
    assert BD.main([str(a), str(b), "--ignore-field", "note"]) == 0


def test_cli_bad_input_exits_2_without_traceback(pair, capsys, tmp_path):
    a, b = pair
    assert BD.main([str(a), str(tmp_path / "nope")]) == 2
    assert "not a directory" in capsys.readouterr().err
    (b / "frames" / SEQ / "000000.json").write_text("{not json", encoding="utf-8")
    assert BD.main([str(a), str(b)]) == 2
    assert "cannot read JSON" in capsys.readouterr().err
    assert BD.main([str(a)]) == 2
    assert BD.main([str(a), str(b), "--max", "-1"]) == 2
    assert BD.main([str(a), str(b), "--json", str(tmp_path / "missing_dir" / "r.json")]) == 2


def test_script_runs_as_a_process(pair):
    import subprocess
    a, b = pair
    r = subprocess.run([sys.executable, "-I", "-B", str(WS / "tools" / "dev" / "bundle_diff.py"), str(a), str(b)],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    shutil.rmtree(b / "frames")
    r = subprocess.run([sys.executable, "-I", "-B", str(WS / "tools" / "dev" / "bundle_diff.py"), str(a), str(b)],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and "[files]" in r.stdout


# -- what run_capture adds on top of the writer (notes, _env/) ---------------------------------------------------------
def make_run_capture_like(run_dir: Path, wall_s: float, step: float) -> Path:
    """make_capture plus the exact notes and files run_capture (~2312-2322) writes at the end of a run. The real
    run_capture needs torch and a model (not installed in this venv), so its end-of-run code is replayed with the
    real FrameTimer on a fake clock."""
    from gtdebug_capture.timing import FrameTimer

    w = BundleWriter(run_dir, run_id="synthetic", source={"config_name": "cfg", "capture_level": "standard"})
    w.write_frame(SEQ, 0, timestamp_ns=0, frame={}, tensors={"q.slot": ("u8", [1, 2, 3])})
    clock = iter(x * step for x in range(100))
    timer = FrameTimer(clock=lambda: next(clock))
    for _ in range(2):
        timer.start_frame()
        timer.mark("forward")
        timer.end_frame()
    w.add_note("explain parameter guard: sha256 start == end: True (abcd)")
    w.add_note(f"frames captured: 2 in {wall_s:.1f}s")
    w.add_note(timer.summary_text())
    timer.write(run_dir / "_env" / "timing.json")
    (run_dir / "_env" / "cwd").mkdir(parents=True)
    (run_dir / "_env" / "cwd" / "scratch.tmp").write_text(str(wall_s), encoding="utf-8")
    w.finalize()
    return run_dir


def test_run_capture_timing_notes_and_env_dir_are_volatile(tmp_path):
    a = make_run_capture_like(tmp_path / "a", 1.2, 0.5)
    b = make_run_capture_like(tmp_path / "b", 7.9, 0.9)
    assert "timing summary" in json.loads((a / "manifest.json").read_text())["source"]["notes"]
    assert (a / "_env" / "timing.json").read_text() != (b / "_env" / "timing.json").read_text()
    assert BD.diff_bundles(a, b) == []


def test_other_note_lines_still_compared(tmp_path):
    a = make_run_capture_like(tmp_path / "a", 1.2, 0.5)
    b = make_run_capture_like(tmp_path / "b", 1.2, 0.5)
    edit_json(b / "manifest.json", lambda j: j["source"].update(
        notes=j["source"]["notes"].replace("True (abcd)", "False (abcd)")))
    [d] = BD.diff_bundles(a, b)
    assert (d.kind, d.path) == ("manifest", "manifest.json:$.source.notes") and "False" in d.detail
    edit_json(b / "manifest.json", lambda j: j["source"].update(notes="only this"))
    assert len(BD.diff_bundles(a, b)) == 1


def test_run_id_is_compared_unless_asked(pair):
    a, b = pair
    edit_json(b / "manifest.json", lambda j: j.update(run_id="other"))
    assert kinds(BD.diff_bundles(a, b)) == [("manifest", "manifest.json:$.run_id")]
    assert BD.diff_bundles(a, b, ignore_run_id=True) == []
    assert BD.main([str(a), str(b)]) == 1 and BD.main([str(a), str(b), "--ignore-run-id"]) == 0


def test_dict_key_starting_with_hash_is_not_a_list_index(tmp_path):
    for name, v in (("a", 1), ("b", 2)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "manifest.json").write_text(json.dumps({"#1": v, "l": [v]}), encoding="utf-8")
    assert kinds(BD.diff_bundles(tmp_path / "a", tmp_path / "b")) == [("manifest", "manifest.json:$.#1"),
                                                                      ("manifest", "manifest.json:$.l[0]")]
    assert BD.diff_bundles(tmp_path / "a", tmp_path / "b", ["#1", "l.0"]) == []


def test_duplicate_json_keys_are_an_error(pair, capsys):
    a, b = pair
    (b / "frames" / SEQ / "000000.json").write_text('{"a": 1, "a": 2}', encoding="utf-8")
    assert BD.main([str(a), str(b)]) == 2
    assert "duplicate key" in capsys.readouterr().err


def test_symlink_inside_a_bundle_is_an_error(pair, capsys):
    a, b = pair
    try:
        (b / "link").symlink_to(a / "manifest.json")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not permitted here")
    assert BD.main([str(a), str(b)]) == 2
    assert "symbolic link" in capsys.readouterr().err


def test_unlistable_directory_is_an_error(pair, monkeypatch, capsys):
    a, b = pair
    real = BD.os.walk

    def walk(top, onerror=None, **kw):
        if onerror is not None:
            onerror(PermissionError(13, "Permission denied", str(top)))
        return real(top, onerror=onerror, **kw)

    monkeypatch.setattr(BD.os, "walk", walk)
    assert BD.main([str(a), str(b)]) == 2
    assert "cannot list" in capsys.readouterr().err
