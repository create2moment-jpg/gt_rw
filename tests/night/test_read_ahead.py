"""Read-ahead: the right files, the right order, and nothing it does can stop the night or outlive it."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

WS = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).parent), str(WS / "tools" / "sensor_state"), str(WS / "modules" / "sensor_state" / "src"), str(WS / "modules" / "sensor_state_loomy" / "src")]
import overnight as OV  # noqa: E402  # pyrefly: ignore[missing-import]
import read_ahead as RA  # noqa: E402  # pyrefly: ignore[missing-import]
from test_overnight import SAMPLE, drive  # noqa: E402  # pyrefly: ignore[missing-import]

# as OmegaConf writes it: aliases for the front camera, no stream name for the radar, labels in a block of their own
CONFIG = """loomy_data_config:
  batch_size_val: 8
  input_stream_configs:
  - batch_key: camera_fc1
    data_loader_config:
      input_columns:
      - image_fc1
      - input_cam_sys_calib
      camera_types:
      - CYLINDER
  - batch_key: camera_fc1_trifocal_cnn_far
    data_loader_config:
      input_columns:
      - image_fc1_l0_cnn_far_v03_a
  - batch_key: camera_tv
    data_loader_config:
      input_columns:
      - IMAGE_TV_FRONT
  - batch_key: RADAR
    data_loader_config:
      max_num_radar_points: 100
  task_stream_configs:
    sparse_detection:
    - batch_key: boxes
      data_loader_config:
        input_stream_name: label_dyo_ground_truth
model:
  input_columns:
  - image_never
"""
sample = pytest.mark.skipif(not SAMPLE.is_dir(), reason="the sample dataset is not here")


def test_streams_are_named_as_the_project_reads_them():
    assert RA.streams_of(CONFIG) == ["image_fc1_l1_wide_v03_a", "image_fc1_l0_cnn_far_v03_a", "image_tv_front_l0_label_v01_a", *RA.RADARS, "label_dyo_ground_truth"]
    assert RA.streams_of(CONFIG.replace("RADAR", "radar_pointcloud")) == RA.streams_of(CONFIG)
    assert RA.streams_of("loomy_data_config:\n  batch_size_val: 1\n") == []


@sample
def test_only_the_files_of_the_wanted_streams():
    index = RA.Index(str(SAMPLE), "train", "", 1, ["image_fc1_l0_cnn_far_v03_a", *RA.RADARS, "label_dyo_ground_truth"])
    assert set(index.streams) >= {"image_fc1_l0_cnn_far_v03_a", "radar_combined_gen5"}
    first, *_ = index.parts
    mine = index.of([first])
    assert mine and mine == sorted(mine) and len(mine) < len(index.files), "not every stream of the recording"
    assert {Path(index.files[i]).suffix for i in mine} & {".jpeg", ".jpg", ".png"}, "images are found, whatever their extension"
    assert index.of(["unknown"]) == []


@sample
def test_a_stream_that_is_not_there_switches_it_off():
    with pytest.raises(RA.NotPossible, match="image_other"):
        RA.Index(str(SAMPLE), "train", "", 1, ["image_fc1_l0_cnn_far_v03_a", "image_other"])


def reader(tmp_path: Path, room: float, busy=lambda: False):
    files = []
    for i in range(6):
        (tmp_path / f"{i}.bin").write_bytes(b"x" * 100)
        files.append(str(tmp_path / f"{i}.bin"))
    told: list[dict] = []
    return RA.Reader(files, room, busy, lambda event, **w: told.append({"event": event, **w})), told


def test_room_is_made_from_old_parts_only(tmp_path):
    r, told = reader(tmp_path, 450)
    assert r.read("a", [0, 1], {0, 1, 2, 3}) and r.read("b", [2, 3], {0, 1, 2, 3})
    assert r.read("c", [4, 5], {2, 3, 4, 5})
    assert set(r.size) >= {2, 3, 4, 5} and len(r.size) < 6, "part a went, b runs and stays"
    tight, told = reader(tmp_path, 250)
    assert not tight.read("a", range(6), set(range(6)))
    assert "full" in [t["event"] for t in told] and len(tight.size) < 6


def test_a_new_request_interrupts_and_the_rest_is_read_later(tmp_path):
    left = [2]

    def busy() -> bool:
        left[0] -= 1
        return left[0] < 0

    r, told = reader(tmp_path, 1e6, busy)
    assert not r.read("b", range(6), set(range(6)))
    assert told[-1]["share"] == round(2 / 6, 3)
    left[0] = 99
    assert r.read("b", range(6), set(range(6))) and told[-1]["bytes"] == 400, "nothing is read twice"


def test_a_file_that_is_gone_is_left_to_the_evaluator(tmp_path):
    r, _ = reader(tmp_path, 1e6)
    (tmp_path / "1.bin").unlink()
    assert r.read("a", [0, 1, 2], {0, 1, 2})


def ahead(tmp_path: Path, *cmd: str):
    said: list[str] = []
    return RA.ReadAhead(cmd, dict(os.environ), tmp_path / "logs", say=lambda t, **_k: said.append(t), debug=lambda _l: None), said


@pytest.mark.parametrize("cmd", [["no-such-program-here"], [sys.executable, "-c", "raise SystemExit(3)"],
                                 [sys.executable, "-c", "import json; print(json.dumps({'event': 'error', 'why': 'no memory'}), flush=True); input()"]])
def test_every_failure_is_one_line_and_no_more(tmp_path, cmd):
    a, said = ahead(tmp_path, *cmd)
    end = time.monotonic() + 20
    while a.proc is not None and time.monotonic() < end:
        a.ask("c000", tmp_path / "x.yaml", ["r"], "c001", ["s"])
        time.sleep(0.1)
    a.ask("c001", tmp_path / "x.yaml", ["s"], "", [])
    a.finish()
    assert a.proc is None and len([s for s in said if "off, " in s]) == 1, said


def test_the_log_says_what_it_brought(tmp_path):
    lines = [{"event": "read", "part": "c001", "files": 4, "bytes": 9_800_000_000, "seconds": 62.0, "share": 1.0}, {"event": "needed", "part": "c001", "share": 0.62}]
    a, said = ahead(tmp_path, sys.executable, "-c", f"import json\nfor x in {lines!r}: print(json.dumps(x), flush=True)\ninput()")
    end = time.monotonic() + 20
    while len(said) < 2 and time.monotonic() < end:
        a.look()
        time.sleep(0.1)
    a.finish()
    assert "9.8 GB in 62 s (158 MB/s)" in said[0] and "62 %" in said[1] and "10 GB in all" in said[2]


@pytest.mark.parametrize(("setting", "slow", "parts", "on"), [("auto", True, 3, True), ("auto", False, 3, False), ("1", False, 3, True), ("0", True, 3, False), ("1", True, 1, False)])
def test_when_it_is_used(tmp_path, monkeypatch, setting, slow, parts, on):
    monkeypatch.setattr(OV.os, "posix_fadvise", lambda *_a: None, raising=False)
    monkeypatch.setattr(OV.RA, "ReadAhead", lambda *_a, **_k: "started")
    n = OV.Night(OV.Settings(work=str(tmp_path), data="d", read_ahead=setting, slow_disk=slow))
    assert (OV.read_ahead_of(n, parts) == "started") is on


@pytest.mark.skipif(os.name != "posix", reason="Linux only")
def test_the_helper_ends_when_the_driver_is_killed(tmp_path):
    host = ("import sys, os, time; from pathlib import Path; sys.path.insert(0, sys.argv[1]); import read_ahead as RA\n"
            "a = RA.ReadAhead(RA.command(sys.executable, sys.argv[2], 'train', '', '1'), dict(os.environ), Path(sys.argv[2]), say=print, debug=print)\n"
            "print(a.proc.pid, flush=True); time.sleep(300)")
    p = subprocess.Popen([sys.executable, "-c", host, str(WS / "tools" / "sensor_state"), str(tmp_path)], stdout=subprocess.PIPE, text=True)
    assert p.stdout is not None
    pid = int(p.stdout.readline())
    time.sleep(1)
    os.kill(p.pid, getattr(signal, "SIGKILL", signal.SIGTERM))
    p.wait()

    def alive() -> bool:
        try:
            return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] not in "ZX"
        except OSError:
            return False

    end = time.monotonic() + 15
    while alive() and time.monotonic() < end:
        time.sleep(0.1)
    assert not alive()


@sample
@pytest.mark.skipif(os.name != "posix", reason="Linux only")
def test_a_night_with_it_has_the_same_result(tmp_path):
    cfg = tmp_path / "streams.yaml"
    cfg.write_text(CONFIG.replace("      - image_fc1\n", "      - image_fc1_l1_wide_v03_a\n").replace("IMAGE_TV_FRONT", "image_fc1_l1_cnn_mid_v03_a"), encoding="utf-8")
    frames = {}
    for on in ("0", "1"):
        home = tmp_path / on
        home.mkdir()
        r = drive(home, NIGHT_READ_AHEAD=on, FAKE_CONFIG=str(cfg), FAKE_SLOW="8", READ_AHEAD_RESERVE_GB="0")
        assert r.returncode in (0, 1), r.stdout + r.stderr
        st = json.loads((Path(str(home / "store with space") + ".night") / "state.json").read_text(encoding="utf-8"))
        frames[on] = {k: (c["status"], c.get("frames")) for k, c in st["chunks"].items()}
        assert ("100 % of its files are in the memory" in r.stdout) == (on == "1"), r.stdout[-6000:]
        assert "read ahead: off" not in r.stdout
    assert frames["0"] == frames["1"]
