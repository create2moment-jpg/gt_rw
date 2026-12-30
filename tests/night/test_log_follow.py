"""The evaluator's own output as DEBUG lines (tools/sensor_state/log_follow.py)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "sensor_state"))
import log_follow as LF  # pyrefly: ignore[missing-import]


class Setup:
    def __init__(self, tmp_path: Path, **kw: int) -> None:
        self.log, self.said, self.now = tmp_path / "log.txt", [], 0.0
        self.f = LF.Follower(self.log, "evaluator", self.said.append, clock=lambda: self.now, **kw)

    def write(self, text: str) -> list[str]:
        """Append, poll, and give the lines this passed on."""
        with self.log.open("ab") as fh:
            fh.write(text.encode())
        return self.poll()

    def poll(self) -> list[str]:
        before = len(self.said)
        self.f.poll()
        return self.said[before:]


def test_new_lines_once_whole_and_without_bars_and_colours(tmp_path):
    s = Setup(tmp_path)
    assert s.poll() == []  # no log yet
    assert s.write("+ python evaluate.py --x\n\x1b[32mloading\x1b[0m\n\n 1/9\r 5/9\r 9/9\r\nhalf") == ["DEBUG evaluator | loading", "DEBUG evaluator |  9/9"]
    assert s.write(" a line\n") == ["DEBUG evaluator | half a line"] and s.poll() == []
    assert len(s.write("x" * 5000 + "\n")[0]) < 230


def test_a_flood_is_bounded_and_says_what_it_leaves_out(tmp_path):
    s = Setup(tmp_path)
    out = s.write("".join(f"line {i}\n" for i in range(500)))
    assert len(out) == LF.BURST + 1 and "one line a minute; full log: " in out[-1]
    s.now = 30
    assert s.write("line 500\n") == []
    s.now = 61
    assert s.poll() == [f"DEBUG evaluator | ({500 - LF.BURST} lines left out) line 500"], "the newest one, and how many are missing"
    total = 0
    for _ in range(600):  # ten hours of noise
        s.now += 60
        total += len(s.write("noise\n" * 50))
    assert total <= 601


def test_a_log_begun_anew_and_one_with_older_runs(tmp_path):
    s = Setup(tmp_path)
    s.write("first try, a long line\n")
    s.log.write_text("second\n", encoding="utf-8")
    assert s.poll() == ["DEBUG evaluator | second"]
    old = Setup(tmp_path, start=s.log.stat().st_size)
    assert old.poll() == [] and old.write("new\n") == ["DEBUG evaluator | new"]
