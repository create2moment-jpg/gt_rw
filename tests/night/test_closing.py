"""The last words of a run (closing.py)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "sensor_state"))
import closing as CL  # pyrefly: ignore[missing-import]


def test_a_finished_run_with_a_warning_is_no_failure_and_says_what_was_solved():
    end = CL.closing(1, finished=True, complete=True, open_=["match failed: x", "match failed: x"], solved=["c0: out of memory", "match failed: x"])
    assert (end.kind, end.headline) == ("warning", "finished, 1 warning")
    assert end.lines[1:5] == [CL.WENT_WRONG, "  1. match failed: x", "SOLVED BY THE RUN ITSELF, nothing to do", "  - c0: out of memory"]
    assert end.lines[-1].startswith("EXIT CODE 1: ") and "not a crash" in end.lines[-1]


def test_every_ending_has_its_own_words():
    assert CL.closing(0, finished=True, complete=True).lines[0] == "==== RESULT: finished, everything is complete ===="
    assert CL.closing(1, finished=True, complete=False).kind == "problems"
    assert CL.closing(1, finished=False, complete=True).headline == "ended before it was finished"
    assert CL.closing(130, finished=False, complete=False).kind == "stopped"
    assert "Correct it in the form" in "\n".join(CL.closing(2, finished=False, complete=True).lines)
    many = CL.closing(1, finished=True, complete=True, open_=[str(i) for i in range(CL.SHOWN + 3)]).lines
    assert "  and 3 more: see summary.txt" in many


def test_one_sequence_without_a_result_is_no_failed_night():
    end = CL.closing(1, finished=True, complete=False, open_=["c001_retry: failed: x"], results=(339, 340))
    assert (end.kind, end.headline) == ("warning", "339 of 340 sequences have results, 1 has none")
    assert "Nothing has to run again" in end.lines[-2] and "not a crash" in end.lines[-1]
    many = CL.closing(1, finished=True, complete=False, results=(200, 340))
    assert many.kind == "problems" and "140 have none" in many.headline and "Nothing has to run again" not in "\n".join(many.lines)
    assert CL.closing(1, finished=False, complete=False, results=(3, 340)).headline == "ended before it was finished"
