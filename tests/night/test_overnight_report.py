"""The last step of a night, report.html: one call per model with what the night has already calculated, next to metrics.csv, and nothing that goes wrong in
it changes how the night ended. No store: the command is a stub."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

WS = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("overnight_report_under_test", WS / "tools" / "sensor_state" / "overnight.py")
assert spec and spec.loader
night = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = night
spec.loader.exec_module(night)


class Stub:
    def __init__(self, tmp: Path, answer: object = (0, {"problems": []}), run_name: str = night.Settings.run_name) -> None:
        self.s = SimpleNamespace(store=str(tmp / "store"), run_name=run_name)
        self.work, self.answer = tmp, answer
        self.calls: list[tuple[str, list[str], int]] = []
        self.said: list[str] = []
        self.warnings: list[str] = []

    def status(self, _: str) -> None: ...

    def say(self, text: str, warn: bool = False) -> None:
        self.said.append(text)
        if warn:
            self.warnings.append(text)

    def ss(self, name: str, args: list[str], *, timeout_s: int = 0):
        self.calls.append((name, args, timeout_s))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def after(args: list[str], flag: str) -> str:
    return args[args.index(flag) + 1]


def test_one_call_per_model_with_the_answers_of_the_night_and_a_time_limit(tmp_path):
    n = Stub(tmp_path)
    for f in ("ss_weakspots_a.json", "ss_why_a.json"):
        (tmp_path / f).write_text("{}", encoding="utf-8")
    night.report_step(n, [{"run_name": "a", "run_id": "ra"}, {"run_name": "b", "run_id": "rb"}, {"run_name": "none"}])
    assert [(c[0], after(c[1], "--run"), c[2]) for c in n.calls] == [("report_a", "ra", night.REPORT_BUDGET_S), ("report_b", "rb", night.REPORT_BUDGET_S)]
    assert after(n.calls[0][1], "--weakspots-file").endswith("ss_weakspots_a.json") and after(n.calls[0][1], "--why-file").endswith("ss_why_a.json")
    assert 0 < int(after(n.calls[0][1], "--timeout")) <= night.REPORT_BUDGET_S - 60  # the page is written before the process would be stopped
    assert "--weakspots-file" not in n.calls[1][1] and "--why-file" not in n.calls[1][1]
    assert [Path(after(c[1], "--out")).relative_to(tmp_path / "store" / "export").as_posix() for c in n.calls] == ["a/report.html", "b/report.html"]


def test_one_model_has_its_page_next_to_its_tables(tmp_path):
    n = Stub(tmp_path)
    night.report_step(n, [{"run_name": "night", "run_id": "r"}])
    assert Path(after(n.calls[0][1], "--out")) == tmp_path / "store" / "export" / "report.html"


@pytest.mark.parametrize("answer", [(4, None), (2, {"problems": []}), OSError("disk")])
def test_a_report_that_was_not_written_is_said_and_is_no_warning(tmp_path, answer):
    n = Stub(tmp_path, answer)
    night.report_step(n, [{"run_name": "a", "run_id": "ra"}, {"run_name": "b", "run_id": "rb"}])
    assert len(n.calls) == 2 and sum("was not written" in s for s in n.said) == 2 and not n.warnings


def test_a_page_with_a_missing_part_is_written_and_the_part_is_named(tmp_path):
    n = Stub(tmp_path, (1, {"problems": [{"code": "REPORT_PART", "where": "causes", "text": "x"}]}))
    night.report_step(n, [{"run_name": "a", "run_id": "ra"}])
    assert "report written" in n.said[-1] and "causes" in n.said[-1] and not n.warnings
