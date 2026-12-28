"""The night step that writes export/budget.csv: 1 m and 2 m in one file, one call each with a time limit, and that a failure never stops the night. No store:
the command is a stub."""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

WS = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("overnight_budget_under_test", WS / "tools" / "sensor_state" / "overnight.py")
assert spec and spec.loader
night = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = night
spec.loader.exec_module(night)

MODEL = {"run_name": "m", "run_id": "r"}


def row(repair: str) -> dict:
    return {**dict.fromkeys(night.BUDGET_COLUMNS[2:-1]), "repair": repair, "class": "all", "band": "all", "hits_added": 3, "reason": "", "later": "a new column"}


class Stub:
    """``answers``: what the command gives per distance; an exception is raised."""

    def __init__(self, tmp: Path, answers: dict[str, object] | None = None) -> None:
        self.s = SimpleNamespace(store=str(tmp / "store"), run_name=night.Settings.run_name)
        self.answers = answers or {}
        self.calls: list[tuple[str, list[str], int]] = []
        self.warnings: list[str] = []

    def status(self, _: str) -> None: ...

    def say(self, text: str, warn: bool = False) -> None:
        if warn:
            self.warnings.append(text)

    def ss(self, name: str, args: list[str], *, timeout_s: int = 0):
        self.calls.append((name, args, timeout_s))
        good = (0, {"result": {"settings": {"label_kind": "manual"}, "sensor_set": {"name": "1v5r"}, "rows": [row("place"), row("all")]}})
        got = self.answers.get(args[args.index("--distance") + 1], good)
        if isinstance(got, Exception):
            raise got
        return got


def table(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_both_distances_are_in_one_file(tmp_path):
    n = Stub(tmp_path)
    night.budget_step(n, [MODEL])
    rows = table(tmp_path / "store" / "export" / "budget.csv")
    assert [(r["distance_m"], r["repair"], r["hits_added"], r["label_kind"], r["sensor_set"]) for r in rows] == [
        (d, i, "3", "manual", "1v5r") for d in ("1", "2") for i in ("place", "all")]
    assert tuple(rows[0]) == night.BUDGET_COLUMNS and not n.warnings
    assert [c[0] for c in n.calls] == ["budget_m_1m", "budget_m_2m"] and {c[2] for c in n.calls} == {night.BUDGET_LIMIT_S}


@pytest.mark.parametrize("bad", [(4, None), (1, {"result": {"differs": []}, "problems": [{"text": "other counts"}]}), OSError("disk"), (0, {"result": {}})])
def test_a_distance_that_fails_costs_only_its_lines(tmp_path, bad):
    n = Stub(tmp_path, {"1": bad})
    night.budget_step(n, [MODEL])
    assert {r["distance_m"] for r in table(tmp_path / "store" / "export" / "budget.csv")} == {"2"}
    assert len(n.warnings) == 1 and "1 m failed" in n.warnings[0]


def test_nothing_that_goes_wrong_stops_the_night(tmp_path):
    n = Stub(tmp_path, {"1": (4, None), "2": ValueError("x")})
    night.budget_step(n, [MODEL])
    assert len(n.warnings) == 2 and not (tmp_path / "store" / "export" / "budget.csv").exists()
    (tmp_path / "store").write_text("no folder can be made here", encoding="utf-8")
    n = Stub(tmp_path)
    night.budget_step(n, [MODEL])
    assert len(n.warnings) == 1 and "not written" in n.warnings[0]


def test_two_models_have_their_own_file(tmp_path):
    night.budget_step(Stub(tmp_path), [MODEL, {"run_name": "b", "run_id": "rb"}, {"run_name": "none"}])
    assert all((tmp_path / "store" / "export" / m / "budget.csv").is_file() for m in ("m", "b"))


def test_the_table_of_an_earlier_export_never_looks_like_a_new_one(tmp_path):
    folder = tmp_path / "store" / "export"
    night.budget_step(Stub(tmp_path), [MODEL])
    night.budget_step(Stub(tmp_path, {"1": (4, None), "2": (4, None)}), [MODEL])
    assert not (folder / "budget.csv").exists() and len(table(folder / "budget_old.csv")) == 4
    night.budget_step(Stub(tmp_path), [MODEL])
    assert [p.name for p in folder.iterdir()] == ["budget.csv"]
    night.budget_step(Stub(tmp_path, {"1": (4, None)}), [MODEL])  # only one distance is new: the complete earlier table is kept beside it
    assert {r["distance_m"] for r in table(folder / "budget.csv")} == {"2"} and len(table(folder / "budget_old.csv")) == 4
