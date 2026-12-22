"""The night step that writes export/why.csv: one call per model, its lines, its time limit, and that a failure never stops the night. No store: the command is a stub."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

WS = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("overnight_under_test", WS / "tools" / "sensor_state" / "overnight.py")
assert spec and spec.loader
night = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = night
spec.loader.exec_module(night)


def cause(i: str, n: int) -> dict:
    return {"id": i, "area": "model", "n": n, "share": n / 10, "share_all_same_class": 0.5, "ratio": 1.0, "recordings": 2, "next": "Maybe look."}


def part(causes: list[dict], total: int) -> dict:
    return {"total": total, "causes": causes}


def answer(slices: list[dict]) -> dict:
    return {"answers": [{"misses": part([cause("score_low", 6), cause("wrong_class", 4)], 10), "false": part([cause("duplicate", 4)], 4)}], "slices": slices}


class Stub:
    def __init__(self, tmp: Path, fail: bool = False) -> None:
        self.s = SimpleNamespace(store="S")
        self.work = tmp
        self.calls: list[tuple[str, list[str], int]] = []
        self.said: list[str] = []
        self.fail = fail

    def status(self, _: str) -> None: ...

    def say(self, text: str, warn: bool = False) -> None:
        self.said.append(text)

    def ss(self, name: str, args: list[str], *, timeout_s: int = 0):
        self.calls.append((name, args, timeout_s))
        if self.fail:
            return 4, None
        todo = json.loads(Path(args[args.index("--slices-file") + 1]).read_text(encoding="utf-8"))
        classes = [{"name": c, "condition": f"class = '{c}'", "misses": part([cause("score_low", 2)], 2), "false": None} for c in ("Car", "Truck's")]
        weak = [{"name": t["name"], "condition": t["condition"], "misses": part([cause("wrong_class", 1)], 1), "false": None} for t in todo]
        return 0, {"result": answer(classes + weak)}


WEAK = {"misses": {"rows": [{"rank": 1, "title": "Cars far away", "condition": "distance_m > 50"}]}, "false": {"rows": [{"rank": 1, "title": "Ghosts", "condition": "x"}]}}


def test_one_call_gives_everything_each_class_and_the_top_weak_spots_with_a_time_limit(tmp_path):
    n = Stub(tmp_path)
    night.write_why(n, {"run_name": "m", "run_id": "r"}, WEAK, tmp_path / "export" / "why.csv")
    rows = list(csv.DictReader((tmp_path / "export" / "why.csv").open(encoding="utf-8")))
    assert {r["scope"] for r in rows} == {"all", "class", "weak_misses", "weak_false"}
    assert {r["name"] for r in rows if r["scope"] == "class"} == {"Car", "Truck's"}
    assert {r["name"] for r in rows if r["scope"] == "weak_false"} == {"Ghosts"}
    assert sum(1 for r in rows if r["scope"] == "all") == 3
    assert len(n.calls) == 1 and n.calls[0][2] == night.WHY_BUDGET_S and "--by-class" in n.calls[0][1]
    assert tuple(rows[0]) == night.WHY_COLUMNS


def test_a_failed_or_late_call_costs_the_file_only(tmp_path):
    n = Stub(tmp_path, fail=True)
    night.write_why(n, {"run_name": "m", "run_id": "r"}, WEAK, tmp_path / "none.csv")
    assert not (tmp_path / "none.csv").exists() and any("failed" in s for s in n.said)


def test_the_step_reads_the_weak_spots_of_the_night_and_skips_a_model_without_a_run(tmp_path):
    n = Stub(tmp_path)
    n.s = SimpleNamespace(store=str(tmp_path / "store"), run_name="x")
    (tmp_path / "ss_weakspots_m.json").write_text(json.dumps({"result": WEAK}), encoding="utf-8")
    night.why_step(n, [{"run_name": "m", "run_id": "r"}, {"run_name": "none"}])
    assert (len(n.calls) == 1 and (tmp_path / "store" / "export" / "m" / "why.csv").is_file()) or (tmp_path / "store" / "export" / "why.csv").is_file()
