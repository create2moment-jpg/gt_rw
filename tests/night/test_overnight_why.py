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


def summary(tmp: Path, state: dict, ended: bool = True) -> str:
    n = SimpleNamespace(state=state, s=night.Settings(), t0=0.0, warnings=[], work=tmp, looked_at="", say=lambda *a, **k: None)
    night.write_summary(n, {}, ended)
    return next(ln for ln in (tmp / "summary.txt").read_text(encoding="utf-8").splitlines() if ln.startswith("RECORDINGS"))


def test_recordings_kept_or_not_reached_did_not_fail(tmp_path):
    done = {"status": "complete", "missing": 0}
    state = {"n_recordings": 6, "kept": {"m": ["a", "b", "c"]}, "recs": {"m": {"d": done, "e": done}}, "chunks": {}}
    assert "2 complete" in summary(tmp_path, state) and " 1 failed" in summary(tmp_path, state)
    stopped = summary(tmp_path, state, ended=False)
    assert " 1 not evaluated yet" in stopped and "failed" not in stopped
    nothing = {"n_recordings": 6, "chunks": {"m_c000": {"status": "failed", "model": "m"}}}      # every chunk failed: no recs at all
    assert " 6 failed" in summary(tmp_path, nothing)


def test_the_launcher_and_the_driver_mean_the_same_folder(monkeypatch):
    for part in ("backend", "integrations"):      # no installed package needed: this checkout is the one that is tested
        monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / part))
    from gtwb_integ_ref import launch_commands as commands

    for store in ("/res/store", "/res/store/"):
        for run in ("night", "model_b"):
            monkeypatch.setenv("NIGHT_STORE", store)
            monkeypatch.setenv("NIGHT_RUN_NAME", run)
            for mode in ("rehearse", "night"):
                got = commands.written_store("overnight", {"mode": mode, "store": store, "run": run})
                assert Path(got) == Path(night.settings_from_env(mode == "rehearse").store)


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


def test_the_files_of_the_night_name_the_sensor_set_and_its_notes(tmp_path):
    used = {"name": "all", "source": "default", "cameras": "all", "radars": [1, 2], "lidar": True, "notes": ["config name 'x' is in no rule"]}
    night.write_weakspots(tmp_path / "weakspots.txt", {**WEAK, "sensor_set": used})
    text = (tmp_path / "weakspots.txt").read_text(encoding="utf-8")
    assert "sensor set: all (default): cameras all; radars 1, 2; lidar" in text and "note: config name 'x' is in no rule" in text

    n, plain = Stub(tmp_path), Stub(tmp_path).ss

    def named(name: str, args: list[str], *, timeout_s: int = 0):
        _, doc = plain(name, args, timeout_s=timeout_s)
        assert doc is not None
        return 0, {"result": {**doc["result"], "sensor_set": used}}
    n.ss = named
    night.write_why(n, {"run_name": "m", "run_id": "r"}, WEAK, tmp_path / "why.csv")
    assert {r["sensor_set"] for r in csv.DictReader((tmp_path / "why.csv").open(encoding="utf-8"))} == {"all"}


def test_an_unknown_front_camera_points_to_the_sensor_set_of_the_model(tmp_path):
    folder = tmp_path / "store" / "datasets" / "d"
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text(json.dumps({"created_utc": "1", "files": {"object_camera": {"unknown_share": {"cameras_in_view": 1}}}}), encoding="utf-8")
    n = Stub(tmp_path)
    n.s = SimpleNamespace(store=str(tmp_path / "store"), cameras="fc1")
    night.warn_if_no_camera(n)
    assert len(n.said) == 1 and "sets assign" in n.said[0] and "Set NIGHT_CAMERAS" not in n.said[0]
