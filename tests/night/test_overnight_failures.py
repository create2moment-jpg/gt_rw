"""An evaluator that does not work: found before the facts when its options are wrong, given up after three parts, said in words, and gone on with after the
repair without building facts again. The small real sample and the stand-in evaluator; ``project`` is a stub of the real one with its parser and decorator."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_overnight import DRIVER, FAKE, WS, drive, pytestmark, state  # noqa: F401  # pyrefly: ignore[missing-import]

spec = importlib.util.spec_from_file_location("overnight_failures_under_test", DRIVER)
assert spec and spec.loader
night = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = night
spec.loader.exec_module(night)
CONFIG_MANAGER = '''
import argparse, enum, functools, os
from pathlib import Path
RunMode = enum.StrEnum("RunMode", {"SHORT": "short", "LONG": "long"})
def load_config(configs, pipeline_step=None):
    def decorator(func):
        @functools.wraps(func)
        def wrapper():
            p = argparse.ArgumentParser()
            for x in ("--config_name", "--environment", "--output_folder", "--input_folder"):
                p.add_argument(x)
            p.add_argument("--run_mode", type=RunMode, choices=list(RunMode))
            p.add_argument("--overrides", action="append", nargs="*")
            a = p.parse_args()
            if a.config_name not in configs:
                raise ValueError(f"Config name '{a.config_name}' not found in registry.")
            Path("outputs").mkdir(exist_ok=True)
            Path("outputs/composed_config.yaml").write_text("x: 1")
            func(a)
        return wrapper
    return decorator
'''
EVALUATE = '''
import os, sys
from pathlib import Path
from xtorch_common.config.config_manager import load_config
@load_config(["good_config"], pipeline_step="evaluate")
def main(config):
    Path(os.environ["FAKE_STATE"]).mkdir(parents=True, exist_ok=True)
    (Path(os.environ["FAKE_STATE"]) / "model_loaded").write_text("x")
    import fake_evaluator
    raise SystemExit(fake_evaluator.main())
if __name__ == "__main__":
    main()
'''


def project(tmp: Path, evaluate: str = EVALUATE) -> dict[str, str]:
    """Settings for a stub of the project that is started as the real one is (no NIGHT_EVALUATOR)."""
    root, lib = tmp / "project", tmp / "lib"
    script = root / night.EVALUATE_REL
    script.parent.mkdir(parents=True)
    script.write_text(evaluate, encoding="utf-8")
    pkg = lib / "xtorch_common" / "config"
    pkg.mkdir(parents=True)
    for d in (pkg, pkg.parent):
        (d / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "config_manager.py").write_text(CONFIG_MANAGER, encoding="utf-8")
    (lib / "torch.py").write_text("import types\n__version__ = '0'\ncuda = types.SimpleNamespace(is_available=lambda: True, device_count=lambda: 1, get_device_name=lambda i: 'stub')\n", encoding="utf-8")
    m = WS / "modules"
    return {"NIGHT_EVALUATOR": "", "NIGHT_REFERENCE": str(root), "NIGHT_CONFIG": "good_config",
            "NIGHT_EVAL_PYTHONPATH": os.pathsep.join([str(lib), str(FAKE.parent), str(m / "sensor_state" / "src"), str(m / "sensor_state_loomy" / "src"), str(m / "sensor_state" / "tests")])}


def test_a_wrong_option_is_found_before_the_facts_and_said_in_words(tmp_path):
    env = project(tmp_path)
    ok = drive(tmp_path, "--check", **env)
    assert ok.returncode == 0 and "options and config are accepted" in ok.stdout, ok.stdout + ok.stderr
    assert not (tmp_path / "fake" / "model_loaded").exists(), "the check never starts the model"
    script = tmp_path / "project" / night.EVALUATE_REL
    script.write_text(EVALUATE.replace('"good_config"', '"other"'), encoding="utf-8")
    run_dir = tmp_path / "run"
    r = drive(tmp_path, **env, RUN_DIR=str(run_dir))
    assert r.returncode == 2 and "CHECK FAILED: the evaluator does not start with these settings: ValueError: Config name 'good_config' not found" in r.stdout, r.stdout + r.stderr
    assert "facts: building" not in r.stdout and not (tmp_path / "store with space" / "objects").exists()
    assert "not found in registry" in (run_dir / "report" / "evaluator_check.txt").read_text(encoding="utf-8")


def test_the_whole_night_with_the_command_line_of_the_real_evaluator(tmp_path):
    r = drive(tmp_path, **project(tmp_path))
    assert r.returncode in (0, 1) and "NOT DONE" not in r.stdout and "2 complete" in r.stdout, r.stdout + r.stderr
    assert r.stdout.index("options and config are accepted") < r.stdout.index("facts: building")


@pytest.mark.parametrize("script", ["def main():\n    raise SystemExit('started')\nif __name__ == '__main__':\n    main()\n"])
def test_a_project_that_cannot_be_checked_is_not_started_by_the_check(tmp_path, script):
    r = drive(tmp_path, "--check", **project(tmp_path, script))
    assert r.returncode == 0 and "cannot be checked before the start" in r.stdout and "started" not in r.stdout, r.stdout + r.stderr


def test_nothing_evaluated_is_said_first_and_the_next_start_needs_no_facts(tmp_path):
    run_dir = tmp_path / "run"
    r = drive(tmp_path, FAKE_DEAD="KeyError: 'boom'", RUN_DIR=str(run_dir), NIGHT_RUNS="")
    out = r.stdout
    assert r.returncode == 1 and "night_c000: failed: KeyError: 'boom' (exit 1). 1 of 1 recordings missing. Full log: " in out, out + r.stderr
    assert " DEBUG evaluator | loading" in out and out.index(" DEBUG evaluator | KeyError") < out.index("night_c000: failed"), "its output, before what is said about it"
    assert "DEBUG evaluator" not in (Path(str(tmp_path / "store with space") + ".night") / "night.log").read_text(encoding="utf-8")
    assert "  | loading" in out and out.count("the last lines of that log") == 1, "once per kind of failure"
    assert "NOTHING WAS EVALUATED: KeyError: 'boom' (exit 1)" in out.split("overnight summary (")[1].splitlines()[1]
    assert "STATUS matching" not in out and "STATUS stopped: NOTHING WAS EVALUATED" in out
    assert "boom" in (run_dir / "report" / "evaluator_night_c000.txt").read_text(encoding="utf-8")
    assert state(tmp_path)["facts"]["done"]
    # the folder as the version before this one left it: every part failed twice, "finished WITH PROBLEMS"
    work = Path(str(tmp_path / "store with space") + ".night")
    (work / "status.txt").write_text("2026-12-29 23:59:00 finished WITH PROBLEMS: see summary.txt\n", encoding="utf-8")
    st = state(tmp_path)
    for c in st["chunks"].values():
        c.update(attempts=2, exit=2, note="")
        for k in ("known", "tail", "refused"):
            c.pop(k, None)
    (work / "state.json").write_text(json.dumps(st), encoding="utf-8")
    r = drive(tmp_path, NIGHT_RUNS="resume")
    assert r.returncode in (0, 1) and "goes on with the run started before" in r.stdout and "2 complete" in r.stdout, r.stdout + r.stderr
    assert "facts: building" not in r.stdout, "the facts of the failed run are used again"


def test_a_failed_rehearsal_gives_no_estimate(tmp_path):
    r = drive(tmp_path, "--rehearse", FAKE_DEAD="KeyError: 'boom'")
    assert r.returncode == 1 and not list(tmp_path.rglob("measure.json")), r.stdout + r.stderr
    work = Path(str(tmp_path / "store with space") + ".night_rehearsal")
    (work / "measure.json").write_text(json.dumps({"frames": 0, "eval_s_per_recording": 3, "facts_s_per_recording": 1, "mb_per_recording": 1}), encoding="utf-8")   # of an older version
    r = drive(tmp_path, "--check")
    assert "estimate: none yet" in r.stdout and "estimate from the rehearsal" not in r.stdout


# ---------------------------------------------------------------- when to give up: the driver without data, 15 parts
def parts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, outcome: Any, start: dict[str, Any] | None = None) -> tuple[list[str], Any, int]:
    """Run ``main_run`` with ``outcome(cid) -> fields of the part``; returns the parts in the order they were tried, the night and its exit code."""
    hashes = [f"{i:064x}" for i in range(15)]
    ck = tmp_path / "m.ckpt"
    ck.write_bytes(b"x")
    s = night.Settings(data=str(tmp_path), store=str(tmp_path / "s"), work=str(tmp_path / "w"), chunk=1, batch=1, checkpoints=[("night", str(ck))], evaluator="x")
    n = night.Night(s)
    if start:
        n.state_file.write_text(json.dumps(start), encoding="utf-8")
    n.checked = ([], hashes)
    tried: list[str] = []

    def run_chunk(_n: Any, _mi: int, _name: str, _ckpt: str, cid: str, hs: list[str], batch: int, *_: Any) -> dict[str, Any]:
        tried.append(cid)
        rec = {"seconds": 1.0, "batch": batch, "exit": 0, "reason": "", "gpu_peak_mb": 0, "recordings": len(hs), "oom": False, "frames": 5, "boxes": 1, "foreign": 0,
               "missing": [], "note": "", "mixed": False, "status": "done", "late_failure": False, "weights": {"n": 0, "first": []}, "asked": night.asked_key(s), "timing": {"startup_s": None, "predict_s": None}}
        bad = outcome(cid)
        return {**rec, **({"frames": 0, "boxes": 0, "missing": hs, "status": "failed", "exit": 1, **bad} if bad else {})}

    for name, fn in {"run_chunk": run_chunk, "stored_results": lambda *_: (set(), ""), "facts_plan": lambda *_: None, "build_facts": lambda *_: 0,
                     "classify_chunk": lambda _n, _c, c, accept_short: (c["hashes"], {}), "ingest_chunk": lambda *_a, **_k: True, "label_model": lambda *_: None,
                     "finish_model": lambda *_: {}, "compact_and_export": lambda *_: {}, "why_step": lambda *_: None, "budget_step": lambda *_: None,
                     "report_step": lambda *_: None}.items():
        monkeypatch.setattr(night, name, fn)
    rc = night.main_run(n, night.argparse.Namespace(check=False, export=False))
    return tried, n, rc


def test_a_dead_evaluator_is_given_up_after_three_parts(tmp_path, monkeypatch, capsys):
    tried, n, rc = parts(monkeypatch, tmp_path, lambda cid: {"note": f"RuntimeError: no driver in /x/{cid} (exit 1)"})
    assert tried == ["night_c000", "night_c001", "night_c014"] and rc == 1, "the third one from the far end, no second round"
    out = capsys.readouterr().out
    assert "3 parts in a row failed for the same reason" in out and "12 part(s) were not tried" in out and "15 not evaluated yet" in out
    # after the repair: what nobody tried comes first, and everything is evaluated
    n.save()
    tried, n, rc = parts(monkeypatch, tmp_path, lambda _cid: None, json.loads(n.state_file.read_text(encoding="utf-8")))
    assert rc == 0 and len(tried) == 15 and tried[:2] == ["night_c002", "night_c003"]


def test_refused_options_are_given_up_at_once(tmp_path, monkeypatch):
    tried, _n, rc = parts(monkeypatch, tmp_path, lambda _cid: {"exit": 2, "refused": True, "note": "it did not accept its options: x (exit 2)"})
    assert tried == ["night_c000"] and rc == 1


@pytest.mark.parametrize("bad", [("night_c000", "night_c001"), ("night_c000", "night_c001", "night_c002"), ("night_c004", "night_c005", "night_c006", "night_c007")])
def test_bad_recordings_do_not_end_the_night(tmp_path, monkeypatch, bad):
    tried, n, _rc = parts(monkeypatch, tmp_path, lambda cid: {"note": "ValueError: bad recording (exit 1)"} if cid in bad else None)
    assert set(tried) == {f"night_c{i:03d}" for i in range(15)} and sum(c["status"] == "done" for c in n.state["chunks"].values()) == 15 - len(bad)
    assert f"{len(bad)} of 15 parts are not complete: ValueError: bad recording" in (n.work / "summary.txt").read_text(encoding="utf-8")


def test_a_part_in_work_says_its_phase_and_the_last_line_of_its_log(tmp_path):
    n = night.Night(night.Settings(store=str(tmp_path / "s"), work=str(tmp_path / "w")))
    n.state = {"chunks": {"night_c000": {"status": "done", "frames": 5, "seconds": 600.0}}}
    part = n.work / "chunks" / "night_c001"
    (part / "dump").mkdir(parents=True)

    def lines(log: str) -> list[str]:
        (part / "log.txt").write_text(log, encoding="utf-8")
        before = len(n.log.read_text(encoding="utf-8").splitlines()) if n.log.is_file() else 0
        with night.part_progress(n, "night_c001", 2, 15, 0.05):
            night.time.sleep(0.4)
        return n.log.read_text(encoding="utf-8").splitlines()[before:]

    assert "part 2 of 15, 0m00s so far, starting, GPU memory 0 MB; about 2h19m" in lines("+ python evaluate.py\n")[0]
    assert "loading or evaluating" in (got := lines("+ python evaluate.py\nRestoring the checkpoint\n")[-1]) and "its last line: Restoring the checkpoint" in got
    assert "evaluating batch 50 of 210" in lines("predict - epoch=1 step=1/210 metric=1/1, a=1\npredict - epoch=1 step=50/210 metric=1/1, a=1\n")[-1]
    (part / "dump" / "frames.parquet").write_bytes(b"x")
    assert "writing the predictions" in lines("x\n")[-1]
