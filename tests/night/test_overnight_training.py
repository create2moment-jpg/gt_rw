"""The night with NIGHT_TRAINING_RUN: the training run id and the file name are noted with the results, and another file with the same name is said."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_overnight import SAMPLE, WS, drive
from test_overnight_base import BIG, build, listing

spec = importlib.util.spec_from_file_location("overnight_training_under_test", WS / "tools" / "sensor_state" / "overnight.py")
assert spec is not None and spec.loader is not None
night = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = night
spec.loader.exec_module(night)


def settings(tmp: Path, **kw):
    return night.Settings(**{"store": str(tmp / "results" / "b"), "base": str(tmp / "facts"), "training_run": "team:run_7", "checkpoints": [("b", str(tmp / "last.ckpt"))], **kw})


def noted(folder: Path, run: str, sha: str, training: str, name: str = "last.ckpt", *, link: bool = True) -> None:
    """A folder with one run and what is noted about it, as the module writes them."""
    (folder / "catalog").mkdir(parents=True)
    (folder / "runs" / run).mkdir(parents=True)
    if link:
        (folder / "link.json").write_text("{}", encoding="utf-8")
    (folder / "runs" / run / "manifest.json").write_text(json.dumps({"checkpoint_sha256": sha}), encoding="utf-8")
    (folder / "catalog" / f"20261223T000000000000Z-label-{run}.json").write_text(
        json.dumps({"kind": "label", "id": run, "run_id": run, "training_run": training, "checkpoint_name": name}), encoding="utf-8")


@pytest.mark.parametrize("bad", ["../x", "-x", "a b", "a/b", "x;y", "a:b:c", "x" * 129])
def test_a_wrong_id_stops_the_night(tmp_path, bad):
    assert "Training run id" in night.training_problems(settings(tmp_path, training_run=bad))[0]


def test_one_checkpoint_with_a_name_that_can_be_noted(tmp_path):
    assert night.training_problems(settings(tmp_path)) == [] == night.training_problems(settings(tmp_path, training_run="", checkpoints=[]))
    assert "one checkpoint" in night.training_problems(settings(tmp_path, checkpoints=[("a", "/a.ckpt"), ("b", "/b.ckpt")]))[0]
    assert "cannot be noted" in night.training_problems(settings(tmp_path, checkpoints=[("a", "/my model.ckpt")]))[0]


def test_another_file_with_the_same_name_is_found_beside_this_folder_and_in_the_base(tmp_path):
    noted(tmp_path / "results" / "a", "a" * 32, "1" * 64, "run_7")                      # the same training without its workspace
    noted(tmp_path / "results" / "same", "b" * 32, "2" * 64, "team:run_7")              # the very same file
    noted(tmp_path / "results" / "other", "c" * 32, "3" * 64, "team:run_8")             # another training
    noted(tmp_path / "facts", "d" * 32, "4" * 64, "team:run_7", link=False)
    noted(tmp_path / "results" / "name", "e" * 32, "5" * 64, "team:run_7", "step=5.ckpt")
    (tmp_path / "results" / "a" / "catalog" / "20261223T000000000001Z-label-x.json").write_text("{", encoding="utf-8")   # a damaged note hides only itself
    text = night.same_name_text(settings(tmp_path), {"b": "2" * 64})
    assert "111111111111 in a" in text and "444444444444 in facts" in text and "this one is 222222222222" in text
    assert "333333333333" not in text and "555555555555" not in text
    assert night.same_name_text(settings(tmp_path, training_run=""), {"b": "2" * 64}) == ""


@pytest.mark.skipif(not (SAMPLE / "train").is_dir(), reason="the small Loomy sample is not here")
def test_the_training_is_noted_with_the_results_and_another_file_is_said_before_the_start(tmp_path):
    base = build(tmp_path)
    before = listing(base)
    first, second = tmp_path / "results" / "first", tmp_path / "results" / "second"
    r = drive(tmp_path, NIGHT_BASE=str(base), NIGHT_STORE=str(first), NIGHT_TRAINING_RUN="team:run_7", **BIG)
    assert r.returncode in (0, 1) and "training run team:run_7, checkpoint ck.ckpt" in r.stdout, r.stdout + r.stderr
    said = [json.loads(p.read_text(encoding="utf-8")) for p in first.glob("catalog/*-label-*.json")]
    assert [(e["training_run"], e["checkpoint_name"], e["remark"]) for e in said] == [("team:run_7", "ck.ckpt", None)]
    later = tmp_path / "later" / "ck.ckpt"
    later.parent.mkdir()
    later.write_bytes(b"the training went on")
    named = {"NIGHT_BASE": str(base), "NIGHT_STORE": str(second), "NIGHT_TRAINING_RUN": "run_7", "NIGHT_CHECKPOINT": str(later), **BIG}
    r = drive(tmp_path, "--check", **named)
    assert r.returncode == 0 and "another ck.ckpt of this training run was evaluated before" in r.stdout and "in first" in r.stdout, r.stdout
    assert [p.name for p in second.iterdir()] == ["night"], "a check writes only its own log: no link, no results"
    r = drive(tmp_path, **named)
    assert r.returncode in (0, 1), r.stdout + r.stderr
    note = json.loads(next(second.glob("catalog/*-label-*.json")).read_text(encoding="utf-8"))
    assert note["remark"].startswith("another ck.ckpt of this training run was evaluated before")
    page = next(second.glob("export/**/report.html")).read_text(encoding="utf-8")
    assert "training run run_7, ck.ckpt" in page and "another ck.ckpt of this training run" in page
    assert listing(base) == before, "the base is only read"
