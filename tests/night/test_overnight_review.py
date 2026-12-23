"""What the night refuses about its inputs: scene facts of another dataset or not complete, a checkpoint that is replaced meanwhile, links into the base."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_overnight import FAKE, SAMPLE, WS, drive, env_for
from test_overnight_base import BIG, FACTS, build, listing

spec = importlib.util.spec_from_file_location("overnight_review_under_test", WS / "tools" / "sensor_state" / "overnight.py")
assert spec is not None and spec.loader is not None
night = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = night
spec.loader.exec_module(night)

needs_sample = pytest.mark.skipif(not (SAMPLE / "train").is_dir(), reason="the small Loomy sample is not here")
KEYS = ["a" * 64, "b" * 64]
GROUPS = ("frame", "object", "object_radar")


class Base:
    """A store with nothing but the manifests of its dataset versions; the first one added is the oldest."""

    def __init__(self, tmp: Path) -> None:
        self.root, self.n = tmp / "facts", 0
        (self.root / "catalog").mkdir(parents=True)
        self.s = night.Settings(store=str(tmp / "results" / "m"), base=str(self.root), dataset_version="14")

    def add(self, version, name="dyo_ground_truth", lacks=(), failed=()) -> str:
        self.n += 1
        vid = f"{self.n}" * 32
        files = {g: {"recordings": {k: {} for k in KEYS[: 1 if g in lacks else 2]}, "failed_recordings": KEYS[1:] if g in failed else []} for g in GROUPS}
        (self.root / "catalog" / f"2026120{self.n}T000000000000Z-dataset-{vid}.json").write_text("{}", encoding="utf-8")
        (self.root / "datasets" / vid).mkdir(parents=True)
        (self.root / "datasets" / vid / "manifest.json").write_text(json.dumps(
            {"label_set": "label_dyo_ground_truth:mixed", "base": {"reader_params": {"catalog_name": name, "catalog_version": version}}, "files": files}), encoding="utf-8")
        return vid

    def pin(self, vid: str) -> None:
        Path(self.s.store).mkdir(parents=True, exist_ok=True)
        (Path(self.s.store) / "link.json").write_text(json.dumps({"base": {"dataset_version": vid}}), encoding="utf-8")

    def pick(self):
        return night.pick_version(self.s, KEYS, GROUPS)


@pytest.fixture()
def base(tmp_path):
    return Base(tmp_path)


# ------------------------------------------------------------------------------------------------ which scene facts
@pytest.mark.parametrize(("stored", "asked"), [(14, "14"), ("14", "14"), (14, "014"), ("014", "14")])
def test_the_same_dataset_version_is_found_however_it_is_written(base, stored, asked):
    good = base.add(stored)
    base.add(13)
    base.s.dataset_version = asked
    assert base.pick() == (good, "", "")


def test_scene_facts_of_another_dataset_are_refused_with_both_names(base):
    base.add(13)
    assert base.pick()[0] == "" and "are of dyo_ground_truth version 13, this run uses dyo_ground_truth version 14" in base.pick()[1] and "correct Dataset version" in base.pick()[1]
    base.add(14, name="other_set")
    assert base.pick()[0] == "" and "other_set version 14" in base.pick()[1]


def test_a_results_folder_on_another_dataset_version_moves_or_is_refused(base):
    old = base.add(13)
    base.pin(old)
    assert base.pick()[0] == "", "the version the folder works on is compared too"
    good = base.add(14)
    use, why, note = base.pick()
    assert (use, why) == (good, "") and f"moves from version {old[:8]}" in note


@pytest.mark.parametrize("hole", ["manifest version", "manifest name", "setting"])
def test_what_is_not_said_is_not_guessed(base, hole):
    vid = base.add(None if hole == "manifest version" else 14, name="" if hole == "manifest name" else "dyo_ground_truth")
    if hole == "setting":
        base.s.dataset_name = ""
    use, why, note = base.pick()
    assert (use, why) == (vid, "") and f"version {vid[:8]} is used" in note and "could not be checked" in note
    if hole != "setting":
        sure = base.add(14)
        base.add(None)
        assert base.pick() == (sure, "", ""), "one that says it comes first, also when another is newer"


def test_a_complete_version_wins_over_a_newer_one_with_holes(base):
    good = base.add(14)
    holes = base.add(14, lacks=("object_radar",))
    assert base.pick() == (good, "", "")
    base.pin(holes)
    use, _why, note = base.pick()
    assert use == good and f"moves from version {holes[:8]}" in note


def test_what_is_missing_is_named(base):
    base.add(14, lacks=("object_radar",), failed=("object_radar",))
    use, why, _note = base.pick()
    assert use == "" and "object_radar (for 1 of 2 sequences, it failed when they were built)" in why and "Build the scene facts first" in why
    base.add(14, lacks=("frame", "object"))
    assert "object_radar" in base.pick()[1], "the version that lacks least is named"


def _edit(base, vid, failed, never=0):
    """40 sequences; the first ``failed`` failed in the build of object_radar, the next ``never`` were never built."""
    keys = [f"{i:064x}" for i in range(40)]
    p = base.root / "datasets" / vid / "manifest.json"
    doc = json.loads(p.read_text(encoding="utf-8"))
    for g in GROUPS:
        gone = failed + never if g == "object_radar" else 0
        doc["files"][g] = {"recordings": {k: {} for k in keys[gone:]}, "failed_recordings": keys[:failed] if g == "object_radar" else []}
    p.write_text(json.dumps(doc), encoding="utf-8")
    return keys


def test_a_few_broken_recordings_do_not_stop_every_night(base):
    vid = base.add(14)
    keys = _edit(base, vid, failed=2)
    use, why, note = night.pick_version(base.s, keys, GROUPS)
    assert (use, why) == (vid, "") and "2 of 40 sequences failed when the scene facts were built" in note and keys[1][:8] in note
    _edit(base, vid, failed=3)
    assert night.pick_version(base.s, keys, GROUPS)[0] == "", "more than 5 % is a fault of the build"
    _edit(base, vid, failed=1, never=1)
    use, why, _note = night.pick_version(base.s, keys, GROUPS)
    assert use == "" and "for 1 of 40 sequences" in why, "never built is not the same as failed"


def test_a_version_without_failures_wins_also_over_the_pin(base):
    good = base.add(14)
    keys = _edit(base, good, failed=0)
    holes = base.add(14)
    _edit(base, holes, failed=1)
    base.pin(holes)
    assert night.pick_version(base.s, keys, GROUPS)[0] == good


@needs_sample
def test_a_base_with_a_part_of_the_fact_groups_stops_before_the_gpu(tmp_path):
    facts = tmp_path / "facts"
    r = subprocess.run([sys.executable, "-I", "-B", str(FACTS), "--mode", "build", "--data", str(SAMPLE), "--store", str(facts), "--split", "TRAINING", "--dataset-version", "1",
                        "--sequences", "", "--groups", "object_lidar", "--workers", "1", "--python", sys.executable], env=env_for(tmp_path), capture_output=True, text=True, timeout=900, check=False)
    assert r.returncode in (0, 1), r.stdout + r.stderr
    before = listing(facts)
    for flags in (("--check",), ()):
        r = drive(tmp_path, *flags, NIGHT_BASE=str(facts), NIGHT_STORE=str(tmp_path / "results" / "m"), **BIG)
        assert r.returncode == 2 and "are not complete, missing:" in r.stdout and "Build the scene facts first" in r.stdout, r.stdout + r.stderr
        assert not (tmp_path / "fake").exists(), "the evaluator did not run"
    r = drive(tmp_path, "--check", NIGHT_BASE=str(facts), NIGHT_STORE=str(tmp_path / "results" / "m"), NIGHT_DATASET_NAME="another", **BIG)
    assert r.returncode == 2, r.stdout
    assert listing(facts) == before, "asking for the groups writes nothing"


# ------------------------------------------------------------------------------------------------ the checkpoint is replaced
@needs_sample
@pytest.mark.parametrize("linked", [True, False])
@pytest.mark.parametrize("when", ["during", "between"])
def test_a_replaced_checkpoint_stops_the_night_and_nothing_of_it_is_stored(tmp_path, linked, when):
    """``during``: the evaluator of the first part replaces it. ``between``: only the second part does, so the first one is finished and stays."""
    ck, seen, a, b = tmp_path / "last.ckpt", tmp_path / "seen", *(hashlib.sha256(x).hexdigest()[:12] for x in (b"A", b"B"))
    ck.write_bytes(b"A")
    ev = tmp_path / "ev.py"
    ev.write_text(f"import runpy, sys\nfrom pathlib import Path\nseen = Path({str(seen)!r})\nn = len(seen.read_text()) if seen.exists() else 0\nseen.write_text('x' * (n + 1))\n"
                  f"if n == {0 if when == 'during' else 1}: Path({str(ck)!r}).write_bytes(b'B')\nsys.argv[0] = {str(FAKE)!r}\nrunpy.run_path({str(FAKE)!r}, run_name='__main__')\n", encoding="utf-8")
    store = tmp_path / "results" / "m" if linked else tmp_path / "store"
    named = {"NIGHT_STORE": str(store), "NIGHT_CHECKPOINT": str(ck), "NIGHT_EVALUATOR": str(ev), **({"NIGHT_BASE": str(build(tmp_path))} if linked else {})}
    r = drive(tmp_path, **named)
    assert r.returncode == 1 and f"the night began with {a}, now it is {b}" in r.stdout and "start again" in r.stdout, r.stdout + r.stderr
    done = 0 if when == "during" else 1
    assert len(seen.read_text()) == done + 1, "no part is evaluated after it"
    stored = [json.loads(p.read_text(encoding="utf-8")) for p in store.glob("runs/*/manifest.json")]
    assert [m["checkpoint_sha256"][:12] for m in stored] == [a] * done
    # the right file is back: only what is missing is evaluated
    ck.write_bytes(b"A")
    r = drive(tmp_path, **{**named, "NIGHT_EVALUATOR": str(FAKE)})
    assert r.returncode in (0, 1) and "2 complete" in r.stdout and r.stdout.count(": done in ") == 2 - done, r.stdout + r.stderr


def test_a_checkpoint_that_is_gone_stops_too(tmp_path):
    with pytest.raises(night.CheckpointChanged, match="cannot be read"):
        night.same_checkpoint(night.Settings(), str(tmp_path / "gone.ckpt"), "1" * 64, "m_c000")


# ------------------------------------------------------------------------------------------------ where nothing may be written
def link(at: Path, to: Path) -> None:
    """A folder link: a junction on Windows, which needs no rights."""
    at.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(at), str(to)], check=True, capture_output=True)
    else:
        at.symlink_to(to)


@pytest.mark.parametrize("where", ["export", "export/m", "night", "night/logs", "night/chunks", "runs", "catalog", "matches"])
def test_a_link_into_the_base_below_the_results_folder_is_refused(tmp_path, where):
    facts, store = tmp_path / "facts", tmp_path / "results" / "m"
    (facts / "export").mkdir(parents=True)
    (facts / "store.json").write_text("{}", encoding="utf-8")
    link(store / where, facts / "export")
    before = listing(facts)
    r = drive(tmp_path, NIGHT_BASE=str(facts), NIGHT_STORE=str(store))
    why = "must be apart" if where == "night" else "is a link into the scene facts"   # the work folder itself was looked at before
    assert r.returncode == 2 and why in r.stdout and "Results folder" in r.stdout, r.stdout + r.stderr
    assert listing(facts) == before


def test_a_link_to_another_disk_is_fine(tmp_path):
    (tmp_path / "facts").mkdir()
    (tmp_path / "disk").mkdir()
    link(tmp_path / "results" / "m" / "export", tmp_path / "disk")
    s = night.Settings(store=str(tmp_path / "results" / "m"), base=str(tmp_path / "facts"), work=str(tmp_path / "results" / "m" / "night"))
    assert night.place_problem(s) == ""


@pytest.mark.parametrize("flags", [(), ("--rehearse",)])
def test_scene_facts_inside_the_rehearsal_folder_are_refused_before_it_is_cleared(tmp_path, flags):
    facts = tmp_path / "m_rehearsal" / "facts"
    facts.mkdir(parents=True)
    (facts / "store.json").write_text("{}", encoding="utf-8")
    r = drive(tmp_path, *flags, NIGHT_BASE=str(facts), NIGHT_STORE=str(tmp_path / "m"))
    assert r.returncode == 2 and "must be apart" in r.stdout and sorted(p.name for p in facts.parent.iterdir()) == ["facts"], r.stdout


# ------------------------------------------------------------------------------------------------ the rest
def test_the_frame_times_are_read_from_the_base_that_was_given(tmp_path, monkeypatch):
    n = night.Night(night.Settings(store=str(tmp_path / "m"), base=str(tmp_path / "moved"), work=str(tmp_path / "w")))
    asked: list[list[str]] = []
    monkeypatch.setattr(n, "run_proc", lambda cmd, *_a, **_k: asked.append(cmd) or (1, ""))
    night.load_frame_times(n)
    assert asked[0][-1] == str(tmp_path / "moved") and "base=sys.argv[3]" in asked[0][-4]


@needs_sample
def test_the_check_says_that_a_training_run_id_is_not_checked(tmp_path):
    r = drive(tmp_path, "--check", NIGHT_TRAINING_RUN="run_7", **BIG)
    assert r.returncode == 0 and "training run run_7: the id is noted as given, it is not checked" in r.stdout, r.stdout + r.stderr
