"""Several nights in one results folder (night_compare.py): with the real module, its refusals, and the route."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "backend"))

from gtdebug_backend import launcher as L  # noqa: E402
from gtdebug_backend import night_compare as NC  # noqa: E402
from gtdebug_backend.ext import launcher as X  # noqa: E402
from gtdebug_backend.sensor_state_view import results as R  # noqa: E402
from gtdebug_backend.store import BadRequest, Forbidden, NotFound  # noqa: E402

SRC = WS / "modules" / "sensor_state" / "src"
if not SRC.is_dir():
    pytest.skip("the sensor_state module is not in this checkout", allow_module_level=True)


def cli(*args: str, ok: tuple[int, ...] = (0,)) -> None:
    env = {**os.environ, "PYTHONPATH": str(SRC), "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    p = subprocess.run([sys.executable, "-B", "-m", "sensor_state", *args], env=env, capture_output=True, text=True, timeout=120, check=False)
    assert p.returncode in ok, p.stderr[-800:] + p.stdout[-800:]


def listing(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.fixture(scope="module")
def made(tmp_path_factory) -> dict[str, Path]:
    """Scene facts and three nights that read them; all three runs have the name "night", as in real life."""
    tmp = tmp_path_factory.mktemp("compare")
    facts = tmp / "results" / "scene_facts"
    cli("build", "--reader", "synthetic", "--data", "basic", "--workers", "1", "--out", str(facts), "--limit-recordings", "1")
    out = {"facts": facts}
    for n in (1, 2, 3):
        night = tmp / "results" / f"2027_01_0{n}_200000"
        cli("link", "--store", str(night), "--base", str(facts))
        cli("add-run", "--store", str(night), "--data", str(facts), "--reader", "synthetic", "--option", "miss_rate=0.2", "--option", f"seed={n}", "--run-name", "night")
        cli("match", "--store", str(night), "--workers", "1")
        out[f"n{n}"] = night
    return out


@pytest.fixture()
def launcher(made, tmp_path, monkeypatch):
    lc = L.Launcher(str(tmp_path / "ws"))
    rows = [{"name": k, "command": "overnight", "status": "ok", "facts": {"mode": "night", "folder": str(made[k]), "folder_base": str(made["facts"])}} for k in ("n1", "n2", "n3")]
    monkeypatch.setattr(lc, "runs", lambda limit=50: {"runs": rows})
    return lc, rows


def test_three_nights_in_one_folder_and_the_nights_stay_as_they_are(made, launcher):
    lc, _ = launcher
    before = {k: listing(made[k]) for k in made}
    got = [lc.night_compare(k) for k in ("n1", "n2", "n3")]
    assert {k: listing(made[k]) for k in made} == before
    store = Path(got[0]["store"])
    assert {g["store"] for g in got} == {str(store)} and store.parent == made["n1"].parent / "_compare" and got[0]["base"] == str(made["facts"])
    sets = R.overview(store)["match_sets"]
    assert len(sets) == 3 and {m["run_id"] for m in sets} == {i for g in got for i in g["run_ids"]}
    after = listing(store)
    assert lc.night_compare("n2") == got[1] and listing(store) == after, "a second time copies nothing"


def test_the_list_says_which_nights_go_together(made, launcher):
    lc, rows = launcher
    got = {k: x["compare"] for k, x in lc.nights()["nights"].items()}
    assert len({x["facts"] for x in got.values()}) == 1 and got["n1"]["facts"] and not any(x["why"] for x in got.values())
    rows[0]["status"] = "running"
    assert lc.nights()["nights"]["n1"]["compare"] == {"facts": "", "why": "it is running"}
    with pytest.raises(BadRequest, match="running"):
        lc.night_compare("n1")


def test_what_cannot_be_compared_says_why_and_copies_nothing(made, launcher, tmp_path, monkeypatch):
    lc, rows = launcher
    empty = tmp_path / "2027_01_09_200000"
    cli("link", "--store", str(empty), "--base", str(made["facts"]))
    for folder, base, why in ((empty, made["facts"], "no results"), (tmp_path / "gone", made["facts"], "not there"), (made["n1"], "", "not on this computer")):
        rows[0]["facts"].update(folder=str(folder), folder_base=str(base))
        for r in rows[1:]:
            r["facts"]["folder_base"] = ""
        with pytest.raises(BadRequest, match=why):
            lc.night_compare("n1")
    assert not (tmp_path / "_compare").exists()
    with pytest.raises(NotFound):
        lc.night_compare("another")


def test_an_older_night_whose_store_holds_the_scene_facts_too(made, launcher, tmp_path):
    """The layout before the run folders, with other scene facts: no link.json, no date in the name, runs of several nights in one store."""
    lc, rows = launcher
    old = tmp_path / "gt" / "my_results"
    cli("build", "--reader", "synthetic", "--data", "basic", "--workers", "1", "--out", str(old), "--limit-recordings", "2")
    for name, seed in (("release", "7"), ("something else", "8")):
        cli("add-run", "--store", str(old), "--data", str(old), "--reader", "synthetic", "--option", f"seed={seed}", "--run-name", name)
        cli("match", "--store", str(old), "--workers", "1")
    rows.append({"name": "old", "command": "overnight", "status": "ok", "facts": {"mode": "night", "folder": "", "store": str(old), "base": "", "run": "release"}})
    before = listing(old)
    recording = next(iter(NC.runs_of(made["n1"])[0]["recordings"]))
    got = lc.nights(recording)["nights"]
    assert got["old"]["compare"]["why"] == "" and got["old"]["compare"]["facts"] not in ("", got["n1"]["compare"]["facts"])
    assert got["old"]["has"] and len(got["old"]["runs"]) == 1, "only the run of this night"
    a, b = lc.night_compare("n1", "n1"), lc.night_compare("old", "n1")          # judged with the facts of n1
    assert a["store"] == b["store"] and b["run_ids"] == got["old"]["runs"] and b["base"] == str(made["facts"])
    store = Path(b["store"])
    assert (store / "runs" / b["run_ids"][0] / "manifest.json").is_file() and not any(m["run_id"] == b["run_ids"][0] for m in R.overview(store)["match_sets"])
    cli("match", "--store", b["store"], "--base", b["base"], "--run", b["run_ids"][0], "--workers", "1", ok=(0, 1))     # 1: one of its two sequences is not in the facts of n1
    assert any(m["run_id"] == b["run_ids"][0] for m in R.overview(store)["match_sets"]), "its boxes are matched with the labels of n1"
    c = lc.night_compare("n1", "old")                                           # and the other way round
    assert c["base"] == str(old) and Path(c["store"]).parent == old.parent / "_compare" and c["run_ids"] == a["run_ids"]
    assert listing(old) == before


def test_a_folder_from_another_computer_joins_the_nights(made, launcher, tmp_path, monkeypatch):
    lc, rows = launcher
    del rows[1:]                                                     # this computer has n1 only
    monkeypatch.setattr(L, "setting_text", lambda key: str(made["facts"]) if key == "sensor_state.store_folder" else str(made["n1"]))
    copied = tmp_path / "usb"
    for k in ("n2", "n3"):
        shutil.copytree(made[k], copied / f"from the lab {k}")
    before = listing(copied)
    ids = lc.night_add(str(copied))["added"]                         # the folder that holds both
    assert len(ids) == 2 and lc.night_add(str(copied / "from the lab n2"))["added"] == [ids[0]], "a second time adds nothing"
    recording = next(iter(NC.runs_of(made["n1"])[0]["recordings"]))
    got = lc.nights(recording)
    assert set(got["added"]) == set(ids)
    pin = got["nights"]["n1"]["compare"]["facts"]
    for x in (got["nights"]["n1"], *got["added"].values()):
        assert x["has"] and len(x["runs"]) == 1 and x["compare"] == {"facts": pin, "why": ""} and pin
    assert not any(x["can_delete"] for x in got["added"].values()) and not lc.nights("another")["nights"]["n1"]["has"]
    a, b = lc.night_compare("n1", "n1"), lc.night_compare(ids[0], "n1")
    assert a["store"] == b["store"] and {m["run_id"] for m in R.overview(Path(a["store"]))["match_sets"]} >= {*a["run_ids"], *b["run_ids"]}
    lc.night_forget(ids[0])
    assert set(lc.nights()["added"]) == {ids[1]} and listing(copied) == before, "the files stay as they are"
    with pytest.raises(NotFound):
        lc.night_compare(ids[0])
    with pytest.raises(NotFound):
        lc.night_trash(ids[1])


def test_a_folder_that_cannot_be_added_says_what_to_do(made, launcher, tmp_path, monkeypatch):
    lc, rows = launcher
    monkeypatch.setattr(L, "setting_text", lambda key: "")
    (tmp_path / "plain").mkdir()
    for folder, why in ((tmp_path / "gone", "no folder"), (tmp_path / "plain", "whole folder of the night"), ("", "choose the folder")):
        with pytest.raises(BadRequest, match=why):
            lc.night_add(str(folder))
    rows.clear()                                                     # no night, no setting: the scene facts are not known here
    item = lc.night_add(str(made["n2"]))["added"][0]
    assert lc.nights()["added"][item]["compare"] == {"facts": "", "why": ""}
    with pytest.raises(BadRequest, match="Tick a night that has them too"):
        lc.night_compare(item)


def test_a_continued_night_gives_its_last_run(tmp_path):
    for name, doc in {"a": {"created_utc": "1"}, "b": {"created_utc": "2", "appended_from": ["a"]}, "c": {"created_utc": "3"}}.items():
        (tmp_path / "runs" / name).mkdir(parents=True)
        (tmp_path / "runs" / name / "manifest.json").write_text(json.dumps(doc), encoding="utf-8")
    (tmp_path / "runs" / "d").mkdir()
    (tmp_path / "runs" / "d" / "manifest.json").write_text("{", encoding="utf-8")
    assert [r["id"] for r in NC.runs_of(tmp_path)] == ["b", "c"]


def test_a_model_on_screen_that_is_of_no_night_can_be_kept(made, launcher, monkeypatch):
    """Adding a night must not take away what is open: its run is named by its id, also when what is open are copies already."""
    lc, rows = launcher
    mine = NC.runs_of(made["n3"])[0]["id"]
    del rows[2]                                                      # the night of n3 is not on the list any more
    opened = {"sensor_state.results_folder": str(made["n3"])}
    monkeypatch.setattr(L, "setting_text", lambda key: opened.get(key, ""))
    assert lc.nights()["open"] == {"folder": str(made["n3"]), "facts": lc.nights()["nights"]["n1"]["compare"]["facts"]}
    a, b = lc.night_compare(f"open:{mine}", f"open:{mine}"), lc.night_compare("n1", f"open:{mine}")
    assert a["store"] == b["store"] and a["run_ids"] == [mine]
    held = {r["id"] for r in NC.runs_of(Path(a["store"]))}
    assert {mine, *b["run_ids"]} <= held
    opened["sensor_state.results_folder"] = a["store"]               # the copies are open now
    before = listing(Path(a["store"]))
    assert lc.night_compare(f"open:{mine}", f"open:{mine}") == a and listing(Path(a["store"])).keys() == before.keys()
    with pytest.raises(NotFound, match="not in the results that are open"):
        lc.night_compare("open:" + "0" * 32)


def test_the_route_answers_only_on_this_machine(launcher, monkeypatch):
    lc, _ = launcher
    monkeypatch.delenv("GTWB_ALLOW_LAUNCH", raising=False)
    here, wide = (SimpleNamespace(bind_host=h, ext_state={"launcher": {"launcher": lc}}) for h in ("127.0.0.1", "0.0.0.0"))
    assert X.handle(here, "POST", ["night_compare"], {}, b'{"run": "n1"}')["run_ids"]
    for route in ("night_compare", "night_add", "night_forget"):
        with pytest.raises(Forbidden):
            X.handle(wide, "POST", [route], {}, b'{"run": "n1"}')
