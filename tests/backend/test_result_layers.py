"""Result layers: the merged boxes of several models are what the store says. A small store with two synthetic runs is made by the module itself;
the statuses under a score limit must be the stored rows of ``match`` (which proves the limit of the player), clusters are checked by hand."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any

import helpers
import pytest
from gtdebug_backend.api.errors import BadRequest, NotFound, StoreError
from gtdebug_backend.ext import result_layers as ROUTES
from gtdebug_backend.result_layers import merge, store_provider
from gtdebug_backend.result_layers import settings as DISPLAY
from gtdebug_backend.settings import registry as REG

duckdb = pytest.importorskip("duckdb")
pytest.importorskip("numpy")
pytest.importorskip("pyarrow")
WS = Path(helpers.WS)
SRC = WS / "modules" / "sensor_state" / "src"
if not SRC.is_dir():
    pytest.skip("the sensor_state module is not in this checkout", allow_module_level=True)
LIMITS = (0.05, 0.3, 0.5, 0.7)
RULES = "".join(f'[rule.at{int(s * 100)}]\ndistance_m = 2.0\nsame_class = true\nscore_min = {s}\n' for s in LIMITS) + \
    "[rule.strict]\ndistance_m = 2.0\nsame_class = true\nscore_min = 0.3\n[rule.strict.score_min_by_class]\nPassengerCar = 0.6\n[rule.near]\ndistance_m = 0.5\nsame_class = true\nscore_min = 0.3\n"


def cli(*args: str) -> None:
    env = {**os.environ, "PYTHONPATH": str(SRC), "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    p = subprocess.run([sys.executable, "-B", "-m", "sensor_state", *args], env=env, capture_output=True, text=True, timeout=120, check=False)
    assert p.returncode == 0, p.stderr[-800:] + p.stdout[-800:]


@pytest.fixture(scope="module")
def store(tmp_path_factory) -> Path:
    tmp = tmp_path_factory.mktemp("layers")
    root = tmp / "store"
    (tmp / "rules.toml").write_text(RULES, encoding="utf-8")
    cli("build", "--reader", "synthetic", "--data", "basic", "--out", str(root), "--workers", "1")
    for seed, name in ((1, "online_a"), (2, "offline_b")):
        cli("add-run", "--store", str(root), "--data", str(root), "--reader", "synthetic", "--run-name", name, "--option", f"seed={seed}",
            "--option", "miss_rate=0.2", "--option", "score_hit=0.5", "--option", "score_sigma=0.2", "--option", "unevaluated_rate=0.2")
        cli("match", "--store", str(root), "--rules", str(tmp / "rules.toml"), "--workers", "1")
    return root


class Env:
    def __init__(self, tmp: Path, root: Path, enabled: str = "1") -> None:
        env = {"GTWB_SENSOR_STATE_ENABLED": enabled, "GTWB_SENSOR_STATE_STORE_FOLDER": str(root)}
        self.prev = REG.set_registry(REG.SettingsRegistry(str(WS), env=env, user_file=str(tmp / "u.toml")))
        self.store = root
        self.app = types.SimpleNamespace(ext_state={})

    def get(self, *parts: str, **q):
        return ROUTES.handle(self.app, "GET", list(parts), q, None)

    def post(self, *parts: str, doc: dict):
        return ROUTES.handle(self.app, "POST", list(parts), {}, json.dumps(doc).encode())


@pytest.fixture()
def env(tmp_path, store):
    e = Env(tmp_path, store)
    yield e
    REG.set_registry(e.prev)


def recordings(root: Path) -> list[str]:
    m = json.loads(next((root / "datasets").glob("*/manifest.json")).read_text(encoding="utf-8"))
    return sorted(m["files"]["object"]["recordings"])


def stored_rows(root: Path, layer: str, rk: str, rule: str) -> dict[str, set]:
    m = json.loads((root / "matches" / layer / "manifest.json").read_text(encoding="utf-8"))
    rows = duckdb.sql(f"SELECT object_key, prediction_key, result FROM read_parquet('{(root / m['files']['match']['recordings'][rk]['file']).as_posix()}') "
                      f"WHERE rule_id = '{rule}'").fetchall()
    return {"hit": {(o, p) for o, p, r in rows if r == "hit"}, "missed": {o for o, _, r in rows if o and r in ("miss", "below_score")},
            "false": {p for _, p, r in rows if r == "false"}, "unsupported": {o or p for o, p, r in rows if r == "not_supported"}}


def seen_rows(doc: dict, layer: str, limit: float | tuple[dict[str, float], float]) -> dict[str, set]:
    """The rules of section 8 on the answer of the route, as the browser applies them. ``limit``: one number, or (per class, the others)."""
    lay, keys = doc["layers"][layer], doc["labels"]["object_key"]
    b = lay["boxes"]
    n = range(len(b["key"]))
    need = [limit if isinstance(limit, float) else limit[0].get(c, limit[1]) for c in b["class"]]
    pair = {b["label"][i]: i for i in n if b["label"][i] >= 0}
    ok = [i for i in range(len(keys)) if lay["evaluated"][doc["labels"]["frame"][i]] and not doc["labels"]["ignore"][i]]
    judged = [i for i in ok if lay["label_state"]["supported"][i]]
    return {"hit": {(keys[i], b["key"][pair[i]]) for i in judged if i in pair and b["score"][pair[i]] >= need[pair[i]]},
            "missed": {keys[i] for i in judged if i not in pair or b["score"][pair[i]] < need[pair[i]]},
            "false": {b["key"][i] for i in n if b["label"][i] < 0 and b["supported"][i] and b["score"][i] >= need[i]},
            "unsupported": {keys[i] for i in ok if not lay["label_state"]["supported"][i]} | {b["key"][i] for i in n if not b["supported"][i]}}


def test_statuses_are_the_stored_rows_at_every_score_limit(env, store):
    checked = 0
    for rk in recordings(store):
        got = env.get("layers", recording_key=rk)
        ids = [x["id"] for x in got["layers"]]
        assert len(ids) == 2 and [x["name"] for x in got["layers"]] == ["online_a", "offline_b"]
        doc = env.get("recording", recording_key=rk, layers=",".join(ids), distance="2")
        assert doc["truncated"] is False and [f["time_ns"] for f in doc["frames"]] == sorted(f["time_ns"] for f in doc["frames"])
        for x in got["layers"]:
            assert sum(doc["layers"][x["id"]]["evaluated"]) == x["evaluated_frames"]
            for s in LIMITS:
                want = stored_rows(store, x["id"], rk, f"at{int(s * 100)}")
                assert seen_rows(doc, x["id"], s) == want
                checked += len(want["hit"]) + len(want["missed"]) + len(want["false"])
            assert seen_rows(doc, x["id"], (x["release_score"], x["release_base"])) == stored_rows(store, x["id"], rk, "strict")      # as the player starts
    assert checked > 20


def test_what_lies_outside_the_evaluation_range_is_neither_missed_nor_false(tmp_path):
    root = tmp_path / "store"
    (tmp_path / "rules.toml").write_text(RULES, encoding="utf-8")
    cli("build", "--reader", "synthetic", "--data", "basic", "--out", str(root), "--workers", "1")
    cli("add-run", "--store", str(root), "--data", str(root), "--reader", "synthetic", "--run-name", "a", "--option", "seed=1", "--option", "miss_rate=0.2")
    cli("match", "--store", str(root), "--rules", str(tmp_path / "rules.toml"), "--workers", "1", "--evaluation-range", "25")
    e, outside = Env(tmp_path, root), 0
    try:
        for rk in recordings(root):
            listed: Any = e.get("layers", recording_key=rk)
            (layer,) = [x["id"] for x in listed["layers"]]
            doc = e.get("recording", recording_key=rk, layers=layer, distance="2")
            m = json.loads((root / "matches" / layer / "manifest.json").read_text(encoding="utf-8"))
            far = {o or p for o, p in duckdb.sql(f"SELECT object_key, prediction_key FROM read_parquet('{(root / m['files']['match']['recordings'][rk]['file']).as_posix()}') "
                                                "WHERE rule_id = 'at30' AND result = 'outside_range'").fetchall()}
            seen, want = seen_rows(doc, layer, 0.3), stored_rows(root, layer, rk, "at30")
            assert (seen["missed"], seen["false"], seen["hit"]) == (want["missed"], want["false"], want["hit"]) and far <= seen["unsupported"]
            outside += len(far)
    finally:
        REG.set_registry(e.prev)
    assert outside > 0


def test_what_lies_in_an_ignore_area_is_neither_missed_nor_false(tmp_path, store):
    root, some = tmp_path / "store", 0
    shutil.copytree(store, root)
    for f in (root / "objects").rglob("*.parquet"):                       # every fourth row of the matches, as if its place were in an area
        src = f"read_parquet('{f.as_posix()}')"
        cols = duckdb.sql(f"SELECT * FROM {src} LIMIT 0").columns
        if "rule_id" in cols and "result" in cols:
            duckdb.sql(f"COPY (SELECT * REPLACE (CASE WHEN hash(coalesce(object_key, prediction_key)) % 4 = 0 THEN 'ignored' ELSE result END AS result) FROM {src}) "
                       f"TO '{f.as_posix()}.new' (FORMAT parquet)")
            Path(f"{f}.new").replace(f)
    e = Env(tmp_path, root)
    try:
        for rk in recordings(root):
            listed: Any = e.get("layers", recording_key=rk)
            x = listed["layers"][0]
            doc = e.get("recording", recording_key=rk, layers=x["id"], distance="2")
            have = seen_rows(doc, x["id"], 0.3)
            m = json.loads((root / "matches" / x["id"] / "manifest.json").read_text(encoding="utf-8"))
            out = {k for row in duckdb.sql(f"SELECT object_key, prediction_key FROM read_parquet('{(root / m['files']['match']['recordings'][rk]['file']).as_posix()}') "
                                           "WHERE result = 'ignored' AND rule_id = 'at30'").fetchall() for k in row if k}
            assert not out & (have["missed"] | have["false"] | have["hit"])
            got = errors_of(e, family=x["family"], distance="2", score="0.3")["recordings"].get(rk)
            if got:
                assert got["errors.missed"] + got["errors.class"] == len(have["missed"]) and got["errors.false"] + got["errors.class"] == len(have["false"])
            some += len(out)
    finally:
        REG.set_registry(e.prev)
    assert some > 0


def test_a_colour_is_proposed_over_the_whole_store(env):
    """A model that is alone on a recording does not take the colour another model has elsewhere."""
    provider = ROUTES._provider(env.app)
    both = provider.models()
    assert [n for _, n in both] == ["online_a", "offline_b"]
    one = types.SimpleNamespace(models=lambda: both, layers=lambda rk: ("v", [x for x in provider.layers(rk)[1] if x.run_name == "offline_b"]))
    assert [x["slot"] for x in ROUTES.layers(one, recordings(Path(str(env.store)))[0])["layers"]] == [DISPLAY.displays(both)[both[1][0]]["slot"]]


def test_the_look_of_a_model_is_given_once_and_kept(env, store):
    rk = recordings(store)[0]
    a, b = env.get("layers", recording_key=rk)["layers"]
    assert (a["role"], b["role"]) == ("online", "offline") and a["slot"] != b["slot"] and 3 not in (a["slot"], b["slot"])
    assert a["score_floor"] == 0.05 and a["release_base"] == 0.3 and a["release_score"]["PassengerCar"] == 0.6 and a["family"] and a["family"] != b["family"] and a["distances"] == [0.5, 2.0] and a["synthetic"] and not a["saved"]
    env.post("display", doc={"models": {b["model_key"]: {"name": "Big one", "slot": 5, "line": "dotted", "role": "offline"}}})
    a2, b2 = env.get("layers", recording_key=rk)["layers"]
    assert (b2["name"], b2["slot"], b2["line"], b2["saved"]) == ("Big one", 5, "dotted", True) and a2["slot"] == a["slot"]
    for bad in ({"slot": 8}, {"line": "wavy"}, {"role": "boss"}, {"name": ""}, {"name": "a\nb"}, {"slot": True}):
        with pytest.raises(BadRequest):
            env.post("display", doc={"models": {b["model_key"]: {"name": "x", "slot": 1, "line": "solid", "role": "", **bad}}})
    with pytest.raises(BadRequest):
        env.post("display", doc={"models": {"../x": {"name": "x", "slot": 1, "line": "solid", "role": ""}}})


def test_a_colour_keeps_no_old_name_and_follows_the_model(env):
    """A name is kept only when the user typed it: a run of the same checkpoint with another name is shown with its own."""
    key = "ckpt:abc:gt"
    first = DISPLAY.displays([(key, "old_run")])[key]
    DISPLAY.save({key: {"slot": 5}}, {key: first})
    now = DISPLAY.displays([(key, "nightly_gt_v2")])
    assert (now[key]["name"], now[key]["slot"]) == ("nightly_gt_v2", 5)
    DISPLAY.save({key: {"name": "Lidar light"}}, now)
    DISPLAY.save({key: {"slot": 2}}, DISPLAY.displays([(key, "x")]))
    assert DISPLAY.displays([(key, "third")])[key]["name"] == "Lidar light"
    # the same colour in every results folder; a taken one goes to another
    alone, other = DISPLAY.displays([("ckpt:m1:c", "a")])["ckpt:m1:c"]["slot"], DISPLAY.displays([("ckpt:zz:c", "z"), ("ckpt:m1:c", "a")])
    assert alone == DISPLAY.displays([("ckpt:m1:c", "renamed")])["ckpt:m1:c"]["slot"] and len({x["slot"] for x in other.values()}) == 2
    assert len(DISPLAY.displays([(f"ckpt:{i}:c", "long_" * 20) for i in range(5)])["ckpt:0:c"]["name"]) == 100


def test_the_words_about_a_model_survive_a_new_colour(env, store):
    rk = recordings(store)[0]
    a = env.get("layers", recording_key=rk)["layers"][0]
    look = {k: a[k] for k in ("name", "slot", "line", "role")}
    assert a["about"] == ""
    env.post("display", doc={"models": {a["model_key"]: {**look, "about": "  trained with\n more rain "}}})
    env.post("display", doc={"models": {a["model_key"]: {**look, "slot": 6}}})
    b = env.get("layers", recording_key=rk)["layers"][0]
    assert (b["about"], b["slot"]) == ("trained with more rain", 6)
    env.post("display", doc={"models": {a["model_key"]: {"about": ""}}})                         # only what changes has to be sent
    assert (env.get("layers", recording_key=rk)["layers"][0]["about"], env.get("layers", recording_key=rk)["layers"][0]["slot"]) == ("", 6)
    with pytest.raises(BadRequest):
        env.post("display", doc={"models": {a["model_key"]: {**look, "about": "x" * 301}}})


def test_a_page_sends_what_it_changed_and_overwrites_nothing_newer(env, store):
    a = env.get("layers", recording_key=recordings(store)[0])["layers"][1]
    assert env.post("display", doc={"models": {a["model_key"]: {}}})["models"][a["model_key"]] == {k: a[k] for k in ("name", "slot", "line", "role", "about")}      # as proposed
    env.post("display", doc={"models": {a["model_key"]: {"about": "newer"}}})
    env.post("display", doc={"models": {a["model_key"]: {"slot": 7}}})                         # an old page
    got = env.post("display", doc={"models": {a["model_key"]: {}}})["models"][a["model_key"]]
    assert (got["about"], got["slot"], got["name"]) == ("newer", 7, a["name"])


def test_bad_ids_and_distances_are_refused(env, store, tmp_path):
    rk = recordings(store)[0]
    ids = [x["id"] for x in env.get("layers", recording_key=rk)["layers"]]
    for q in ({"layers": ""}, {"layers": f"{ids[0]},{ids[0]}"}, {"layers": "../../x"}, {"layers": ",".join(f"m{i}" for i in range(9))}, {"distance": "nan"},
              {"distance": "x"}, {"distance": "0"}, {"recording_key": ""}, {"recording_key": "a/../b"}):
        with pytest.raises(BadRequest):
            env.get("recording", **{"recording_key": rk, "layers": ids[0], "distance": "2", **q})
    for q in ({"layers": "unknown"}, {"recording_key": "f" * 64}):
        with pytest.raises(NotFound):
            env.get("recording", **{"recording_key": rk, "layers": ids[0], "distance": "2", **q})
    with pytest.raises(StoreError) as e:
        env.get("recording", recording_key=rk, layers=ids[0], distance="1")
    assert e.value.status == 409 and "online_a was not matched with 1 m" in e.value.message
    off = Env(tmp_path, store, enabled="0")
    try:
        with pytest.raises(NotFound, match="switched off"):
            off.get("layers", recording_key=rk)
    finally:
        REG.set_registry(off.prev)


def test_frames_over_the_cap_are_not_evaluated_instead_of_missed(env, store, monkeypatch):
    rk = recordings(store)[0]
    ids = ",".join(x["id"] for x in env.get("layers", recording_key=rk)["layers"])
    whole = env.get("recording", recording_key=rk, layers=ids)
    n = sum(len(v["boxes"]["key"]) for v in whole["layers"].values())
    monkeypatch.setattr(store_provider, "MAX_BOXES", n // 2)
    env.app.ext_state.clear()
    cut = env.get("recording", recording_key=rk, layers=ids)
    assert cut["truncated"] is True and len(cut["frames"]) == len(whole["frames"])
    assert 0 < sum(len(v["boxes"]["key"]) for v in cut["layers"].values()) <= n // 2
    for v in cut["layers"].values():
        assert v["evaluated"][-1] == 0 and all(v["evaluated"][f] for f in v["boxes"]["frame"])


def test_clusters_by_hand():
    #        frame class score   x     y    layer
    rows = [(0, "Car", 0.9, 10.0, 0.0, 0),        # opens A
            (0, "Car", 0.8, 11.0, 0.0, 1),        # 1.0 m from A: joins
            (0, "Car", 0.7, 10.5, 0.0, 1),        # nearer to A, but A has a box of this layer: opens B
            (0, "Car", 0.6, 10.6, 0.0, 2),        # B is nearer than A
            (0, "Pedestrian", 0.95, 10.0, 0.0, 1),    # another class
            (0, "Car", 0.5, 12.0, 0.0, 2),        # exactly 2 m from A (strictly nearer is needed), and B has this layer
            (1, "Car", 0.9, 10.0, 0.0, 1)]        # another frame
    def run(rows: list[tuple]) -> list[int]:
        f, c, s, x, y, who = (list(v) for v in zip(*rows, strict=True))
        return merge.clusters(f, c, s, x, y, who, 2.0)

    got = run(rows)
    assert got[0] == got[1] and got[2] == got[3] and len({got[0], got[2], got[4], got[5], got[6]}) == 5
    assert merge.clusters([], [], [], [], [], [], 2.0) == []
    order = [3, 1, 6, 0, 5, 4, 2]                 # the order of the rows does not matter
    again = run([rows[i] for i in order])
    assert [again[order.index(i)] for i in range(len(rows))] == got


def wrong_pairs(doc: dict, layer: str, rows: dict[str, set], distance: float) -> int:
    """Labels not found with a false box of another class near them, nearest first, each once: as the player pairs them."""
    b, lab = doc["layers"][layer]["boxes"], doc["labels"]
    near = sorted((((b["x"][i] - lab["x"][n]) ** 2 + (b["y"][i] - lab["y"][n]) ** 2) ** 0.5, n, i) for i in range(len(b["key"])) if b["key"][i] in rows["false"]
                  for n in range(len(lab["object_key"])) if lab["object_key"][n] in rows["missed"] and lab["frame"][n] == b["frame"][i] and lab["class"][n] != b["class"][i])
    labels: set[int] = set()
    boxes: set[int] = set()
    for d, n, i in near:
        if d <= distance and n not in labels and i not in boxes:
            labels.add(n)
            boxes.add(i)
    return len(labels)


def errors_of(e: Env, **q) -> dict:
    for _ in range(100):
        got = e.get("errors", **q)
        if got["state"] != "reading":
            return got
        time.sleep(0.1)
    raise AssertionError("the errors were never ready")


def test_the_errors_of_every_sequence_are_the_ones_of_the_player(tmp_path, store):
    root = tmp_path / "store"
    shutil.copytree(store, root)
    for f in (root / "objects").rglob("*.parquet"):                       # some boxes get another class, so that there are wrong ones on a label
        if "pred_class" in duckdb.sql(f"SELECT * FROM read_parquet('{f.as_posix()}') LIMIT 0").columns:
            duckdb.sql(f"COPY (SELECT * REPLACE (CASE WHEN pred_index % 3 = 0 THEN 'LargeVehicle' ELSE pred_class END AS pred_class) FROM read_parquet('{f.as_posix()}')) TO '{f.as_posix()}.new' (FORMAT parquet)")
            Path(f"{f}.new").replace(f)
    for f in (root / "objects").rglob("*.parquet"):                    # and these boxes lose their label, as a match with the same class would leave them
        cols = duckdb.sql(f"SELECT * FROM read_parquet('{f.as_posix()}') LIMIT 0").columns
        if "rule_id" in cols and "result" in cols:
            src = f"read_parquet('{f.as_posix()}')"
            duckdb.sql(f"COPY (SELECT * REPLACE (CASE WHEN object_key IS NOT NULL THEN NULL ELSE prediction_key END AS prediction_key) FROM {src}) TO '{f.as_posix()}.new' (FORMAT parquet)")
            Path(f"{f}.new").replace(f)
    e, wrong, seen = Env(tmp_path, root), 0, 0
    try:
        listed: Any = {rk: e.get("layers", recording_key=rk) for rk in recordings(root)}
        layers = {rk: x["layers"] for rk, x in listed.items()}
        for n in range(2):
            family = next(iter(layers.values()))[n]["family"]
            for score in (None, 0.05, 0.5):
                got = errors_of(e, family=family, distance="2", **({} if score is None else {"score": str(score)}))
                assert got["state"] == "ready"
                for rk, rows in layers.items():
                    x = rows[n]
                    doc = e.get("recording", recording_key=rk, layers=x["id"], distance="2")
                    have = seen_rows(doc, x["id"], (x["release_score"], x["release_base"]) if score is None else score)
                    hits, missed, false = len(have["hit"]), len(have["missed"]), len(have["false"])
                    if not hits + missed:
                        assert rk not in got["recordings"]
                        continue
                    w = wrong_pairs(doc, x["id"], have, 2.0)
                    want = {"errors.missed": missed - w, "errors.class": w, "errors.false": false - w, "errors.recall": round(100 * hits / (hits + missed))}
                    if hits + false:
                        want["errors.precision"] = round(100 * hits / (hits + false))
                    assert got["recordings"][rk] == want
                    wrong, seen = wrong + w, seen + 1
        assert seen and wrong
        assert e.get("errors", family="no such family", distance="2")["state"] == "none"
        assert e.get("errors", family=family, distance="3")["state"] == "none"
        for bad in ({"distance": "x"}, {"distance": "nan"}, {"distance": "2", "score": "7"}):
            with pytest.raises(BadRequest):
                e.get("errors", family=family, **bad)
    finally:
        REG.set_registry(e.prev)
