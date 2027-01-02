"""``metrics`` with three and four runs (DR-53): one common ground, every run against the first, and what stays with two. The counts are made by hand."""

from __future__ import annotations

import json
import random
import weakref
from collections.abc import Sequence
from itertools import permutations
from pathlib import Path
from typing import Any

import pytest
from contract_check import validate_result
from metrics_fixtures import case, hand_run, real_store

from sensor_state import app, cli
from sensor_state.core.errors import UsageError
from sensor_state.core.run_names import listed, run_letter
from sensor_state.metrics import numbers as nb
from sensor_state.metrics.engine import compute
from sensor_state.metrics.render import render_text
from sensor_state.metrics.rows import Run

ALL4 = ("near05m", "near1m", "strict", "far4m")


def metrics(*runs: Run, **kw: Any) -> dict[str, Any]:
    return compute("hand", opened=list(runs), **kw)


def texts(out: dict[str, Any], level: str) -> str:
    return " | ".join(m["text"] for m in out["messages"] if m["level"] == level)


def hit(frame: int, at: float, **errors: float) -> dict[str, Any]:
    return case(frame=frame, label={"x": at}, box={"x": at, "score": 0.9}, errors=errors)


def limits(far: float | None = None, low: float = 0.05) -> dict[str, Any]:
    return {"limits": {"score_min": low, **({} if far is None else {"range_x_max_m": far})}}


def scene() -> tuple[Run, Run, Run]:
    """Labels at 10 m (frame 1, found by all), 20 m (frame 2, C does not support it) and 30 m (frame 3, missed by B); false boxes at 60 m (frame 4, A and B;
    beyond the 50 m of C) and at 40 m (frame 5, only A)."""
    false60, false40, nothing = case(frame=4, box={"x": 60.0, "score": 0.9}), case(frame=5, box={"x": 40.0, "score": 0.9}), {"label": None, "box": None}
    a = hand_run([hit(1, 10.0), hit(2, 20.0), hit(3, 30.0, x=30.0, y=40.0), false60, false40], run_name="A")
    b = hand_run([hit(1, 10.0, x=0.6, y=0.8), hit(2, 20.0), case(frame=3, label={"x": 30.0}), false60, case(frame=5, **nothing)], run_name="B", index=1)
    c = hand_run([hit(1, 10.0, x=0.0, y=0.0), case(frame=2, label={"x": 20.0}, result="not_supported"), hit(3, 30.0), case(frame=4, **nothing), case(frame=5, **nothing)],
                 run_name="C", index=2, run_extra=limits(50.0))
    return a, b, c


def test_what_one_run_cannot_have_is_left_out_for_all_and_each_run_says_what_it_lost():
    out = metrics(*scene())
    [table] = out["many"]
    assert table["label_kind"] is None and table["ground"] == {"recordings": 1, "frames": 5, "labels": 2, "hit_by_all": 1}
    a, b, c = table["models"]
    assert [(m["run"], m["recall"], m["precision"], m["fp"], m["fp_per_100_frames"]) for m in (a, b, c)] == [(0, 1.0, 2 / 3, 1, 20.0), (1, 0.5, 1.0, 0, 0.0), (2, 1.0, 1.0, 0, 0.0)]
    assert [m["f1"] for m in (a, b, c)] == [pytest.approx(0.8), pytest.approx(2 / 3), 1.0]
    # the label at 20 m with its box, and the false box at 60 m
    assert [m["left_out"] for m in (a, b, c)] == [{"frames": 0, "labels": 1, "boxes": 2}] * 2 + [{"frames": 0, "labels": 0, "boxes": 0}]
    # only the label at 10 m was found by all: the 50 m of A at 30 m are not in its error
    assert [m["position_error_m"] for m in (a, b, c)] == [pytest.approx(0.5), pytest.approx(1.0), 0.0]
    assert [[x["counts"][k] for k in ("labels", "tp", "fp")] for x in out["answers"]] == [[2, 2, 1], [2, 1, 0], [2, 2, 0]]
    assert "left out: 1 of A, 1 of B and 0 of C" in texts(out, "warning") and "1 of A, 1 of B and 0 of C were left out (another model" in texts(out, "note")
    # without C the label and the far false box count
    assert [[x["counts"][k] for k in ("labels", "tp", "fp")] for x in metrics(*scene()[:2])["answers"]] == [[3, 3, 2], [3, 2, 1]]


def test_a_third_run_equal_to_the_first_has_differences_of_zero_and_the_second_stays_as_in_the_pair():
    def runs() -> list[Run]:
        found = [[case(rec=f"r{i:02d}", label={}, box={"score": 0.9 if k != 1 or i % 2 else 0.1}) for i in range(24)] for k in range(3)]
        return [hand_run(c, run_name="ABC"[k], index=k) for k, c in enumerate(found)]
    out, pair = metrics(*runs()), metrics(*runs()[:2])
    ab, ac = out["comparisons"]
    assert [(c["a"], c["b"], c["difference_is"]) for c in (ab, ac)] == [(0, 1, "B minus A"), (0, 2, "C minus A")]
    for row in ac["rows"]:
        assert all(d["difference"] == 0 for d in row["difference"].values()) and all(v == [0.0, 0.0] for v in row["interval"]["interval"].values())
    assert ab["rows"] == pair["comparison"]["rows"] and out["answers"][:2] == pair["answers"] and ab["rows"][0]["difference"]["recall"]["difference"] == -0.5
    assert "comparison" not in out and "many" not in pair and "first_decides" not in pair
    assert all("ap" not in c and "errors_on_common_hits" not in c for c in (ab, ac))


def many_cases(seed: int, far: float) -> list[dict[str, Any]]:
    """44 recordings of two label kinds, the same labels in every run; which are found, the scores and the false boxes follow ``seed``."""
    world, mine = random.Random(0), random.Random(seed)
    out = []
    for r in range(44):
        for frame in (1, 2):
            for _ in range(4):
                x = world.uniform(5, 80)
                lost = mine.random() < 0.3
                out.append(case(rec=f"r{r:02d}", frame=frame, label={"x": x}, box=None if lost or x > far else {"x": x, "score": round(mine.uniform(0.06, 1), 3)},
                                errors={"x": mine.uniform(0, 1), "y": 0.0}, result="not_supported" if x > far else None))
            out += [case(rec=f"r{r:02d}", frame=frame, box={"x": mine.uniform(5, far), "score": round(mine.uniform(0.06, 1), 3)}) for _ in range(mine.randrange(3))]
    return out


SETUP = {"A": (1, 90.0, 0.05, 0), "B": (2, 50.0, 0.05, 3), "C": (3, 70.0, 0.1, 5), "D": (4, 60.0, 0.05, 1)}  # seed, range in m, lowest stored score, a recording it did not evaluate


def random_runs(names: Sequence[str]) -> tuple[list[Run], dict[str, list[dict[str, Any]]]]:
    cases = {n: [c for c in many_cases(SETUP[n][0], SETUP[n][1]) if c["box"] is None or c["label"] is not None or c["box"]["score"] >= SETUP[n][2]] for n in names}
    for n in names:
        for c in cases[n]:
            if c["box"] is not None and c["box"]["score"] < SETUP[n][2]:
                c["box"] = None
    runs = [hand_run(cases[n], run_name=n, index=i, score_min=SETUP[n][2], run_extra=limits(SETUP[n][1], SETUP[n][2]), rules=ALL4,
                     recordings={f"r{k:02d}": {"kind": "auto" if k % 2 else "manual"} for k in range(44)},
                     evaluated=[(f"r{k:02d}", f) for k in range(44) for f in (1, 2) if k != SETUP[n][3]]) for i, n in enumerate(names)]
    return runs, cases


@pytest.mark.parametrize("names", ["ABC", "ABCD"])
def test_every_count_is_the_one_of_a_plain_count_over_the_cases(names):
    """The same question answered without the program: go through the cases, keep what all cover, count."""
    runs, cases = random_runs(names)
    out = metrics(*runs)
    far, cut, not_in = min(SETUP[n][1] for n in names), max(SETUP[n][2] for n in names), {f"r{SETUP[n][3]:02d}" for n in names}
    assert [t["label_kind"] for t in out["many"]] == ["auto", "manual"] and out["operating_point"]["cut_score"] == cut
    assert [(c["b"], c["label_kind"]) for c in out["comparisons"]] == [(i, k) for i in range(1, len(names)) for k in ("auto", "manual")]
    for t in out["many"]:
        odd = t["label_kind"] == "auto"
        recs = {f"r{k:02d}" for k in range(44) if k % 2 == odd}
        ground = recs - not_in
        found: list[set[int]] = []
        for i, n in enumerate(names):
            counted = [(j, c) for j, c in enumerate(c for c in cases[n] if c["label"] is not None) if c["rec"] in ground and c["label"]["x"] <= far]
            hits = {j for j, c in counted if c["box"] is not None and c["box"]["score"] >= 0.3}
            false = [c for c in cases[n] if c["label"] is None and c["rec"] in ground and c["box"]["x"] <= far and c["box"]["score"] >= 0.3]
            m = t["models"][i]
            assert (m["recall"], m["fp"]) == (len(hits) / len(counted), len(false)) and t["ground"]["labels"] == len(counted)
            assert m["precision"] == len(hits) / (len(hits) + len(false)) and m["fp_per_100_frames"] == pytest.approx(100 * len(false) / (2 * len(ground)))
            own = [c for c in cases[n] if c["rec"] in recs - {f"r{SETUP[n][3]:02d}"} and c["result"] is None]
            boxes = [c for c in own if c["box"] is not None and c["box"]["score"] >= cut]
            kept = [c for c in boxes if c["rec"] in ground and (c["label"] or c["box"])["x"] <= far]
            assert m["left_out"] == {"frames": 2 * (len(recs - {f"r{SETUP[n][3]:02d}"}) - len(ground)), "labels": sum(c["label"] is not None for c in own) - len(counted),
                                     "boxes": len(boxes) - len(kept)}
            found.append(hits)
        by_all = set.intersection(*found)
        assert t["ground"]["hit_by_all"] == len(by_all) > 0 and t["ground"]["frames"] == 2 * len(ground) and t["ground"]["recordings"] == len(ground)
        for i, n in enumerate(names):
            error = sorted(c["errors"]["x"] for j, c in enumerate(c for c in cases[n] if c["label"] is not None) if j in by_all)
            k = len(error)
            assert t["models"][i]["position_error_m"] == pytest.approx((error[(k - 1) // 2] + error[k // 2]) / 2)


def test_the_first_run_has_the_same_values_in_every_comparison_and_in_the_table():
    out = metrics(*random_runs("ABCD")[0])
    for t in out["many"]:
        pairs = [c for c in out["comparisons"] if c["label_kind"] == t["label_kind"]]
        assert len(pairs) == 3 and all(c["rows"][k]["a"] == pairs[0]["rows"][k]["a"] for c in pairs for k in (0, 1))
        assert all(c["common"] == {k: t["ground"][k] for k in ("frames", "labels", "recordings")} for c in pairs)
        for m, side in zip(t["models"], [pairs[0]["rows"][0]["a"], *(c["rows"][0]["b"] for c in pairs)], strict=True):
            answer = next(a for a in out["answers"] if a["run"] == m["run"] and a["label_kind"] == t["label_kind"])
            assert m["recall"] == side["recall"] == answer["recall"]["value"] and m["fp"] == side["fp"] == answer["false_boxes"]["value"]
            assert m["map"] == pytest.approx(answer["ap"]["map"]) and t["map_distances"] == [0.5, 1.0, 2.0, 4.0]


def test_the_order_changes_no_value_of_a_model_with_equal_limits():
    seen = []
    for order in permutations("ABC"):
        out = metrics(*random_runs(order)[0], score=0.4)
        seen.append([(t["ground"], {n: {k: v for k, v in m.items() if k != "run"} for n, m in zip(order, t["models"], strict=True)}) for t in out["many"]])
    assert all(s == seen[0] for s in seen)


def test_a_fact_boxes_of_one_run_lack_takes_precision_from_all():
    runs = [hand_run([case(label={}, box={"score": 0.9})], run_name=n, index=i) for i, n in enumerate("ABC")]
    bind = runs[2].prepare

    def without_boxes(*a: Any, **k: Any) -> None:
        bind(*a, **k)
        runs[2].box_defined = False

    runs[2].prepare = without_boxes  # type: ignore[method-assign]  # an older match set, whose boxes lack the fact
    out = metrics(*runs)
    assert [(m["recall"], m["precision"], m["fp"]) for m in out["many"][0]["models"]] == [(1.0, None, None)] * 3
    assert "boxes in some runs and not in the others: precision is not compared" in texts(out, "note")


def test_the_map_is_over_the_distances_every_run_has():
    def run(i: int, rules: Sequence[str], **kw: Any) -> Run:
        return hand_run([case(frame=f, label={}, box={"score": 0.9 - 0.01 * f}, pair_in=["strict", "far4m"]) for f in range(1, 21)], run_name="ABC"[i], index=i, rules=rules, **kw)
    out = metrics(run(0, ALL4), run(1, ALL4), run(2, ("strict", "far4m")))
    assert out["many"][0]["map_distances"] == [2.0, 4.0] and [m["map"] for m in out["many"][0]["models"]] == [pytest.approx(1.0)] * 3
    assert out["answers"][0]["ap"]["map"] == pytest.approx(0.5) and "over 2 and 4 m only" in texts(out, "note")  # alone A has two distances without a pair
    none = metrics(run(0, ALL4), run(1, ALL4), run(2, ALL4, path_score_min=0.3), names=["my_lane"])
    assert none["many"][0]["map_distances"] == [] and {m["map"] for m in none["many"][0]["models"]} == {None}
    assert "no mAP in the table: run C: boxes with a score under 0.3" in texts(none, "note")
    assert "no mAP" not in texts(metrics(run(0, ALL4), run(1, ALL4), run(2, ALL4), with_ap=False), "note")


def test_at_the_false_boxes_of_the_first_the_note_names_the_run():
    a = hand_run([case(label={}, box={"score": 0.9}), case(frame=2, box={"score": 0.6})], run_name="A")
    b, c = (hand_run([case(label={}, box={"score": 0.9}), case(frame=2, box=false)], run_name=n, index=i) for i, n, false in ((1, "B", {"score": 0.5}), (2, "C", None)))
    ab, ac = metrics(a, b, c)["comparisons"]
    assert ab["rows"][1]["note"] != "" and ac["rows"][1]["note"].startswith("C has no more false boxes than A") and "what C stored" in ac["rows"][1]["note"]


# ------------------------------------------------------------------------------------------------------------------- refusals
def test_nothing_in_common_is_refused_with_the_numbers():
    frames = [hand_run([case(rec=r, label={}) for r in recs], run_name=n, index=i) for i, (n, recs) in enumerate((("A", "xy"), ("B", "yz"), ("C", "zx")))]
    with pytest.raises(UsageError, match=r"no frame that all 3 runs evaluated \(A 2, B 2, C 2\), so there is nothing to compare"):
        metrics(*frames)
    labels = [hand_run([case(label={}, result="not_supported" if k == i else None) for k in range(3)], run_name="ABC"[i], index=i) for i in range(3)]
    with pytest.raises(UsageError, match=r"no label that all 3 runs support \(A 2, B 2, C 2 in the common frames\)"):
        metrics(*labels)


def test_what_stays_with_one_or_two_runs_says_so(tmp_path: Path):
    runs = scene()
    select = tmp_path / "all.sql"
    select.write_text("SELECT count(*) AS n FROM match_v", encoding="utf-8")
    for kw, text in (({"relax": True}, "--relax works with one or two runs; give two of the 3"), ({"list_kind": "misses"}, "--list works with one or two runs; give two of the 3"),
                     ({"files": [select]}, "a complete SELECT runs on one run")):
        with pytest.raises(UsageError, match=text):
            metrics(*runs, **kw)
    with pytest.raises(UsageError, match="two to 4 to compare"):
        compute("hand", runs=["A"] * 5)


def test_refusals_name_the_run():
    a, b, c = scene()
    with pytest.raises(UsageError, match=r"run A: this match set has no rule with 4 m"):
        metrics(a, b, c, distance=4.0)
    low = hand_run([hit(1, 10.0)], run_name="C", index=2, score_min=0.2)
    with pytest.raises(UsageError, match=r"run C: --score 0.1 is below the lowest score the run stored \(0.2\)"):
        metrics(a, b, low, score=0.1)
    c.dataset_version = "other"
    with pytest.raises(UsageError, match=r"different dataset versions \(A ds, B ds, C other\)"):
        metrics(a, b, c)


def test_letters_and_lists_of_runs():
    assert [run_letter(i) for i in range(4)] == ["A", "B", "C", "D"]
    assert [listed(x) for x in ([], ["A"], ["A", "B"], ["A", "B", "C"])] == ["", "A", "A and B", "A, B and C"]


# --------------------------------------------------------------------------------------------------------- memory, command, text
def test_only_the_rows_of_the_first_run_and_of_one_other_are_in_memory(monkeypatch: pytest.MonkeyPatch):
    runs, _ = random_runs("ABCD")
    made: list[weakref.ref[nb.Rows]] = []
    alive: list[int] = []
    init, fetch = nb.Rows.__init__, Run.fetch_rows

    def noted(self: nb.Rows, *a: Any, **k: Any) -> None:
        init(self, *a, **k)
        made.append(weakref.ref(self))

    def watched(self: Run, *a: Any, **k: Any) -> nb.Rows:
        alive.append(sum(r() is not None for r in made))
        return fetch(self, *a, **k)

    monkeypatch.setattr(nb.Rows, "__init__", noted)
    monkeypatch.setattr(Run, "fetch_rows", watched)
    metrics(*runs)
    assert alive == [0] * 4 + [1] * 12  # before every read of B, C and D: the rows of A, and of nobody else


def test_the_command_follows_the_schema_and_the_text_has_one_row_per_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    made = real_store(tmp_path, runs=[["seed=1"], ["seed=2", "miss_rate=0.4"], ["seed=3", "miss_rate=0.2"]], names=["good", "worse", "third"])
    args = ["metrics", "--store", made["store"], "--run", "good", "--run", "worse", "--run", "third", "--where", "distance_m < 40"]
    assert cli.main([*args, "--json"]) == 0
    env = json.loads(capsys.readouterr().out)
    assert validate_result(env) == [] and [m["run"] for m in env["result"]["many"][0]["models"]] == [0, 1, 2]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert "A = good, B = worse, C = third" in out and "B minus A: found " in out and "C minus A: found " in out
    assert [line.split()[:2] for line in out.splitlines() if line.startswith(("  A ", "  B w", "  C t"))] == [["A", "good"], ["B", "worse"], ["C", "third"]]
    assert "Each interval is 95 %, not corrected for the number of models or queries." in out and "counted on what all of them cover" in out
    assert cli.main([*args, "--relax"]) == 2 and "one or two runs" in capsys.readouterr().err
    assert app.metrics(store=made["store"], runs=["good"] * 5).exit_code == 2
    assert "many" not in app.metrics(store=made["store"], runs=["good", "worse"]).result


def test_the_text_of_two_label_kinds_says_which_table_is_which():
    text = render_text(metrics(*random_runs("ABCD")[0]))
    assert text.count("4 models [auto labels], counted on") == text.count("4 models [manual labels], counted on") == 1 and "D minus A: found " in text
