"""How often ``export`` and a selection read the store (counted, not timed), and the order of the rows that come from one read.
Before, every condition opened every file of the store several times and was read twice (by class, by distance)."""

from __future__ import annotations

import weakref
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
from metrics_fixtures import case, hand_run, real_store

from sensor_state import app, export_tables
from sensor_state.metrics import engine
from sensor_state.metrics import numbers as nb
from sensor_state.metrics import selection as sel
from sensor_state.metrics.rows import Run, _shared, open_run


def test_export_reads_the_rows_of_a_query_once_per_distance_and_looks_for_near_boxes_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    store = real_store(tmp_path)["store"]
    calls: Counter[str] = Counter()

    def count(name: str) -> None:
        real = getattr(Run, name)

        def counted(self: Run, *a: Any, **k: Any) -> Any:
            calls[name] += 1
            return real(self, *a, **k)

        monkeypatch.setattr(Run, name, counted)

    for name in ("prepare", "fetch_rows", "_near"):
        count(name)
    assert app.export(store=store, out=str(tmp_path / "out")).exit_code == 0
    queries = sum(s.kind == sel.CONDITION for s in sel.list_files())
    assert queries > 0
    assert calls == {"prepare": queries, "fetch_rows": queries * len(nb.AP_DISTANCES), "_near": queries}


def test_checking_a_condition_opens_no_file_of_the_store(tmp_path: Path):
    store = Path(real_store(tmp_path)["store"])
    run = open_run(str(store), None)
    store.rename(tmp_path / "away")  # any file that is opened now is missing
    kinds = {n: sel.bind(run.con, sel.load_named(n), run.views).fact_kind for n in sel.shipped_names()}
    assert kinds["my_lane"] == sel.OBJECT and kinds["highway"] == sel.SCENE
    run.con.close()


@pytest.mark.parametrize(("any_class", "want"), [
    (False, ["auto all", "auto class", "manual all", "manual class", "auto distance", "manual distance"]),
    (True, ["auto all", "auto distance", "manual all", "manual distance"])])
def test_the_rows_of_a_query_with_two_label_kinds_keep_their_order(any_class: bool, want: list[str]):
    group = {"group": "g", **dict.fromkeys(("labels", "tp", "fn", "fp", "recall", "precision", "f1"), 1)}
    value = {"value": 1.0}
    answers = [{"label_kind": kind, "counts": group, "recall": value, "precision": value, "f1": value, "unknown": {"labels": 0, "false_boxes": 0},
                "by_distance": [group], **({} if any_class else {"by": [group]})} for kind in ("auto", "manual")]
    rows = export_tables._metric_rows(sel.from_where("TRUE"), {"answers": answers}, 2.0, "A")
    assert [f"{r['label_kind']} {r['by']}" for r in rows] == want


def test_only_one_distance_is_in_memory_at_a_time(monkeypatch: pytest.MonkeyPatch):
    made: list[weakref.ref[nb.Rows]] = []
    alive: list[int] = []
    real = Run.fetch_rows

    def watched(self: Run, *a: Any, **k: Any) -> nb.Rows:
        alive.append(sum(r() is not None for r in made))
        rows = real(self, *a, **k)
        made.append(weakref.ref(rows))
        return rows

    monkeypatch.setattr(Run, "fetch_rows", watched)
    run = hand_run([case(label={}, box={"score": 0.9})], rules=("near05m", "near1m", "strict", "far4m"))
    assert engine.compute("hand", opened=[run])["answers"][0]["ap"]["available"]
    assert alive == [0, 0, 0, 0]


def test_a_label_whose_box_falls_under_the_common_cut_is_explained_like_a_label_without_a_box():
    cases = [case(label={"x": 10.0}, box={"x": 10.0, "score": 0.06}), case(box={"x": 10.5, "class": "Truck", "score": 0.9})]
    low = hand_run(cases, score_min=0.05)
    high = hand_run([case(label={"x": 10.0}), cases[1]], score_min=0.1, run_name="B", index=1)
    answer = engine.compute("hand", opened=[low, high])["answers"][0]
    assert answer["why_missed"] == {"missed": 1, "score": 0, "class": 1, "position": 0, "nothing": 0}


def test_texts_are_the_same_whatever_the_chunks():
    parts = [["a", None, "b"], [], ["c", "a", None], ["b"]]
    t = pa.table({"x": pa.chunked_array(parts, pa.string())})
    assert _shared(t, "x").tolist() == ["a", None, "b", "c", "a", None, "b"]
    assert _shared(t, "x", "").tolist() == ["a", "", "b", "c", "a", "", "b"]
    assert _shared(t.slice(0, 0), "x").tolist() == [] and _shared(pa.table({"x": pa.chunked_array([], pa.string())}), "x").tolist() == []
