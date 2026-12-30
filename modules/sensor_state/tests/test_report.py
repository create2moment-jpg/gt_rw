"""The report on a small real store: its numbers are those of metrics.csv, intervals only when the module gives one, one other model, privacy, escaping, a
part that fails, answers made earlier, coverage and the command."""

from __future__ import annotations

import csv
import html
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from contract_check import validate_result
from metrics_fixtures import RULES_TOML, case, hand_run, real_store

from sensor_state import app, cli
from sensor_state.core.errors import UsageError
from sensor_state.metrics import engine, weakspots
from sensor_state.metrics.render import number
from sensor_state.metrics.rows import Run, open_run
from sensor_state.report import collect, render, shape
from sensor_state.report.collect import coverage
from sensor_state.report.deadline import Deadline, OutOfTime

TWO = {"runs": (("seed=1",), ("seed=2",)), "names": ("A", "B")}
VERDICT = re.compile(r"\b(good|bad|pass(ed)?|fail(ed|s)?|better|worse)\b", re.I)


@pytest.fixture(scope="module")
def small(tmp_path_factory) -> dict[str, Any]:
    return real_store(tmp_path_factory.mktemp("small"), **TWO)


@pytest.fixture(scope="module")
def wide(tmp_path_factory) -> dict[str, Any]:
    return real_store(tmp_path_factory.mktemp("wide"), recs=22, frames=3, **TWO)


def cells(text: str) -> dict[str, str]:
    return {html.unescape(k): html.unescape(v) for k, v in re.findall(r'<span data-k="([^"]*)">([^<]*)</span>', text)}


def test_the_numbers_of_the_page_are_those_of_metrics_csv(small, tmp_path):
    (tmp_path / "q").mkdir()
    (tmp_path / "q" / "everything.sql").write_text("-- title: Everything\nTRUE\n", encoding="utf-8")
    assert app.export(store=small["store"], out=str(tmp_path / "e"), run="B", filters_dirs=[str(tmp_path / "q")]).exit_code == 0
    with (tmp_path / "e" / "metrics.csv").open(encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["query"] == "everything"]
    data, problems = collect(small["store"], run="B")
    assert not problems and {r["by"] for r in rows} == {"all", "class", "distance"}
    on_page = cells(render(data))
    seen = 0
    for r in rows:
        block = next(b for b in data["metrics"] if not r["label_kind"] or b["label_kind"] == r["label_kind"])
        row = block["all"] if r["by"] == "all" else next(x for x in block["classes" if r["by"] == "class" else "distance"] if x["name"] == r["group"])
        assert [row[k] for k in ("labels", "tp", "fn", "fp")] == [int(r[k]) for k in ("labels", "tp", "fn", "fp")]
        for k in ("recall", "precision", "f1"):
            v = float(r[k]) if r[k] else None
            assert row[k]["value"] == (pytest.approx(v, abs=1e-12) if v is not None else None)
            where = "all" if r["by"] == "all" else f"{r['by']}|{r['group']}"
            assert on_page[f"{block['label_kind']}|{where}|{k}"] == ("–" if v is None else number(v))
            seen += 1
    assert seen == 3 * sum(1 + len(b["classes"]) + len(b["distance"]) for b in data["metrics"])


def test_an_interval_is_the_one_of_the_module(wide):
    data, _ = collect(wide["store"], run="A", baseline="none")
    rows = data["metrics"][0]["classes"]
    assert rows
    for r in rows:  # every class: the interval of the answer for that class alone
        alone = engine.compute(wide["store"], runs=["A"], where=[f"class = '{r['name']}'"])["answers"][0]["interval"]["interval"]
        assert {k: [r[k]["low"], r[k]["high"]] for k in ("recall", "precision", "f1")} == {k: v or [None, None] for k, v in alone.items()}
    want = engine.compute(wide["store"], runs=["A"], where=["class = 'PassengerCar'"])["answers"][0]["interval"]["interval"]
    row = next(r for r in data["metrics"][0]["classes"] if r["name"] == "PassengerCar")
    assert [row["recall"]["low"], row["recall"]["high"]] == want["recall"] and [row["f1"]["low"], row["f1"]["high"]] == want["f1"]
    text = render(data)
    assert "Only 22" not in text and "How to read the interval" in text and "No other model is compared" in text


def test_few_sequences_give_no_interval_and_a_line_at_the_top(small):
    data, _ = collect(small["store"], run="A", baseline="none")
    assert all(r[k]["low"] is None for b in data["metrics"] for r in (b["all"], *b["classes"]) for k in ("recall", "precision", "f1"))
    text = render(data)
    assert "Only 3 sequences." in text and "(no interval)" in text and "3 sequences have this, 20 are needed" in text


def test_the_other_model_is_compared_as_this_minus_the_other(wide):
    data, _ = collect(wide["store"], run="B")  # auto: the only other one
    c = data["compare"]
    got = engine.compute(wide["store"], runs=["A", "B"])["comparisons"][0]
    row = next(r for r in got["rows"] if r["name"] == "same_limit")
    assert c["other"]["run_name"] == "A" and c["difference_is"] == "B minus A"
    for k in ("recall", "precision", "f1", "fp"):
        x = c["kinds"][0]["all"][k]
        assert (x["this"], x["other"], x["difference"]) == (row["b"][k], row["a"][k], row["difference"][k]["difference"])
        assert [x["low"], x["high"]] == row["interval"]["interval"][k] and x["reading"] == shape.reading(x["low"], x["high"])
    for r in c["kinds"][0]["classes"]:  # every class: the comparison for that class alone
        alone = engine.compute(wide["store"], runs=["A", "B"], where=[f"class = '{r['name']}'"])["comparisons"][0]["rows"][0]
        for k in ("recall", "precision", "f1", "fp"):
            assert (r[k]["this"], r[k]["other"], r[k]["difference"]) == (alone["b"][k], alone["a"][k], alone["difference"][k]["difference"])
            assert [r[k]["low"], r[k]["high"]] == (alone["interval"]["interval"][k] or [None, None])
    back, _ = collect(wide["store"], run="A", baseline="B")
    assert back["compare"]["kinds"][0]["all"]["recall"]["difference"] == pytest.approx(-row["difference"]["recall"]["difference"])


def test_several_other_models_are_not_guessed_and_wrong_names_are_wrong_use(tmp_path):
    s = real_store(tmp_path, recs=2, frames=2, runs=(("seed=1",), ("seed=2",), ("seed=3",)), names=("A", "B", "C"))
    data, problems = collect(s["store"], run="A")
    assert not problems and data["compare"]["kinds"] == [] and "2 other models are in this store, so none was chosen" in render(data)
    wrong: list[dict[str, Any]] = [{"run": "nope"}, {"baseline": "nope"}, {"run": "A", "baseline": "A"}, {"top": 0}, {"sensor_set": "nope"}]
    for bad in wrong:
        with pytest.raises(UsageError):
            collect(s["store"], **bad)


def test_runs_of_different_dataset_versions_are_not_compared(small, monkeypatch):
    module = sys.modules[collect.__module__]  # the function hides the module of the same name
    real = module.open_run

    def other_version(store, ms, index=0, sensor_set=None):
        r = real(store, ms, index, sensor_set)
        if r.run_name == "A":
            r.dataset_version = "older"
        return r

    monkeypatch.setattr(module, "open_run", other_version)
    data, problems = collect(small["store"], run="B", baseline="A")
    assert not problems and "Not compared: the two runs were matched to different dataset versions." in render(data)


def test_the_page_has_no_key_no_path_no_script_and_no_verdict(small):
    data, _ = collect(small["store"], run="B")
    text = render(data)
    assert not re.search(r"[0-9a-f]{16,}", text) and not re.search(r"[A-Za-z]:[\\/]", text) and "\\" not in text
    assert Path(small["store"]).name + "/" not in text and str(Path(small["store"]).parent.name) not in text
    assert not any(x in text for x in ("<script", "src=", "href=", "://", "url(", "@import"))
    assert all(x in text for x in ("default-src 'none'", "prefers-color-scheme", "@media print"))
    assert not VERDICT.search(re.sub(r"<style>.*?</style>", "", text, flags=re.S))


def test_every_text_is_escaped(small):
    data, _ = collect(small["store"], run="B")
    evil = '<script>alert(1)</script>"&'
    for part in (data["model"], data["compare"]["other"]):
        part.update(run_name=evil, config_name=evil, change_note=evil)
    data["compare"]["difference_is"] = evil
    data["dataset"]["catalog"] = data["dataset"]["split"] = evil
    data["notes"] = [{"level": "note", "text": evil}]
    data["limits"].append(evil)
    data["metrics"][0]["classes"][0].update(name=evil, title=evil)
    text = render(data)
    assert "<script" not in text and "&lt;script&gt;alert(1)&lt;/script&gt;&quot;&amp;" in text


def test_a_part_that_cannot_be_made_costs_only_itself(small, tmp_path, monkeypatch):
    def broken(*_a, **_k):
        raise RuntimeError("cannot read C:\\data\\secret\\x.parquet of Max Muster")

    monkeypatch.setattr(weakspots, "compute", broken)
    r = app.report(store=small["store"], run="B", out=str(tmp_path / "r.html"))
    assert r.exit_code == 1 and [(p.code, p.where) for p in r.problems] == [("REPORT_PART", "weak spots")]
    text = (tmp_path / "r.html").read_text(encoding="utf-8")
    assert "Not available: RuntimeError (" in text and "secret" not in text and "Muster" not in text and "Precision, recall, F1" in text and "Compared with A" in text


def test_answers_made_earlier_are_used_when_they_fit_and_made_again_when_not(small, tmp_path, monkeypatch):
    for name in ("A", "B"):
        assert cli.main(["weakspots", "--store", small["store"], "--run", name, "--result-file", str(tmp_path / f"w{name}.json")]) == 0
        assert cli.main(["why", "--store", small["store"], "--run", name, "--result-file", str(tmp_path / f"y{name}.json")]) == 0
    fresh, _ = collect(small["store"], run="B", baseline="none")
    calls = []
    real = weakspots.compute
    monkeypatch.setattr(weakspots, "compute", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    used = app.report(store=small["store"], run="B", baseline="none", no_file=True, weakspots_file=str(tmp_path / "wB.json"), why_file=str(tmp_path / "yB.json"))
    assert used.exit_code == 0 and not calls and used.result["data"]["weak"] == fresh["weak"] and used.result["data"]["why"] == fresh["why"]
    (tmp_path / "broken.json").write_text("{", encoding="utf-8")
    for other in ("wA.json", "broken.json"):
        calls.clear()
        again = app.report(store=small["store"], run="B", baseline="none", no_file=True, weakspots_file=str(tmp_path / other))
        assert again.exit_code == 0 and calls and again.result["data"]["weak"] == fresh["weak"] and "calculated again" in again.result["html"]
    assert app.report(store=small["store"], no_file=True, why_file=str(tmp_path / "none.json")).exit_code == 2


def test_the_coverage_is_what_match_counted(tmp_path):
    s = real_store(tmp_path, recs=2, frames=6)
    run = open_run(s["store"], None)
    lost = [r[0] for r in run.con.execute("SELECT frame_key FROM run_frame ORDER BY frame_key LIMIT 2").fetchall()]
    run.con.execute("CREATE TEMP TABLE rf AS SELECT * FROM run_frame")
    # as match counts it: linked, not linked, labelled frames without a linked frame
    m = app.match(store=s["store"], run=s["run_ids"][0], link_max_offset_ms=40.0).result
    c = coverage(open_run(s["store"], m["match_set_id"]), "strict")
    assert (c["frames_evaluated"], c["frames_not_linked"], c["labelled_frames_not_evaluated"]) == (m["frames_linked"], m["frames_not_linked"], m["labelled_frames_not_evaluated"])
    # two frames without a link: the same count on changed tables
    run.con.execute(f"UPDATE rf SET link_status = 'no_frame', frame_key = NULL WHERE frame_key IN ('{lost[0]}', '{lost[1]}')")
    run.con.execute("CREATE OR REPLACE TEMP VIEW run_frame AS SELECT * FROM rf")
    c = coverage(run, "strict")
    assert (c["frames_not_linked"], c["labelled_frames_not_evaluated"], c["frames_evaluated"]) == (2, 2, c["frames_labelled"] - 2)
    data, _ = collect(s["store"])
    data["coverage"] = c
    assert "2 labelled frames were not evaluated. Objects in them are in no number." in shape.limits(data)


def test_the_command(small, tmp_path, capsys):
    assert cli.main(["report", "--store", small["store"], "--run", "B", "--no-file", "--json"]) == 0
    env = json.loads(capsys.readouterr().out)
    assert validate_result(env) == [] and env["result"]["file"] is None and env["result"]["html"].startswith("<!DOCTYPE html>")
    assert not (Path(small["store"]) / "export").exists()
    assert cli.main(["report", "--store", small["store"], "--run", "B", "--out", str(tmp_path / "new" / "page.html"), "--json"]) == 0
    env = json.loads(capsys.readouterr().out)
    assert validate_result(env) == [] and env["result"]["file"] == "page.html" and env["result"]["html"] is None
    assert sorted(p.name for p in (tmp_path / "new").iterdir()) == ["page.html", "page.json", "page.md"]
    assert json.loads((tmp_path / "new" / "page.json").read_text(encoding="utf-8"))["kind"] == "report"
    assert cli.main(["report", "--store", small["store"]]) == 0
    assert (Path(small["store"]) / "export" / "report.html").is_file() and "report: written report.html" in capsys.readouterr().out
    assert cli.main(["report", "--store", small["store"], "--run", "nope"]) == 2 and cli.main(["report", "--store", str(tmp_path / "no")]) == 2


def test_the_same_page_for_an_agent(small):
    """Every number of the page is in the Markdown, in a table with as many cells in every row as its head has; no tag is left over."""
    got = app.report(store=small["store"], run="B", no_file=True).result
    page, text = got["html"], got["markdown"]
    assert text.startswith("Evaluation report · made ") and "**For an AI agent.**" in text and "\n## 1. What was evaluated\n" in text and "\n## 6. What this page cannot tell\n" in text
    assert not re.search(r"</?(p|td|tr|span|small|b|li|h\d)\b", text) and "font" not in text.split("## 1.")[0].split("**For an AI")[0]
    for value in re.findall(r'data-k="[^"]*">([^<]+)<', page):
        assert " ".join(html.unescape(value).split()) in text
    width = 0
    for line in text.splitlines():
        cells = len(re.findall(r"(?<!\\)\|", line)) if line.startswith("|") else 0
        assert not width or not cells or cells == width, line
        width = cells


def test_sequences_without_scene_facts_are_not_counted_as_evaluated(tmp_path):
    (tmp_path / "s").mkdir()
    (tmp_path / "b").mkdir()
    s, big = real_store(tmp_path / "s", recs=2, frames=2), real_store(tmp_path / "b", recs=22, frames=2)
    for name in ("wide", "wide2"):  # the model ran on 22 sequences, the store has 2
        r = app.add_run(store=s["store"], reader="synthetic", data=big["store"], reader_options=["seed=5" if name == "wide" else "seed=6"], run_name=name)
        assert app.match(store=s["store"], run=r.result["run_id"]).exit_code in (0, 1)
    data, _ = collect(s["store"], run="wide", baseline="wide2")
    c, text = data["coverage"], render(data)
    assert (c["recordings_run"], c["recordings_evaluated"], c["recordings_no_facts"], c["recordings_dataset"]) == (22, 2, 20, 2)
    assert "2 evaluated of 2 in the dataset" in text and "Only 2 sequences." in text and "also ran on 20 sequences without scene facts" in text
    assert data["compare"]["recordings"] == 2 and "what both evaluated: 2 sequences" in text
    lost = {**data, "coverage": {**c, "recordings_dataset": 5}}
    assert any("3 sequences of the dataset are not in this evaluation" in x for x in shape.limits(lost))


def test_the_score_limit_of_the_comparison_is_said_when_it_is_another_one(tmp_path):
    s = real_store(tmp_path, recs=2, frames=4, **TWO)
    high = tmp_path / "high.toml"
    high.write_text(RULES_TOML.replace("score_min = 0.3", "score_min = 0.85"), encoding="utf-8")
    same, _ = collect(s["store"], run="B")
    assert same["compare"]["limits"]["same_as_page"] and "Sections 1 to 4 use the limit" not in render(same)
    assert app.match(store=s["store"], run=s["run_ids"][1], rules_file=str(high)).exit_code == 0
    data, _ = collect(s["store"], run="B")
    text = render(data)
    assert data["rules"]["score_limit"] == 0.85 and data["compare"]["limits"] == {"score_limit": 0.3, "score_by_class": {}, "same_as_page": False}
    assert data["compare"]["kinds"][0]["all"]["recall"]["this"] != data["metrics"][0]["all"]["recall"]["value"]
    assert "at least 0.3, the limit of A. Sections 1 to 4 use the limit of B: 0.85" in text and "score limit of A: 0.3 instead of 0.85" in text


def test_labels_the_model_does_not_support_are_named(tmp_path):
    s = real_store(tmp_path, recs=2, frames=3)  # labels at 15, 20, 30 and 60 m in front
    r = app.add_run(store=s["store"], reader="synthetic", data=s["store"], reader_options=["seed=3"], limits=["range_x_max_m=25"], run_name="near")
    assert app.match(store=s["store"], run=r.result["run_id"]).exit_code == 0
    data, _ = collect(s["store"], run="near", baseline="none")
    assert data["coverage"]["labels_not_supported"] == 12 and data["metrics"][0]["all"]["labels"] == 12  # each label once, although every rule has a row of it
    text = render(data)
    assert "12 objects outside the range or the classes of the model" in text and "recall is not over all labelled objects" in text
    assert "Not counted" not in render(collect(s["store"], run="A", baseline="none")[0])


def _blocks(kinds: dict[str, str | None], empty: str | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cases = [case(r, 1, label={"class": "PassengerCar"}, box={"score": 0.8}) for r in kinds if r != empty]
    run = hand_run(cases + ([case(empty, 1, box={"score": 0.1})] if empty else []), recordings={r: {"kind": k} for r, k in kinds.items()})
    res = engine.compute("hand", opened=[run], by="class", detail=True)
    return shape.metric_blocks(res), res["label_kinds"]


def test_the_label_kind_comes_from_the_counted_labels_and_unknown_is_said():
    from sensor_state.report.render import block_words

    blocks, kinds = _blocks({"r1": "auto", "r2": "auto", "r3": None})
    assert kinds == [{"kind": "auto", "labels": 2}, {"kind": None, "labels": 1}]
    assert blocks[0]["label_kind"] is None and block_words(blocks[0]) == "labels (2 automatic, 1 of unknown kind)"
    blocks, kinds = _blocks({"r1": "auto", "r2": "auto", "r3": "manual"}, empty="r3")  # a manual sequence without an object
    assert kinds == [{"kind": "auto", "labels": 2}] and blocks[0]["label_kind"] == "auto" and block_words(blocks[0]) == "automatic labels"
    blocks, kinds = _blocks({"r1": "auto", "r2": "auto", "r3": "manual"})
    assert [(b["label_kind"], block_words(b)) for b in blocks] == [("auto", "automatic labels"), ("manual", "manual labels")]


def test_what_the_label_kinds_mean_is_in_the_last_section(small):
    data, _ = collect(small["store"], run="A", baseline="none")
    data["metrics"][0]["label_kind"], data["label_kinds"] = None, [{"kind": "auto", "labels": 24}, {"kind": None, "labels": 12}]
    data["weak"]["label_kind"] = data["why"]["label_kind"] = None
    said = " ".join(shape.limits(data))
    assert "For 12 objects it is not known whether the label is manual or automatic." in said and "Sections 3 and 4 use" not in said and "All labels are automatic" not in said
    assert render(data).count("From the labels (24 automatic, 12 of unknown kind).") == 2  # the sections 3 and 4 count what section 2 counts
    data["metrics"][0]["label_kind"], data["label_kinds"] = "auto", [{"kind": "auto", "labels": 24}]
    assert "All labels are automatic" in " ".join(shape.limits(data))


def test_mean_ap_names_the_classes_it_leaves_out():
    from sensor_state.report.render import _left_out

    cases = [case(f"r{i}", 1, label={"class": "PassengerCar"}, box={"score": 0.8}) for i in range(20)] + [case("r1", 2, label={"class": "Pedestrian"})]
    block = shape.metric_blocks(engine.compute("hand", opened=[hand_run(cases)], by="class", detail=True))[0]
    assert block["ap_map"] is not None and _left_out(block) == f", without {shape.class_title('Pedestrian')} (fewer than 20 objects)"
    assert _left_out({**block, "ap_without": []}) == ""


def test_two_models_without_a_common_frame_are_not_compared_and_nothing_is_wrong(small, monkeypatch):
    module = sys.modules[collect.__module__]
    monkeypatch.setattr(module, "_evaluated", lambda run: {f"{run.run_name}-frame": "r"})
    data, problems = collect(small["store"], run="B")
    assert not problems and "Not compared: the two models evaluated no common frame." in render(data)


def test_the_rows_are_read_once_per_run_and_distance(small, monkeypatch):
    calls: list[tuple[int, str]] = []
    real = Run.fetch_rows
    monkeypatch.setattr(Run, "fetch_rows", lambda self, rule, *a, **k: (calls.append((self.index, rule)), real(self, rule, *a, **k))[1])
    data, problems = collect(small["store"], run="B")
    assert not problems and data["compare"]["kinds"][0]["classes"] and data["metrics"][0]["distance"]
    assert len(calls) == 4 + 2  # this run at 0.5, 1, 2 and 4 m for AP; the pair at 2 m; not once more per class


def test_a_page_is_written_when_the_time_is_over_during_the_comparison(small, tmp_path, monkeypatch):
    over: list[int] = []
    monkeypatch.setattr(Deadline, "passed", lambda self: bool(over))
    real = engine.compute

    def compute(*a, **k):
        if len(k["opened"]) == 2:
            over.append(1)
            raise RuntimeError("INTERRUPT Error: Interrupted!")
        return real(*a, **k)

    monkeypatch.setattr(engine, "compute", compute)
    r = app.report(store=small["store"], run="B", out=str(tmp_path / "r.html"), timeout_s=600)
    text = (tmp_path / "r.html").read_text(encoding="utf-8")
    assert r.exit_code == 1 and [p.where for p in r.problems] == ["comparison"] and "Not compared: not enough time (limit 600 s)" in text and "By distance" in text


def test_the_parts_of_the_night_are_on_the_page_even_without_time_for_the_rest(small, tmp_path):
    for name in ("weakspots", "why"):
        assert cli.main([name, "--store", small["store"], "--run", "B", "--result-file", str(tmp_path / f"{name}.json")]) == 0
    r = app.report(store=small["store"], run="B", out=str(tmp_path / "r.html"), weakspots_file=str(tmp_path / "weakspots.json"), why_file=str(tmp_path / "why.json"), timeout_s=1e-6)
    assert [p.where for p in r.problems] == ["metrics", "comparison"] and "calculated again" not in (tmp_path / "r.html").read_text(encoding="utf-8")


def test_the_deadline_stops_a_query_that_starts_after_it():
    run = hand_run([case(label={})])
    with Deadline(0.05) as d:
        d.watch(run)
        while not d.passed():
            time.sleep(0.01)
        with pytest.raises(Exception, match=r"(?i)interrupt"):
            run.con.execute("SELECT sum(a.range * b.range) FROM range(10000000) a, range(10000000) b").fetchall()
        with pytest.raises(OutOfTime):
            d.check()
    with Deadline(0) as none:
        none.check()
