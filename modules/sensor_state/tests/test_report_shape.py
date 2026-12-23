"""The pure parts of the report: how a difference is read, what text may be on the page, which earlier answers may be used."""

from __future__ import annotations

from typing import Any

import pytest

from sensor_state.report import shape
from sensor_state.report.render import THIN, count, ratio, signed


@pytest.mark.parametrize(("low", "high", "word"), [(-0.01, 0.02, "no clear difference"), (0.0, 0.02, "no clear difference"), (-0.02, 0.0, "no clear difference"),
                                                   (0.001, 0.02, "higher"), (-0.02, -0.001, "lower"), (None, None, "no interval")])
def test_a_difference_is_read_from_its_interval_alone(low, high, word):
    assert shape.reading(low, high) == word


def test_text_loses_paths_ids_and_recording_keys():
    key = "0123456789abcdef" * 4
    text = shape.clean_message(f"match set 9446a1353d24: recording {key} in C:\\data\\x\\y.parquet and abc12345", [key])
    assert "9446" not in text and "abcdef" not in text and "\\" not in text and "abc12345" not in text and "sequence (id)" in text
    assert shape.clean("checkpoint model_b.ckpt") == "checkpoint model_b.ckpt"
    assert "drive_7" not in shape.clean_message("recording drive_7 has no labels", ["drive_7"])


def test_messages_that_name_recordings_or_repeat_the_page_are_left_out_and_letters_become_names():
    said = [{"level": "warning", "text": "2 recordings failed and are not in the numbers: recording secret"}, {"level": "note", "text": "boxes of A and 3 of B were left out"}]
    assert shape.notes_of(said, (), ("old", "new")) == [{"level": "note", "text": "boxes of old and 3 of new were left out"}]


def test_numbers_as_text():
    assert ratio(None) == "–" and ratio(0.9121) == "0.912" and ratio(0.0) == "0.000"
    assert count(None) == "–" and count(398120) == f"398{THIN}120"
    assert signed(-0.0211, True) == "−0.021" and signed(12.0, False) == "+12" and signed(0.0001, True) == "0.000" and signed(None, True) == "–"
    assert signed(-2700, False) == f"−2{THIN}700" and signed(10, False) == "+10" and signed(0, False) == "0"
    assert shape.band_title("80-inf") == "80 m and more" and shape.band_title("0-20") == "0 to 20 m" and shape.class_title("None") == "Class not known"


def _weak(**o: Any) -> dict[str, Any]:
    return {"kind": "weakspots", "runs": [{"match_set_id": "m"}], "settings": {"score": None, "distance_m": 2.0, "kind": "both", "label_kind": "auto", "top": 10},
            "sensor_set": {"name": "1v5r"}, **o}


def test_an_earlier_answer_is_used_only_for_the_same_run_and_rules():
    def ok(res: Any, label_kind: str | None = "auto", sensor_set: str = "1v5r") -> bool:
        kinds = [{"kind": label_kind, "labels": 9}, {"kind": "manual" if label_kind == "auto" else "auto", "labels": 2}]  # weakspots and why take the kind with most labels
        return shape.usable(res, "weakspots", "m", label_kinds=kinds, sensor_set=sensor_set, top=5)

    assert ok(_weak()) and not ok({}) and not ok(None)
    assert not ok(_weak(runs=[{"match_set_id": "other"}])) and not ok(_weak(runs=[{"match_set_id": "m"}, {"match_set_id": "n"}]))
    assert not ok(_weak(), label_kind="manual") and not ok(_weak(), sensor_set="all") and not ok(_weak(settings={**_weak()["settings"], "top": 3}))
    assert not ok(_weak(settings={**_weak()["settings"], "score": 0.5})) and not ok(_weak(kind="why"))
    mixed = [{"kind": "auto", "labels": 9}, {"kind": None, "labels": 2}]  # one known kind and unknown ones: all are counted together, and no kind is named
    both = _weak(settings={**_weak()["settings"], "label_kind": None})
    assert [shape.usable(x, "weakspots", "m", label_kinds=mixed, sensor_set="1v5r", top=5) for x in (_weak(), both)] == [False, True]


def test_only_the_listed_fields_of_a_weak_spot_reach_the_page():
    row = {"title": "Cars far away", "condition": "MARK1", "examples": [{"recording_key": "MARK2"}], "cost": 3.0, "cost_interval": None, "confirmed": None, "n": 40, "recordings": 4,
           "misses": 9, "recall": 0.5, "recall_similar": 0.9}
    res: dict[str, Any] = {**_weak(), "data": {"hint_only": True, "recordings": 4, "find_recordings": 4, "confirm_recordings": 0}, "misses": {"rows": [row] * 7}, "false": None}
    res["settings"]["min_recordings"] = 10
    got = shape.weak_part(res, 5)
    assert len(got["misses"]) == 5 and got["misses"][0]["mark"] == "hint" and "MARK" not in str(got)


@pytest.mark.parametrize("text", ['IO Error: No files found that match "D:/Max Muster/night store/objects/x.parquet"', "cannot open /data/Max Muster/night/x.parquet",
                                  "cannot open D:\\Max, Muster\\night store\\x.parquet", "'\\\\server\\Max Muster\\x.parquet' is gone",
                                  "read \\\\?\\D:\\Max Muster\\a b\\x.parquet"])
def test_a_folder_name_with_a_space_leaves_nothing(text):
    got = shape.clean_message(text)
    assert "x.parquet" in got and not any(x in got for x in ("Max", "Muster", "night", "store", "server", "/", "\\"))


def test_the_store_folder_is_replaced_in_both_forms_and_plain_text_stays():
    roots = ("D:\\My Data\\night store",)
    for text in ("--store D:/my data/night store --run x", "--store D:\\My Data\\night store --run x"):
        assert shape.clean_message(text, (), roots) == "--store (store) --run x"
    for plain in ("precision and/or recall", "AP over 0.5 / 1 / 2 m", "10 km/h, 3 / 4", "checkpoint a.ckpt"):
        assert shape.clean(plain) == plain


def test_a_false_box_spot_gives_the_share_of_its_own_half_and_the_definition_covers_distance():
    from sensor_state.report.render import _spot

    row = {"title": "Cars at night", "cost": 35.0, "cost_low": None, "cost_high": None, "mark": "confirmed", "n": 191, "recordings": 11, "events": 36, "of": 107, "rate": 0.336,
           "rate_similar": 0.01, "per_100_frames": 22.5}
    assert "36 false boxes of 107 boxes (34 %, similar boxes 1 %)" in _spot(row, False)
