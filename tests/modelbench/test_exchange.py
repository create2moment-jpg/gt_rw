"""The gtbench.predictions format: round trip and every error."""
import json

import pytest
from gtdebug_backend.modelbench import BenchError, exchange
from gtdebug_backend.modelbench.exchange import (
    Detection,
    PredictionFrame,
    check_against,
    make_header,
    read_predictions,
    write_predictions,
)

CLASSES = ["car", "truck"]
TIMES = {("s1", 0): 100, ("s1", 1): 200}


def box(**changes):
    d = {"cls_name": "car", "score": 0.5, "center": [1.0, 2.0, 0.5], "size": [4.0, 2.0, 1.5], "yaw": 0.1}
    d.update(changes)
    return d


def line(index=0, ts=100, dets=None, seq="s1"):
    return {"seq_id": seq, "index": index, "timestamp_ns": ts, "detections": [box()] if dets is None else dets}


def write(tmp_path, *rows, header=None):
    path = tmp_path / "p.jsonl"
    rows = [make_header("m", "c") if header is None else header, *rows]
    path.write_text("".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows), encoding="utf-8")
    return path


def test_round_trip(tmp_path):
    frames = [PredictionFrame("s1", 1, 200, ()),
              PredictionFrame("s1", 0, 100, (Detection("car", 0.5, (1.0, 2.0, 0.5), (4.0, 2.0, 1.5), 0.1,
                                                       (1.0, -1.0), 7),))]
    path = tmp_path / "out" / "p.jsonl"
    write_predictions(path, make_header("m", "c", {"repo": "r"}), frames)
    loaded = read_predictions(path)
    assert loaded.header["producer"] == {"repo": "r", "commit": None, "checkpoint_sha256": None, "env_digest": None}
    assert loaded.frames == {f.key: f for f in frames}
    assert check_against(loaded, TIMES, CLASSES) == []


@pytest.mark.parametrize("det, message", [
    (box(score=1.5), "outside"),
    (box(score=-0.1), "outside"),
    (box(score="high"), "expected a number"),
    (box(size=[4.0, 0.0, 1.0]), "must be > 0"),
    (box(size=[4.0, -2.0, 1.0]), "must be > 0"),
    (box(center=[1.0, 2.0]), "expected 3 numbers"),
    (box(center=[float("nan"), 0.0, 0.0]), "non-finite"),
    (box(yaw=float("inf")), "non-finite"),
    (box(velocity=[float("nan"), 0.0]), "non-finite"),
    (box(velocity=[1.0]), "expected 2 numbers"),
    (box(track_id="a"), "integer"),
    (box(cls_name=3), "non-empty string"),
    ({"cls_name": "car"}, "missing"),
])
def test_detection_errors(tmp_path, det, message):
    with pytest.raises(BenchError, match=message):
        read_predictions(write(tmp_path, line(dets=[det])))


@pytest.mark.parametrize("header, message", [
    ({"schema": "other"}, "header"),
    ({**make_header("m", "c"), "version": "2.0.0"}, "not supported"),
    ({**make_header("m", "c"), "frame": "world"}, "ego_current"),
    ({**make_header("m", "c"), "producer": {}}, "producer"),
    ({**make_header("m", "c"), "model_id": ""}, "model_id"),
])
def test_header_errors(tmp_path, header, message):
    with pytest.raises(BenchError, match=message):
        read_predictions(write(tmp_path, line(), header=header))


def test_file_errors(tmp_path):
    with pytest.raises(BenchError, match="duplicate frame"):
        read_predictions(write(tmp_path, line(), line()))
    with pytest.raises(BenchError, match="invalid JSON"):
        read_predictions(write(tmp_path, "{not json"))
    with pytest.raises(BenchError, match="empty file"):
        (tmp_path / "empty.jsonl").write_text("", encoding="utf-8")
        read_predictions(tmp_path / "empty.jsonl")
    with pytest.raises(BenchError, match="cannot read"):
        read_predictions(tmp_path / "absent.jsonl")
    for bad in (line(index="0"), line(seq=""), {**line(), "detections": None}, line(ts=1.5), "[]"):
        with pytest.raises(BenchError):
            read_predictions(write(tmp_path, bad))


def test_checks_against_the_contract(tmp_path):
    def load(*rows):
        return read_predictions(write(tmp_path, *rows))

    with pytest.raises(BenchError, match="unknown class tram"):
        check_against(load(line(dets=[box(cls_name="tram")]), line(1, 200)), TIMES, CLASSES)
    with pytest.raises(BenchError, match="not in the contract"):
        check_against(load(line(5, 100)), TIMES, CLASSES)
    with pytest.raises(BenchError, match="differs from GT"):
        check_against(load(line(0, 101), line(1, 200)), TIMES, CLASSES)
    with pytest.raises(BenchError, match="no predictions line"):
        check_against(load(line()), TIMES, CLASSES)
    assert check_against(load(line()), TIMES, CLASSES, allow_partial=True) == [("s1", 1)]


@pytest.mark.parametrize("field", ["score", "yaw", "center"])
@pytest.mark.parametrize("digits", [400, 6000])
def test_huge_integers_are_an_error_not_a_traceback(tmp_path, field, digits):
    huge = "1" + "0" * digits
    value = f"[{huge}, 0, 0]" if field == "center" else huge
    det_json = json.dumps(box(**{field: "HUGE"})).replace('"HUGE"', value)
    row = json.dumps(line(dets=["DET"])).replace('"DET"', det_json)
    with pytest.raises(BenchError, match=r"too large|invalid JSON"):
        read_predictions(write(tmp_path, row))


def test_line_length_is_bounded(tmp_path, monkeypatch):
    path = write(tmp_path, line(), line(1, 200, dets=[box()] * 50))
    monkeypatch.setattr(exchange, "MAX_LINE_CHARS", 1000)
    with pytest.raises(BenchError, match=":3: line longer than 1000"):
        read_predictions(path)
    with pytest.raises(BenchError, match="invalid JSON"):
        read_predictions(write(tmp_path, "[" * 900))
