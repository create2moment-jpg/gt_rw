"""``build --limit-recordings`` / ``--recordings`` (core/choose.py) and the DuckDB feature probe."""

from __future__ import annotations

from pathlib import Path

import pytest
from helpers import reader_of
from question_scenes import key, scene

import sensor_state
from sensor_state.core import choose
from sensor_state.core.errors import UsageError
from sensor_state.core.model import RecordingInfo, RecordingMetadata
from sensor_state.store import duckdb_compat


def infos(n: int) -> list[RecordingInfo]:
    return [RecordingInfo(f"{i:064x}", "manual", None) for i in range(1, n + 1)]


def meta_of(table: dict[str, tuple[str, str]]):
    return lambda k: RecordingMetadata({"road_type": [table[k][0]], "time_of_day": [table[k][1]]})


def test_the_choice_is_stable_and_does_not_depend_on_the_order():
    a, b = infos(30), list(reversed(infos(30)))
    assert {i.recording_key for i in choose.limit(a, 7)} == {i.recording_key for i in choose.limit(b, 7)}
    assert len(choose.limit(a, 7)) == 7 and len(choose.limit(a, 99)) == 30
    with pytest.raises(UsageError):
        choose.limit(a, 0)


def test_the_choice_mixes_road_type_and_time_of_day():
    rs = infos(40)
    table = {r.recording_key: (("highway", "Day") if n < 30 else ("urban", "Night")) for n, r in enumerate(rs)}
    got = choose.limit(rs, 4, meta_of(table))
    assert {table[g.recording_key] for g in got} == {("highway", "Day"), ("urban", "Night")}  # the small group is not left out
    assert choose.stratum(None) == "unknown" and choose.stratum(RecordingMetadata({})) == "?|?"


def test_a_recordings_file_has_one_key_per_line_with_comments():
    k1, k2 = f"{1:064x}", f"{2:064x}"
    assert choose.parse_keys(f"# my set\n{k1}\n\n{k2}  # second\n") == [k1, k2]
    for bad in ("", "# only a comment\n", "abc\n", f"{k1}\nnot-a-key\n"):
        with pytest.raises(UsageError):
            choose.parse_keys(bad)
    chosen, missing = choose.from_file(infos(3), [f"{2:064x}", f"{9:064x}"])
    assert [c.recording_key for c in chosen] == [f"{2:064x}"] and missing == 1


def test_build_takes_n_recordings_or_a_file(tmp_path: Path):
    scenes = [scene(i, frames=4) for i in range(5)]
    res = sensor_state.build(out=str(tmp_path / "a"), reader=reader_of(*scenes), limit_recordings=2)
    assert res.exit_code == 0 and res.result["chosen"]["limit"] == 2
    f = tmp_path / "keys.txt"
    f.write_text(f"{key(1)}\n{key(3)}\n{'f' * 64}\n", encoding="utf-8")
    res = sensor_state.build(out=str(tmp_path / "b"), reader=reader_of(*scenes), recordings_file=str(f))
    assert res.exit_code in (0, 1) and res.result["chosen"]["keys_not_in_dataset"] == 1
    assert sensor_state.build(out=str(tmp_path / "c"), reader=reader_of(*scenes), recordings_file=str(tmp_path / "none.txt")).exit_code == 2


def test_the_probe_names_each_feature_and_what_it_is_for():
    p = duckdb_compat.probe()
    assert set(p) == {"allowed_directories", "json_serialize_sql", "arrow_table"}
    assert all(v["needed_for"] and isinstance(v["ok"], bool) for v in p.values())
    assert all(v["ok"] for v in p.values())  # this environment has all three; an older duckdb says which one is missing in `doctor`


def test_doctor_reports_the_features_and_a_missing_one_is_a_problem(monkeypatch: pytest.MonkeyPatch):
    names = {c["check"] for c in sensor_state.doctor().result["checks"]}
    assert {"duckdb feature allowed_directories", "duckdb feature json_serialize_sql", "duckdb feature arrow_table"} <= names
    monkeypatch.setattr(duckdb_compat, "probe", lambda: {"allowed_directories": {"ok": False, "detail": "old duckdb", "needed_for": "metrics"}})
    res = sensor_state.doctor()
    bad = [c for c in res.result["checks"] if c["check"] == "duckdb feature allowed_directories"]
    assert bad and bad[0]["ok"] is False and "old duckdb" in bad[0]["detail"]


def test_arrow_table_works_with_each_spelling_of_the_api():
    class Old:
        def fetch_arrow_table(self):
            return "old"

    class Older:
        def arrow(self):
            return "older"

    assert duckdb_compat.arrow_table(Old()) == "old" and duckdb_compat.arrow_table(Older()) == "older"
