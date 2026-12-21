"""Frame-rate independence of the AEB surrogate and the input-quality block of its reports (coarse frames, ego sources)."""
from __future__ import annotations

import json
import os
import shutil

import aeb_helpers as H
import helpers  # (sys.path for backend/)
import pytest
from fixture_cache import fixture_runs
from gtdebug_backend.aeb import expectations as EX
from gtdebug_backend.aeb import params as PM
from gtdebug_backend.aeb import quality as Q
from gtdebug_backend.aeb import report as RP
from gtdebug_backend.aeb import review as RV
from gtdebug_backend.aeb import review_store as RS
from gtdebug_backend.aeb import runinput as RI
from gtdebug_backend.aeb import simulator as S
from gtdebug_backend.aeb.batch_report import batch_document
from gtdebug_backend.store import Store

DEF = PM.load_profile("default")


@pytest.fixture(scope="module")
def scen_dir() -> str:
    return fixture_runs({}, extra=H.build_scenarios, tag="aeb_scenarios_v1")


# ------------------------------------------------------------------------------------------------ persistence in seconds
def _lead(dt: float, n_s: float = 4.0, age_s: float | None = None):
    """An object that is a collision from the first frame (static, 12 m ahead of an ego at 15 m/s), sampled every ``dt`` s."""
    n = int(n_s / dt)
    return H.frames(n, lambda k, t: [H.obj(1, 12.0, 0.0, 0.0, age=10, age_s=age_s)], dt=dt)


@pytest.mark.parametrize("dt", [1 / 15, 0.1, 0.25, 0.5])
def test_persistence_confirms_after_min_confirm_s_at_any_frame_rate(dt):
    res = S.run_sequence(DEF, "s", _lead(dt))
    assert len(res.events) == 1
    t0 = res.events[0].t_start_s
    assert DEF.persistence.min_confirm_s - 1e-6 <= t0 <= DEF.persistence.min_confirm_s + dt + 1e-6     # the first frame at or after 0.2 s


def test_the_activation_decision_is_the_same_at_15_and_2_hz_within_one_frame():
    fast, slow = S.run_sequence(DEF, "s", H.approaching(120, 60.0)), None
    frames_2hz = H.approaching(120, 60.0)
    kept = [f for f in frames_2hz if abs((f.t_s / 0.5) - round(f.t_s / 0.5)) < 1e-6]            # the same motion sampled every 0.5 s
    assert len(kept) >= 8
    slow = S.run_sequence(DEF, "s", kept)
    assert len(fast.events) == len(slow.events) == 1
    assert abs(fast.events[0].t_start_s - slow.events[0].t_start_s) <= 0.5 + 1e-6                # within one (coarse) frame


def test_track_age_is_counted_in_seconds_not_frames():
    young = [H.obj(1, 12.0, 0.0, 0.0, age=50, age_s=0.1)]                                         # many frames, but only 0.1 s old
    res = S.run_sequence(DEF, "s", H.frames(30, lambda k, t: young, dt=0.01))
    assert not res.events and "persistence" in res.decisions[5].objects[0].reasons
    old = S.run_sequence(DEF, "s", H.frames(30, lambda k, t: [H.obj(1, 12.0, 0.0, 0.0, age=1, age_s=5.0)], dt=0.01))
    assert "persistence" not in old.decisions[25].objects[0].reasons


def test_the_frame_keys_of_the_old_profile_are_refused():
    d = DEF.to_dict()
    d["persistence"] = {"min_frames": 3, "min_track_age_frames": 3}
    with pytest.raises(PM.ParamError, match="min_frames"):
        PM.from_mapping(d)


# ------------------------------------------------------------------------------------------------ ego from rel_ego
def _rel(tx: float, dt: float) -> dict:
    T = [[1.0, 0.0, 0.0, tx], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    return {"rel_ego": {"curr_T_prev": T, "dt_s": dt, "source": "derived"}}


def test_the_first_frame_of_a_sequence_uses_the_next_frames_relative_motion():
    first, second = _rel(0.0, 0.0), _rel(-1.0, 0.1)            # the previous origin is 1 m behind: the ego drove 1 m in 0.1 s
    r0 = RI._ego_raw(first, None, second, 0.0, None, 0.1)
    assert r0 is not None and r0[3] == "rel_ego" and r0[0] == pytest.approx(10.0)
    assert RI._ego_raw(second, first, None, 0.1, 0.0, None) == (pytest.approx(10.0), pytest.approx(0.0), pytest.approx(0.0), "rel_ego")
    assert RI._ego_raw(first, None, None, 0.0, None, None) is None        # nothing to difference with: still "none"


# ------------------------------------------------------------------------------------------------ input quality
def _stretched(scen_dir: str, tmp_path, name: str, factor: int):
    """A copy of scenario ``name`` whose frame times are ``factor`` times further apart (a subsampled / coarse run)."""
    dst = tmp_path / "runs"
    shutil.copytree(os.path.join(scen_dir, f"aeb_{name}"), dst / f"aeb_{name}")
    for f in (dst / f"aeb_{name}" / "frames").rglob("*.json"):
        fr = json.loads(f.read_text(encoding="utf-8"))
        fr["timestamp_ns"] = int(fr["timestamp_ns"]) * factor
        f.write_text(json.dumps(fr), encoding="utf-8")
    return Store(str(dst)).get(f"aeb_{name}")


def test_a_coarse_run_is_flagged_and_kept_out_of_the_headline_rate(scen_dir, tmp_path):
    none = EX.parse_setting("none")
    run = _stretched(scen_dir, tmp_path, "known_negative_spray_ghost", 8)
    with helpers.standin_source_kinds():      # the data-source name of preprocessed datasets comes from an integration
        rep = RP.run_report(run, DEF, run_setting=none)
    q = rep["sequences"][0]
    assert q["coarse"] is True and q["median_dt_s"] > Q.COARSE_DT_S
    assert any(Q.COARSE_WARNING in w for w in q["warnings"])
    s = rep["summary"]
    assert s["known_negative"]["sequences"] == 0 and s["known_negative"]["hours"] == 0
    assert s["coarse"]["sequences"] == 1 and s["coarse"]["in_headline"] is False and s["coarse"]["hours"] > 0
    iq = rep["input_quality"]
    assert iq["coarse_sequences"] == 1 and iq["data_source"] == "preprocessed" and iq["median_dt_s"] == q["median_dt_s"]
    assert iq["ego_sources"] and isinstance(iq["radar_points"], bool) and any("coarse" in w for w in iq["warnings"])
    inc = RP.run_report(run, DEF, run_setting=none, include_coarse=True)
    assert inc["summary"]["known_negative"]["sequences"] == 1 and inc["summary"]["coarse"]["in_headline"] is True
    assert RP.report_key(inc) != RP.report_key(rep)
    md = RP.render_markdown(rep)
    assert "coarse (timing approximate)" in md and "## Input quality" in md


def test_a_regular_run_has_no_coarse_row_and_a_scene_run_is_named(scen_dir):
    run = Store(scen_dir).get("aeb_known_negative_spray_ghost")
    rep = RP.run_report(run, DEF, run_setting=EX.parse_setting("none"))
    assert rep["sequences"][0]["coarse"] is False and rep["summary"]["coarse"]["sequences"] == 0
    assert rep["summary"]["known_negative"]["sequences"] == 1
    assert not any("coarse" in w for w in rep["input_quality"]["warnings"])
    assert Q.data_source({"source": {"kind": "capture", "data": {"scenes": []}}}) == "scene"
    assert Q.data_source({"source": {"kind": "capture", "split": "TEST"}}, "preprocessed") == "preprocessed" and Q.data_source({}) == "dataset"


def test_a_preprocessed_dataset_run_with_relative_ego_only_is_warned():
    rows = [{"ego_sources": {"rel_ego": 10}, "median_dt_s": 0.0667, "coarse": False, "has_radar": True}]
    iq = Q.run_quality({}, rows, "preprocessed")
    assert any("relative ego only" in w for w in iq["warnings"]) and iq["radar_points"] is True
    assert not Q.run_quality({"source": {"data": {}}}, rows)["warnings"]            # a scene run is not a preprocessed-dataset run
    assert not Q.run_quality({}, [{**rows[0], "ego_sources": {"ego_motion": 10}}])["warnings"]


def test_coarse_recordings_get_their_own_row_in_the_nights_and_the_batch_report(tmp_path):
    with RS.open_store(str(tmp_path / "r.sqlite")) as st:
        base = {"batch": "b1", "night": "n1", "status": "done", "hours": 1.0, "km": 30.0, "known_negative": 1, "profile_key8": "abcd1234"}
        st.upsert_recording({**base, "recording": "fine", "run": "r1", "events": 1, "coarse": 0})
        st.upsert_recording({**base, "recording": "slow", "run": "r2", "events": 5, "coarse": 1})
        rows = st.per_night("abcd1234")
        assert [(r["coarse"], r["hours"], r["recordings"]) for r in rows] == [(False, 1.0, 1), (True, 1.0, 1)]
        assert len(st.per_night("abcd1234", include_coarse=True)) == 1
        assert st.per_night("abcd1234", include_coarse=True)[0]["hours"] == 2.0
        doc = batch_document(st, "b1")
        assert doc["known_negative_exposure"]["activations"] == 1 and doc["known_negative_exposure"]["hours"] == 1.0
        assert doc["coarse"]["recordings"] == 1 and doc["coarse"]["activations"] == 5 and doc["coarse"]["in_headline"] is False
        assert batch_document(st, "b1", include_coarse=True)["known_negative_exposure"]["activations"] == 6


def test_ingest_marks_a_recording_coarse(scen_dir, tmp_path):
    run = _stretched(scen_dir, tmp_path, "known_negative_spray_ghost", 8)
    rep = RP.run_report(run, DEF, run_setting=EX.parse_setting("none"))
    with RS.open_store(str(tmp_path / "r.sqlite")) as st:
        RV.ingest_run(run, DEF, rep, st, str(tmp_path / "clips"), batch="b", night="n", recording="rec", clips=False)
        assert st.recordings("b")[0]["coarse"] == 1


def test_a_v2_database_gets_the_coarse_column(tmp_path):
    import sqlite3
    p = str(tmp_path / "v2.sqlite")
    db = sqlite3.connect(p)
    for step in RS.MIGRATIONS[:2]:
        for stmt in filter(None, (x.strip() for x in step.split(";"))):
            db.execute(stmt)
    db.execute("PRAGMA user_version = 2")
    db.commit()
    db.close()
    with RS.open_store(p) as st:
        assert st.version() == RS.SCHEMA_VERSION
        assert "coarse" in [c[0] for c in st.db.execute("SELECT * FROM recordings").description]
