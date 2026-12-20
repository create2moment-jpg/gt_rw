"""AEB review clip (aeb/clip.py, clip_player.py, review.py): built from the bundle's windowed camera images, self-contained,
escaped, synchronised data, never written into the bundle, isolated failures. Synthetic runs only (procedural images)."""
from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path

import aeb_scenarios as AS
import pytest
from gtdebug_backend.aeb import clip as CP
from gtdebug_backend.aeb import clip_player as PL
from gtdebug_backend.aeb import expectations as EX
from gtdebug_backend.aeb import overlay as OV
from gtdebug_backend.aeb import params as PM
from gtdebug_backend.aeb import report as RP
from gtdebug_backend.aeb import review as RV
from gtdebug_backend.aeb import review_store as RS
from gtdebug_backend.store import Run, Store

DEF = PM.load_profile("default")

def _rt(path):
    return Path(path).read_text(encoding="utf-8")


def _rb(path):
    return Path(path).read_bytes()


@pytest.fixture(scope="module")
def runs(tmp_path_factory) -> str:
    d = str(tmp_path_factory.mktemp("clip_runs"))
    AS.generate(os.path.join(d, "aeb_lead"), "stationary_lead", images=True)
    AS.generate(os.path.join(d, "aeb_noimg"), "stationary_lead", images=False)
    return d


def _setup(runs: str, name: str):
    run = Store(runs).get(name)
    rep = RP.run_report(run, DEF, run_setting=EX.Expectation("none", None, None, source="run"))
    ev = rep["sequences"][0]["events"][0]
    return run, rep, ev, OV.simulate(run, "seq_0001", DEF)


def _data(html: str) -> dict:
    m = re.search(r'<script id="clip-data" type="application/json">(.*?)</script>', html, re.S)
    assert m
    return json.loads(m.group(1))


def test_clip_is_one_self_contained_file_with_synchronised_data(runs, tmp_path):
    run, _rep, ev, sim = _setup(runs, "aeb_lead")
    r = CP.write_clip(run, sim, DEF, ev, str(tmp_path / "clips"))
    html = _rt(r["clip"])
    assert "Content-Security-Policy" in html and "default-src 'none'" in html
    assert "connect-src" not in html and "frame-src" not in html           # nothing re-allows the network: also holds when opened in a tab (no sandbox)
    assert not re.search(r"(src|href)=[\"']https?:", html)                      # no external asset
    assert "innerHTML" not in html and "eval(" not in html
    d = _data(html)
    assert d["label"] == "surrogate AEB (gtdebug), not the production AEB"
    frs = d["frames"]
    assert len(frs) == r["frames"] and 25 <= len(frs) <= 70                      # 2.7 s before + the post window at about 10 fps, thinned from 15 Hz
    assert [f["i"] for f in frs] == sorted(f["i"] for f in frs)
    assert d["peak_index"] in [f["i"] for f in frs]
    assert frs[0]["t"] == pytest.approx(-ev["t_start_s"], abs=0.01) and frs[-1]["t"] >= 0.5   # the event starts 2.7 s into the run: the clip starts with it
    assert all(len(f["obj"]) >= 0 and f["stage"] in ("none", "fcw", "partial", "full") for f in frs)
    # every frame has its own image, embedded as a data URI (the bytes of the bundle's file)
    assert all(f["img"] >= 0 for f in frs) and len(d["images"]) == len(frs)
    assert all(u.startswith("data:image/png;base64,") for u in d["images"])
    raw = base64.b64decode(d["images"][frs[0]["img"]].split(",", 1)[1])
    first = run.frame("seq_0001", frs[0]["i"])["cameras"][0]["image"]
    assert raw == _rb(os.path.join(run.path, first))
    # the signals and the target match the simulation at the peak
    pk = next(f for f in frs if f["i"] == d["peak_index"])
    k = sim.by_index[d["peak_index"]]
    assert pk["ego"]["v"] == pytest.approx(sim.si.frames[k].ego.speed_m_s, abs=0.01)
    assert pk["stage"] == sim.res.decisions[k].stage and pk["tgt"] and pk["tgt"]["closing"] == pytest.approx(15.0, abs=0.1)
    assert any(o["tgt"] for o in pk["obj"]) and pk["cor"] and pk["path"] and pk["past"]
    assert r["props"]["target_class"] == "car" and r["props"]["ego_speed_m_s"] == pytest.approx(15.0, abs=0.1)
    assert os.path.isfile(r["thumb"]) and r["thumb"].endswith(".png")
    assert not any(n.endswith(".tmp") for n in os.listdir(r["dir"]))


def test_rebuilding_gives_identical_files(runs, tmp_path):
    run, _rep, ev, sim = _setup(runs, "aeb_lead")
    a = CP.write_clip(run, sim, DEF, ev, str(tmp_path / "a"))
    b = CP.write_clip(run, sim, DEF, ev, str(tmp_path / "b"))
    assert _rb(a["clip"]) == _rb(b["clip"])


def test_clip_options_thin_and_cap(runs, tmp_path):
    run, _rep, ev, sim = _setup(runs, "aeb_lead")
    r = CP.write_clip(run, sim, DEF, ev, str(tmp_path), CP.ClipOptions(pre_s=1.0, post_s=0.5, fps=5.0, max_frames=6))
    assert r["frames"] <= 6
    d = json.loads(_rt(os.path.join(r["dir"], "clip.json")))
    assert "images" not in d and d["fps"] == 5.0 and d["peak_index"] in [f["i"] for f in d["frames"]]


def test_without_images_the_clip_is_bev_only_and_says_so(runs, tmp_path):
    run, _rep, ev, sim = _setup(runs, "aeb_noimg")
    r = CP.write_clip(run, sim, DEF, ev, str(tmp_path))
    d = _data(_rt(r["clip"]))
    assert d["images"] == [] and all(f["img"] == -1 for f in d["frames"])
    assert r["thumb"] == "" and any("no camera image" in n for n in r["notes"])


def test_oversized_images_are_not_embedded(runs, tmp_path):
    run, _rep, ev, sim = _setup(runs, "aeb_lead")
    r = CP.write_clip(run, sim, DEF, ev, str(tmp_path), CP.ClipOptions(max_image_bytes=10))
    assert r["notes"] and "max_image_bytes" in r["notes"][0]
    assert _data(_rt(r["clip"]))["images"] == []


def test_refuses_to_write_inside_the_bundle(runs):
    run, _rep, ev, sim = _setup(runs, "aeb_lead")
    with pytest.raises(ValueError, match="run bundle"):
        CP.write_clip(run, sim, DEF, ev, os.path.join(run.path, "clips"))


def test_image_path_traversal_in_a_frame_is_not_followed(runs, tmp_path):
    run, _rep, ev, _sim = _setup(runs, "aeb_lead")
    idx = ev["peak_index"]
    fr = run.frame("seq_0001", idx)
    secret = tmp_path / "secret.png"
    secret.write_bytes(b"\x89PNG-secret")
    fr["cameras"][0]["image"] = "../" * 12 + str(secret).replace("\\", "/").lstrip("/")
    assert CP._camera_image(run, "seq_0001", idx, "auto", 10**6) is None


def test_hostile_text_cannot_leave_the_script_element():
    nasty = "</script><img src=x onerror=alert(1)> &    "
    html = PL.render_html({"label": nasty, "run": nasty, "seq": "s", "event_id": "e", "peak_stage": "fcw", "triage": nasty,
                           "notes": [nasty], "images": [], "frames": [], "peak_index": 0, "ego_len": 4.7, "ego_wid": 2.0, "ego_front": 3.65})
    body = html.split('<script id="clip-data" type="application/json">', 1)[1].split("</script>", 1)[0]
    assert "<" not in body and ">" not in body and "&" not in body and " " not in body and " " not in body
    assert json.loads(body)["label"] == nasty                                  # and it round-trips
    assert html.count("</script>") == 2 and "<img src=x" not in html


def test_event_dir_is_a_safe_file_name():
    d = CP.event_dir("abcd1234", "seq/../0001:40 ?*")
    assert re.fullmatch(r"[A-Za-z0-9_.-]+", d) and ".." not in d.replace("_.._", "") and len(d) <= 120


def test_ingest_writes_clips_and_rows_and_isolates_a_failing_clip(runs, tmp_path, monkeypatch):
    run, rep, _ev, _sim = _setup(runs, "aeb_lead")
    real = CP.write_clip
    calls = {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("disk full")
        return real(*a, **k)

    # a second event so one clip can fail while the other works
    rep["sequences"][0]["events"].append({**rep["sequences"][0]["events"][0], "event_id": "seq_0001:99"})
    monkeypatch.setattr(CP, "write_clip", flaky)
    with RS.open_store(str(tmp_path / "r.sqlite")) as st:
        out = RV.ingest_run(run, DEF, rep, st, str(tmp_path / "clips"), batch="b1", night="2026-01-01", recording="rec")
        assert out["events"] == 2 and out["clips"] == 1 and "disk full" in out["clip_errors"][0]["error"]
        rows = st.query({"batch": "b1"})["rows"]
        assert sorted(bool(r["clip_path"]) for r in rows) == [False, True]
        ok = next(r for r in rows if r["clip_path"])
        assert ok["clip_path"].endswith("clip.html") and not os.path.isabs(ok["clip_path"]) and ok["thumb_path"]
        assert ok["night"] == "2026-01-01" and ok["recording"] == "rec" and ok["target_class"] == "car"
        rec = st.recordings("b1")[0]
        assert rec["status"] == "done" and rec["known_negative"] == 1 and rec["events"] == 2 and rec["hours"] > 0


def test_a_partial_report_touches_neither_other_sequences_nor_the_exposure(runs, tmp_path):
    from types import SimpleNamespace
    from typing import cast
    _run, rep, _ev, _sim = _setup(runs, "aeb_lead")
    seq = rep["sequences"][0]["seq"]
    two = cast(Run, SimpleNamespace(seq_frames={seq: [], "seq_other": []}))                          # the run has a second sequence this report does not cover
    other_row = {"batch": "b1", "night": "n", "run": rep["run"]["id"], "recording": "rec", "seq": "seq_other", "event_id": "seq_other:1",
                 "profile": DEF.name, "profile_key8": DEF.key8(), "t_start_s": 1.0}
    with RS.open_store(str(tmp_path / "r.sqlite")) as st:
        key = st.upsert_event(other_row)
        st.set_review(key, "real", "keep")
        st.upsert_recording({"batch": "b1", "night": "n", "recording": "rec", "run": rep["run"]["id"], "status": "done", "hours": 5.0, "km": 100.0,
                             "known_negative": 1, "profile_key8": DEF.key8()})
        out = RV.ingest_run(two, DEF, rep, st, str(tmp_path / "clips"), batch="b1", night="n", recording="rec", clips=False)
        assert out["partial"] is True and out["marked_stale"] == 0
        row = st.event(key)
        assert row is not None and row["stale"] == 0 and row["verdict"] == "real"       # the other sequence is untouched
        assert st.recordings("b1")[0]["hours"] == 5.0                                   # exposure did not shrink to the covered sequence
        gone = {**rep, "sequences": [{**rep["sequences"][0], "events": []}]}
        out = RV.ingest_run(two, DEF, gone, st, str(tmp_path / "clips"), batch="b1", night="n", recording="rec", clips=False)
        assert out["removed_stale"] == 1 and (kept := st.event(key)) is not None and kept["stale"] == 0                # unreviewed events of the covered sequence only


def test_a_re_report_with_fewer_events_removes_the_stale_one_and_keeps_the_verdict(runs, tmp_path):
    run, rep, _ev, _sim = _setup(runs, "aeb_lead")
    rep["sequences"][0]["events"].append({**rep["sequences"][0]["events"][0], "event_id": "seq_0001:99"})
    with RS.open_store(str(tmp_path / "r.sqlite")) as st:
        RV.ingest_run(run, DEF, rep, st, str(tmp_path / "clips"), batch="b1", night="2026-01-01", recording="rec", clips=False)
        keep = next(r["ukey"] for r in st.query()["rows"] if r["event_id"] != "seq_0001:99")
        st.set_review(keep, "real", "mine")
        rep["sequences"][0]["events"].pop()                                       # the next report no longer finds the second event
        out = RV.ingest_run(run, DEF, rep, st, str(tmp_path / "clips"), batch="b1", night="2026-01-01", recording="rec", clips=False)
        assert out["removed_stale"] == 1 and out["marked_stale"] == 0 and out["partial"] is False
        rows = st.query()["rows"]
        assert [r["event_id"] for r in rows] == [next(e["event_id"] for e in rep["sequences"][0]["events"])]
        assert rows[0]["verdict"] == "real" and rows[0]["note"] == "mine"


# ------------------------------------------------------------------ opt-in sanity clips (sequences without an activation)
def test_sanity_clips_cover_only_quiet_sequences_unless_all_and_stay_out_of_the_store(runs, tmp_path):
    AS.generate(os.path.join(runs, "aeb_clean"), "known_negative_clean", images=True)
    run = Store(runs).get("aeb_clean")
    rep = RP.run_report(run, DEF, run_setting=EX.Expectation("none", None, None, source="run"))
    assert not any(q["events"] for q in rep["sequences"])                     # a clean drive: the surrogate never activates
    root = str(tmp_path / "clips")
    got = CP.write_sanity_clips(run, DEF, rep, root)
    assert got["errors"] == [] and len(got["clips"]) == len(rep["sequences"])
    c = got["clips"][0]
    assert os.path.basename(os.path.dirname(c["clip"])) == f"{DEF.key8()}_sanity_{c['seq']}" and c["frames"] > 0
    data = _data(_rt(c["clip"]))
    assert data["event_id"] == "sanity:" + c["seq"] and data["triage"].startswith("sanity check, no activation")
    assert not os.path.exists(os.path.join(str(tmp_path), "review.sqlite"))
    lead, rep2, _ev, _sim = _setup(runs, "aeb_lead")                            # an activated sequence: skipped unless every=True
    assert CP.write_sanity_clips(lead, DEF, rep2, root)["clips"] == []
    assert len(CP.write_sanity_clips(lead, DEF, rep2, root, every=True)["clips"]) == len(rep2["sequences"])


def test_sanity_event_picks_the_lowest_ttc_else_the_middle(runs):
    _run, _rep, _ev, sim = _setup(runs, "aeb_lead")
    ev = CP.sanity_event(sim)
    ttcs = [d.ttc_s for d in sim.res.decisions if d.ttc_s is not None]
    assert ev is not None and ev["min_ttc_s"] == min(ttcs) and "lowest TTC" in ev["triage"]
    empty = OV.Simulated("s", sim.si, type(sim.res)("s"), {})
    assert CP.sanity_event(empty) is None
