"""perfkit (stdlib leaf): summarize, classify, actions, merge (with a failed part), render, load_raw."""
from __future__ import annotations

import json
import re
from pathlib import Path

from perfkit import report
from perfkit.actions import actions
from perfkit.classify import classify
from perfkit.merge import merge
from perfkit.raw import load_raw
from perfkit.render import console_lines, render_html, render_md
from perfkit.summary import summarize


def write_raw(pdir: Path, forwards: list[dict], *, phases=(), counters=None, state="finished", wall_ms=None,
              part=None, run_id="r1", env=None) -> Path:
    """A raw profile as the capture writes it: each forward is {stage: ms}; its wall is their sum."""
    pdir.mkdir(parents=True, exist_ok=True)
    recs = []
    for i, ms in enumerate(forwards):
        recs.append({"t": "f", "ts_ns": i, "i": i, "slots": 1, "ms": ms, "wall_ms": sum(ms.values()),
                     "io": [3, 1000, 1.0, 0]})
    for name, ms in phases:
        recs.append({"t": "p", "ts_ns": 0, "name": name, "ms": ms, "tags": {}})
    for k, n in (counters or {}).items():
        recs.append({"t": "c", "ts_ns": 0, "k": k, "n": n})
    (pdir / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    total = sum(sum(m.values()) for m in forwards) + sum(ms for _n, ms in phases)
    meta = {"schema": "gtdebug.perf.raw", "schema_version": "1.0.0", "run_id": run_id, "part": part, "mode": "L0",
            "origin": "cli", "state": state, "warmup_forwards": 1,
            "wall_ms": wall_ms if wall_ms is not None else total, "env": env or {}}
    (pdir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return pdir


def fake_summary(shares: dict[str, float], env=None) -> dict:
    return {"stages": {k: {"share": v, "total_ms": v * 1000, "steady_ms": v * 1000, "wall_share": v}
                       for k, v in shares.items()}, "env": env or {}, "io": {}}


def test_summarize_stats_phases_counters_closure(tmp_path):
    fw = [{"data": 10.0, "forward": 100.0, "sink": 20.0}] * 5
    p = write_raw(tmp_path / "profile", fw, phases=[("model_build", 500.0)], counters={"frames.read": 7},
                  wall_ms=1000.0)
    s = summarize(load_raw(p))
    assert s["frames"] == 5 and s["steady_frames"] == 4 and s["warmup"] == 1
    st = s["stages"]
    assert st["forward"]["p50_ms"] == 100.0 and abs(st["forward"]["share"] - 100 / 130) < 1e-9
    assert s["phases"][0]["name"] == "model_build" and s["counters"] == {"frames.read": 7.0}
    # attributed = 500 + 5 * 130 = 1150 > wall 1000 is impossible in a real run; here we only check the arithmetic
    assert s["closure"]["attributed_ms"] == 1150.0 and s["closure"]["pct"] == 115.0
    assert s["io"]["files"] == 15


def test_load_raw_skips_a_truncated_last_line(tmp_path):
    p = write_raw(tmp_path / "profile", [{"forward": 5.0}] * 3)
    with open(p / "records.jsonl", "a", encoding="utf-8") as fh:
        fh.write('{"t":"f","i":3,"ms":{"for')   # a crashed writer
    s = summarize(load_raw(tmp_path))   # accepts the run folder too
    assert s["frames"] == 3 and any("undecodable" in n for n in s["notes"])


def test_classify_write_beats_data_when_both_reach_threshold():
    v = classify(fake_summary({"data": 0.40, "sink": 0.45, "forward": 0.15}))
    assert v["class"] == "write" and v["runners_up"][0]["class"] == "data"


def test_classify_forward_dominated_l0_is_undetermined():
    v = classify(fake_summary({"forward": 0.7, "decode": 0.05, "data": 0.1, "sink": 0.15}))
    assert v["class"] == "forward_undetermined" and v["confidence"] == "low" and "L1" in v["detail"]


def test_classify_balanced_lists_top_three_and_never_gpu_or_sync():
    v = classify(fake_summary({"data": 0.2, "sink": 0.2, "forward": 0.3, "extract": 0.1, "cameras": 0.1, "explain": 0.05}))
    assert v["class"] == "balanced" and len(v["top_shares"]) == 3
    for shares in ({"forward": 0.9}, {"data": 0.9}, {"sink": 0.9}, {"cameras": 0.9}):
        assert classify(fake_summary(shares))["class"] not in ("gpu", "sync")


def test_classify_write_detail_flags_manifest_growth_and_retries():
    s = fake_summary({"sink": 0.2, "manifest_flush": 0.3})
    s["io"] = {"retries": 4}
    v = classify(s)
    assert v["class"] == "write" and "manifest_flush" in v["detail"] and "4 replace retries" in v["detail"]


def test_actions_rank_by_share_and_name_file_function(tmp_path):
    fw = [{"data": 5.0, "forward": 20.0, "sink": 200.0}] * 4
    s = summarize(load_raw(write_raw(tmp_path / "profile", fw)))
    acts = actions(s, classify(s))
    assert acts[0]["name"] == "sink" and "bundle_writer.py:_atomic_write_bytes" in acts[0]["where"]
    assert acts[0]["headroom_x"] > 1


def test_merge_weights_by_frames_and_lists_a_failed_part(tmp_path):
    a = write_raw(tmp_path / "a", [{"forward": 10.0}] * 5, part="p0")       # steady 4 x 10 ms
    b = write_raw(tmp_path / "b", [{"forward": 40.0}] * 2, part="p1")       # steady 1 x 40 ms
    dead = tmp_path / "c"
    dead.mkdir()
    (dead / "meta.json").write_text(json.dumps({"part": "p2", "state": "failed"}), encoding="utf-8")
    sums = [summarize(load_raw(a)), summarize(load_raw(b)), summarize(load_raw(dead))]
    m = merge(sums, {"run_id": "merged", "wall_ms": 1234.0})
    assert m["frames"] == 7 and m["run_id"] == "merged" and m["elapsed_ms"] == 1234.0
    assert abs(m["stages"]["forward"]["mean_ms"] - (4 * 10 + 1 * 40) / 5) < 1e-9
    assert [p["state"] for p in m["parts"]] == ["finished", "finished", "failed"]
    assert m["incomplete"] and any("p2" in n for n in m["notes"]) and any("contended" in n for n in m["notes"])


def test_load_raw_of_a_parallel_run_and_report_build(tmp_path):
    prof = tmp_path / "run" / "profile"
    write_raw(prof / "parts" / "p0", [{"data": 50.0, "forward": 5.0}] * 4, part="p0")
    write_raw(prof / "parts" / "p1", [{"data": 50.0, "forward": 5.0}] * 4, part="p1")
    (prof / "parts" / "p2").mkdir()
    (prof / "parts" / "p2" / "meta.json").write_text(json.dumps({"part": "p2", "state": "failed"}), encoding="utf-8")
    (prof / "meta.json").write_text(json.dumps({"run_id": "par", "state": "finished", "wall_ms": 900.0}), encoding="utf-8")
    s = report.build(tmp_path / "run")
    assert s["frames"] == 8 and len(s["parts"]) == 3 and s["verdict"]["class"] == "data"
    for name in ("summary.json", "report.md", "report.html"):
        assert (prof / name).is_file()


def test_html_report_is_self_contained_and_escapes(tmp_path):
    fw = [{"data": 5.0, "forward": 20.0, "sink": 200.0}] * 4
    s = summarize(load_raw(write_raw(tmp_path / "profile", fw)))
    s["verdict"] = classify(s)
    s["actions"] = actions(s, s["verdict"])
    page = render_html(s)
    assert "<svg" in page and "<style>" in page
    assert not re.search(r"https?://|//cdn|<script|<link|<img|src=|href=|@import|url\(", page)
    s["run_id"] = "<script>alert(1)</script>"   # a hostile run id is escaped, never markup
    assert "<script" not in render_html(s) and "&lt;script&gt;" in render_html(s)
    md = render_md(s)
    assert "Where to optimise" in md and "sink" in md


def test_console_lines_are_short_and_show_verdict_closure_and_actions(tmp_path):
    fw = [{"data": 5.0, "forward": 20.0, "sink": 200.0}] * 4
    s = summarize(load_raw(write_raw(tmp_path / "profile", fw)))
    s["verdict"] = classify(s)
    s["actions"] = actions(s, s["verdict"])
    lines = console_lines(s)
    assert 3 <= len(lines) <= 8 and "verdict: write" in lines[0]
    assert any("closure" in x for x in lines) and any("bundle_writer.py" in x for x in lines)


def test_a_single_candidate_with_a_close_larger_non_candidate_is_not_high():
    v = classify(fake_summary({"data": 0.36, "forward": 0.45, "sink": 0.19}))
    assert v["class"] == "data" and v["confidence"] != "high" and "forward_undetermined is close" in v["detail"]
    assert classify(fake_summary({"data": 0.7, "forward": 0.1, "sink": 0.2}))["confidence"] == "high"
