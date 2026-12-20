"""The L0 profiler driven like run_capture.main drives it (fake stages instead of a model): closure, IO accounting,
generator phases, discard counters, injected bottlenecks named first, error isolation, the parallel merge."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from unittest import mock

import pytest
from gtdebug_capture import bundle_writer as bw
from gtdebug_capture import parallel_plan as PP
from gtdebug_capture import perf_gate as G
from gtdebug_capture.perf.config import PerfConfig
from gtdebug_capture.perf.profiler import Profiler
from perfkit import report
from test_parallel_plan import _part


def ms(x: float) -> None:
    time.sleep(x / 1000.0)


def fake_capture(prof, tmp: Path, frames: int = 8, *, writer_delay: float = 0.0, loader_delay: float = 0.0,
                 writers: int = 1) -> list[bw.BundleWriter]:
    """The shape of the capture loop: generator with phases + discards, then the per-forward marks."""
    ws = [bw.BundleWriter(tmp / f"b{i}", run_id=f"r{i}", io_observer=prof.io_observer()) for i in range(writers)]
    prof.attach(tmp / "b0" / "profile")
    prof.lap("config")
    ms(2)
    prof.lap("model_build")

    def gen():
        with prof.phase("dm_setup"):
            ms(5)
        for i in range(frames + 2):
            ms(1 + loader_delay)
            prof.count("frames.read")
            if i % 5 == 4:
                prof.count("frames.discarded.sequence_not_selected")
                continue
            yield i

    for w in ws:
        w.begin_sequence("s")
    for idx, _item in enumerate(prof.instrument_iter(gen())):
        prof.begin_forward(idx, 1)
        ms(1)
        prof.mark("transfer")
        ms(4)
        prof.mark("forward")
        ms(1)
        prof.mark("extract")
        ms(1)
        prof.mark("frame_record")
        for w in ws:
            ms(writer_delay)
            w.write_frame("s", idx, timestamp_ns=idx, frame={}, tensors={"x": ("f32", [1.0])})
        prof.mark("sink")
        prof.mark("manifest_flush")
        prof.end_forward()
    for w in ws:
        w.finalize()
    return ws


def run(tmp_path: Path, env: dict | None = None, **kw) -> tuple[dict, list[str]]:
    p = G.make_profiler("L0", "cli", env or {}, run_id="r0", batch=1, workers=0)
    fake_capture(p, tmp_path, **kw)
    notes = p.finish()
    return json.loads((tmp_path / "b0" / "profile" / "summary.json").read_text(encoding="utf-8")), notes


def test_files_report_and_closure(tmp_path, capsys):
    s, notes = run(tmp_path)
    prof = tmp_path / "b0" / "profile"
    assert {f.name for f in prof.iterdir()} >= {"records.jsonl", "meta.json", "summary.json", "report.md", "report.html"}
    meta = json.loads((prof / "meta.json").read_text(encoding="utf-8"))
    assert meta["schema"] == "gtdebug.perf.raw" and meta["state"] == "finished" and meta["mode"] == "L0"
    assert meta["sources"]["cuda_events"]["available"] is False and meta["sources"]["nvml"]["reason"]
    assert 90.0 <= s["closure"]["pct"] <= 100.5              # setup + generator + forwards cover the wall time (the rest: loop glue, finalize)
    assert any("performance report" in n for n in notes)
    assert "perf L0" in capsys.readouterr().out               # the console summary
    recs = [json.loads(x) for x in (prof / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    for f in (r for r in recs if r["t"] == "f"):             # per forward: stages (incl. data) add up to the wall
        assert abs(sum(f["ms"].values()) - f["wall_ms"]) / f["wall_ms"] <= 0.02


def test_generator_phases_are_not_part_of_the_data_wait(tmp_path):
    s, _ = run(tmp_path, frames=6)
    assert s["phases"][0]["name"] in ("dm_setup", "model_build") and any(p["name"] == "dm_setup" for p in s["phases"])
    first = next(json.loads(x) for x in (tmp_path / "b0" / "profile" / "records.jsonl").read_text().splitlines()
                 if json.loads(x)["t"] == "f")
    assert first["ms"]["data"] < 4.0      # 1 ms loader + overhead; the 5 ms dm_setup is a phase of its own
    dm = next(p for p in s["phases"] if p["name"] == "dm_setup")
    assert dm["ms"] >= 4.5 and dm["n"] == 1


def test_discard_counters(tmp_path):
    s, _ = run(tmp_path, frames=8)
    assert s["counters"]["frames.read"] == 10 and s["counters"]["frames.discarded.sequence_not_selected"] == 2


def test_io_accounting_two_writers_and_replace_retries(tmp_path):
    real = os.replace
    calls = {"n": 0}

    def flaky(a, b):
        calls["n"] += 1
        if calls["n"] in (3, 4):
            raise PermissionError("a reader holds the file")
        return real(a, b)

    with mock.patch.object(bw.os, "replace", flaky):
        s, _ = run(tmp_path, frames=4, writers=2)
    # per frame and writer: blob + index + frame json = 3 files; one manifest per writer
    assert s["frames"] == 5 and s["io"]["files"] == 2 * s["frames"] * 3 + 2
    assert s["io"]["retries"] == 2 and s["io"]["bytes"] > 0 and s["io"]["ms"] > 0


def test_injected_write_bottleneck_is_named_first(tmp_path):
    s, _ = run(tmp_path, {"GTDEBUG_PERF_INJECT": "write=40"})
    assert s["inject"] == {"sink": 40.0}
    assert s["verdict"]["class"] == "write"
    top = s["actions"][0]
    assert top["name"] == "sink" and "bundle_writer.py:_atomic_write_bytes" in top["where"]


def test_injected_data_bottleneck_is_named_first(tmp_path):
    s, _ = run(tmp_path, {"GTDEBUG_PERF_INJECT": "data=40"})
    assert s["verdict"]["class"] == "data"
    top = s["actions"][0]
    assert top["name"] == "data" and "iterate_batches" in top["where"]
    assert s["stages"]["data"]["p50_ms"] >= 40.0


def test_the_off_run_pays_nothing_and_a_bad_inject_is_ignored(tmp_path, capsys):
    cfg = PerfConfig.from_env("L0", "cli", {"GTDEBUG_PERF_INJECT": "write=oops"})
    assert cfg.inject == {} and "ignoring GTDEBUG_PERF_INJECT" in capsys.readouterr().err
    with pytest.raises(ValueError):
        PerfConfig.from_env("L0", "cli", {"GTDEBUG_PERF_INJECT": "write=oops", "GTDEBUG_PERF_STRICT": "1"})


def test_levels_above_l0_are_accepted_and_noted(tmp_path):
    p = G.make_profiler("L2", "env", {})
    fake_capture(p, tmp_path, frames=3)
    notes = p.finish()
    assert any("not built yet" in n for n in notes)
    assert json.loads((tmp_path / "b0" / "profile" / "summary.json").read_text())["mode"] == "L2"


def test_a_failing_report_builder_becomes_a_note_and_strict_raises(tmp_path, capsys):
    p = G.make_profiler("L0", "cli", {})
    fake_capture(p, tmp_path / "a", frames=3)
    with mock.patch.object(report, "build", side_effect=RuntimeError("boom")):
        notes = p.finish()           # does not raise
    assert any("performance report failed: RuntimeError: boom" in n for n in notes)
    assert "boom" in capsys.readouterr().err
    q = G.make_profiler("L0", "cli", {"GTDEBUG_PERF_STRICT": "1"})
    fake_capture(q, tmp_path / "b", frames=3)
    with mock.patch.object(report, "build", side_effect=RuntimeError("boom")), pytest.raises(RuntimeError):
        q.finish()


def test_a_failing_component_switches_the_profiler_off_without_touching_the_run(tmp_path, capsys):
    p = G.make_profiler("L0", "cli", {})
    with mock.patch.object(Profiler, "_rec", side_effect=ValueError("bad record")):
        p.lap("x")                    # raises inside, is contained
    p.mark("y")
    p.begin_forward(0, 1)
    p.end_forward()                   # all no-ops now
    assert p._dead and "bad record" in capsys.readouterr().err
    notes = p.finish()
    assert any("profiling stopped" in n for n in notes)


def test_instrument_iter_passes_exceptions_and_items_through(tmp_path):
    p = G.make_profiler("L0", "cli", {})

    def gen():
        yield 1
        raise KeyError("loader died")

    it = p.instrument_iter(gen())
    assert next(it) == 1
    with pytest.raises(KeyError):
        next(it)


def test_parallel_parts_are_moved_and_a_failed_part_is_kept(tmp_path):
    from gtdebug_capture.perf.merged import build_merged

    for i in range(2):
        part = _part(tmp_path, f"r_p{i}", {f"s{i}": 1}, f"{i}/3")
        sub = tmp_path / f"r_p{i}"
        p = G.make_profiler("L0", "cli", {}, run_id=f"r_p{i}", shard=f"{i}/3")
        p.attach(part / "profile")
        fake_capture_loop_only(p, 5)
        p.finish()
    dead = _part(tmp_path, "r_p2", {"s2": 1}, "2/3", state="failed")   # crashed: no profile written
    assert (tmp_path / "r_p0" / "profile").is_dir() and sub.is_dir()
    PP.merge_parts([tmp_path / "r_p0", tmp_path / "r_p1"], tmp_path / "r", "r", labels=[0, 1])
    PP.take_profile(dead, tmp_path / "r", 2, "failed")
    parts = sorted(d.name for d in (tmp_path / "r" / "profile" / "parts").iterdir())
    assert parts == ["p0", "p1", "p2"]
    note = build_merged(tmp_path / "r", run_id="r", mode="L0", origin="cli", elapsed_s=1.5)
    assert "performance report of the merged run" in note
    s = json.loads((tmp_path / "r" / "profile" / "summary.json").read_text(encoding="utf-8"))
    assert s["frames"] == 10 and [x["state"] for x in s["parts"]] == ["finished", "finished", "failed"]
    assert s["incomplete"] and s["elapsed_ms"] == 1500.0
    man = json.loads((tmp_path / "r" / "manifest.json").read_text(encoding="utf-8"))
    assert any(n.get("id") == "PERF" for n in man["model"]["notes"])


def fake_capture_loop_only(p, n: int) -> None:
    p.lap("config")
    for i in p.instrument_iter(iter(range(n))):
        p.begin_forward(i, 1)
        ms(1)
        p.mark("forward")
        p.end_forward()


def test_a_failed_merged_report_is_a_note_not_an_error(tmp_path, capsys):
    from gtdebug_capture.perf.merged import build_merged

    (tmp_path / "manifest.json").write_text(json.dumps({"model": {}}), encoding="utf-8")
    with mock.patch.object(report, "build", side_effect=RuntimeError("nope")):
        note = build_merged(tmp_path, run_id="x", mode="L0", origin="cli", elapsed_s=1.0)
    assert "failed" in note and "nope" in capsys.readouterr().err
    assert json.loads((tmp_path / "manifest.json").read_text())["model"]["notes"][0]["id"] == "PERF"
