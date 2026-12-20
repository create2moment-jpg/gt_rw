"""The batch-size bench (tools/bench/capture_bench.py + perfkit.bench): a fake capture that drives the real L0 profiler
with sleeps scaled by batch and workers (tests/capture/fake_bench_capture.py), the aggregation, the recommendation,
failures, timeouts, cleanup, the batch blockers and the report files. No torch, no model."""
from __future__ import annotations

import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from perfkit import bench as B
from perfkit import bench_render as BR

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
FAKE = HERE / "fake_bench_capture.py"


def _load_tool():
    spec = importlib.util.spec_from_file_location("capture_bench_under_test", WS / "tools" / "bench" / "capture_bench.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


CB = _load_tool()


def bench(out: Path, *args: str, tag: str = "t") -> int:
    return CB.main(["--capture-cmd", f'"{sys.executable}" "{FAKE}"', "--random_weights", "--device", "cpu",
                    "--tag", tag, "--out", str(out), *args])


def result(out: Path, tag: str = "t") -> dict:
    return json.loads((out / "results" / f"capture_{tag}.json").read_text(encoding="utf-8"))


def cell(res: dict, cid: str) -> dict:
    return next(c for c in res["cells"] if c["id"] == cid)


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    out = tmp_path_factory.mktemp("bench") / "full"
    rc = bench(out, "--batch", "1,4", "--workers", "0,6", "--max_frames", "12", "--repeats", "2")
    return out, rc, result(out)


def test_the_matrix_runs_and_the_cells_are_measured(full):
    out, rc, res = full
    assert rc == 0 and res["schema"] == "gtdebug.bench.capture"
    assert [c["id"] for c in res["cells"]] == ["b1_w0_minimal_L0", "b1_w6_minimal_L0", "b4_w0_minimal_L0", "b4_w6_minimal_L0"]
    for c in res["cells"]:
        assert c["status"] == "ok" and len(c["repeats"]) == 2 and c["agg"]["fps"]["n"] == 2
        st = c["agg"]["stages"]
        assert {"data", "transfer", "forward", "sink"} <= set(st)
        # the stages cover the forward's wall time: the cost per frame is the ms per frame
        assert abs(c["agg"]["cost_ms_per_frame"]["median"] - c["agg"]["ms_per_frame"]["median"]) < 0.05 * c["agg"]["ms_per_frame"]["median"]
        assert c["agg"]["fill"]["median"] == 1.0 and c["agg"]["steady_forwards"] >= 5 and not c["flags"]
        # the tails are read as a skip stage: left out of the stages, fps excl. skip is the higher one
        assert "skip" not in c["agg"]["stages"] and not c["notes"]
        if c["batch"] == 1:      # four waves: the tails between them are read by the loader and show up as skip
            assert c["agg"]["has_skip"] and c["agg"]["skip_ms_per_frame"]["median"] > 0
            assert c["agg"]["fps"]["median"] > c["agg"]["fps_incl_skip"]["median"]
        else:                    # one wave: its tail is read after the last forward: no skip stage, known to be 0
            assert c["agg"]["has_skip"] and c["agg"]["skip_ms_per_frame"]["median"] == 0
        # per forward and per frame views agree: stage ms per forward = ms per frame x frames per forward
        spf = c["agg"]["slots_per_forward"]
        assert c["agg"]["stages_per_forward"]["forward"] == pytest.approx(c["agg"]["stages"]["forward"] * spf, rel=0.02)
        assert c["agg"]["closure_pct"]["median"] > 80
    assert (out / "bench.md").is_file() and (out / "bench.html").is_file()
    assert res["env"]["cpu_count"] and res["env"]["python"]


def test_batching_amortises_the_forward_but_not_the_latency(full):
    _out, _rc, res = full
    b1, b4 = (cell(res, "b1_w6_minimal_L0")["agg"], cell(res, "b4_w6_minimal_L0")["agg"])
    assert b4["ms_per_frame"]["median"] < b1["ms_per_frame"]["median"]      # per frame cheaper
    assert b4["ms_per_forward"]["median"] > b1["ms_per_forward"]["median"]   # one sample waits longer
    assert b4["stages"]["forward"] < b1["stages"]["forward"]                  # (10 + 5B) / B: 15 vs 7.5 ms per frame
    w0 = cell(res, "b1_w0_minimal_L0")["agg"]["stages"]["data"]
    assert w0 > 3 * cell(res, "b1_w6_minimal_L0")["agg"]["stages"]["data"]   # workers shrink the data wait


def test_recommendation_picks_the_injected_fastest_and_lowest_latency(full):
    _out, _rc, res = full
    (rec,) = res["recommendation"]["levels"]
    assert rec["best_throughput"]["cell"] == "b4_w6_minimal_L0"
    assert rec["best_latency"]["cell"] == "b1_w6_minimal_L0"
    assert rec["suggested"]["cell"] in ("b4_w6_minimal_L0", "b1_w6_minimal_L0")
    md = (full[0] / "bench.md").read_text(encoding="utf-8")
    assert "## Recommendation" in md and "batch 4, workers 6" in md and "## Cost per frame (amortised)" in md
    assert "## Time per forward (latency view)" in md and "| fill (best possible) |" in md and "100%" in md
    assert "cells/b4_w6_minimal_L0/r1/profile/report.html" in md          # the per-cell report is linked


def test_cleanup_keeps_only_profile_and_manifest(full):
    out, _rc, _res = full
    bundles = list((out / "cells").glob("*/r?"))
    assert len(bundles) == 8
    for b in bundles:
        assert {x.name for x in b.iterdir()} == {"profile", "manifest.json"}
        assert (b / "profile" / "report.html").is_file() and (b / "profile" / "summary.json").is_file()
    assert (out / "cells" / "b1_w0_minimal_L0" / "r1.log").is_file()


def test_keep_bundles_keeps_the_heavy_data(tmp_path):
    assert bench(tmp_path, "--batch", "1", "--workers", "0", "--max_frames", "8", "--repeats", "1", "--keep-bundles") == 0
    b = tmp_path / "cells" / "b1_w0_minimal_L0" / "r1"
    assert (b / "tensors.bin").is_file() and (b / "frames").is_dir()


def test_html_is_self_contained(full):
    text = (full[0] / "bench.html").read_text(encoding="utf-8")
    assert "<svg" in text and "<style>" in text
    assert not re.search(r"https?:|//|<script|<link|@import|url\(", text), "external reference in bench.html"
    assert 'href="cells/b1_w0_minimal_L0/r1/profile/report.html"' in text


def test_a_failed_cell_is_recorded_and_the_rest_continue(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_FAIL_BATCH", "4")
    rc = bench(tmp_path, "--batch", "1,4,2", "--workers", "0", "--max_frames", "8", "--repeats", "2")
    res = result(tmp_path)
    assert rc == 0
    bad = cell(res, "b4_w0_minimal_L0")
    assert bad["status"] == "failed" and len(bad["repeats"]) == 1                    # not tried again
    assert "exit code 3" in bad["repeats"][0]["error"] and "out of memory" in bad["repeats"][0]["error"]
    assert cell(res, "b1_w0_minimal_L0")["status"] == "ok" and cell(res, "b2_w0_minimal_L0")["status"] == "ok"
    assert res["recommendation"]["levels"][0]["best_throughput"]["cell"] != bad["id"]
    assert "failed: exit code 3" in (tmp_path / "bench.md").read_text(encoding="utf-8")


def test_all_cells_failing_is_exit_code_1(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_FAIL_BATCH", "1")
    assert bench(tmp_path, "--batch", "1", "--workers", "0", "--max_frames", "8", "--repeats", "1") == 1
    assert result(tmp_path)["recommendation"]["levels"] == []


def test_a_timeout_kills_the_run_and_the_matrix_goes_on(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_HANG_BATCH", "2")
    t0 = time.monotonic()
    rc = bench(tmp_path, "--batch", "2,1", "--workers", "0", "--max_frames", "8", "--repeats", "1", "--timeout", "4")
    assert time.monotonic() - t0 < 30 and rc == 0
    res = result(tmp_path)
    assert cell(res, "b2_w0_minimal_L0")["status"] == "failed" and "timeout" in cell(res, "b2_w0_minimal_L0")["repeats"][0]["error"]
    assert cell(res, "b1_w0_minimal_L0")["status"] == "ok"


def test_batch_blockers_skip_the_cell_with_the_reason(tmp_path):
    rc = bench(tmp_path, "--batch", "1,4", "--workers", "0", "--level", "explain", "--max_frames", "8", "--repeats", "1")
    res = result(tmp_path)
    assert rc == 0
    skipped = cell(res, "b4_w0_explain_L0")
    assert skipped["status"] == "skipped" and "explain" in skipped["reason"] and skipped["repeats"] == []
    assert cell(res, "b1_w0_explain_L0")["status"] == "ok"
    assert "skipped: explain" in (tmp_path / "bench.md").read_text(encoding="utf-8")


def test_extra_arguments_after_double_dash_reach_the_blocker_check(tmp_path):
    bench(tmp_path, "--batch", "1,2", "--workers", "0", "--max_frames", "8", "--repeats", "1", "--", "--save-head-inputs")
    res = result(tmp_path)
    assert cell(res, "b2_w0_minimal_L0")["status"] == "skipped" and "--save-head-inputs" in cell(res, "b2_w0_minimal_L0")["reason"]


def test_profile_off_cells_give_process_time_and_the_profiling_cost(tmp_path):
    assert bench(tmp_path, "--batch", "1", "--workers", "0", "--profile", "off,L0", "--max_frames", "8", "--repeats", "1") == 0
    res = result(tmp_path)
    off = cell(res, "b1_w0_minimal_off")
    assert off["status"] == "ok" and set(off["agg"]) == {"elapsed_s"}
    assert not (tmp_path / "cells" / "b1_w0_minimal_off" / "r1" / "profile").exists()
    assert len(res["profile_overhead"]) == 1 and res["recommendation"]["levels"][0]["best_throughput"]["cell"].endswith("_L0")
    assert "## Profiling cost" in (tmp_path / "bench.md").read_text(encoding="utf-8")


def test_a_capture_that_cannot_start_is_a_failed_cell_not_a_crash(tmp_path):
    rc = CB.main(["--capture-cmd", "no_such_program_xyz", "--random_weights", "--batch", "1", "--workers", "0",
                  "--repeats", "1", "--tag", "t", "--out", str(tmp_path)])
    c = cell(result(tmp_path), "b1_w0_minimal_L0")
    assert rc == 1 and c["status"] == "failed" and "cannot start" in c["repeats"][0]["error"]


def test_dry_run_runs_nothing(tmp_path, capsys):
    assert bench(tmp_path, "--batch", "1,2", "--workers", "0,6", "--dry-run") == 0
    out = capsys.readouterr().out
    assert "4 cell(s)" in out and not (tmp_path / "cells").exists()


# ---- options and the matrix file

def test_matrix_file_sets_defaults_and_the_command_line_wins(tmp_path):
    m = tmp_path / "m.toml"
    m.write_text('batch = [1, 2]\nworkers = [0]\n[fixed]\nmax_frames = 12\nrandom_weights = true\n', encoding="utf-8")
    a, extra = CB.parse(["--matrix", str(m), "--workers", "3", "--tag", "x"])
    assert (a.batches, a.worker_counts, a.max_frames, a.random_weights, extra) == ([1, 2], [3], 12, True, [])


@pytest.mark.parametrize("argv", [
    ["--random_weights", "--batch", "0"], ["--random_weights", "--workers", "-1"], ["--random_weights", "--batch", "a,b"],
    ["--random_weights", "--level", "huge"], ["--random_weights", "--profile", "L9"], ["--random_weights", "--repeats", "0"],
    ["--random_weights", "--tag", "../x"], [], ["--checkpoint", "c", "--random_weights"]])
def test_bad_options_are_refused(argv):
    with pytest.raises(CB.BenchError):
        CB.parse(argv)


def test_unknown_matrix_key_is_refused(tmp_path):
    m = tmp_path / "m.toml"
    m.write_text("batchh = [1]\n", encoding="utf-8")
    with pytest.raises(CB.BenchError, match="unknown key"):
        CB.parse(["--matrix", str(m), "--random_weights"])


def test_usage_errors_exit_with_2(capsys):
    assert CB.main([]) == 2 and "checkpoint" in capsys.readouterr().err


# ---- aggregation and recommendation on made-up numbers (exact)

def _met(fps: float, per_fwd: float, closure: float = 99.0, verdict: str = "data", fill: float = 1.0, steady: int = 10) -> dict:
    return {"fps": fps, "fps_incl_skip": fps * 0.9, "has_skip": True, "skip_ms_per_frame": 1.0, "data_outliers": 0, "ms_per_frame": 1000.0 / fps, "ms_per_forward": per_fwd, "cost_ms_per_frame": 1000.0 / fps,
            "forward_share": 0.5, "wall_s": 10.0, "closure_pct": closure, "verdict": verdict, "slots_per_forward": 1.0,
            "forwards": 10, "steady_forwards": steady, "fill": fill, "not_kept": 0.0,
            "stage_ms_per_frame": {"data": 400.0 / fps * 2, "forward": 1000.0 / fps - 800.0 / fps},
            "stage_ms_per_forward": {"data": per_fwd / 2, "forward": per_fwd / 2}}


def _cell(batch: int, workers: int, fps: list[float], per_fwd: float, level: str = "minimal", n_sequences: int | None = None,
          **kw) -> dict:
    reps = [{"rep": i + 1, "status": "ok", "elapsed_s": 5.0 + i, "metrics": _met(f, per_fwd, **kw)} for i, f in enumerate(fps)]
    return B.aggregate_cell({"id": f"b{batch}_w{workers}_{level}_L0", "batch": batch, "workers": workers, "level": level,
                             "profile": "L0", "n_sequences": n_sequences, "status": "pending", "reason": "", "repeats": reps,
                             "agg": {}})


def test_aggregation_median_spread_and_partial():
    c = _cell(2, 0, [10.0, 12.0, 11.0], 200.0)
    assert c["status"] == "ok" and c["agg"]["fps"]["median"] == 11.0
    assert c["agg"]["fps"]["spread_pct"] == pytest.approx(100 * 2.0 / 11.0)
    assert c["agg"]["elapsed_s"]["median"] == 6.0 and c["agg"]["verdict"] == "data"
    c["repeats"][1]["status"] = "failed"
    B.aggregate_cell(c)
    assert c["status"] == "partial" and c["agg"]["fps"]["n"] == 2 and c["agg"]["fps"]["median"] == 10.5
    for r in c["repeats"]:
        r["status"] = "failed"
    assert B.aggregate_cell(c)["status"] == "failed" and c["agg"] == {}


def test_recommendation_picks_best_fps_and_lowest_latency():
    cells = [_cell(1, 0, [5.0, 5.1, 4.9], 200.0), _cell(4, 0, [12.0, 12.1, 11.9], 330.0), _cell(8, 0, [20.0, 20.2, 19.8], 400.0)]
    (r,) = B.recommend(cells)["levels"]
    assert r["best_throughput"]["cell"] == "b8_w0_minimal_L0" and r["best_throughput"]["fps"] == 20.0
    assert r["best_latency"]["cell"] == "b1_w0_minimal_L0" and r["equivalent_to_best"] == []
    assert r["suggested"]["cell"] == "b8_w0_minimal_L0"


def test_cells_inside_the_noise_band_are_called_equal_and_the_lower_latency_is_suggested():
    cells = [_cell(4, 0, [20.0, 20.4, 19.6], 330.0), _cell(8, 0, [20.3, 21.0, 19.5], 400.0)]
    (r,) = B.recommend(cells)["levels"]
    assert r["equivalent_to_best"] and r["suggested"]["cell"] == "b4_w0_minimal_L0"
    assert any("noise band" in n for n in r["notes"]) and any("lower latency" in n for n in r["notes"])


def test_noisy_cells_and_a_single_repeat_are_flagged():
    (r,) = B.recommend([_cell(1, 0, [10.0, 14.0, 12.0], 100.0), _cell(2, 0, [20.0], 150.0)])["levels"]
    assert any("noisy" in n and "batch 1" in n for n in r["notes"]) and any("only 1 repeat" in n for n in r["notes"])


def test_each_level_gets_its_own_recommendation():
    cells = [_cell(1, 0, [5.0, 5.0], 200.0, "minimal"), _cell(1, 0, [3.0, 3.0], 330.0, "standard")]
    assert [x["level"] for x in B.recommend(cells)["levels"]] == ["minimal", "standard"]


def test_run_metrics_refuses_unusable_profiles(tmp_path):
    (tmp_path / "profile").mkdir()
    with pytest.raises(FileNotFoundError):
        B.run_metrics(tmp_path / "profile")
    (tmp_path / "profile" / "meta.json").write_text(json.dumps({"state": "running"}), encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete"):
        B.run_metrics(tmp_path / "profile")


def test_renderers_escape_values():
    c = _cell(1, 0, [5.0, 5.0], 200.0)
    c["reason"] = "<b>x</b>"
    c["status"] = "skipped"
    c["agg"] = {}
    res = B.build_result("t", [c], {}, {"config": "<i>"}, "now")
    assert "<b>x</b>" not in BR.render_html(res) and "&lt;b&gt;x&lt;/b&gt;" in BR.render_html(res)


def test_low_fill_few_steady_forwards_and_partial_cells_are_never_recommended():
    cells = [_cell(1, 0, [5.0, 5.1], 200.0), _cell(8, 0, [30.0, 30.1], 300.0, fill=0.125, n_sequences=2),
             _cell(4, 0, [25.0, 25.1], 250.0, steady=3), _cell(2, 0, [9.0, 9.1], 220.0)]
    cells[3]["repeats"][1]["status"] = "failed"
    B.aggregate_cell(cells[3])
    (r,) = B.recommend(cells)["levels"]
    assert r["best_throughput"]["cell"] == "b1_w0_minimal_L0" == r["suggested"]["cell"]
    why = {e["cell"]: e["reason"] for e in r["excluded"]}
    assert "2 sequence(s) for a batch of 8" in why["b8_w0_minimal_L0"] and "3 steady forward" in why["b4_w0_minimal_L0"]
    assert "failed" in why["b2_w0_minimal_L0"]
    assert B.recommend([cells[1]])["levels"] == [] and "no recommendation" in B.recommend([cells[1]])["notes"][0]


# ---- the batching model: one sequence per slot

def test_sequences_fewer_than_the_batch_are_refused_and_the_default_is_the_largest_batch(tmp_path):
    with pytest.raises(CB.BenchError, match="cannot fill a batch of 8"):
        CB.parse(["--random_weights", "--batch", "1,8", "--sequences", "1"])
    with pytest.raises(CB.BenchError, match="cannot fill"):
        CB.parse(["--random_weights", "--batch", "4", "--sequences", "a,b"])
    a, _ = CB.parse(["--random_weights", "--batch", "1,2,8"])
    assert a.sequences == "8" and a.n_sequences == 8
    a, _ = CB.parse(["--random_weights", "--batch", "4", "--sequences", "a,b,c,d"])
    assert a.n_sequences == 4
    a, _ = CB.parse(["--random_weights", "--batch", "4", "--sequences", "1", "--allow-underfilled"])
    assert a.n_sequences == 1


def test_regression_one_sequence_with_batch_4_is_flagged_and_not_recommended(tmp_path):
    rc = bench(tmp_path, "--batch", "1,4", "--workers", "0", "--sequences", "1", "--allow-underfilled", "--max_frames", "16",
               "--repeats", "2")
    res = result(tmp_path)
    assert rc == 0
    b4, b1 = cell(res, "b4_w0_minimal_L0"), cell(res, "b1_w0_minimal_L0")
    assert b4["agg"]["fill"]["median"] == pytest.approx(0.25) and b4["agg"]["not_kept"] > 0
    assert any("fill 25%" in f for f in b4["flags"]) and b1["agg"]["fill"]["median"] == 1.0
    (rec,) = res["recommendation"]["levels"]
    assert rec["best_throughput"]["cell"] == "b1_w0_minimal_L0" == rec["suggested"]["cell"]
    assert [e["cell"] for e in rec["excluded"]] == ["b4_w0_minimal_L0"]
    md = (tmp_path / "bench.md").read_text(encoding="utf-8")
    assert "25%" in md and "(not recommended)" in md


def test_with_enough_sequences_the_bigger_batch_wins(tmp_path):
    bench(tmp_path, "--batch", "1,4", "--workers", "0", "--max_frames", "12", "--repeats", "2")
    (rec,) = result(tmp_path)["recommendation"]["levels"]
    assert rec["best_throughput"]["cell"] == "b4_w0_minimal_L0" and rec["excluded"] == []


def test_few_steady_forwards_are_flagged(tmp_path):
    bench(tmp_path, "--batch", "1", "--workers", "0", "--max_frames", "6", "--repeats", "1")
    c = cell(result(tmp_path), "b1_w0_minimal_L0")
    assert c["agg"]["steady_forwards"] == 3 and any("steady forward" in f for f in c["flags"])


# ---- stop, output guards, limits

def test_a_stop_kills_the_capture(tmp_path, monkeypatch):
    pidf = tmp_path / "pid.txt"
    monkeypatch.setenv("FAKE_HANG_BATCH", "1")
    monkeypatch.setenv("FAKE_PID_FILE", str(pidf))
    real = subprocess.Popen

    class Stoppable(real):    # the parent is interrupted while it waits (Ctrl-C / SIGTERM -> SystemExit)
        def wait(self, timeout=None):
            if str(FAKE).replace("\\", "\\\\") in str(self.args) and not getattr(self, "_stopped", False):
                self._stopped = True
                for _ in range(200):
                    if pidf.is_file() and pidf.read_text(encoding="utf-8"):
                        break
                    time.sleep(0.1)
                raise KeyboardInterrupt
            return super().wait(timeout)

    monkeypatch.setattr(CB.subprocess, "Popen", Stoppable)
    cmd = [sys.executable, str(FAKE), "--out", str(tmp_path / "b")]
    with pytest.raises(KeyboardInterrupt):
        CB.run_process(cmd, {**os.environ, "PYTHONPATH": str(WS / "adapters" / "capture")}, 60, tmp_path / "log")
    pid = int(pidf.read_text(encoding="utf-8"))
    for _ in range(50):
        if not _alive(pid):
            break
        time.sleep(0.1)
    assert not _alive(pid)


def _alive(pid: int) -> bool:
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True, check=False).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


@pytest.mark.skipif(os.name == "nt", reason="SIGTERM semantics: POSIX only")
def test_sigterm_to_the_bench_kills_the_capture_too(tmp_path):
    pidf = tmp_path / "pid.txt"
    env = {**os.environ, "FAKE_HANG_BATCH": "1", "FAKE_PID_FILE": str(pidf), "PYTHONPATH": str(WS / "adapters" / "capture")}
    p = subprocess.Popen([sys.executable, str(WS / "tools" / "bench" / "capture_bench.py"), "--capture-cmd",
                          f"{sys.executable} {FAKE}", "--random_weights", "--batch", "1", "--workers", "0",
                          "--out", str(tmp_path / "o"), "--tag", "t"], env=env, stdout=subprocess.DEVNULL)
    for _ in range(200):
        if pidf.is_file() and pidf.read_text(encoding="utf-8"):
            break
        time.sleep(0.1)
    child = int(pidf.read_text(encoding="utf-8"))
    p.send_signal(signal.SIGTERM)
    assert p.wait(30) == 143
    for _ in range(50):
        if not _alive(child):
            break
        time.sleep(0.1)
    assert not _alive(child)


def test_output_guards(tmp_path):
    ref = tmp_path / "reference"
    ref.mkdir()
    with pytest.raises(CB.BenchError, match="reference"):
        CB.guard_out(ref / "out", str(ref), False)
    full_dir = tmp_path / "full"
    full_dir.mkdir()
    (full_dir / "x").write_text("1", encoding="utf-8")
    with pytest.raises(CB.BenchError, match="not empty"):
        CB.guard_out(full_dir, None, False)
    CB.guard_out(full_dir, None, True)
    CB.guard_out(tmp_path / "new", None, False)


def test_a_symlinked_bundle_is_never_deleted_into(tmp_path):
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "precious.txt").write_text("keep", encoding="utf-8")
    link = tmp_path / "link"
    try:
        link.symlink_to(victim, target_is_directory=True)
    except OSError:
        pytest.skip("no symlink permission")
    CB.prune_bundle(link)
    assert (victim / "precious.txt").is_file()
    a, extra = CB.parse(["--random_weights", "--out", str(tmp_path / "o"), "--tag", "t"])
    (tmp_path / "o" / "cells" / "c").mkdir(parents=True)
    (tmp_path / "o" / "cells" / "c" / "r1").symlink_to(victim, target_is_directory=True)
    r = CB.run_repeat(a, extra, {}, {"id": "c", "batch": 1, "workers": 0, "level": "minimal", "profile": "L0"}, 1)
    assert r["status"] == "failed" and "symbolic link" in r["error"] and (victim / "precious.txt").is_file()


def test_limits_and_the_default_timeout():
    with pytest.raises(CB.BenchError, match="CPUs"):
        CB.parse(["--random_weights", "--workers", str(2 * (os.cpu_count() or 1) + 1)])
    with pytest.raises(CB.BenchError, match="at most"):
        CB.parse(["--random_weights", "--batch", ",".join(str(i) for i in range(1, 40)), "--workers", "0,1,2"])
    a, _ = CB.parse(["--random_weights", "--batch", "8", "--max_frames", "100"])
    assert a.timeout == 60 + 15 * 8 * 100
    a, _ = CB.parse(["--random_weights", "--batch", "1", "--max_frames", "5"])
    assert a.timeout == 1800
    assert CB.parse(["--random_weights", "--timeout", "5"])[0].timeout == 5


# ---- fill is information, not a verdict (batch 3, 6 with 8 sequences), short recordings, tails

def test_partly_filled_last_waves_are_not_excluded_and_say_what_is_possible(tmp_path):
    bench(tmp_path, "--batch", "1,3,6,8", "--workers", "0", "--max_frames", "8", "--repeats", "2")
    res = result(tmp_path)
    (rec,) = res["recommendation"]["levels"]
    assert rec["excluded"] == [] and all(cell(res, f"b{b}_w0_minimal_L0")["status"] == "ok" for b in (1, 3, 6, 8))
    b3, b6, b8 = (cell(res, f"b{b}_w0_minimal_L0") for b in (3, 6, 8))
    assert b3["agg"]["fill"]["median"] == pytest.approx(8 / 9, abs=0.02) and b3["agg"]["fill_achievable"] == pytest.approx(8 / 9)
    assert 0.5 < b6["agg"]["fill"]["median"] < 0.7 and not b6["flags"]     # steady state: warm-up (full) left out
    assert b8["agg"]["fill"]["median"] == 1.0 and not b8["notes"]
    assert any("not a multiple of batch 3" in n and "89%" in n for n in b3["notes"])
    md = (tmp_path / "bench.md").read_text(encoding="utf-8")
    assert "## Notes on cells" in md and "(89%)" in md and "not recommended" not in md.split("## Cost per frame")[0].split("## Results")[1]


def test_short_recordings_lower_the_fill_without_excluding_the_cell(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_SHORT", "1")
    bench(tmp_path, "--batch", "1,4", "--workers", "0", "--max_frames", "12", "--repeats", "2")
    res = result(tmp_path)
    b4 = cell(res, "b4_w0_minimal_L0")
    assert 0.8 < b4["agg"]["fill"]["median"] < 1.0 and b4["flags"] == [] and b4["agg"]["fill_achievable"] == 1.0
    (rec,) = res["recommendation"]["levels"]
    assert rec["excluded"] == [] and rec["best_throughput"]["cell"] == "b4_w0_minimal_L0"


def test_the_skip_stage_keeps_tail_reading_out_of_the_comparison(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_TAIL", "6")
    bench(tmp_path, "--batch", "1,2", "--workers", "0", "--max_frames", "8", "--sequences", "4", "--repeats", "2")
    res = result(tmp_path)
    for b in (1, 2):
        a = cell(res, f"b{b}_w0_minimal_L0")["agg"]
        assert a["has_skip"] and a["skip_ms_per_frame"]["median"] > 0 and a["fps"]["median"] > a["fps_incl_skip"]["median"]
        assert a["stages"]["data"] == pytest.approx(8.0 * b / b, rel=0.35)      # 8 ms x batch per forward / batch frames
    md = (tmp_path / "bench.md").read_text(encoding="utf-8")
    assert "fps excl. skip" in md and "fps incl. skip" in md and "reading not-kept ms/frame" in md


def test_without_a_skip_stage_data_outliers_are_noted(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_NO_SKIP_STAGE", "1")
    monkeypatch.setenv("FAKE_TAIL", "6")
    bench(tmp_path, "--batch", "2", "--workers", "0", "--max_frames", "8", "--sequences", "4", "--repeats", "1",
          "--skip-stage", "no")
    c = cell(result(tmp_path), "b2_w0_minimal_L0")
    assert c["agg"]["has_skip"] is False and any("no skip stage" in n for n in c["notes"])
    assert c["repeats"][0]["metrics"]["data_outliers"] >= 1
    assert "n/a (no skip stage)" in (tmp_path / "bench.md").read_text(encoding="utf-8")


def test_batch_1_counts_the_one_frame_path_discards_as_not_kept(tmp_path):
    bench(tmp_path, "--batch", "1", "--workers", "0", "--max_frames", "8", "--sequences", "2", "--repeats", "1")
    c = cell(result(tmp_path), "b1_w0_minimal_L0")
    assert c["agg"]["not_kept"] == 2 * 3 and c["repeats"][0]["metrics"]["frames_read"] == 2 * (8 + 3)


def test_a_symlinked_cells_folder_is_refused(tmp_path):
    victim = tmp_path / "victim"
    victim.mkdir()
    out = tmp_path / "out"
    out.mkdir()
    try:
        (out / "cells").symlink_to(victim, target_is_directory=True)
    except OSError:
        pytest.skip("no symlink permission")
    with pytest.raises(CB.BenchError, match="symbolic link"):
        CB.guard_out(out, None, True)
    a, extra = CB.parse(["--random_weights", "--out", str(out), "--tag", "t"])
    r = CB.run_repeat(a, extra, {}, {"id": "c", "batch": 1, "workers": 0, "level": "minimal", "profile": "L0"}, 1)
    assert r["status"] == "failed" and "symbolic link" in r["error"]


def test_the_skip_stage_support_is_detected_and_a_missing_stage_counts_as_zero(tmp_path):
    a, _ = CB.parse(["--random_weights"])
    assert CB.detect_skip_stage(a, CB.capture_env(a)) is True          # the real Profiler.skip is in this repo
    a, _ = CB.parse(["--random_weights", "--skip-stage", "no"])
    assert CB.detect_skip_stage(a, {}) is False
    bench(tmp_path, "--batch", "4", "--workers", "0", "--max_frames", "8", "--sequences", "4", "--repeats", "1")
    res = result(tmp_path)
    c = cell(res, "b4_w0_minimal_L0")          # batch = sequences: the tail is never read between forwards
    assert res["settings"]["skip_stage"] is True and c["notes"] == [] and c["agg"]["skip_ms_per_frame"]["median"] == 0
