"""Stage machinery: statuses, requirements, dry-run, failure isolation, time-boxing, Ctrl-C, budget, children."""
from __future__ import annotations

import _thread
import time

from gpuval import core as C  # pyrefly: ignore[missing-import]
from val_helpers import FakeChildren, runner, stage  # pyrefly: ignore[missing-import]


def test_aggregate_rules():
    mk = lambda *sts: [C.Check(str(i), "t", s) for i, s in enumerate(sts)]  # noqa: E731
    assert C.aggregate(mk(C.PASS, C.WARN, C.FAIL)) == C.FAIL
    assert C.aggregate(mk(C.PASS, C.WARN, C.SKIP)) == C.WARN
    assert C.aggregate(mk(C.PASS, C.INFO, C.MANUAL)) == C.PASS
    assert C.aggregate(mk(C.MANUAL, C.SKIP)) == C.MANUAL
    assert C.aggregate(mk(C.SKIP)) == C.SKIP
    assert C.aggregate([]) == C.SKIP


def test_missing_requirements_skip_with_reason(tmp_path):
    ran = []
    r = runner(tmp_path, caps={"torch": False, "torch_why": "no torch here", "cuda": True})
    res = r.run_all([stage("S1", lambda sc: ran.append(1), needs=("torch", "cuda"))])
    assert not ran
    assert res[0].status == C.SKIP and "torch (no torch here)" in res[0].reason and "cuda" not in res[0].reason


def test_dry_run_runs_only_dry_ok_stages_and_records_plans(tmp_path):
    ran = []
    r = runner(tmp_path, caps={"torch": False}, dry_run=True)
    res = r.run_all([
        stage("S0", lambda sc: (ran.append("S0"), sc.check("a", "a", C.PASS)), dry_ok=True),
        stage("S2", lambda sc: ran.append("S2"), needs=("torch",), plan=lambda rr: ["python -m x --level standard"]),
    ])
    assert ran == ["S0"]
    s2 = res[1]
    assert s2.status == C.SKIP and s2.reason.startswith("dry-run") and "missing: torch" in s2.reason
    assert s2.plan == ["python -m x --level standard"]


def test_failure_isolation_exception_becomes_blocking_fail_and_next_stage_runs(tmp_path):
    def boom(sc):
        sc.check("first", "recorded before the crash", C.PASS)
        raise RuntimeError("kaputt")

    r = runner(tmp_path)
    res = r.run_all([stage("S1", boom), stage("S2", lambda sc: sc.check("ok", "fine", C.PASS))])
    assert res[0].status == C.FAIL
    err = next(c for c in res[0].checks if c.id == "stage_error")
    assert "kaputt" in err.value and err.blocks_pilot and "Traceback" in err.detail
    assert res[1].status == C.PASS
    assert r.shared["progress"] == [1, 2]          # the report is rewritten after every stage


def test_time_box_kills_and_moves_on(tmp_path):
    late = []

    def slow(sc):
        sc.check("early", "before the time box", C.PASS)
        time.sleep(1.5)
        late.append(sc.check("late", "after the time box (ignored)", C.PASS))

    r = runner(tmp_path)
    r.grace_s = 0.1
    t0 = time.monotonic()
    res = r.run_all([stage("S1", slow, budget_min=0.4 / 60), stage("S2", lambda sc: sc.check("x", "x", C.PASS))])
    assert time.monotonic() - t0 < 1.4                # did not wait for the slow stage
    ids = [c.id for c in res[0].checks]
    assert res[0].status == C.FAIL and "timeout" in ids and "early" in ids
    assert "time box" in res[0].reason and res[1].status == C.PASS
    time.sleep(1.3)
    assert late and "late" not in [c.id for c in res[0].checks]    # closed context ignores late calls


def test_ctrl_c_marks_interrupted_rest_not_run_and_final_still_runs(tmp_path):
    def interrupted(sc):
        _thread.interrupt_main()
        for _ in range(40):
            if sc.cancelled():
                return
            time.sleep(0.05)

    finals = []
    r = runner(tmp_path)
    res = r.run_all([stage("S1", lambda sc: sc.check("a", "a", C.PASS)), stage("S2", interrupted),
                     stage("S3", lambda sc: sc.check("b", "b", C.PASS)),
                     stage("S9", lambda sc: (finals.append(1), sc.check("f", "final", C.PASS)), final=True)])
    st = {x.id: x.status for x in res}
    assert st == {"S1": C.PASS, "S2": C.INTERRUPTED, "S3": C.NOT_RUN, "S9": C.PASS}
    assert finals == [1] and r.interrupted.is_set()


def test_budget_minutes_skips_later_stages(tmp_path):
    now = [0.0]
    r = runner(tmp_path, budget_minutes=10)
    r.clock = lambda: now[0]
    r.t0 = 0.0

    def eat(sc):
        now[0] += 11 * 60
        sc.check("a", "a", C.PASS)

    res = r.run_all([stage("S1", eat, budget_min=30), stage("S2", lambda sc: sc.check("b", "b", C.PASS)),
                     stage("S9", lambda sc: sc.check("f", "f", C.PASS), final=True)])
    assert res[0].budget_s == 600.0                  # the stage box is clipped to the overall budget
    assert res[1].status == C.SKIP and "budget" in res[1].reason
    assert res[2].status == C.PASS                   # final stages ignore the overall budget


def test_selected_and_quick_budget(tmp_path):
    r = runner(tmp_path, quick=True)
    res = r.run_all([stage("S1", lambda sc: sc.check("a", "a", C.PASS), budget_min=30, quick_budget_min=5),
                     stage("S2", lambda sc: sc.check("b", "b", C.PASS))], selected={"S1"})
    assert res[0].budget_s == 300.0
    assert res[1].status == C.SKIP and "not selected" in res[1].reason


def test_stage_run_uses_remaining_time_and_records_failures(tmp_path):
    kids = FakeChildren(rc=3)
    r = runner(tmp_path, children=kids)

    def body(sc):
        res = sc.run("child", ["python", "-c", "x"], timeout_s=10_000)
        sc.ok("child_ok", "child exits 0", res.ok, value=res.returncode)

    res = r.run_all([stage("S5", body, budget_min=2)])
    assert kids.calls[0]["timeout_s"] <= 120                     # min(asked, the stage's remaining time)
    assert res[0].status == C.FAIL and res[0].processes[0]["returncode"] == 3
    assert "fake child" in res[0].excerpt and res[0].logs[0].endswith("S5_child.log")


def test_ok_helper_statuses(tmp_path):
    r = runner(tmp_path)

    def body(sc):
        sc.ok("t", "true", True)
        sc.ok("f", "false", False, fail_status=C.WARN)
        sc.ok("n", "none", None)
        sc.ok("b", "blocking", False, blocks=True)

    res = r.run_all([stage("S1", body)])
    st = {c.id: (c.status, c.blocks_pilot) for c in res[0].checks}
    assert st == {"t": (C.PASS, False), "f": (C.WARN, False), "n": (C.SKIP, False), "b": (C.FAIL, True)}
    assert [c.id for c in res[0].blocking_failures] == ["b"]


def test_progress_tail_passes_progress_lines_only(tmp_path):
    from gpuval import proc  # pyrefly: ignore[missing-import]
    log = tmp_path / "child.log"
    got: list[str] = []
    t = proc.ProgressTail(log, got.append, max_lines=3)
    assert t.poll() == 0                                    # no file yet
    log.write_text("noise\n[capture 10:00:00 +1.0s] plan: 1 sequence(s)\n[capture 10:00:01 +2.0s] frame 1/2: s/0 (")
    t.poll()
    assert got == ["[capture 10:00:00 +1.0s] plan: 1 sequence(s)"]   # the unfinished line waits
    with open(log, "a") as f:
        f.write("sequence 1/1)\nmore noise\n" + "".join(f"[progress] p{i}\n" for i in range(5)))
    t.poll()   # 6 new progress lines (the completed frame line + p0..p4), at most 3 shown: summary + the newest 3
    assert got[1:] == ["... (3 progress lines in the step log)", "[progress] p2", "[progress] p3", "[progress] p4"]
    with open(log, "a") as f:
        f.write("[capture 10:00:02 +3.0s] frame 2/2: s/1 (sequence 1/1)\n")
    t.poll()
    assert got[-1].startswith("[capture 10:00:02 +3.0s] frame 2/2: s/1")


def test_each_child_step_gets_an_orientation_banner(tmp_path):
    kids = FakeChildren(rc=0)
    r = runner(tmp_path, children=kids)
    r.run_all([stage("S2", lambda sc: (sc.run("capture_cap_standard", ["python", "-c", "x"]),
                                       sc.run("report_cap_standard", ["python", "-c", "x"])))])
    banners = [ln for ln in r.log_lines if "▶ step" in ln]
    assert len(banners) == 2
    assert "▶ step 1: capture_cap_standard - capture:" in banners[0] and "reads the frames again" in banners[0]
    assert "▶ step 2: report_cap_standard" in banners[1] and "no data reading" in banners[1]
    assert C.step_purpose("equiv_standard").startswith("equivalence:")
