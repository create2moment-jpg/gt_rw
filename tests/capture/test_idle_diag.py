"""Idle stop, per-recording finish over pieces, skip heartbeat, diagnostics lines, stop reasons and the SIGTERM
handler of the batched capture (owner report 2026-12: 292 frames written, then 20+ minutes of nothing kept)."""
from __future__ import annotations

import argparse
import signal
import threading
from typing import Any

import pytest
from gtdebug_capture import run_capture as rc


def _a(**kw):
    return argparse.Namespace(**{"max_frames": None, "max_total_frames": None, "idle_stop_batches": 4, **kw})


def _step(st, a, names, idxs, keep_names=None, keep_count=None):
    valid = [True] * len(names)
    out = rc.select_slots(st, names, idxs, valid, a, keep_names, keep_count)
    rc.note_batch(st, len(valid), len(out))
    return out


def test_pieces_count_toward_the_recording_once_no_slot_holds_it():
    st, a, keep = rc.new_slot_state(), _a(max_frames=4), {"R"}
    _step(st, a, ["R", "R"], [0, 50], keep)          # main 1 + part 2: 1
    _step(st, a, ["R", "R"], [1, 51], keep)          # 2 + 2 = 4, but both slots still hold R
    assert st["per_seq"] == {"R": 2, "R (part 2)": 2} and st["rec_kept"]["R"] == 4
    assert "R" not in st["done"] and not rc.slots_finished(st, a, keep, None)
    _step(st, a, ["X", "X"], [0, 1], keep)           # both pieces ended: R is done by its parts
    assert rc.recording_done(st, a, "R") and rc.slots_finished(st, a, keep, None)


def test_a_concurrent_long_main_and_a_part_do_not_finish_early():
    st, a, keep = rc.new_slot_state(), _a(max_frames=5), {"R"}
    for n in range(3):
        _step(st, a, ["R", "R"], [n, 50 + n], keep)   # main 3 + part 3 = 6 kept >= 5, main still running
    assert st["rec_kept"]["R"] == 6 and st["per_seq"]["R"] == 3
    assert not rc.recording_done(st, a, "R") and not rc.slots_finished(st, a, keep, None)
    _step(st, a, ["R", "R"], [3, 53], keep)
    _step(st, a, ["R", "R"], [4, 54], keep)          # the main sequence reaches --max_frames (as before)
    assert "R" in st["done"] and rc.slots_finished(st, a, keep, None)


def test_short_recording_idle_stop_after_k_batches_not_before():
    st, a, keep = rc.new_slot_state(), _a(max_frames=50), {"R"}
    _step(st, a, ["R"], [0], keep)
    assert not rc.slots_finished(st, a, keep, None)   # R has 1 of 50 frames
    _step(st, a, ["X"], [0], keep)                    # R's stream ended, the rest is not wanted: idle 1
    for n in range(1, 3):
        _step(st, a, ["X"], [n], keep)
        assert not rc.idle_stop_reached(st, a, keep, None), n   # idle 2, 3 of K=4
    _step(st, a, ["X"], [3], keep)
    assert st["idle"] == 4 and rc.idle_stop_reached(st, a, keep, None)


def test_idle_stop_never_while_a_wanted_recording_that_is_not_done_runs():
    st, a, keep = rc.new_slot_state(), _a(max_frames=100), {"R"}
    _step(st, a, ["R", "X"], [0, 0], keep)
    st["idle"] = 99                                  # nothing kept for long, yet R (not done) is in slot 0
    assert not rc.idle_stop_reached(st, a, keep, None)


def test_a_done_recording_running_its_tail_does_not_block_the_idle_stop():
    st, a, keep = rc.new_slot_state(), _a(max_frames=2), {"R", "Z"}
    _step(st, a, ["R", "Z"], [0, 0], keep)
    _step(st, a, ["R", "X"], [1, 0], keep)           # R is done (2 frames) but keeps running; Z ended with 1 frame
    for n in range(2, 8):
        _step(st, a, ["R", "X"], [n, n], keep)       # R's tail: wanted, done, not kept
    assert "R" in st["done"] and not rc.slots_finished(st, a, keep, None)
    assert rc.idle_stop_reached(st, a, keep, None)


def test_idle_stop_needs_every_wanted_recording_seen_and_k_zero_disables():
    st, a, keep = rc.new_slot_state(), _a(), {"R", "Z"}
    for n in range(10):
        _step(st, a, ["X"], [n], keep)
    assert not rc.idle_stop_reached(st, a, keep, None)   # Z never seen
    st2, off = rc.new_slot_state(), _a(idle_stop_batches=0)
    for n in range(10):
        _step(st2, off, ["R" if n == 0 else "X"], [n], {"R"})
    assert not rc.idle_stop_reached(st2, off, {"R"}, None)
    assert not rc.idle_stop_reached(rc.new_slot_state(), _a(), None, None)   # no selection: nothing to wait for


def test_idle_stop_with_a_count_selection():
    st, a = rc.new_slot_state(), _a(max_frames=9)
    _step(st, a, ["A"], [0], None, 1)
    for n in range(5):
        _step(st, a, ["B"], [n], None, 1)
    assert rc.idle_stop_reached(st, a, None, 1)


def test_skip_heartbeat_and_line():
    hb = rc.SkipHeartbeat(30.0, now=0.0)
    assert not hb.due(29.0) and hb.due(30.0) and not hb.due(31.0)
    assert rc.skip_line(1234) == ("reading data, nothing to keep for the selected sequences: 1234 frames skipped "
                                  "since the last kept frame")


def test_status_line_format_and_slots():
    st, a = rc.new_slot_state(), _a(max_frames=2)
    rc.select_slots(st, ["rec_aaaaaaaaaaaaaaaaaaaa", "R"], [0, 0], [True, False], a, {"rec_aaaaaaaaaaaaaaaaaaaa"}, None)
    assert rc.slots_text(st) == "~aaaaaaaaaaaaa/1 -"
    c = rc.slot_counts(st)
    assert c == {"read": 2, "kept": 1, "not_selected": 0, "padded": 1, "beyond": 0}
    line = rc.status_line(c, rc.slots_text(st), 0, 1, 10.0)
    assert line == ("[status] read 2 frames (kept 1, not selected 0, padded 1, beyond max_frames 0) | slots: "
                    "~aaaaaaaaaaaaa/1 - | wanted recordings: done 0/1 | fps (kept) 0.10")
    assert "done -" in rc.status_line(c, "-", 0, None, 10.0)


def test_stall_warning_fires_once_per_episode():
    d = rc.Diag(every_s=30, stall_s=60, stall_batches=3, now=0.0)
    def why() -> str:
        return "because"
    out: list[str] = []
    for i in range(1, 8):
        d.resumed(float(i))
        out += [x for x in d.tick(0, lambda: "S", why, float(i)) if "[stall]" in x]
    assert len(out) == 1 and "no frame kept" in out[0] and "because" in out[0]
    d.resumed(8.0)
    assert d.tick(1, lambda: "S", why, 8.0) == []          # a kept frame ends the episode
    more: list[str] = []
    for i in range(9, 14):
        d.resumed(float(i))
        more += [x for x in d.tick(1, lambda: "S", why, float(i)) if "[stall]" in x]
    assert len(more) == 1                                  # a new episode warns once more


def test_loader_gap_and_status_cadence():
    d = rc.Diag(every_s=30, stall_s=60, stall_batches=999, now=0.0)
    assert d.tick(1, lambda: "STATUS", lambda: "w", 5.0) == []       # the clocks start at the first batch
    d.resumed(5.0)
    lines = d.tick(2, lambda: "STATUS", lambda: "w", 100.0)
    assert lines[0] == "WARNING [stall] the loader produced no batch for 95 s" and lines[-1] == "STATUS"
    d.resumed(101.0)
    assert d.tick(3, lambda: "STATUS", lambda: "w", 110.0) == []   # status again only after 30 s


def test_stall_clocks_start_at_the_first_batch_not_at_the_setup():
    d = rc.Diag(every_s=30, stall_s=60, stall_batches=3, now=0.0)    # created before a 10 minute data setup
    assert d.tick(0, lambda: "S", lambda: "why", 600.0) == []


def test_busy_wanted_recording_is_not_a_stall():
    d = rc.Diag(every_s=1e9, stall_s=60, stall_batches=3, now=0.0)
    for i in range(1, 50):
        d.resumed(float(i))
        assert d.tick(0, lambda: "S", lambda: "why", float(i), busy=True) == []


def test_stall_why_texts():
    assert "none in a slot: reading the rest of the split; the idle stop triggers after 64 batches" in rc.stall_why(
        True, False, 64)
    assert "idle stop is off" in rc.stall_why(True, False, 0)
    assert "running in a slot" in rc.stall_why(True, True, 64)
    assert "waiting" in rc.stall_why(False, False, 64)


def test_stop_reasons_and_summary():
    assert rc.stop_reason(_a()) == "end of data"
    assert rc.stop_reason(_a(finished_early=True, max_frames=5)) == "max_frames reached"
    assert rc.stop_reason(_a(wall_capped_s=3.0)) == "wall cap"
    assert rc.stop_reason(_a(idle_stopped={"k": 4, "skipped": 9})) == "idle stop"
    assert rc.stop_reason(_a(user_stopped=True)) == "stopped by user"
    assert rc.stop_reason(_a(), KeyboardInterrupt) == "stopped by user"
    assert rc.stop_reason(_a(), RuntimeError) == "failed"
    c = {"read": 10, "kept": 6, "not_selected": 3, "padded": 1, "beyond": 0}
    assert rc.summary_line(c, "idle stop", 12.34) == ("[summary] read 10 frames: kept 6, not selected 3, padded 1, "
                                                       "beyond max_frames 0 | stop reason: idle stop | wall 12.3 s")
    assert "idleness" in (rc.idle_stop_note(_a(idle_stopped={"k": 4, "skipped": 9})) or "")
    assert rc.idle_stop_note(_a()) is None and rc.stopped_note(_a()) is None
    assert "stopped by the user" in (rc.stopped_note(_a(user_stopped=True)) or "")


def test_idle_stop_ready_pure():
    assert rc.idle_stop_ready(4, 4, True, False)
    assert not rc.idle_stop_ready(3, 4, True, False)
    assert not rc.idle_stop_ready(4, 4, True, True)
    assert not rc.idle_stop_ready(4, 4, False, False)
    assert not rc.idle_stop_ready(99, 0, True, False)


class _Sig:
    SIGTERM = 15
    SIGINT = 2

    def __init__(self):
        self.handlers: dict[int, Any] = {15: "old-term", 2: "old-int"}

    def signal(self, num, fn):
        old = self.handlers[num]
        self.handlers[num] = fn
        return old

    def getsignal(self, num):
        return self.handlers[num]


def test_sigterm_handler_raises_once_flags_after_and_restores():
    a, sig = _a(), _Sig()
    old = rc.install_stop_handler(a, sig)
    assert old == {15: "old-term", 2: "old-int"}
    with pytest.raises(KeyboardInterrupt):
        sig.handlers[15](15, None)
    assert a.user_stopped is True
    sig.handlers[15](15, None)                       # a second signal only sets the flag
    rc.flag_only_handlers(a, sig)                    # finalizing: SIGINT / SIGTERM never raise
    a.user_stopped = False
    sig.handlers[2](2, None)
    sig.handlers[15](15, None)
    assert a.user_stopped is True
    rc.restore_handlers(old, sig)
    assert sig.handlers == {15: "old-term", 2: "old-int"}


def test_stop_handler_not_installed_off_the_main_thread():
    res: list = []
    t = threading.Thread(target=lambda: res.append(rc.install_stop_handler(_a())))
    t.start()
    t.join()
    assert res == [{}]


def test_real_sigterm_runs_the_finally_path():
    """A generator-like capture loop: the handler's KeyboardInterrupt unwinds through ``finally`` (which finalizes
    the bundle in main)."""
    if not hasattr(signal, "raise_signal"):
        pytest.skip("no raise_signal")
    a, finalized = _a(), []
    old = rc.install_stop_handler(a)
    try:
        with pytest.raises(KeyboardInterrupt):
            try:
                signal.raise_signal(signal.SIGTERM)
            finally:
                finalized.append(rc.stop_reason(a, KeyboardInterrupt))
    finally:
        rc.restore_handlers(old)
    assert finalized == ["stopped by user"] and a.user_stopped


def _simulate(lengths: dict[str, list[range]], order: list[str], bsz: int, a, keep_count=None, keep_names=None):
    """A tiny loader: recordings (pieces = frame ranges) are fed to bsz slots as slots free up; returns the state, the
    number of batches read and why the loop ended."""
    queue = [(r, i) for r in order for piece in lengths[r] for i in piece]
    streams: list[list[tuple[str, int]]] = []
    cur: list[tuple[str, int]] = []
    for item in queue:   # one stream per piece
        if cur and (cur[-1][0] != item[0] or item[1] != cur[-1][1] + 1):
            streams.append(cur)
            cur = []
        cur.append(item)
    streams.append(cur)
    st = rc.new_slot_state()
    slots: list[list[tuple[str, int]]] = [[] for _ in range(bsz)]
    batches = 0
    while streams or any(slots):
        names, idxs, valid = [], [], []
        for b in range(bsz):
            if not slots[b] and streams:
                slots[b] = streams.pop(0)
            if slots[b]:
                n, i = slots[b].pop(0)
                names.append(n)
                idxs.append(i)
                valid.append(True)
            else:
                names.append("pad")
                idxs.append(0)
                valid.append(False)
        out = rc.select_slots(st, names, idxs, valid, a, keep_names, keep_count)
        rc.note_batch(st, sum(valid), len(out))
        batches += 1
        if rc.slots_finished(st, a, keep_names, keep_count):
            return st, batches, "finished"
        if rc.idle_stop_reached(st, a, keep_names, keep_count):
            return st, batches, "idle"
    return st, batches, "end"


def test_owner_setup_ten_recordings_292_of_300():
    """--sequences 10 --max_frames 30 --batch 4: one recording has only 22 frames, one is cut by a frame gap into two
    pieces of 15 + 15 (parts); 40 more recordings follow in the split. The run must end by the idle stop, long before
    the end of the split, and say which recording fell short."""
    lengths = {f"rec{n:02d}": [range(30)] for n in range(10)}
    lengths["rec03"] = [range(22)]
    lengths["rec07"] = [range(15), range(25, 40)]
    for n in range(40):
        lengths[f"zz{n:02d}"] = [range(30)]
    order = list(lengths)
    a = _a(max_frames=30, idle_stop_batches=8)
    st, batches, why = _simulate(lengths, order, 4, a, keep_count=10)
    total_batches = 50 * 30 // 4   # batches the whole split needs
    assert why == "idle" and batches < total_batches // 2
    assert st["total"] == 292 and "rec07" in st["done"]   # parts + main reach 30
    a.idle_stopped = {"k": 8, "skipped": st["skipped"]}
    assert rc.stop_reason(a) == "idle stop"
    text = rc.slots_shortfall_text(st, None, 10, 300, 30, True)
    assert text == "292/300 frames: recording rec03 had only 22 frames (short by 8 of --max_frames 30)"
    line = rc.status_line(rc.slot_counts(st), "-", 9, 10, 5.0, short=text)
    assert line.endswith("| short: " + text)
    assert "stop reason: idle stop" in rc.summary_line(rc.slot_counts(st), "idle stop", 5.0, text)


def test_shortfalls_skip_running_and_unseen_recordings():
    kept = {"A": 30, "B": 10}
    assert rc.shortfalls(kept, ["A", "B", "C"], 30) == [("B", 10), ("C", 0)]
    assert rc.shortfalls(kept, ["A", "B", "C"], 30, {"B"}) == [("C", 0)]
    assert rc.shortfalls(kept, ["B"], None) == []
    assert "gave no frame" in rc.shortfall_text(0, 30, [("C", 0)], 30)
    assert rc.shortfall_text(1, 30, [(f"r{i}", 0) for i in range(7)], 30).endswith("; and 2 more")


def test_shortfall_note_is_information_only():
    a = _a(max_frames=30)
    assert rc.shortfall_note(a) is None
    a.run_diag = (dict, None, lambda: "292/300 frames: recording rec03 had only 22 frames (short by 8 of --max_frames 30)")
    assert (rc.shortfall_note(a) or "").startswith("info: 292/300 frames")
    a.run_diag = (dict, None, lambda: "")
    assert rc.shortfall_note(a) is None
    assert "WARNING" not in rc.summary_line({"read": 1, "kept": 1, "not_selected": 0, "padded": 0, "beyond": 0},
                                            "end of data", 1.0, "1/1 frames: recording x had only 1 frames")


# ---------------------------------------------------------------- fake loader through the real iterate_* wiring
class _Meta:
    def __init__(self, names, idxs):
        self.sequence_name, self.frame_idx = names, idxs


def _install_fakes(monkeypatch, batches):
    """The reference modules iterate_* import, replaced by fakes; ``batches`` is an iterator the data module serves."""
    import sys
    import types

    class K:
        FRAME_META = "FRAME_META"
        DATA = "DATA"
        VALID = "VALID"

    mods = {}
    for name in ("xcontract", "xcontract.data", "xcontract.data.definitions", "xtorch_usecases",
                 "xtorch_usecases.multimodal", "xtorch_usecases.multimodal.modules"):
        mods[name] = types.ModuleType(name)
    inputs = types.SimpleNamespace(InputDataId=K)
    usage = types.SimpleNamespace(ValueKey=K)

    class DM:
        def setup(self, stage):
            return None

        def predict_dataloader(self):
            return batches

        def teardown(self, stage):
            return None

    data = types.SimpleNamespace(get_data_module=lambda config: DM())
    for name, m in {**mods, "xcontract.data.definitions.inputs": inputs, "xcontract.data.definitions.usage": usage,
                    "xtorch_usecases.multimodal.modules.data": data}.items():
        monkeypatch.setitem(sys.modules, name, m)
    return K


def _slot_batches(K, lengths, order, bsz, counter):
    streams = [[(r, i) for i in range(lengths[r])] for r in order]
    slots = [[] for _ in range(bsz)]
    while streams or any(slots):
        names, idxs, valid = [], [], []
        for b in range(bsz):
            if not slots[b] and streams:
                slots[b] = streams.pop(0)
            if slots[b]:
                n, i = slots[b].pop(0)
                names.append(n)
                idxs.append(i)
                valid.append(True)
            else:
                names.append("pad")
                idxs.append(0)
                valid.append(False)
        counter[0] += 1
        yield {K.FRAME_META: {K.DATA: _Meta(names, idxs), K.VALID: valid}}


def _single_batches(K, lengths, order, counter):
    for r in order:
        for i in range(lengths[r]):
            counter[0] += 1
            yield {K.FRAME_META: {K.DATA: _Meta([r], [i]), K.VALID: [True]}}


def _owner_lengths():
    lengths = {f"rec{n:02d}": 120 for n in range(10)}
    lengths["rec03"] = 22
    lengths.update({f"zz{n:02d}": 120 for n in range(40)})
    return lengths


def _cfg():
    return types_ns(loomy_data_config=types_ns(shuffle_level="None", iterator_configs={"detection": {"task_identifiers": ["t"]}}))


def types_ns(**kw):
    return argparse.Namespace(**kw)


def test_owner_setup_through_iterate_slots(monkeypatch, capsys):
    """--sequences 10 --max_frames 30 --batch 4, K = 64: recordings are 4x longer than max_frames, rec03 has 22
    frames, 40 recordings follow. The real iterate_slots stops by the idle stop and says which recording fell short."""
    counter = [0]
    lengths = _owner_lengths()
    order = list(lengths)
    K = _install_fakes(monkeypatch, None)
    _install_fakes(monkeypatch, _slot_batches(K, lengths, order, 4, counter))
    a = rc.parse_args(["--random_weights", "--sequences", "10", "--max_frames", "30", "--batch", "4"])
    assert a.idle_stop_batches == 64
    kept = sum(len(slots) for _b, slots in rc.iterate_slots(_cfg(), a))
    total_batches = sum(lengths.values()) // 4
    assert kept == 292 and a.idle_stopped and rc.stop_reason(a) == "idle stop"
    assert counter[0] < total_batches // 2
    text = rc.end_text(a)
    assert "292/300 frames: recording rec03 had only 22 frames (short by 8 of --max_frames 30)" in text
    assert "stop reason: idle stop" in text
    out = capsys.readouterr().out
    assert "stopping: every selected recording was read" in out


def test_batch1_names_finish_without_idle(monkeypatch):
    counter = [0]
    lengths = {f"rec{n:02d}": 120 for n in range(10)} | {f"zz{n}": 120 for n in range(20)}
    K = _install_fakes(monkeypatch, None)
    _install_fakes(monkeypatch, _single_batches(K, lengths, list(lengths), counter))
    names = ",".join(f"rec{n:02d}" for n in range(10))
    a = rc.parse_args(["--random_weights", "--sequences", names, "--max_frames", "30"])
    kept = sum(1 for _ in rc.iterate_batches(_cfg(), a))
    assert kept == 300 and a.finished_early and rc.stop_reason(a) == "max_frames reached"
    assert counter[0] <= 9 * 120 + 30 and not getattr(a, "idle_stopped", None)


@pytest.mark.parametrize("sel", ["names", "count"])
def test_batch1_short_recording_stops_by_idle(monkeypatch, sel):
    counter = [0]
    lengths = _owner_lengths()
    K = _install_fakes(monkeypatch, None)
    _install_fakes(monkeypatch, _single_batches(K, lengths, list(lengths), counter))
    seq = ",".join(f"rec{n:02d}" for n in range(10)) if sel == "names" else "10"
    a = rc.parse_args(["--random_weights", "--sequences", seq, "--max_frames", "30"])
    kept = sum(1 for _ in rc.iterate_batches(_cfg(), a))
    assert kept == 292 and a.idle_stopped and rc.stop_reason(a) == "idle stop"
    assert counter[0] < sum(lengths.values()) // 2
    assert "recording rec03 had only 22 frames" in a.run_diag[2]()


def test_total_frame_cap_is_its_own_reason_without_shortfall_note(monkeypatch):
    counter = [0]
    lengths = {f"rec{n:02d}": 120 for n in range(3)}
    K = _install_fakes(monkeypatch, None)
    _install_fakes(monkeypatch, _slot_batches(K, lengths, list(lengths), 2, counter))
    a = rc.parse_args(["--random_weights", "--sequences", "3", "--max_frames", "30", "--max_total_frames", "40",
                       "--batch", "2"])
    list(rc.iterate_slots(_cfg(), a))
    assert rc.stop_reason(a) == "total frame cap" and rc.shortfall_note(a) is None


def test_frame_shuffle_disables_the_idle_stop(monkeypatch):
    counter = [0]
    lengths = _owner_lengths()
    K = _install_fakes(monkeypatch, None)
    _install_fakes(monkeypatch, _single_batches(K, lengths, list(lengths)[:12], counter))
    a = rc.parse_args(["--random_weights", "--sequences", "10", "--max_frames", "30"])
    cfg = types_ns(loomy_data_config=types_ns(shuffle_level=types_ns(value="Frame")))
    list(rc.iterate_batches(cfg, a))
    assert a.idle_stop_batches == 0 and "disabled" in (rc.idle_disabled_note(a) or "")
    assert not getattr(a, "idle_stopped", None)
    assert rc.frame_shuffled(types_ns()) is False


def test_negative_idle_stop_is_rejected():
    with pytest.raises(SystemExit):
        rc.parse_args(["--random_weights", "--idle-stop-batches", "-1"])
    assert rc.parse_args(["--random_weights", "--idle-stop-batches", "0"]).idle_stop_batches == 0


# ---------------------------------------------------------------- loader drops, broken pipe, profiler skip stage
def test_loomy_drop_watch_counts_per_recording_and_explains_shortfalls():
    import logging

    w = rc.LoomyDropWatch()
    w.attach()
    try:
        log = logging.getLogger(rc.DROP_LOGGER)
        log.warning("37 frames were dropped out of the recording (rec03)")
        log.warning("10 frames were dropped out of the recording (rec03)")
        log.warning("unrelated message")
    finally:
        w.detach()
    logging.getLogger(rc.DROP_LOGGER).warning("5 frames were dropped out of the recording (late)")
    assert w.counts == {"rec03": 47} and w.total == 47
    t = rc.shortfall_text(292, 300, [("rec03", 22)], 30, drops=w.counts)
    assert t.endswith("(short by 8 of --max_frames 30; Loomy reported 47 dropped frames of this recording)")
    c = {"read": 1, "kept": 1, "not_selected": 0, "padded": 0, "beyond": 0}
    assert "| Loomy reported 47 dropped frames" in rc.status_line(c, "-", 0, 1, 1.0, dropped=47)
    assert "Loomy reported 47 dropped frames" in rc.summary_line(c, "end of data", 1.0, dropped=47)
    assert rc.drops_of({"rec03": 5, "rec03x": 9}, "rec03") == 5          # exact match first
    assert rc.drops_of({"rec03x": 9}, "rec03") == 9                      # prefix only as a fallback


def test_drop_watch_keeps_the_console_warning_when_nothing_is_configured(capfd):
    """An unconfigured logger shows WARNING through logging.lastResort (stderr); the watch must not hide it."""
    import logging

    root = logging.getLogger()
    saved, root.handlers = root.handlers[:], []
    lg = logging.getLogger(rc.DROP_LOGGER)
    lg_saved, lg.handlers = lg.handlers[:], []
    try:
        w = rc.LoomyDropWatch()
        w.attach()
        assert w.passthrough is True
        lg.warning("3 frames were dropped out of the recording (recA)")
        w.detach()
        lg.warning("4 frames were dropped out of the recording (recB)")
    finally:
        root.handlers = saved
        lg.handlers = lg_saved
    err = capfd.readouterr().err
    assert "3 frames were dropped out of the recording (recA)" in err      # still printed while attached
    assert "4 frames were dropped out of the recording (recB)" in err      # and after the detach
    assert err.count("recA") == 1                                            # not printed twice
    assert w.counts == {"recA": 3}


def test_drop_watch_does_not_duplicate_a_configured_handler(caplog):
    import logging

    w = rc.LoomyDropWatch()
    with caplog.at_level(logging.WARNING, logger=rc.DROP_LOGGER):
        w.attach()
        try:
            assert w.passthrough is False   # the logger already has handlers (pytest's): no extra output
            logging.getLogger(rc.DROP_LOGGER).warning("2 frames were dropped out of the recording (r)")
        finally:
            w.detach()
    assert w.counts == {"r": 2}


def test_worker_runs_say_the_drop_count_is_unavailable():
    a = _a(drops_unavailable=True,
           run_diag=(lambda: {"read": 1, "kept": 1, "not_selected": 0, "padded": 0, "beyond": 0}, rc.Diag(),
                     lambda: ""))
    assert "loader drop count not available with data workers" in rc.end_text(a)
    assert "Loomy reported 0" not in rc.end_text(a)


class _DeadStdout:
    def write(self, *_a):
        raise BrokenPipeError

    def flush(self):
        raise BrokenPipeError


def test_a_dead_log_pipe_does_not_raise_in_the_finalize_path(monkeypatch):
    monkeypatch.setattr("sys.stdout", _DeadStdout())
    rc.safe_progress("x")
    rc.safe_print("y", flush=True)
    a = _a(run_diag=(lambda: {"read": 1, "kept": 1, "not_selected": 0, "padded": 0, "beyond": 0},
                     rc.Diag(), lambda: ""))
    rc.end_summary(a, KeyboardInterrupt)             # must not raise: finalize runs before it anyway
    with pytest.raises(BrokenPipeError):
        rc.progress("unguarded")                     # (the plain progress still raises: only the guard is safe)


def test_profiler_skip_stage_follows_the_contract():
    from gtdebug_capture.perf.config import PerfConfig
    from gtdebug_capture.perf.profiler import Profiler

    t = [0.0]
    p = Profiler(PerfConfig.from_env("L0", "cli", {}), clock=lambda: t[0])

    def gen():
        for i in range(2):
            t[0] += 0.010            # a batch that keeps nothing
            p.skip(0.010)
            t[0] += 0.004            # the batch that is kept
            yield i
        t[0] += 0.020                # the tail: charged to data_tail, never to a forward
        p.skip(0.020)

    for idx, _ in enumerate(p.instrument_iter(gen())):
        p.begin_forward(idx, 1)
        t[0] += 0.006
        p.mark("forward")
        p.end_forward()
    fw = [r for r in p._records if r.get("t") == "f"]
    assert [round(r["ms"]["skip"], 3) for r in fw] == [10.0, 10.0]
    assert [round(r["ms"]["data"], 3) for r in fw] == [4.0, 4.0]
    for r in fw:   # stages (incl. skip) sum to wall_ms
        assert abs(sum(r["ms"].values()) - r["wall_ms"]) <= 0.02 * r["wall_ms"]
    assert any(r.get("name") == "data_tail" for r in p._records)


def test_null_profiler_skip_is_inert():
    from gtdebug_capture import perf_gate as G

    assert G.NULL.skip(1.0) is None


def test_drop_watch_does_not_duplicate_when_root_logging_is_configured_after_attach():
    import io
    import logging as L

    root = L.getLogger()
    saved = root.handlers[:]
    lg = L.getLogger(rc.DROP_LOGGER)
    saved_lg = lg.handlers[:]
    root.handlers[:] = []
    lg.handlers[:] = []
    w = rc.LoomyDropWatch()
    try:
        w.attach()
        buf = io.StringIO()
        h = L.StreamHandler(buf)
        root.addHandler(h)        # configured late, as an import-time basicConfig would
        err = io.StringIO()
        import contextlib
        with contextlib.redirect_stderr(err):
            lg.warning("8 frames were dropped out of the recording (recX)")
        assert buf.getvalue().count("8 frames were dropped") == 1
        assert "8 frames were dropped" not in err.getvalue()
        assert w.counts == {"recX": 8}
    finally:
        w.detach()
        root.handlers[:] = saved
        lg.handlers[:] = saved_lg


# ---------------------------------------------------------------------------------------------------------------
# --max_frames -1: no limit per sequence (EVAL_FRAMES=-1): selected recordings are read to their end, the rest is not
# ---------------------------------------------------------------------------------------------------------------

def test_max_frames_minus_one_means_no_limit_zero_stays_zero_other_negatives_are_refused(capsys):
    assert rc.parse_args(["--max_frames", "-1"]).max_frames is None
    assert rc.parse_args(["--max_frames", "0"]).max_frames == 0
    for bad in ("-2", "-100"):
        with pytest.raises(SystemExit) as e:
            rc.parse_args(["--max_frames", bad])
        assert e.value.code == 2
    assert "only -1" in capsys.readouterr().err
    assert rc.parse_args(["--max_frames", "7"]).max_frames == 7
    assert rc.parse_args([]).max_frames is None


def test_no_limit_pure_helpers():
    assert rc.plan_total(3, None, None) is None and rc.plan_text(3, None, None) == "plan: 3 sequence(s), all their frames"
    assert "frame 5 of it" in rc.frame_text(5, None, "R", 4, 1, 3, 5, None, 2.0)
    assert rc.shortfalls({"R": 3}, ["R"], None) == [] and rc.names_finished({"R"}, {"R": 99}, None) is False
    assert rc.stop_reason(_a(finished_early=True)) == rc.NO_LIMIT_DONE == "all frames of the selected sequences"
    assert rc.stop_reason(_a(finished_early=True, max_frames=5)) == "max_frames reached"


@pytest.mark.parametrize("sel", ["names", "count"])
def test_batch1_no_limit_reads_selected_recordings_fully_and_stops(monkeypatch, sel):
    counter = [0]
    lengths = {"rec00": 50, "rec01": 70, "rec02": 40} | {f"zz{n}": 120 for n in range(30)}
    K = _install_fakes(monkeypatch, None)
    _install_fakes(monkeypatch, _single_batches(K, lengths, list(lengths), counter))
    pick = "rec00,rec01" if sel == "names" else "2"
    a = rc.parse_args(["--random_weights", "--sequences", pick, "--max_frames", "-1"])
    kept = sum(1 for _ in rc.iterate_batches(_cfg(), a))
    assert kept == 120 and a.finished_early and not getattr(a, "idle_stopped", None)   # 50 + 70: every frame
    assert counter[0] <= 120 + 1 and rc.stop_reason(a) == "all frames of the selected sequences"   # +1: first frame of the next
    assert "stop reason: all frames of the selected sequences" in rc.end_text(a)


def test_batch1_no_limit_names_selected_later_in_the_data(monkeypatch):
    counter = [0]
    lengths = {"aa": 30, "rec00": 50, "bb": 30, "rec01": 20} | {f"zz{n}": 120 for n in range(30)}
    K = _install_fakes(monkeypatch, None)
    _install_fakes(monkeypatch, _single_batches(K, lengths, list(lengths), counter))
    a = rc.parse_args(["--random_weights", "--sequences", "rec00,rec01", "--max_frames", "-1"])
    kept = sum(1 for _ in rc.iterate_batches(_cfg(), a))
    assert kept == 70 and a.finished_early and counter[0] <= 30 + 50 + 30 + 20 + 1   # the zz recordings are never read


def test_batched_no_limit_stops_when_the_selected_recordings_left_their_slots(monkeypatch):
    counter = [0]
    lengths = {f"rec{n:02d}": 40 for n in range(4)} | {f"zz{n:02d}": 120 for n in range(40)}
    K = _install_fakes(monkeypatch, None)
    _install_fakes(monkeypatch, _slot_batches(K, lengths, list(lengths), 4, counter))
    a = rc.parse_args(["--random_weights", "--sequences", "4", "--max_frames", "-1", "--batch", "4"])
    kept = sum(len(slots) for _b, slots in rc.iterate_slots(_cfg(), a))
    assert kept == 160 and a.finished_early and not getattr(a, "idle_stopped", None)
    assert counter[0] < (160 + 3 * 4 * 4) // 4 + 8   # a few batches past the end, not the 40 other recordings
    assert rc.stop_reason(a) == rc.NO_LIMIT_DONE and rc.slots_shortfall_text(rc.new_slot_state(), None, 4, None, None, True, a) == ""


def test_no_limit_with_frame_shuffle_does_not_conclude_early(monkeypatch):
    counter = [0]
    lengths = {"rec00": 30, "rec01": 30, "zz0": 30}
    K = _install_fakes(monkeypatch, None)
    _install_fakes(monkeypatch, _single_batches(K, lengths, list(lengths), counter))
    cfg = types_ns(loomy_data_config=types_ns(shuffle_level="FRAME"))
    a = rc.parse_args(["--random_weights", "--sequences", "rec00", "--max_frames", "-1"])
    kept = sum(1 for _ in rc.iterate_batches(cfg, a))
    assert kept == 30 and not getattr(a, "finished_early", False) and counter[0] == 90   # read to the end of the data


def test_no_limit_early_stop_needs_exactly_one_active_iterator(monkeypatch, capsys):
    """Several iterator configs go through RoundRobinBalancingIterator (pieces interleave): read to the end, say so once."""
    two = types_ns(loomy_data_config=types_ns(shuffle_level="None", iterator_configs={
        "detection": {"task_identifiers": ["det"]}, "occupancy": {"task_identifiers": ["occ"]}}),
        multi_task_collection=lambda: types_ns(enabled_task_to_config={"det": 1, "occ": 1}))
    one_active = types_ns(loomy_data_config=two.loomy_data_config,
                          multi_task_collection=lambda: types_ns(enabled_task_to_config={"det": 1}))   # occupancy not enabled
    assert rc.active_iterators(two) == 2 and rc.active_iterators(one_active) == 1 and rc.active_iterators(_cfg()) == 1
    assert rc.active_iterators(types_ns()) == -1
    a = rc.parse_args(["--random_weights", "--max_frames", "-1"])
    assert rc.no_limit_stop_ok(two, a) is False and rc.no_limit_stop_ok(two, a) is False
    assert capsys.readouterr().out.count("Loomy iterator configs are active") == 1       # one line, not per call
    assert rc.no_limit_stop_ok(one_active, rc.parse_args(["--random_weights"])) is True
    counter = [0]
    lengths = {"rec00": 30, "rec01": 30} | {f"zz{n}": 30 for n in range(6)}
    K = _install_fakes(monkeypatch, None)
    _install_fakes(monkeypatch, _single_batches(K, lengths, list(lengths), counter))
    b = rc.parse_args(["--random_weights", "--sequences", "rec00", "--max_frames", "-1"])
    kept = sum(1 for _ in rc.iterate_batches(two, b))
    assert kept == 30 and not getattr(b, "finished_early", False)   # no early "left the recording" conclusion
    assert b.idle_stopped and rc.stop_reason(b) == "idle stop" and counter[0] > 30 + 8   # the idle stop ends it, after more reads


def test_batch1_skipped_frames_are_not_reported_as_a_loader_stall(monkeypatch, capsys):
    """Owner run 2026-12-21 (batch 1, 2 s per frame): frames the capture skips (beyond --max_frames) still come from
    the loader. Only kept frames reset the loader clock before, so every skipped frame after 60 s printed
    "WARNING [stall] the loader produced no batch for N s"."""
    clock = [0.0]

    def frames():
        for r in ("rec00", "rec01"):
            for i in range(120):
                clock[0] += 2.0                       # the loader takes 2 s per frame
                yield {K.FRAME_META: {K.DATA: _Meta([r], [i]), K.VALID: [True]}}

    K = _install_fakes(monkeypatch, None)
    _install_fakes(monkeypatch, frames())
    monkeypatch.setattr(rc.time, "monotonic", lambda: clock[0])
    a = rc.parse_args(["--random_weights", "--sequences", "rec00,rec01", "--max_frames", "30"])
    kept = sum(1 for _ in rc.iterate_batches(_cfg(), a))
    out = capsys.readouterr().out
    assert kept == 60
    assert "the loader produced no batch" not in out


def test_status_line_says_when_done_is_not_knowable():
    c = {"read": 5, "kept": 4, "not_selected": 1, "padded": 0, "beyond": 0}
    assert "done ?/4 (known at the end)" in rc.status_line(c, "-", -1, 4, 10.0)
    assert "done 2/4 |" in rc.status_line(c, "-", 2, 4, 10.0)

