"""W33 workers: frames of interleaved sequences come out one sequence at a time and in order; out-of-order frames
within a sequence stop the capture; the buffer is bounded."""
from __future__ import annotations

import pytest
from gtdebug_capture import timing
from gtdebug_capture.ordering import OrderError, ordered_by_sequence


def run(items, **kw):
    return list(ordered_by_sequence(items, seq_of=lambda x: x[0], idx_of=lambda x: x[1], **kw))


def test_interleaved_sequences_become_contiguous():
    src = [("A", 0), ("B", 0), ("A", 1), ("C", 0), ("B", 1), ("A", 2), ("C", 1), ("B", 2), ("C", 2)]
    assert run(src) == [("A", 0), ("A", 1), ("A", 2), ("B", 0), ("B", 1), ("B", 2), ("C", 0), ("C", 1), ("C", 2)]


def test_max_frames_finishes_a_sequence_early_and_drops_its_extra_frames():
    src = [("A", 0), ("B", 0), ("A", 1), ("B", 1), ("A", 2), ("B", 2), ("B", 3)]
    out = run(src, max_frames=2)
    assert out == [("A", 0), ("A", 1), ("B", 0), ("B", 1)]


def test_single_worker_order_passes_unchanged():
    src = [("A", 0), ("A", 1), ("B", 5), ("B", 6)]
    assert run(src) == src


def test_out_of_order_within_a_sequence_stops():
    with pytest.raises(OrderError, match="num_workers 0"):
        run([("A", 0), ("A", 2), ("A", 1)])


def test_buffer_is_bounded():
    src = [("A", 0)] + [("B", i) for i in range(10)]
    with pytest.raises(OrderError, match="max_frames"):
        run(src, max_buffer=5)
    notes = []
    list(ordered_by_sequence([("A", 0), ("B", 0), ("A", 1)], lambda x: x[0], lambda x: x[1], on_note=notes.append))
    assert notes and "1 frames" in notes[0]


def test_frame_timer_stages_and_summary():
    t = [0.0]
    ft = timing.FrameTimer(clock=lambda: t[0])
    for _ in range(4):
        t[0] += 2.0
        ft.start_frame()       # 2 s data wait
        t[0] += 0.1
        ft.mark("h2d")
        t[0] += 0.3
        ft.mark("forward")
        t[0] += 0.6
        ft.end_frame()         # capture 0.6 s
    s = ft.summary()
    assert s["frames"] == 4 and s["per_frame_s"] == {"data": 2.0, "h2d": 0.1, "forward": 0.3, "capture": 0.6}
    assert s["dominant"] == "data" and s["dominant_share"] == pytest.approx(2 / 3, abs=1e-3)
    assert "num_workers" in s["hint"]
    assert "data wait 2.00 s" in ft.line() and "(data wait 67%)" in ft.line()
    assert ft.summary_text().startswith("timing summary: 4 frames")
