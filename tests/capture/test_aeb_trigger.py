"""Recorder trigger ``aeb_activation``: fires at the configured stage with the configured window, follows escalations,
keeps the light data of every frame, and never stops a capture (broken core / profile / surrogate). Stdlib only."""
import math
import os
import sys
import tempfile
import unittest
from unittest import mock

from gtdebug_capture.recorder import RecorderConfig, aeb_core
from gtdebug_capture.recorder.aeb_trigger import AebActivation
from gtdebug_capture.recorder.core import FlightRecorder
from gtdebug_capture.recorder.triggers import DEFAULT_TRIGGERS, TRIGGERS, TriggerContext, build_triggers

DT_NS = 66_666_667          # 15 Hz
CLASSES = ["car", "truck", "pedestrian", "cyclist"]


def scene_ctx(i, ego_v=15.0, lead_x0=60.0, tid=3, seq="s"):
    """Ego at ego_v m/s towards a STATIONARY car (track 3) lead_x0 m ahead at frame 0."""
    x = lead_x0 - ego_v * i / 15.0
    dets = [] if x < 4.0 else [{"id": 0, "query": 5, "cls": 0, "score": 0.9, "center": [x, 0.0, 0.8], "size": [4.5, 1.9, 1.6],
                                "yaw": 0.0, "velocity": [0.0, 0.0], "track_id": tid}]
    return TriggerContext(seq_id=seq, index=i, timestamp_ns=1_000_000_000 + i * DT_NS, detections=dets,
                          ego_motion={"velocity": [ego_v, 0.0], "yaw_rate": 0.0}, class_names=CLASSES, score_threshold=0.3)


def rel_ctx(i, seq="s"):
    """Same drive, ego motion only as rel_ego the way AbsoluteEgoTracker writes it: dt_s = 0.0 on the first frame of a sequence."""
    c = scene_ctx(i, seq=seq)
    c.ego_motion = None
    dt = 0.0 if i == 0 else 1 / 15
    c.rel_ego = {"curr_T_prev": [[1, 0, 0, -15.0 * dt], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], "dt_s": dt}
    return c


def trigger(**kw) -> AebActivation:
    t = build_triggers([("aeb_activation", kw)])[0]
    assert isinstance(t, AebActivation)
    return t


class Fires(unittest.TestCase):
    def test_opt_in_only(self):
        self.assertNotIn("aeb_activation", DEFAULT_TRIGGERS)
        self.assertNotIn("aeb_activation", TRIGGERS)
        self.assertNotIn("aeb_activation", [t.id for t in build_triggers([])])
        self.assertEqual(build_triggers([("aeb_activation", {})])[0].id, "aeb_activation")

    def test_fires_at_the_stage_with_window_and_escalates(self):
        t = trigger()
        fired = {}
        for i in range(60):
            for e in t.run(scene_ctx(i)):
                fired[i] = e
        self.assertIsNone(t.unavailable, t.unavailable)
        stages = [(i, e["stage"]) for i, e in sorted(fired.items())]
        self.assertEqual([s for _i, s in stages], ["fcw", "partial", "full"])     # rising edge, then each escalation
        i_fcw = stages[0][0]
        # 1 m per frame from 60 m: TTC 2.6 s = gap 39 m (centre distance minus the ego front and half the length)
        self.assertTrue(13 <= i_fcw <= 17, stages)
        e = fired[i_fcw]
        self.assertEqual(e["window"], {"pre": 60, "post": 23})                  # 4.0 s / 1.5 s at 15 Hz (1.5 * 15 = 22.5 -> 23)
        self.assertEqual(e["track_id"], 3)
        self.assertLessEqual(e["ttc_s"], 2.6)

    def test_stage_parameter_and_seconds(self):
        t = trigger(stage="full", pre_s=2.0, post_s=1.0, fps=10)
        got = [e for i in range(60) for e in t.run(scene_ctx(i))]
        self.assertEqual([e["stage"] for e in got], ["full"])
        # the timestamps say 15 Hz: post = 1.0 s * 15; pre = 2.0 s * 15 = 30 is clamped to what the buffer keeps (2 s * fps 10 + 1)
        self.assertEqual(got[0]["window"], {"pre": 21, "post": 15})
        self.assertEqual(t.retain_frames, 21)

    def test_frame_rate_comes_from_the_timestamps(self):
        t = trigger(fps=60)                                                       # a wrong default: timestamps win
        got = [e for i in range(60) for e in t.run(scene_ctx(i))]
        self.assertEqual(got[0]["window"]["pre"], 60)

    def test_no_activation_without_a_target_or_when_not_closing(self):
        t = trigger()
        self.assertEqual([e for i in range(60) for e in t.run(scene_ctx(i, lead_x0=400.0, ego_v=1.0))], [])
        self.assertEqual([e for i in range(60) for e in t.run(scene_ctx(i, ego_v=0.0))], [])

    def test_a_new_sequence_starts_clean(self):
        t = trigger()
        a = [e for i in range(60) for e in t.run(scene_ctx(i, seq="a"))]
        t.reset()
        b = [e for i in range(60) for e in t.run(scene_ctx(i, seq="b"))]
        self.assertEqual([e["stage"] for e in a], [e["stage"] for e in b])

    def test_rel_ego_is_the_fallback_ego(self):
        dt = 1 / 15.0
        c = scene_ctx(44)
        c.ego_motion = None
        c.rel_ego = {"curr_T_prev": [[1, 0, 0, -15.0 * dt], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], "dt_s": dt}
        t = trigger()
        for i in range(44):
            t.run(scene_ctx(i))
        self.assertTrue(t.run(c) or t.unavailable is None)


class Isolated(unittest.TestCase):
    def tearDown(self):
        for k in [k for k in sys.modules if k.startswith(aeb_core.ALIAS)]:
            del sys.modules[k]

    def test_missing_core_marks_the_trigger_unavailable(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"GTDEBUG_AEB_DIR": d}):
            for k in [k for k in sys.modules if k.startswith(aeb_core.ALIAS)]:
                del sys.modules[k]
            t = trigger()
            self.assertIn("AEB core", t.unavailable or "")
            self.assertEqual([e for i in range(60) for e in t.run(scene_ctx(i))], [])

    def test_unknown_profile_and_bad_parameters(self):
        self.assertIn("profile", trigger(profile="nope_nope").unavailable or "")
        with self.assertRaises(ValueError):
            trigger(stage="partialish")
        with self.assertRaises(ValueError):
            trigger(bogus=1)

    def test_a_failing_surrogate_never_raises_and_disables_itself(self):
        t = trigger()
        t._sim = mock.Mock()
        t._sim.step.side_effect = RuntimeError("boom")
        for i in range(10):
            self.assertEqual(t.run(scene_ctx(i)), [])                            # no exception reaches the recorder
        self.assertIn("disabled after 3 errors", t.unavailable or "")
        self.assertIn("boom", t.unavailable or "")

    def test_a_single_frame_without_ego_motion_is_skipped_not_fatal(self):
        t = trigger()
        c = scene_ctx(0)
        c.ego_motion = None
        self.assertEqual(t.run(c), [])
        self.assertIsNone(t.unavailable)

    def test_rel_ego_with_dt_zero_on_the_first_frame_does_not_kill_the_trigger(self):
        """AbsoluteEgoTracker writes rel_ego dt_s = 0.0 on the first frame of every sequence (reproduced: 0 events all night)."""
        t = trigger()
        got = []
        for i in range(60):
            got += [e["stage"] for e in t.run(rel_ctx(i))]
        self.assertIsNone(t.unavailable, t.unavailable)
        self.assertEqual(got, ["fcw", "partial", "full"])

    def test_every_new_sequence_may_start_with_a_dt_zero_frame(self):
        t = trigger()
        for seq in ("a", "b"):
            t.reset()
            got = []
            for i in range(60):
                got += [e["stage"] for e in t.run(rel_ctx(i, seq=seq))]
            self.assertEqual(got, ["fcw", "partial", "full"], seq)

    def test_many_frames_without_ego_in_a_row_mark_unavailable_a_gap_does_not(self):
        t = trigger()
        for i in range(40):
            c = scene_ctx(i)
            if i % 10 == 5:
                c.ego_motion = None
            t.run(c)
        self.assertIsNone(t.unavailable)
        t = trigger()
        for i in range(40):
            c = scene_ctx(i)
            c.ego_motion = None
            t.run(c)
        self.assertIn("ego motion", t.unavailable or "")

    def test_yaw_rate_falls_back_to_angular_rates_like_the_offline_path(self):
        c = scene_ctx(0)
        c.ego_motion = {"velocity": [10.0, 0.0], "angular_rates": [0.0, 0.0, 0.2]}
        ego = AebActivation._ego(aeb_core.load()[0], c)
        assert ego is not None
        self.assertAlmostEqual(ego.yaw_rate_rad_s, 0.2)

    def test_a_reversing_ego_has_a_negative_speed_and_never_activates(self):
        core = aeb_core.load()[0]
        c = scene_ctx(0)
        c.ego_motion = {"velocity": [-6.0, 0.0], "yaw_rate": 0.0}
        ego = AebActivation._ego(core, c)
        assert ego is not None
        self.assertAlmostEqual(ego.speed_m_s, -6.0)
        t = trigger()
        self.assertEqual([e for i in range(60) for e in t.run(scene_ctx(i, ego_v=-15.0))], [])

    def test_an_unavailable_trigger_holds_no_frames(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"GTDEBUG_AEB_DIR": d}):
            for k in [k for k in sys.modules if k.startswith(aeb_core.ALIAS)]:
                del sys.modules[k]
            t = trigger()
            self.assertIsNotNone(t.unavailable)
            self.assertEqual(t.retain_frames, 0)
        for k in [k for k in sys.modules if k.startswith(aeb_core.ALIAS)]:
            del sys.modules[k]
        self.assertGreater(trigger().retain_frames, 0)


class InTheRecorder(unittest.TestCase):
    def run_recorder(self, n=75, **kw):
        rows = []
        rec = FlightRecorder(RecorderConfig(enabled=True, pre=5, post=5, background="standard"),
                             build_triggers([("aeb_activation", kw)]),
                             sink=lambda seq, idx, **k: rows.append((idx, k["frame"]["recorder"]["level"])))
        for i in range(n):
            rec.push(scene_ctx(i), {"i": i}, None, timestamp_ns=1_000_000_000 + i * DT_NS)
        return rec, rec.finish(), rows

    def test_every_frame_is_written_only_the_window_is_full(self):
        rec, man, rows = self.run_recorder()
        self.assertEqual([i for i, _l in rows], list(range(75)))                 # light data of the whole run stays
        full = [i for i, lvl in rows if lvl == "full"]
        w = man["windows"][0]
        self.assertEqual(full, list(range(w["start"], w["end"] + 1)))
        self.assertEqual(w["start"], 0)                                          # 60 frames before the event reach the sequence start
        self.assertEqual(w["end"], min(74, rec.events[-1]["index"] + 23))        # follows the last escalation
        self.assertEqual(man["num_events"], 3)
        self.assertEqual(man["unavailable_triggers"], {})

    def test_the_ring_buffer_keeps_the_trigger_window_not_only_recorder_pre(self):
        rec, _man, _rows = self.run_recorder(n=60, pre_s=2.0, fps=15)
        self.assertEqual(rec.keep, 31)
        self.assertGreater(rec.keep, rec.cfg.pre)

    def test_a_late_event_gets_its_full_pre_window(self):
        rec = FlightRecorder(RecorderConfig(enabled=True, pre=5, post=5, background="standard"),
                             build_triggers([("aeb_activation", {"pre_s": 2.0, "post_s": 0.5, "fps": 15})]),
                             sink=lambda seq, idx, **k: None)
        for i in range(200):
            c = scene_ctx(0, lead_x0=1000.0) if i < 100 else scene_ctx(i - 100)   # 100 frames of a far lead (no activation), then the approach
            c.index = i
            c.timestamp_ns = 1_000_000_000 + i * DT_NS
            rec.push(c, {"i": i}, None, timestamp_ns=c.timestamp_ns)
        man = rec.finish()
        first = rec.events[0]["index"]
        self.assertGreaterEqual(first, 100)
        w = man["windows"][0]
        self.assertEqual(w["start"], first - 30)                                  # the full 2.0 s x 15 Hz before the event
        self.assertEqual(man["stats"]["pre_truncated"], 0)

    def test_a_memory_cap_shorter_than_the_window_is_reported_as_pre_truncated(self):
        rows = []
        rec = FlightRecorder(RecorderConfig(enabled=True, pre=5, post=5, background="standard", max_mb=0.0001),
                             build_triggers([("aeb_activation", {"pre_s": 2.0, "post_s": 0.5, "fps": 15})]),
                             sink=lambda seq, idx, **k: rows.append(idx))
        for i in range(75):
            c = scene_ctx(i)
            rec.push(c, {"i": i, "pad": [0.0] * 2000}, None, timestamp_ns=c.timestamp_ns)
        man = rec.finish()
        self.assertEqual(rows, list(range(75)))                                   # nothing lost, only the window is shorter
        self.assertGreater(man["stats"]["pre_truncated"], 0)

    def test_a_broken_trigger_does_not_stop_the_capture(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"GTDEBUG_AEB_DIR": d}):
            for k in [k for k in sys.modules if k.startswith(aeb_core.ALIAS)]:
                del sys.modules[k]
            _rec, man, rows = self.run_recorder(n=30)
        self.assertEqual(len(rows), 30)
        self.assertIn("aeb_activation", man["unavailable_triggers"])
        self.assertEqual(man["windows"], [])
        self.assertTrue(math.isfinite(man["stats"]["frames_seen"]))


if __name__ == "__main__":
    unittest.main()
