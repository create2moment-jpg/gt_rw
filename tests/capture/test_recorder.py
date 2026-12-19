"""Schema 1.4 flight recorder (W22): trigger logic per trigger (GT, no-GT and radar-slot configs), window merging,
ring-buffer memory cap, background levels, atomic / in-order writes with live progress files, CLI, off by default.
Stdlib only (no torch)."""
import contextlib
import io
import json
import math
import os
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from bundle_reader import read_json, read_tensors
from gtdebug_capture import bundle_writer as bw
from gtdebug_capture.bundle_writer import BundleWriter
from gtdebug_capture.points import PointIndex
from gtdebug_capture.recorder import (
    RecorderConfig,
    RecorderConfigError,
    config_from_args,
    load_trigger_config,
    parse_trigger_spec,
)
from gtdebug_capture.recorder.core import STANDARD_TENSORS, FlightRecorder, estimate_nbytes
from gtdebug_capture.recorder.triggers import (
    DEFAULT_TRIGGERS,
    TRIGGERS,
    TriggerContext,
    build_triggers,
    context_from_capture,
    map_group,
    match_detections,
)
from gtdebug_capture.run_capture import needs_points, parse_args, schema14_options
from gtdebug_capture.schema14 import check_schema14, check_windows

# GT-like layout (learned | memory) and a 1v5r-like layout (radar | learned | memory), N = 10
GT_GROUPS = [{"id": "learned", "kind": "learned", "start": 0, "count": 8},
             {"id": "memory", "kind": "memory", "start": 8, "count": 2}]
R1V5_GROUPS = [{"id": "radar", "kind": "radar", "start": 0, "count": 3},
               {"id": "learned", "kind": "learned", "start": 3, "count": 5},
               {"id": "memory", "kind": "memory", "start": 8, "count": 2}]
GT_MAPS = [{"id": "cam_0_s16", "sensor": "cam_0", "kind": "camera"}, {"id": "lidar_s4", "sensor": "lidar", "kind": "bev"}]
R1V5_MAPS = [{"id": "camera_fc1_0_s8", "sensor": "camera_fc1_0", "kind": "camera"},
             {"id": "radar", "sensor": "radar", "kind": "bev"}]


def det(q, score, center=(10.0, 0.0, 0.0), cls=0, tid=-1, size=(4.0, 2.0, 1.5), yaw=0.0):
    return {"id": q, "query": q, "score": score, "cls": cls, "center": list(center), "size": list(size), "yaw": yaw,
            "track_id": tid, "velocity": [0.0, 0.0]}


def ctx(index, dets=(), gt=None, seq="s", **kw):
    return TriggerContext(seq_id=seq, index=index, timestamp_ns=index * 66_666_667, detections=list(dets), gt=gt,
                          score_threshold=0.3, **kw)


def run(trigger, ctxs):
    out = []
    for c in ctxs:
        out.append(trigger.run(c))
    return out


class ConfigTests(unittest.TestCase):
    def test_trigger_spec_parsing(self):
        self.assertEqual(parse_trigger_spec("score_spike"), ("score_spike", {}))
        self.assertEqual(parse_trigger_spec("score_spike:delta=0.4,min_score=0.5"),
                         ("score_spike", {"delta": 0.4, "min_score": 0.5}))
        self.assertEqual(parse_trigger_spec("custom:path=pkg.mod:fn,k=3,flag=true,name=x"),
                         ("custom", {"path": "pkg.mod:fn", "k": 3, "flag": True, "name": "x"}))
        with self.assertRaises(RecorderConfigError):
            parse_trigger_spec("score_spike:delta")

    def test_off_by_default_everywhere(self):
        a = parse_args([])
        rec, pat = schema14_options(a)
        self.assertFalse(rec.enabled)
        self.assertFalse(pat.enabled)
        self.assertFalse(needs_points(rec, pat))
        self.assertFalse(a.live_progress)
        with tempfile.TemporaryDirectory() as d:
            w = BundleWriter(Path(d) / "run")
            w.write_frame("s", 0, timestamp_ns=0, frame={}, tensors=None)
            w.finalize()
            names = sorted(p.name for p in (Path(d) / "run").iterdir())
            self.assertEqual(names, ["frames", "manifest.json"])  # no progress / events files
            self.assertEqual(read_json(Path(d) / "run" / "manifest.json")["schema_version"], "1.1.0")

    def test_cli(self):
        a = parse_args(["--recorder", "--recorder-pre", "5", "--recorder-post", "3", "--recorder-background", "none",
                        "--recorder-max-mb", "64", "--trigger", "score_spike:delta=0.5", "--trigger", "fp_burst"])
        rec, _ = schema14_options(a)
        self.assertEqual((rec.pre, rec.post, rec.background, rec.max_mb), (5, 3, "none", 64.0))
        self.assertEqual(rec.triggers, [("score_spike", {"delta": 0.5}), ("fp_burst", {})])
        self.assertFalse(needs_points(rec, schema14_options(parse_args([]))[1]))
        rec2, _ = schema14_options(parse_args(["--recorder"]))
        self.assertTrue(needs_points(rec2, schema14_options(parse_args([]))[1]))  # default set has unsupported_birth
        for bad in (["--trigger", "fp_burst"], ["--recorder", "--level", "minimal"],
                    ["--recorder", "--trigger", "nope"], ["--recorder", "--trigger", "score_spike:bogus=1"],
                    ["--recorder", "--trigger", "custom:path=no_such_module_xyz:f"], ["--patches"],
                    ["--recorder", "--recorder-background", "full"]):
            with self.assertRaises(SystemExit, msg=bad), contextlib.redirect_stderr(io.StringIO()):
                schema14_options(parse_args(bad))

    def test_toml_config(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.toml"
            p.write_text('[recorder]\npre = 7\nbackground = "none"\n\n[[trigger]]\nid = "ego_yaw_spike"\n'
                         'deg_s = 20.0\n\n[[trigger]]\nid = "track_flicker"\nn = 2\n', encoding="utf-8")
            rec, trig = load_trigger_config(p)
            self.assertEqual(rec, {"pre": 7, "background": "none"})
            self.assertEqual(trig, [("ego_yaw_spike", {"deg_s": 20.0}), ("track_flicker", {"n": 2})])
            cfg = config_from_args(types.SimpleNamespace(recorder=True, trigger_config=str(p), recorder_pre=None,
                                                         recorder_post=9, recorder_background=None,
                                                         recorder_max_mb=None, trigger=["fp_burst:thr=2"]))
            self.assertEqual((cfg.pre, cfg.post, cfg.background), (7, 9, "none"))
            self.assertEqual([t for t, _ in cfg.triggers], ["ego_yaw_spike", "track_flicker", "fp_burst"])
            p.write_text("[recorder]\nbogus = 1\n", encoding="utf-8")
            with self.assertRaises(RecorderConfigError):
                load_trigger_config(p)

    def test_default_trigger_set(self):
        self.assertEqual(set(DEFAULT_TRIGGERS), set(TRIGGERS) - {"custom"})
        self.assertEqual([t.id for t in build_triggers([])], DEFAULT_TRIGGERS)
        self.assertEqual(set(TRIGGERS), {"unsupported_birth", "score_spike", "sensor_disagreement", "kept_by_boost_fp",
                                         "ego_yaw_spike", "track_flicker", "fp_burst", "custom"})


class TriggerTests(unittest.TestCase):
    def _points(self, lidar=(), radar=()):
        return {"lidar": PointIndex([list(p) for p in lidar]), "radar": PointIndex([list(p) for p in radar])}

    def test_unsupported_birth_with_and_without_gt_and_without_track_ids(self):
        t = TRIGGERS["unsupported_birth"]({"min_points": 3})
        supported = [(10.0 + 0.1 * k, 0.0, 0.0) for k in range(5)]
        pts = self._points(lidar=supported)
        r = run(t, [ctx(0, [det(1, 0.9, tid=5)], points=pts),                      # 5 points: supported
                    ctx(1, [det(1, 0.9, tid=5), det(2, 0.8, (40.0, 5.0, 0.0), tid=6)], points=pts),  # new, empty
                    ctx(2, [det(2, 0.8, (40.0, 5.0, 0.0), tid=6)], points=pts)])  # not a birth any more
        self.assertEqual([len(x) for x in r], [0, 1, 0])
        self.assertEqual((r[1][0]["track_id"], r[1][0]["slot"], r[1][0]["value"], r[1][0]["threshold"]), (6, 2, 0, 3))
        # low score births do not fire; a GT box does not matter (config-agnostic, no GT needed)
        t = TRIGGERS["unsupported_birth"]({})
        self.assertEqual(run(t, [ctx(0, [det(1, 0.1, tid=1)], points=pts, gt=[{"cls": 0, "center": [10, 0, 0]}])]),
                         [[]])
        # non-tracking config (all track ids -1): proximity births
        t = TRIGGERS["unsupported_birth"]({})
        r = run(t, [ctx(0, [det(1, 0.9, (40.0, 0, 0))], points=pts), ctx(1, [det(4, 0.9, (40.5, 0, 0))], points=pts)])
        self.assertEqual([len(x) for x in r], [1, 0])
        # radar only (1v5r): radar points count as support
        t = TRIGGERS["unsupported_birth"]({"min_points": 2})
        rp = {"radar": PointIndex([[40.0, 0.2, 0.0, 1.0], [40.3, -0.1, 0.0, 2.0]])}
        self.assertEqual(run(t, [ctx(0, [det(0, 0.9, (40.0, 0, 0), tid=1)], points=rp)]), [[]])
        # no points in the capture: unavailable, reported once
        t = TRIGGERS["unsupported_birth"]({})
        self.assertEqual(run(t, [ctx(0, [det(1, 0.9, tid=1)]), ctx(1, [det(2, 0.9, tid=2)])]), [[], []])
        self.assertIn("no sensor points", t.unavailable)

    def test_score_spike_memory_lineage_radar_slots_and_gt(self):
        t = TRIGGERS["score_spike"]({"delta": 0.3})
        N = 10
        s0 = [0.1] * N
        s1 = [0.1] * N
        s0[4] = 0.2   # learned slot 4 is kept into memory slot 8 of the next frame
        s1[8] = 0.8   # +0.6 via lineage
        s1[0] = 0.9   # radar slot 0: no predecessor -> no spike
        c = [[0.0, 0.0, 0.0]] * N
        cls = [0] * N
        def mk(i, s, sel):
            return ctx(i, slot_score=s, slot_center=[list(x) for x in c], slot_cls=cls,
                       slot_track_id=[-1] * N, memory_start=8, memory_size=2, memory_selected_prev=sel)

        r = run(t, [mk(0, s0, None), mk(1, s1, [4, 5])])
        self.assertEqual(len(r[1]), 1)
        self.assertEqual(r[1][0]["slot"], 8)
        self.assertAlmostEqual(r[1][0]["value"], 0.6)
        # with a matching GT the spike is not reported
        t = TRIGGERS["score_spike"]({"delta": 0.3})
        def mkg(i, s, sel):
            return ctx(i, slot_score=s, slot_center=[list(x) for x in c], slot_cls=cls,
                       slot_track_id=[-1] * N, memory_start=8, memory_selected_prev=sel,
                       gt=[{"cls": 0, "center": [0.5, 0.0, 0.0]}])

        self.assertEqual(run(t, [mkg(0, s0, None), mkg(1, s1, [4, 5])])[1], [])
        # minimal level: per track id from detections; non-temporal config (no memory group)
        t = TRIGGERS["score_spike"]({"delta": 0.3})
        r = run(t, [ctx(0, [det(1, 0.35, tid=3)]), ctx(1, [det(2, 0.9, tid=3)])])
        self.assertEqual((len(r[1]), r[1][0]["track_id"]), (1, 3))

    def test_sensor_disagreement_gt_and_1v5r(self):
        # GT config: camera + lidar maps; camera dominates while lidar sees nothing in the box
        t = TRIGGERS["sensor_disagreement"]({"share": 0.8, "min_points": 3})
        contrib = [[0.0, 0.0] for _ in range(10)]
        contrib[2] = [0.95, 0.05]
        pts = {"lidar": PointIndex([])}
        r = t.run(ctx(0, [det(2, 0.9)], contrib=contrib, feature_maps=GT_MAPS, points=pts,
                      sensor_kinds={"lidar": "lidar"}))
        self.assertEqual(len(r), 1)
        self.assertAlmostEqual(r[0]["value"], 0.95)
        # lidar confirms -> no event
        pts = {"lidar": PointIndex([[10.0, 0.0, 0.0]] * 5)}
        self.assertEqual(t.run(ctx(1, [det(2, 0.9)], contrib=contrib, feature_maps=GT_MAPS, points=pts,
                                   sensor_kinds={"lidar": "lidar"})), [])
        # 1v5r: sensor_norm with P = 2 sampling points ([N][P][M]), radar-dominant, no other point sensor -> none;
        # camera-dominant with no radar points -> event
        t = TRIGGERS["sensor_disagreement"]({})
        sn = [[[0.0, 0.0], [0.0, 0.0]] for _ in range(10)]
        sn[0] = [[0.1, 5.0], [0.1, 4.0]]
        pts = {"radar": PointIndex([])}
        self.assertEqual(t.run(ctx(0, [det(0, 0.9)], sensor_norm=sn, feature_maps=R1V5_MAPS, points=pts,
                                   sensor_kinds={"radar": "radar"})), [])
        sn[0] = [[6.0, 0.1], [5.0, 0.1]]
        self.assertEqual(len(t.run(ctx(1, [det(0, 0.9)], sensor_norm=sn, feature_maps=R1V5_MAPS, points=pts,
                                       sensor_kinds={"radar": "radar"}))), 1)
        self.assertEqual([map_group(m) for m in R1V5_MAPS + GT_MAPS], ["camera", "radar", "camera", "lidar"])
        t = TRIGGERS["sensor_disagreement"]({})
        t.run(ctx(0, [det(0, 0.9)]))
        self.assertIn("contrib", t.unavailable)

    def test_kept_by_boost_fp_gt_and_no_gt(self):
        N = 10
        kb = [0] * N
        kb[9] = 1
        sc = [0.1] * N
        cen = [[50.0, 0.0, 0.0]] * N
        base = dict(kept_by_boost=kb, slot_score=sc, slot_center=cen, slot_cls=[0] * N, slot_track_id=[-1] * 9 + [7])
        t = TRIGGERS["kept_by_boost_fp"]({})
        r = run(t, [ctx(i, gt=[{"cls": 0, "center": [0.0, 0.0, 0.0]}], **base) for i in range(12)])
        self.assertEqual([i for i, x in enumerate(r) if x], [0, 10])  # cooldown 10 frames per track
        self.assertEqual(r[0][0]["track_id"], 7)
        # matched by a GT -> nothing
        t = TRIGGERS["kept_by_boost_fp"]({})
        self.assertEqual(t.run(ctx(0, gt=[{"cls": 0, "center": [50.5, 0.0, 0.0]}], **base)), [])
        # no GT: fires when the slot stayed below the score threshold for k frames
        t = TRIGGERS["kept_by_boost_fp"]({"k": 3, "cooldown": 0})
        r = run(t, [ctx(i, **base) for i in range(5)])
        self.assertEqual([i for i, x in enumerate(r) if x], [2])
        t = TRIGGERS["kept_by_boost_fp"]({})
        t.run(ctx(0))
        self.assertIn("kept_by_boost", t.unavailable)

    def test_ego_yaw_spike_from_ego_motion_and_rel(self):
        t = TRIGGERS["ego_yaw_spike"]({"deg_s": 15.0, "cooldown": 0})
        self.assertEqual(t.run(ctx(0, ego_motion={"yaw_rate": math.radians(10)})), [])
        r = t.run(ctx(1, ego_motion={"yaw_rate": math.radians(-20)}))
        self.assertAlmostEqual(r[0]["value"], 20.0)
        # fallback: rel pose (curr_T_prev) at 15 Hz with 2 deg per frame = 30 deg/s
        a = math.radians(-2.0)  # prev expressed in curr: rotated by -dyaw
        T = [[math.cos(a), -math.sin(a), 0, 0], [math.sin(a), math.cos(a), 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
        r = t.run(ctx(2, rel_ego={"curr_T_prev": T, "dt_s": 1 / 15}))
        self.assertAlmostEqual(r[0]["value"], 30.0, places=4)
        self.assertEqual(t.run(ctx(3)), [])

    def test_track_flicker_frames_and_seconds(self):
        t = TRIGGERS["track_flicker"]({"n": 3, "w": 10})
        seq = [[det(0, 0.9, tid=4)], [], [det(0, 0.9, tid=4)], [], []]
        r = run(t, [ctx(i, d) for i, d in enumerate(seq)])
        self.assertEqual([i for i, x in enumerate(r) if x], [2])  # appear, disappear, appear
        # transitions spread too far apart do not count
        t = TRIGGERS["track_flicker"]({"n": 3, "w": 2})
        self.assertFalse(any(run(t, [ctx(i, d) for i, d in enumerate(seq)])))
        # seconds window (15 Hz: 0.2 s = 3 frames)
        t = TRIGGERS["track_flicker"]({"n": 3, "w_s": 0.2})
        self.assertTrue(run(t, [ctx(i, d) for i, d in enumerate(seq)])[2])

    def test_fp_burst_gt_and_no_gt(self):
        gt = [{"cls": 0, "center": [10.0, 0.0, 0.0]}]
        dets = [det(0, 0.9, (10.2, 0, 0))] + [det(k, 0.8, (20.0 + 5 * k, 0, 0)) for k in range(1, 6)]
        t = TRIGGERS["fp_burst"]({"thr": 5})
        r = t.run(ctx(0, dets, gt=gt))
        self.assertEqual(r[0]["value"], 5)
        self.assertIn("FPs", r[0]["summary"])
        self.assertEqual(t.run(ctx(1, dets[:4], gt=gt)), [])
        # no GT: new tracks per frame
        t = TRIGGERS["fp_burst"]({"thr": 3})
        tracked = [det(k, 0.8, (20.0 + 5 * k, 0, 0), tid=k) for k in range(4)]
        r = run(t, [ctx(0, tracked), ctx(1, tracked)])
        self.assertEqual((len(r[0]), len(r[1])), (1, 0))
        self.assertIn("no GT", r[0][0]["summary"])
        self.assertEqual(match_detections(dets, gt, 2.0, 0.3), [True] + [False] * 5)

    def test_custom_trigger(self):
        mod = types.ModuleType("gtdebug_test_custom_trig")
        mod.many = lambda c, p: [{"slot": 1, "value": 2.0, "summary": "x"}] if c.index == p["at"] else None
        mod.boom = lambda c, p: 1 / 0
        sys.modules[mod.__name__] = mod
        try:
            t = TRIGGERS["custom"]({"path": f"{mod.__name__}:many", "at": 1})
            r = run(t, [ctx(0), ctx(1)])
            self.assertEqual((r[0], r[1][0]["slot"], r[1][0]["value"]), ([], 1, 2.0))
            t = TRIGGERS["custom"]({"path": f"{mod.__name__}:boom"})
            run(t, [ctx(i) for i in range(4)])
            self.assertIn("disabled after 3 errors", t.unavailable)
            with self.assertRaises(ValueError):
                TRIGGERS["custom"]({})
        finally:
            del sys.modules[mod.__name__]

    def test_context_from_capture(self):
        model = {"slot_groups": R1V5_GROUPS, "feature_maps": R1V5_MAPS, "score_threshold": 0.4}
        frame = {"gt": [], "detections": [det(0, 0.9)], "memory_selected_slots": [3, 4],
                 "ego_motion": {"yaw_rate": 0.1}}
        tensors = {"q.layer.score": ("f32", [[0.0] * 10, [0.5] * 10]), "q.track_id": ("i32", [-1] * 10),
                   "q.layer.center": ("f32", [[[0, 0, 0]] * 10] * 2), "q.layer.cls": ("u8", [[0] * 10] * 2)}
        c = context_from_capture("s", 3, 7, frame, tensors, model, prev_memory_selected=[1, 2])
        self.assertEqual((c.memory_start, c.memory_size, c.slot_score[0], c.gt, c.thr), (8, 2, 0.5, None, 0.4))
        self.assertFalse(c.has_gt)
        self.assertEqual(c.memory_selected_prev, [1, 2])


def _fake_frame(i):
    return {"gt": [], "detections": [], "memory_selected_slots": None,
            "capture_checks": {"explain": {"x": 1}, "ego": {}}}


def _fake_tensors(i, big=0):
    t = {"q.slot_type": ("u8", [0, 1]), "q.layer.score": ("f32", [[0.1, float(i)]]),
         "q.layer.sample_point": ("f32", [[[0.0, 0.0, 0.0]] * 2]), "p.slots": ("i32", [0])}
    if big:
        t["fm.x"] = ("u8", bytes(big), [big])
    return t


class FireAt:
    """Test trigger: fires at the given indices."""
    id = "fire_at"

    def __init__(self, at):
        self.at = set(at)
        self.unavailable = None

    def reset(self):
        pass

    def run(self, c):
        return [{"value": 1.0, "threshold": None, "summary": "t"}] if c.index in self.at else []

    def describe(self):
        return {"id": self.id, "params": {"at": sorted(self.at)}}


class RecorderCoreTests(unittest.TestCase):
    def _run(self, n, at, pre=2, post=1, background="standard", max_mb=100.0, big=0, seqs=("s",)):
        written = []
        cfg = RecorderConfig(enabled=True, pre=pre, post=post, background=background, max_mb=max_mb)
        def sink(seq, idx, **kw):
            return written.append((seq, idx, kw["frame"]["recorder"]["level"], kw["tensors"]))

        rec = FlightRecorder(cfg, [FireAt(at)], sink)
        for s in seqs:
            for i in range(n):
                rec.push(ctx(i, seq=s), _fake_frame(i), _fake_tensors(i, big))
        return rec.finish(), written

    def test_window_merge_and_order(self):
        block, w = self._run(15, at=[5, 7, 12], pre=2, post=1)
        self.assertEqual([(x["start"], x["end"]) for x in block["windows"]], [(3, 8), (10, 13)])
        self.assertEqual(block["windows"][0]["events"], ["ev000000", "ev000001"])
        self.assertEqual([i for _, i, _, _ in w], list(range(15)))  # all frames, in order
        full = [i for _, i, lvl, _ in w if lvl == "full"]
        self.assertEqual(full, [3, 4, 5, 6, 7, 8, 10, 11, 12, 13])
        bg = [t for _, i, lvl, t in w if lvl == "background"]
        self.assertTrue(all(set(t) <= set(STANDARD_TENSORS) for t in bg))
        self.assertTrue(all("q.layer.sample_point" in t and "p.slots" in t for _, _, lvl, t in w if lvl == "full"))
        self.assertEqual(block["stats"]["frames_full"], 10)
        self.assertEqual(check_windows(block["windows"]), [])
        # adjacency merges too: windows [3,6] and [7,9]
        block, _ = self._run(12, at=[5, 9], pre=2, post=1)
        self.assertEqual([(x["start"], x["end"]) for x in block["windows"]], [(3, 10)])

    def test_background_none_drops_and_window_clipping(self):
        block, w = self._run(6, at=[0, 5], pre=3, post=4, background="none")
        self.assertEqual([(x["start"], x["end"]) for x in block["windows"]], [(0, 5)])  # clipped to 0 and seq end
        self.assertEqual(block["dropped_frames"], 0)
        block, w = self._run(10, at=[8], pre=1, post=0, background="none")
        self.assertEqual([i for _, i, _, _ in w], [7, 8])
        self.assertEqual(block["dropped_frames"], 8)

    def test_radar_points_and_debug_tensors_follow_the_windows_like_the_images(self):
        """W40: s0.radar.points and the capture-only s0.radar.debug are written only inside windows; background frames keep the
        standard tensors, so the debug fields never cost disk outside an AEB window."""
        written = []
        cfg = RecorderConfig(enabled=True, pre=1, post=1, background="standard")
        rec = FlightRecorder(cfg, [FireAt([4])], lambda seq, idx, **kw: written.append((idx, kw["frame"]["recorder"]["level"], kw["tensors"])))
        for i in range(9):
            t: dict[str, Any] = dict(_fake_tensors(i))
            t["s0.radar.points"] = ("f32", [0.0] * 16, [2, 8])
            t["s0.radar.debug"] = ("f32", [0.0] * 14, [2, 7])
            rec.push(ctx(i), _fake_frame(i), t)
        rec.finish()
        full = {i: t for i, lvl, t in written if lvl == "full"}
        bg = {i: t for i, lvl, t in written if lvl == "background"}
        self.assertEqual(sorted(full), [3, 4, 5])
        self.assertTrue(all("s0.radar.points" in t and "s0.radar.debug" in t for t in full.values()))
        self.assertTrue(bg and all("s0.radar.points" not in (t or {}) and "s0.radar.debug" not in (t or {}) for t in bg.values()))

    def test_heavy_point_payload_in_the_aeb_ring_is_warned_about_up_front(self):
        """B1: radar clouds (100k points x 16 columns as python lists, about 50 MB) in a 61-frame AEB ring exceed the default
        cap, so the capture warns before the first frame; a light ring and a raised cap do not warn. The heavy payload really
        does truncate the pre-window (the warning is not decorative)."""
        class Retain(FireAt):
            retain_frames = 61
        cfg = RecorderConfig(enabled=True, pre=1, post=1, background="standard")
        trig: list[Any] = [Retain([70])]
        rec = FlightRecorder(cfg, trig, lambda *a, **k: None)
        warn = rec.ring_budget_warning(100_000, 16)
        self.assertIsNotNone(warn)
        self.assertIn("pre_truncated", warn or "")
        self.assertIsNone(rec.ring_budget_warning(1_000, 8))
        big = FlightRecorder(RecorderConfig(enabled=True, pre=1, post=1, max_mb=20000.0), trig, lambda *a, **k: None)
        self.assertIsNone(big.ring_budget_warning(100_000, 16))
        # measured: 1 MB frames, a 61-frame ring under a 10 MB cap loses pre-window frames
        written = []
        cfg2 = RecorderConfig(enabled=True, pre=1, post=1, max_mb=10.0)
        r2 = FlightRecorder(cfg2, trig, lambda seq, idx, **kw: written.append(idx))
        for i in range(75):
            r2.push(ctx(i), _fake_frame(i), _fake_tensors(i, 2**20))
        self.assertGreater(r2.finish()["stats"]["pre_truncated"], 0)

    def test_sequences_are_independent(self):
        block, w = self._run(4, at=[3], pre=1, post=5, seqs=("a", "b"))
        self.assertEqual([(x["seq_id"], x["start"], x["end"]) for x in block["windows"]], [("a", 2, 3), ("b", 2, 3)])
        self.assertEqual([(s, i) for s, i, _, _ in w], [("a", k) for k in range(4)] + [("b", k) for k in range(4)])

    def test_ring_buffer_memory_cap(self):
        # each frame ~1 MB of payload; cap 2.5 MB keeps at most 2 undecided frames although pre = 5
        block, w = self._run(12, at=[10], pre=5, post=0, max_mb=2.5, big=2**20)
        self.assertLessEqual(block["stats"]["max_buffer_bytes"], int(2.5 * 2**20) + 2**20 + 10_000)
        self.assertGreater(block["stats"]["pre_truncated"], 0)
        win = block["windows"][0]
        self.assertGreaterEqual(win["start"], 8)  # the pre-window was shortened by the cap
        full = [i for _, i, lvl, _ in w if lvl == "full"]
        self.assertEqual(full, list(range(win["start"], 11)))
        self.assertEqual(check_windows(block["windows"]), [])
        # no cap problem: full pre window
        block, _ = self._run(12, at=[10], pre=5, post=0, max_mb=100, big=2**20)
        self.assertEqual(block["windows"][0]["start"], 5)

    def test_estimate_nbytes(self):
        self.assertEqual(estimate_nbytes(bytes(100)), 100)
        self.assertGreater(estimate_nbytes([[0.0] * 10] * 10), 100 * 32)
        self.assertEqual(estimate_nbytes(types.SimpleNamespace(nbytes=77)), 77)


class LiveWriteTests(unittest.TestCase):
    def test_progress_frames_jsonl_events_and_checker(self):
        with tempfile.TemporaryDirectory() as d:
            run_dir = Path(d) / "run"
            w = BundleWriter(run_dir, schema_version="1.4.0", live=True)
            prog = read_json(run_dir / "progress.json")
            self.assertEqual((prog["state"], prog["frames_written"]), ("running", 0))
            cfg = RecorderConfig(enabled=True, pre=1, post=1, background="standard")
            rec = FlightRecorder(cfg, [FireAt([3])], sink=w.write_frame, event_sink=w.write_event)
            for i in range(7):
                rec.push(ctx(i), _fake_frame(i), _fake_tensors(i), timestamp_ns=i)
                if i == 4:
                    p = read_json(run_dir / "progress.json")
                    self.assertEqual(p["state"], "running")
                    self.assertEqual(p["last"], {"seq_id": "s", "index": 4})
            w.source["recorder"] = rec.finish()
            w.finalize()
            prog = read_json(run_dir / "progress.json")
            self.assertEqual((prog["state"], prog["frames_written"], prog["events"]), ("finished", 7, 1))
            lines = (run_dir / "frames.jsonl").read_text(encoding="utf-8").splitlines()
            rows = [json.loads(x) for x in lines]
            self.assertEqual([r["n"] for r in rows], list(range(7)))
            self.assertEqual([r["level"] for r in rows], ["background", "background", "full", "full", "full",
                                                          "background", "background"])
            ev = [json.loads(x) for x in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(ev[0]["event_id"], "ev000000")
            self.assertEqual(set(ev[0]), {"event_id", "trigger", "seq_id", "index", "value", "threshold", "summary"})
            f3 = read_json(run_dir / "frames" / "s" / "000003.json")
            self.assertEqual(f3["recorder"], {"level": "full", "events": ["ev000000"]})
            f0 = read_json(run_dir / "frames" / "s" / "000000.json")
            self.assertNotIn("explain", f0["capture_checks"])
            _, t0 = read_tensors(run_dir, f0["tensors"])
            self.assertEqual(set(t0), {"q.slot_type", "q.layer.score"})
            man = read_json(run_dir / "manifest.json")
            self.assertEqual(man["schema_version"], "1.4.0")
            self.assertEqual(man["source"]["recorder"]["windows"], [{"seq_id": "s", "start": 2, "end": 4,
                                                                     "events": ["ev000000"]}])
            self.assertFalse(list(run_dir.rglob("*.part")))
            rep = check_schema14(run_dir)
            self.assertTrue(rep["ok"], rep["problems"])
            self.assertEqual(rep["recorder"]["full_frames"], 3)
            self.assertEqual(rep["live"]["frames_jsonl"], 7)
            # tamper: a background frame inside a window, an unmerged window, a partial trailing line
            fp = run_dir / "frames" / "s" / "000003.json"
            f = read_json(fp)
            f["recorder"]["level"] = "background"
            fp.write_text(json.dumps(f), encoding="utf-8")
            with open(run_dir / "events.jsonl", "a", encoding="utf-8") as fh:
                fh.write('{"event_id": "ev0000')  # still being written: ignored
            man["source"]["recorder"]["windows"].append({"seq_id": "s", "start": 5, "end": 5, "events": []})
            (run_dir / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
            rep = check_schema14(run_dir)
            self.assertFalse(rep["ok"])
            txt = "\n".join(rep["problems"])
            self.assertIn("background level inside a window", txt)
            self.assertIn("not merged", txt)
            self.assertNotIn("events.jsonl:", txt)

    def test_atomic_replace_retries_while_reader_holds_file(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "x.json"
            real = os.replace
            calls = {"n": 0}

            def flaky(a, b):
                calls["n"] += 1
                if calls["n"] < 3:
                    raise PermissionError("in use")
                return real(a, b)

            with mock.patch.object(bw.os, "replace", flaky):
                bw._atomic_write_bytes(target, b"{}")
            self.assertEqual(target.read_bytes(), b"{}")
            self.assertEqual(calls["n"], 3)
            self.assertFalse((Path(d) / "x.json.part").exists())

    def test_reader_never_sees_partial_frames(self):
        """A concurrent reader polling frames.jsonl only ever reads complete frame JSONs and tensor indexes."""
        with tempfile.TemporaryDirectory() as d:
            run_dir = Path(d) / "run"
            w = BundleWriter(run_dir, live=True)
            stop = threading.Event()
            errors, seen = [], set()

            def reader():
                while not stop.is_set() or len(seen) < 40:
                    p = run_dir / "frames.jsonl"
                    text = p.read_text(encoding="utf-8") if p.exists() else ""
                    for line in text.split("\n")[:-1]:
                        r = json.loads(line)
                        if r["n"] in seen:
                            continue
                        try:
                            fr = json.loads((run_dir / "frames" / r["seq_id"] / f"{r['index']:06d}.json").read_text(
                                encoding="utf-8"))
                            read_tensors(run_dir, fr["tensors"])
                        except Exception as e:
                            errors.append(repr(e))
                        seen.add(r["n"])
                    if stop.is_set() and len(seen) >= 40:
                        break

            th = threading.Thread(target=reader)
            th.start()
            for i in range(40):
                w.write_frame("s", i, timestamp_ns=i, frame={}, tensors={"q.layer.score": ("f32", [[0.5] * 300])})
            w.finalize()
            stop.set()
            th.join(timeout=30)
            self.assertEqual(errors, [])
            self.assertEqual(len(seen), 40)


if __name__ == "__main__":
    unittest.main()
