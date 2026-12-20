"""Fixture runs of the negative-effect tests: crafted bundles of the same six sequences (40 frames, 10 Hz) with a baseline and
variants that plant one defect each. Shared fixture cache, READ-ONLY."""
from __future__ import annotations

import zlib
from collections.abc import Callable

from helpers import BundleBuilder, det, fixture_runs, gt

TAG = "negative_effects_v4"
SEQS = [f"s{i}" for i in range(1, 7)]
N_FRAMES = 40
CAR, TRUCK, PED, CYC = 0, 1, 2, 3
SECTORS = {"fc1": [-55.8, 55.8], "radar-only": [55.8, -55.8]}
# track id -> (class, x(frame), y, velocity, frames present)
OBJECTS = {
    1: (PED, lambda i: 35.0 + 0.1 * i, 3.0, [1.2, 0.0], range(N_FRAMES)),       # moving pedestrian, 30-50 m (the planted regression)
    2: (PED, lambda i: 20.0 + 0.1 * i, -2.0, [1.0, 0.0], range(N_FRAMES)),      # moving pedestrian, 0-30 m (first detection)
    3: (PED, lambda i: 60.0, 4.0, [0.0, 0.0], range(N_FRAMES)),                 # static pedestrian, 50-80 m
    4: (CAR, lambda i: 25.0 + 0.5 * i, 0.0, [10.0, 0.0], range(N_FRAMES)),      # in-lane moving car
    5: (CAR, lambda i: 90.0, 0.5, [0.0, 0.0], range(N_FRAMES)),                 # stopped in-lane car, 80-120 m (beyond the control range cap)
    6: (TRUCK, lambda i: 45.0, -6.0, [0.0, 0.0], range(N_FRAMES)),              # static truck
    7: (CYC, lambda i: 30.0, 1.0, [3.0, 0.0], range(5, 7)),                     # a cyclist in two frames only: a cell too small to judge
}


def make_run(runs: str, rid: str, seqs: list[str] = SEQS, *, miss: Callable[[str, int, int], bool] = lambda s, i, t: False,
             late: Callable[[str, int, int], int] = lambda s, i, t: 0, fp: Callable[[str, int], bool] = lambda s, i: False,
             shift_gt: bool = False, sectors: bool = True, velocity: bool = True, ego_v: float | None = None) -> None:
    """``miss(seq, frame, track)``: the run does not detect that GT object in that frame. ``fp(seq, frame)``: one extra FP car.
    ``velocity=False``: labels without velocity (real manual labels). ``ego_v``: write ``ego_pose`` (None = no pose) with the ego driving
    that fast along x; GT and detections are then in the moving ego frame, the objects keep their world trajectories."""
    b = BundleBuilder(runs, rid)
    if sectors:
        b.model_extra = {"fov_metric_ranges_deg": SECTORS}
    for s in seqs:
        for i in range(N_FRAMES):
            gts, dets = [], []
            for tid, (cls, fx, y, vel, present) in OBJECTS.items():
                if i not in present:
                    continue
                tx = (ego_v or 0.0) * 0.1 * i
                x = fx(i) - tx + (1.0 if shift_gt and tid == 1 else 0.0)
                g = gt(len(gts), cls, x, y, track_id=tid, size=(0.6, 0.6, 1.7) if cls in (PED, CYC) else (4.0, 2.0, 1.5))
                if velocity:
                    g["velocity"] = list(vel)
                else:
                    del g["velocity"]
                gts.append(g)
                if not miss(s, i, tid):
                    dets.append(det(len(dets), len(dets), cls, 0.9, x + 0.3, y))
            if fp(s, i):
                dets.append(det(len(dets), len(dets), CAR, 0.8, 15.0, 8.0))
            extra: dict = {"timestamp_ns": i * 100_000_000}
            if ego_v is not None:
                tx = ego_v * 0.1 * i
                extra["ego_pose"] = [[1.0, 0.0, 0.0, tx], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
            b.add_frame(s, i, gts, dets, extra=extra)
    b.write()


def _h(seed: int, s: str, i: int, t: int) -> int:
    """A reproducible pseudo-random number in 0..99."""
    return zlib.crc32(f"{seed}|{s}|{i}|{t}".encode()) % 100


def _build(runs: str) -> None:
    make_run(runs, "ne_a", fp=lambda s, i: i % 10 == 0)
    make_run(runs, "ne_same", fp=lambda s, i: i % 10 == 0)
    # B misses the pedestrian at 30-50 m in most frames (the injected regression); it also has more FP
    make_run(runs, "ne_reg", miss=lambda s, i, t: t == 1 and i >= 8, fp=lambda s, i: i % 10 == 0 or i % 4 == 0)
    # B loses the in-lane car for two frames of the sequence s1 only
    make_run(runs, "ne_ctrl", miss=lambda s, i, t: t == 4 and s == "s1" and i in (5, 6), fp=lambda s, i: i % 10 == 0)
    # B detects the pedestrian of track 2 five frames later in every sequence
    make_run(runs, "ne_late", miss=lambda s, i, t: t == 2 and i < 5, fp=lambda s, i: i % 10 == 0)
    make_run(runs, "ne_gt", shift_gt=True)                                   # another GT
    make_run(runs, "ne_two", ["s1", "s2"], fp=lambda s, i: i % 10 == 0)      # only two sequences: no interval
    make_run(runs, "ne_other", ["z1"])                                        # no common sequence
    make_run(runs, "ne_nosec", sectors=False, fp=lambda s, i: i % 10 == 0)
    make_run(runs, "ne_lost", miss=lambda s, i, t: t == 3)                                   # B never detects the static pedestrian
    make_run(runs, "ne_ctrl2", miss=lambda s, i, t: t == 4 and s == "s1")                    # B never detects the in-lane car of s1
    make_run(runs, "ne_late8", miss=lambda s, i, t: t == 2 and i < 8)                        # B detects track 2 eight frames later
    make_run(runs, "ne_far", miss=lambda s, i, t: t == 5 and s == "s1")                      # B loses a car at 90 m (beyond the control range cap)
    make_run(runs, "ne_cyc", miss=lambda s, i, t: t == 7)                                    # B loses the cyclist: a row too small to judge
    make_run(runs, "ne_noisy_a", miss=lambda s, i, t: _h(1, s, i, t) < 3, fp=lambda s, i: _h(3, s, i, 0) < 4)   # independent random misses and FP
    make_run(runs, "ne_noisy_b", miss=lambda s, i, t: _h(2, s, i, t) < 3, fp=lambda s, i: _h(4, s, i, 0) < 4)
    make_run(runs, "ne_deg", miss=lambda s, i, t: t == 4 and s == "s1" and i != 10)           # B detects the car of s1 exactly once
    for name, ego_v in (("v", 0.5), ("ve", 2.0), ("vn", None), ("vi", 0.0)):   # labels without velocity: pose, moving ego, no pose, identity poses
        make_run(runs, f"ne_{name}_a", velocity=False, ego_v=ego_v)
        make_run(runs, f"ne_{name}_b", velocity=False, ego_v=ego_v)


def ne_runs() -> str:
    """runs dir with ne_a (baseline) and the variants ne_same, ne_reg, ne_ctrl, ne_late, ne_gt, ne_two, ne_other, ne_nosec."""
    return fixture_runs({}, extra=_build, tag=TAG)
