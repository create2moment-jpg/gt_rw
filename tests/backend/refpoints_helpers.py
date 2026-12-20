"""Fixture run of the reference-point tests: a crafted 1v5r-like bundle (4 radar | 8 learned | 4 memory slots, 2 layers) of two
sequences with exact, known reference points. Built into the pytest tmp dir by the test (the run is small)."""
from __future__ import annotations

from helpers import BundleBuilder

SEQS = ("sa", "sb")
FRAMES = 6
NR, NL, NM = 4, 8, 4
N = NR + NL + NM
SECTORS = {"fc1": [-55.8, 55.8], "radar-only": [55.8, -55.8]}
TRACKS = [5, -1, 7, -1]          # q.track_id of the four memory slots


def ref_points(seq: str, i: int) -> list[list[float]]:
    """radar r: (10 + r, 0, 0) with r == 2 behind the car (-10, 0, 0) and r == 3 parked at the origin;
    learned k: (20 + k, 2, 0.5); memory: tracked slots (50, -3, 1), idle slots (0, 0, 0)."""
    pts: list[list[float]] = [[10.0, 0.0, 0.0], [11.0, 0.0, 0.0], [-10.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    pts += [[20.0 + k, 2.0, 0.5] for k in range(NL)]
    pts += [[50.0, -3.0, 1.0] if t >= 0 else [0.0, 0.0, 0.0] for t in TRACKS]
    if seq == "sb":                      # the second sequence is shifted 10 m forward (learned and tracked)
        for p in pts[NR:]:
            if p != [0.0, 0.0, 0.0]:
                p[0] += 10.0
    return pts


def tensors(seq: str, i: int) -> list:
    flat = [v for p in ref_points(seq, i) for v in p]
    score_last = [0.9, 0.9, 0.9, 0.9] + [0.9 if k < 2 else 0.1 for k in range(NL)] + [0.8, 0.2, 0.8, 0.2]
    return [("q.slot_type", "u8", [N], [2] * NR + [0] * NL + [1] * NM),
            ("q.track_id", "i32", [N], [-1] * (NR + NL) + TRACKS),
            ("q.ref_point", "f32", [N, 3], flat),
            ("q.layer.score", "f32", [2, N], [0.0] * N + score_last),
            ("r.prop.parked", "u8", [NR], [0, 0, 0, 1])]


def make_run(runs: str, rid: str = "rp", *, with_tensors: bool = True, radar: bool = True, frames: int = FRAMES) -> str:
    b = BundleBuilder(runs, rid, nl=NL, nm=NM, layers=2)
    groups = ([{"id": "radar", "kind": "radar", "start": 0, "count": NR}] if radar else []) + \
        [{"id": "learned", "kind": "learned", "start": NR if radar else 0, "count": NL},
         {"id": "memory", "kind": "memory", "start": (NR if radar else 0) + NL, "count": NM}]
    b.model_extra = {"slot_groups": groups, "fov_metric_ranges_deg": SECTORS, "radar_detection_range": [[-96.0, 192.0], [-48.0, 48.0]]}
    if radar:
        b.model_extra["radar_proposals"] = {"num_queries": NR, "score_threshold": 0.01, "heatmap_hw": None}
    mem0 = (NR if radar else 0) + NL
    for s in SEQS:
        for i in range(frames):
            b.add_frame(s, i, [], [], mss=list(range(mem0, mem0 + NM)), tensors=tensors(s, i) if with_tensors else None)
    return b.write()
