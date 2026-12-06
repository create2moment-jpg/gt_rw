"""Planted label defects for the synthetic generator (``--label-defects``, features/label_quality.md).

Defects are injected into the *written* ``gt`` lists only, after the sensor points, images, feature maps and model
outputs of a frame are simulated, so everything but ``gt`` is identical to a run without the flag. They use their own
RNG stream (``random.Random(seed * 7919 + 17 + seq_idx * 1000003)``): a run without the flag is byte-identical to one
generated before this module existed.

Kinds (one of each per sequence when the scene has a suitable track):

- ``class_flip``       2-3 consecutive mid-track frames of one track carry another class
- ``size_jump``        length and width x1.6 for 2 consecutive mid-track frames of one track
- ``duplicate_label``  a second box of the same class 0.3 m beside a car / truck / cyclist box (2 frames, new track id)
- ``ghost_label``      a car-sized box for 3 frames in space with no object and no above-ground simulated sensor return
                       (static structures, poles, radar clutter; new track id)
- ``track_break``      from frame k on a track continues under a new track id

Each defect is recorded in ``manifest["synthetic"]["label_defects"]``::

    {"kind", "seq", "indices": [frame index...], "gt_id": id in the first frame, "gt_ids": [id per index],
     "track_id": the (new) track id of the planted box, "orig_track_id": the changed track (None for new boxes)}

GT ids are per-frame positions (0..n-1), so ``gt_ids`` lists the id in each listed frame.
"""
from __future__ import annotations

import math
import random
from typing import Any

KINDS = ("class_flip", "size_jump", "duplicate_label", "ghost_label", "track_break")
MIN_RUN = 8                    # frames a track must be continuously visible to take a mid-track defect
ID_OFFSET = 1000               # new track ids: max object id + ID_OFFSET + n
GHOST_CLEAR_M = 8.0            # empty space: no visible object within this distance (all ghost frames)
GHOST_RANGE_M = (22.0, 52.0)   # ghost range from the ego (inside the 60 m review radius)
DUP_SHIFT_M = 0.3
SIZE_FACTOR = 1.6
GHOST_SIZE = (4.5, 1.9, 1.6)
CLUTTER_MARGIN_M = 1.0         # ghost footprint grown by this when looking for simulated sensor returns


def rng_for(seed: int, seq_idx: int) -> random.Random:
    return random.Random(seed * 7919 + 17 + seq_idx * 1000003)


def _runs(visible: dict[int, dict], n_frames: int) -> list[tuple[int, int, int]]:
    """[(object id, first frame, last frame)] of the maximal runs of consecutive frames an object is visible in."""
    out = []
    open_: dict[int, int] = {}
    for t in range(n_frames + 1):
        now = visible.get(t, {}) if t < n_frames else {}
        for oid in list(open_):
            if oid not in now:
                out.append((oid, open_.pop(oid), t - 1))
        for oid in now:
            open_.setdefault(oid, t)
    out.sort()
    return out


def plan(seed: int, seq_idx: int, seq_id: str, n_frames: int, visible: dict[int, dict], max_obj_id: int,
         clutter=None) -> list[dict]:
    """The defects of one sequence. ``visible[t]`` = {object id: (cls, x, y, size_xy)} of the objects that become GT
    boxes in frame t (ego frame). ``clutter(t)`` (optional) returns the simulated sensor points [(x, y, z)] of frame t
    (ego frame); a ghost box is never placed where one of them would stand inside it. Returns ops (dicts with
    ``kind``, ``indices`` and the kind's parameters)."""
    rng = rng_for(seed, seq_idx)
    runs = [r for r in _runs(visible, n_frames) if r[2] - r[1] + 1 >= MIN_RUN]
    rng.shuffle(runs)
    used: set[int] = set()
    new_id = [max_obj_id + ID_OFFSET]

    def fresh() -> int:
        new_id[0] += 1
        return new_id[0]

    def take(pred=None):
        for r in runs:
            if r[0] not in used and (pred is None or pred(r)):
                used.add(r[0])
                return r
        return None

    ops: list[dict] = []
    r = take()
    if r:
        oid, a, b = r
        n = rng.choice((2, 3))
        k = rng.randint(a + 2, b - n - 1)
        cls0 = visible[k][oid][0]
        ops.append({"kind": "class_flip", "seq": seq_id, "indices": list(range(k, k + n)), "oid": oid,
                    "cls": rng.choice([c for c in range(4) if c != cls0])})
    r = take()
    if r:
        oid, a, b = r
        k = rng.randint(a + 2, b - 3)
        ops.append({"kind": "size_jump", "seq": seq_id, "indices": [k, k + 1], "oid": oid})
    r = take(lambda r: visible[r[1]][r[0]][0] != 2)       # a pedestrian box beside itself has IoU < 0.5
    if r:
        oid, a, b = r
        k = rng.randint(a + 1, b - 2)
        ops.append({"kind": "duplicate_label", "seq": seq_id, "indices": [k, k + 1], "oid": oid, "track_id": fresh()})
    r = take()
    if r:
        oid, a, b = r
        k = rng.randint(a + 3, b - 3)
        ops.append({"kind": "track_break", "seq": seq_id, "indices": [k], "oid": oid, "track_id": fresh()})
    ghost = _plan_ghost(rng, seq_id, n_frames, visible, clutter)
    if ghost:
        ghost["track_id"] = fresh()
        ops.append(ghost)
    return ops


def _clear_of_points(pts, x: float, y: float) -> bool:
    """No point stands in the ghost footprint (grown by CLUTTER_MARGIN_M) at a height of 0.2-2.0 m (above the ground)."""
    hl, hw = (GHOST_SIZE[0] + CLUTTER_MARGIN_M) / 2.0, (GHOST_SIZE[1] + CLUTTER_MARGIN_M) / 2.0
    return not any(abs(px - x) <= hl and abs(py - y) <= hw and 0.2 <= pz <= 2.0 for px, py, pz in pts)


def _plan_ghost(rng, seq_id, n_frames, visible, clutter=None):
    cache: dict = {}

    def points(t):   # the sensor points of frame t, simulated once
        if t not in cache:
            cache[t] = clutter(t) if clutter is not None else []
        return cache[t]
    for _ in range(300):
        k = rng.randint(1, n_frames - 4)
        rr = rng.uniform(*GHOST_RANGE_M)
        az = math.radians(rng.uniform(-40.0, 40.0))
        x, y = rr * math.cos(az), rr * math.sin(az)
        if all(math.hypot(x - ox, y - oy) > GHOST_CLEAR_M
               for t in range(k, k + 3) for (_c, ox, oy, _s) in visible.get(t, {}).values()) \
                and (clutter is None or all(_clear_of_points(points(t), x, y) for t in range(k, k + 3))):
            return {"kind": "ghost_label", "seq": seq_id, "indices": [k, k + 1, k + 2], "oid": None, "x": x, "y": y}
    return None


def apply(ops: list[dict], t: int, gt_json: list[dict], log: dict, r3) -> None:
    """Edit the written GT list of frame ``t`` in place for the ops that cover it; records the affected GT id in
    ``log[id(op)]`` (a dict {frame index: gt id}). New boxes are appended, so existing ids keep their value."""
    for op in ops:
        kind = op["kind"]
        first = op["indices"][0]
        if t not in op["indices"] and not (kind == "track_break" and t >= first):
            continue
        gid = None
        box: dict[str, Any]
        if kind == "ghost_label":
            box = {"cls": 0, "center": [r3(op["x"]), r3(op["y"]), r3(GHOST_SIZE[2] / 2.0)],
                   "size": [r3(v) for v in GHOST_SIZE], "yaw": 0.0, "velocity": [0.0, 0.0], "ignore": False,
                   "manual": False, "track_id": op["track_id"], "id": len(gt_json)}
            gt_json.append(box)
            log.setdefault(id(op), {})[t] = box["id"]
            continue
        src = next((g for g in gt_json if g["track_id"] == op["oid"] and not g["ignore"]), None)
        if src is None:
            continue
        if kind == "class_flip":
            src["cls"] = op["cls"]
            gid = src["id"]
        elif kind == "size_jump":
            src["size"] = [r3(src["size"][0] * SIZE_FACTOR), r3(src["size"][1] * SIZE_FACTOR), src["size"][2]]
            gid = src["id"]
        elif kind == "track_break":
            src["track_id"] = op["track_id"]      # the rest of the track continues under the new id
            gid = src["id"] if t == first else None
        else:   # duplicate_label
            box = dict(src)
            box["center"] = [r3(src["center"][0] + DUP_SHIFT_M), src["center"][1], src["center"][2]]
            box["track_id"] = op["track_id"]
            box["id"] = len(gt_json)
            gt_json.append(box)
            gid = box["id"]
        if gid is not None:
            log.setdefault(id(op), {})[t] = gid


def records(ops: list[dict], log: dict) -> list[dict]:
    """Manifest records of the ops that were applied to at least one frame."""
    out = []
    for op in ops:
        got = log.get(id(op))
        if not got:
            continue
        idx = [t for t in op["indices"] if t in got]
        out.append({"kind": op["kind"], "seq": op["seq"], "indices": idx, "gt_id": got[idx[0]],
                    "gt_ids": [got[t] for t in idx], "track_id": op.get("track_id", op["oid"]),
                    "orig_track_id": op["oid"] if op["kind"] in ("duplicate_label", "track_break") else None})
    return out
