"""Query lineage through memory via `memory_selected_slots`.

Memory slot j (slot memory.start + j, from the run's slot groups) of frame t+1 is the continuation of slot
memory_selected_slots[j] of frame t (schemas/README.md, frame JSON and "Schema 1.1").
- back: from (t, slot) while slot is a memory slot, step to (t-1, parent). Stops at a non-memory slot (the birth
  query: learned, radar, ...) or the first frame of the sequence.
- forward: from (t, slot) while slot is in frame t's memory_selected_slots at position j,
  step to (t+1, memory.start + j).
The returned lists exclude the starting (seq, index, slot) itself; back is ordered from the
nearest previous frame backwards, forward from the next frame onwards.
Without temporal memory (capabilities.temporal_memory false) both lists are empty.
"""
from __future__ import annotations

from .store import POINT_TENSOR_BASE_RANK, Run


def back_lineage(run: Run, seq: str, index: int, slot: int, max_steps: int = 10000) -> list[dict]:
    out = []
    if not run.temporal:
        return out
    cur_i, cur_s = index, slot
    while len(out) < max_steps and run.slots.is_memory(cur_s):
        pi = run.prev_index(seq, cur_i)
        if pi is None:
            break
        sel = run.frame(seq, pi).get("memory_selected_slots")
        j = cur_s - run.memory_start
        if sel is None or j >= len(sel):
            break
        cur_i, cur_s = pi, sel[j]
        out.append({"seq_id": seq, "index": cur_i, "slot": cur_s})
    return out


def forward_lineage(run: Run, seq: str, index: int, slot: int, max_steps: int = 10000) -> list[dict]:
    out = []
    if not run.temporal:
        return out
    cur_i, cur_s = index, slot
    while len(out) < max_steps:
        ni = run.next_index(seq, cur_i)
        if ni is None:
            break
        inv = run.selected_inverse(seq, cur_i)
        if inv is None or cur_s not in inv:
            break
        cur_i, cur_s = ni, run.slots.memory_slot(inv[cur_s])
        out.append({"seq_id": seq, "index": cur_i, "slot": cur_s})
    return out


def _r(v):
    return round(float(v), 5)


def _chunks(flat: list, size: int) -> list[list]:
    return [flat[i:i + size] for i in range(0, len(flat), size)]


def _point_block(run: Run, seq: str, index: int, name: str, li: int, slot: int):
    """Values of a per-point tensor for (layer, slot) as nested lists, or None.

    P = 1 (rank = base rank): the 1.0 shape, e.g. sample_point [3], cam_uv [C][2], cam_valid [C], sensor_norm /
    xattn_w [M]. P > 1 (rank = base + 1): one more leading list over points, e.g. sample_point [P][3],
    cam_uv [P][C][2], cam_valid [P][C], sensor_norm / xattn_w [P][M].
    """
    t, P = run.point_tensor(seq, index, name)
    if t is None or t.shape[0] <= li or t.shape[1] <= slot:
        return None, None, False
    flat = t.block(li, slot)
    if name == "q.layer.cam_uv":
        conv = lambda b: [[_r(b[2 * c]), _r(b[2 * c + 1])] for c in range(len(b) // 2)]  # noqa: E731
    elif name == "q.layer.cam_valid":
        conv = lambda b: [int(v) for v in b]  # noqa: E731
    else:
        conv = lambda b: [_r(v) for v in b]  # noqa: E731
    if len(t.shape) == POINT_TENSOR_BASE_RANK[name]:  # 1.0 layout, no point axis
        return conv(flat), 1, False
    if not P:
        return [], 0, True
    return [conv(b) for b in _chunks(flat, len(flat) // P)], P, True


def query_record(run: Run, seq: str, index: int, slot: int) -> dict:
    """All captured per-query data for one slot (the /queries API payload)."""
    from .store import NotFound
    run.check_frame(seq, index)
    if not 0 <= slot < run.num_slots:
        raise NotFound(f"slot {slot} out of range [0, {run.num_slots})")
    fr = run.frame(seq, index)

    def t(name):
        return run.tensor(seq, index, name)

    def scalar(name, default=None):
        x = t(name)
        return x.data[slot] if x is not None and slot < len(x.data) else default

    st = scalar("q.slot_type")
    slot_type = run.slot_kind(slot, st)
    group = run.slots.group(slot)
    ref = t("q.ref_point")
    tensors = {n: t(n) for n in ("q.layer.score", "q.layer.cls", "q.layer.center", "q.layer.size", "q.layer.yaw",
                                 "q.layer.attn_topk_idx", "q.layer.attn_topk_w")}
    layers = []
    L = run.num_layers
    points = set()
    axis = False
    for li in range(L):
        def blk(name, li=li):
            x = tensors[name]
            if x is None or x.shape[0] <= li:
                return None
            return x.block(li, slot)
        rec = {}
        for key, name in (("score", "q.layer.score"), ("cls", "q.layer.cls"), ("yaw", "q.layer.yaw")):
            x = tensors[name]
            ok = x is not None and x.shape[0] > li
            rec[key] = (_r(x.at(li, slot)) if key != "cls" else int(x.at(li, slot))) if ok else None
        for key, name in (("center", "q.layer.center"), ("size", "q.layer.size")):
            b = blk(name)
            rec[key] = [_r(v) for v in b] if b is not None else None
        for key, name in (("sample_point", "q.layer.sample_point"), ("cam_uv", "q.layer.cam_uv"),
                          ("cam_valid", "q.layer.cam_valid"), ("sensor_norm", "q.layer.sensor_norm"),
                          ("xattn_w", "q.layer.xattn_w")):
            rec[key], P, has_axis = _point_block(run, seq, index, name, li, slot)
            if P is not None:
                points.add(P)
            axis = axis or has_axis
        bi, bw = blk("q.layer.attn_topk_idx"), blk("q.layer.attn_topk_w")
        rec["attn_topk"] = [[int(s), _r(w)] for s, w in zip(bi, bw)] if bi is not None and bw is not None else None
        layers.append(rec)
    det_id = None
    for d in fr["detections"]:
        if d["query"] == slot:
            det_id = d["id"]
            break
    sel_inv = run.selected_inverse(seq, index)
    num_points = max(points) if points else int(run.caps.get("num_sampling_points") or 1)
    return {
        "seq_id": seq, "index": index, "slot": slot, "slot_type": slot_type,
        "slot_group": group["id"] if group else None,
        "track_id": scalar("q.track_id"), "num_misses": scalar("q.num_misses"),
        "ref_point": [_r(v) for v in ref.block(slot)] if ref is not None else None,
        "num_sampling_points": num_points,
        "point_axis": axis,
        "layers": layers,
        "detection_id": det_id,
        "memory_position": (sel_inv or {}).get(slot),
        "camera_ids": run.camera_ids, "feature_map_ids": run.feature_map_ids,
        "temporal_memory": run.temporal,
        "lineage": {"back": back_lineage(run, seq, index, slot), "forward": forward_lineage(run, seq, index, slot)},
    }
