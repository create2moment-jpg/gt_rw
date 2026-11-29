"""Track analytics for one sequence.

A track id T is present in frame t if some query slot has q.track_id == T after the update
(standard capture; falls back to detections[].track_id when tensors are missing).

end_reason (F-32):
- sequence_end: the track is still present in the last frame of the sequence;
- explicit: in its last frame the track's slot WAS kept in memory (in memory_selected_slots),
  so the id disappeared because the tracker killed it (misses > miss tolerance);
- evicted: the track's slot was NOT in memory_selected_slots (it left the top-256), so the id
  was lost although it was still alive (num_misses <= 4 in practice).
Without memory_selected_slots the reason falls back to last_num_misses >= 4 -> explicit.

GT association: per frame, a detection with track_id >= 0 that is TP (dist_thr, score_thr)
votes for its matched GT's track_id; gt_track_id is the majority vote (ties: earliest).
ID switch: for each GT track, when the pred track matched to it differs from the pred track
that matched it most recently; the frame is listed in the NEW pred track's id_switch_frames.
"""
from __future__ import annotations

from .analysis import match_cached
from .hypotheses import Params
from .matching import TP
from .store import Run


TRACKS_UNAVAILABLE = "no temporal memory in this model"


def compute_tracks(run: Run, seq: str, p: Params) -> list[dict]:
    """Track list of a sequence; [] when the model has no temporal memory (no tracking)."""
    if not run.temporal:
        return []
    return run.derived_cache.get(("tracks", seq) + p.key(), lambda: _compute(run, seq, p))


def tracks_payload(run: Run, seq: str, p: Params):
    """Body of GET /tracks/{seq}: the list for temporal runs (unchanged), and for a model without temporal memory
    {"tracks": [], "unavailable": "no temporal memory in this model", "capability": "temporal_memory"}."""
    if not run.temporal:
        return {"tracks": [], "unavailable": TRACKS_UNAVAILABLE, "capability": "temporal_memory"}
    return compute_tracks(run, seq, p)


def _compute(run: Run, seq: str, p: Params) -> list[dict]:
    if seq not in run.seq_frames:
        run.check_frame(seq, -1)
    frames = run.seq_frames[seq]
    tracks: dict[int, dict] = {}
    votes: dict[int, dict] = {}          # pred tid -> {gt_tid: [count, first_frame]}
    gt_last_pred: dict[int, int] = {}    # gt tid -> last matched pred tid
    switches: dict[int, list[int]] = {}
    for index in frames:
        fr = run.frame(seq, index)
        tid_t = run.tensor(seq, index, "q.track_id")
        mis_t = run.tensor(seq, index, "q.num_misses")
        sc_t = run.tensor(seq, index, "q.layer.score")
        present: dict[int, tuple] = {}
        if tid_t is not None:
            N = tid_t.shape[0]
            last = (sc_t.shape[0] - 1) * N if sc_t is not None else 0
            tdata = tid_t.data
            for n in range(N):
                tid = tdata[n]
                if tid < 0:
                    continue
                score = sc_t.data[last + n] if sc_t is not None else None
                miss = mis_t.data[n] if mis_t is not None else None
                old = present.get(tid)
                if old is None or (score or 0) > (old[1] or 0):
                    present[tid] = (n, score, miss)
        else:
            for d in fr["detections"]:
                tid = d.get("track_id", -1)
                if tid >= 0 and (tid not in present or d["score"] > present[tid][1]):
                    present[tid] = (d["query"], d["score"], None)
        for tid, (slot, score, miss) in present.items():
            tr = tracks.get(tid)
            if tr is None:
                tr = tracks[tid] = {"track_id": tid, "frames": [], "slots": [], "scores": [], "misses": []}
            tr["frames"].append(index)
            tr["slots"].append(slot)
            tr["scores"].append(None if score is None else round(float(score), 4))
            tr["misses"].append(miss)
        m = match_cached(run, seq, index, p.dist_thr, p.score_thr)
        gts = fr["gt"]
        for di, d in enumerate(fr["detections"]):
            tid = d.get("track_id", -1)
            if tid < 0 or m.det_status[di] != TP:
                continue
            g = gts[m.det_gt[di]]
            gtid = g.get("track_id", -1)
            if gtid < 0:
                continue
            v = votes.setdefault(tid, {})
            if gtid not in v:
                v[gtid] = [0, index]
            v[gtid][0] += 1
            prev = gt_last_pred.get(gtid)
            if prev is not None and prev != tid:
                switches.setdefault(tid, []).append(index)
            gt_last_pred[gtid] = tid

    last_frame = frames[-1] if frames else None
    out = []
    for tid, tr in tracks.items():
        end = tr["frames"][-1]
        last_slot = tr["slots"][-1]
        last_miss = tr["misses"][-1]
        source = "lineage"
        if end == last_frame:
            reason = "sequence_end"
        else:
            inv = run.selected_inverse(seq, end)
            if inv is not None:
                reason = "explicit" if last_slot in inv else "evicted"
            else:
                source = "misses_heuristic"
                reason = "explicit" if (last_miss is not None and last_miss >= 4) else "evicted"
        v = votes.get(tid, {})
        gt_tid = None
        if v:
            gt_tid = sorted(v.items(), key=lambda kv: (-kv[1][0], kv[1][1]))[0][0]
        out.append({
            "track_id": tid, "frames": tr["frames"], "slots": tr["slots"], "scores": tr["scores"],
            "num_misses": tr["misses"],
            "birth": tr["frames"][0], "end": end, "end_reason": end_reason_check(reason),
            "end_reason_source": source, "last_num_misses": last_miss,
            "birth_slot_type": run.slot_kind(tr["slots"][0]),
            "gt_track_id": gt_tid, "gt_votes": {str(k): c[0] for k, c in v.items()},
            "num_matched": sum(c[0] for c in v.values()),
            "id_switch_frames": switches.get(tid, []),
        })
    out.sort(key=lambda t: (t["birth"], t["track_id"]))
    return out


def end_reason_check(r: str) -> str:
    assert r in ("explicit", "evicted", "sequence_end"), r
    return r
