"""Temporal memory and tracking studies (tracks.py end reasons, lineage, timing)."""
from __future__ import annotations

import math

from ..matching import FP, TP
from .core import Skip, finding, sev_from, study
from .stats import describe, mean, pearson, ratio, rnd

C = "temporal"
REQ = ("temporal",)


def _tol(ctx):
    return int(ctx.run.model.get("miss_tolerance") or 4)


def _tracks(ctx):
    ts = ctx.all_tracks()
    if not ts:
        raise Skip("no tracks in this run")
    return ts


def _trk_example(ctx, t, label=None):
    return {"label": label or f"{t['seq']} track {t['track_id']} ({t['birth']}-{t['end']}, {t['end_reason']})",
            "link": ctx.link("tracking", t["seq"], t["end"], trk=t["track_id"])}


@study("tt.end_reasons", "How tracks end: explicit death vs eviction (F-32)", C, requires=REQ,
       how="Per track the backend end reason: explicit (the tracker killed it after too many misses), evicted (its "
           "slot left the top-K memory while still alive, F-32) or sequence_end. Evictions are implicit deaths that "
           "fragment tracks and cause ID switches in dense scenes.",
       next="tt.evicted_alive for live evictions; OPP-04 (prioritise tracks) is the fix candidate.",
       refs=("F-32", "FM-T01", "OPP-04", "DC-Q-05"))
def end_reasons(ctx, p):
    """End reasons of all tracks."""
    ts = _tracks(ctx)
    if ctx.has_gt() and any(t["num_matched"] > 0 for t in ts):
        ts = [t for t in ts if t["num_matched"] > 0]   # tracks that ever matched GT (FP tracks dominate otherwise)
    cnt = {}
    for t in ts:
        cnt[t["end_reason"]] = cnt.get(t["end_reason"], 0) + 1
    ended = cnt.get("explicit", 0) + cnt.get("evicted", 0)
    share = ratio(cnt.get("evicted", 0), ended) or 0
    ev = [t for t in ts if t["end_reason"] == "evicted"]
    return [finding(sev_from(share, 0.4, 0.15, 0.05) if ev else "info",
                    f"{cnt.get('evicted', 0)} evicted vs {cnt.get('explicit', 0)} explicit deaths "
                    f"({100 * share:.0f}% of ended tracks are evictions); {cnt.get('sequence_end', 0)} reach the end"
                    + (" [GT-matched tracks only]" if ctx.has_gt() else ""),
                    metrics={"evicted": cnt.get("evicted", 0), "explicit": cnt.get("explicit", 0),
                             "sequence_end": cnt.get("sequence_end", 0), "eviction_share": rnd(share)},
                    evidence={"sources": {s: sum(1 for t in ts if t["end_reason_source"] == s)
                                          for s in ("lineage", "misses_heuristic")}},
                    examples=[_trk_example(ctx, t) for t in sorted(ev, key=lambda t: -len(t["frames"]))[:6]],
                    score=share)]


@study("tt.evicted_alive", "Live tracks evicted with few misses (F-32 signature)", C, requires=REQ,
       how="Evicted tracks whose last num_misses was <= the miss tolerance: the track was alive (even well matched) "
           "but lost its memory slot. With GT, how many of them matched a GT track and how many of those GT tracks "
           "got a new ID later (fragmentation).",
       next="Run the Tracking tab on the examples; replay with prioritise_tracks=True (P0-5).",
       refs=("F-32", "FM-T01", "FM-T14", "OPP-04"))
def evicted_alive(ctx, p):
    """Evictions of live tracks."""
    ts = _tracks(ctx)
    tol = _tol(ctx)
    ev = [t for t in ts if t["end_reason"] == "evicted" and (t["last_num_misses"] is None or t["last_num_misses"] <= tol)]
    matched = [t for t in ev if t["num_matched"] > 0]
    reborn = 0
    if ctx.has_gt():
        by_gt = {}
        for t in ts:
            if t["gt_track_id"] is not None:
                by_gt.setdefault((t["seq"], t["gt_track_id"]), []).append(t)
        for t in matched:
            later = [u for u in by_gt.get((t["seq"], t["gt_track_id"]), []) if u["birth"] > t["end"]]
            if later:
                reborn += 1
    key = matched if ctx.has_gt() else ev
    sev = sev_from(len(key), 10, 3, 1)
    lead = (f"{len(matched)} GT-matched tracks evicted while alive (misses <= {tol}), {reborn} of them re-born under a "
            f"new ID; {len(ev)} evictions in total (incl. unmatched FP tracks)") if ctx.has_gt() else         f"{len(ev)} tracks evicted while alive (misses <= {tol})"
    return [finding(sev, lead,
                    "observation", metrics={"evicted_alive": len(ev), "matched": len(matched), "reborn": reborn},
                    evidence={"last_misses": describe([t["last_num_misses"] for t in ev
                                                        if t["last_num_misses"] is not None])},
                    examples=[_trk_example(ctx, t) for t in (matched or ev)[:6]], score=len(key))]


def _gt_pred_ids(ctx):
    """(seq, gt_track) -> {pred track ids} from TP detections with a track id."""
    def build():
        out = {}
        for r in ctx.above():
            if r["status"] == TP and r["track_id"] >= 0 and r.get("gt_track", -1) >= 0:
                out.setdefault((r["seq"], r["gt_track"]), set()).add(r["track_id"])
        return out
    return ctx.cached("gt_pred_ids", build)


@study("tt.fragmentation", "Pred IDs per GT track (fragmentation)", C, requires=REQ + ("gt",),
       how="Number of distinct predicted track ids that matched each GT track. 1 is ideal; > 1 means the object was "
           "re-born (after eviction, explicit death or a duplicate).",
       next="Split by end reason of the earlier ids (tt.end_reasons) to separate F-32 from FM-T02.",
       refs=("FM-T01", "FM-T02", "FM-T09", "F-32"))
def fragmentation(ctx, p):
    """IDs per GT track."""
    m = _gt_pred_ids(ctx)
    if not m:
        raise Skip("no GT track matched by a tracked detection")
    n = [len(v) for v in m.values()]
    frag = [(k, v) for k, v in m.items() if len(v) > 1]
    share = len(frag) / len(m)
    gtt = ctx.gt_tracks()
    ex = []
    for (s, gid), v in frag[:6]:
        rows = gtt.get((s, gid))
        if rows:
            ex.append(ctx.gt_example(rows[0], "tracking", f"{s} GT track {gid}: pred ids {sorted(v)}"))
    return [finding(sev_from(share, 0.3, 0.1, 0.03), f"{len(frag)} of {len(m)} GT tracks ({100 * share:.0f}%) "
                    f"carry more than one pred ID (mean {mean(n):.2f})", metrics={"fragmented": len(frag),
                                                                                  "share": rnd(share),
                                                                                  "mean_ids": rnd(mean(n))},
                    examples=ex, score=share)]


@study("tt.id_switches", "ID switches", C, requires=REQ + ("gt",),
       how="ID switches as computed by the backend (a GT track matched by a different pred track than last time), "
           "per 100 matched tracks.", next="Tracking tab ID-switch tile; FM-T07 (no identity term).",
       refs=("FM-T07", "FM-T08", "F-125"))
def id_switches(ctx, p):
    """ID switch count."""
    ts = _tracks(ctx)
    sw = [(t, f) for t in ts for f in t["id_switch_frames"]]
    matched = sum(1 for t in ts if t["num_matched"] > 0)
    rate = 100 * len(sw) / max(1, matched)
    return [finding(sev_from(rate, 20, 8, 2), f"{len(sw)} ID switches ({rate:.1f} per 100 matched tracks)",
                    metrics={"switches": len(sw), "per_100": rnd(rate)},
                    examples=[{"label": f"{t['seq']}#{f} switch to track {t['track_id']}",
                               "link": ctx.link("tracking", t["seq"], f, trk=t["track_id"])} for t, f in sw[:6]],
                    score=rate / 100)]


@study("tt.birth_latency", "Birth latency", C, requires=REQ + ("gt",),
       how="Frames from the first appearance of a GT track to its first TP detection with a track id. Latency is "
           "multiplied by the frame spacing (≈ 0.47 s in GT data, F-99): 2 frames are ~1 s.",
       next="Long latencies far away: sensor support; near: birth threshold (F-102).", refs=("F-102", "F-99", "FM-T09"))
def birth_latency(ctx, p):
    """First appearance to first tracked TP."""
    gtt = ctx.gt_tracks()
    if not gtt:
        raise Skip("no GT tracks")
    first_tp = {}
    for r in ctx.above():
        if r["status"] == TP and r["track_id"] >= 0 and r.get("gt_track", -1) >= 0:
            k = (r["seq"], r["gt_track"])
            if k not in first_tp or r["pos"] < first_tp[k]:
                first_tp[k] = r["pos"]
    lat, never = [], []
    for k, rows in gtt.items():
        if rows[0]["pos"] == 0:
            continue  # present before the sequence starts: latency undefined
        if k in first_tp:
            lat.append(first_tp[k] - rows[0]["pos"])
        elif len(rows) >= 3:
            never.append(rows[0])
    if not lat and not never:
        raise Skip("no GT track born inside a sequence")
    d = describe(lat)
    dts = [r["dt"] for r in ctx.frame_rows() if r["dt"]]
    mdt = mean(dts) if dts else None
    return [finding(sev_from(d.get("mean") or 0, 3, 1.5, 0.8), f"Mean birth latency {d.get('mean')} frames"
                    + (f" (~{(d.get('mean') or 0) * mdt:.2f} s)" if mdt else "") + f"; {len(never)} GT tracks "
                    f"(>= 3 frames) never tracked", metrics={"latency": d, "never": len(never)},
                    examples=[ctx.gt_example(g, "tracking") for g in never[:5]], score=(d.get("mean") or 0) / 5)]


@study("tt.coasting", "Coasting (frames with misses > 0)", C, requires=REQ + ("tensors",),
       how="Per track, the longest run of frames with num_misses > 0 (the track is kept without a confirming "
           "detection). With constant-velocity propagation the error grows with Δt² (FM-T08).",
       next="Compare long coasts with GT (tt.carryover_after_gt_end).", refs=("FM-T03", "FM-T08", "F-165"))
def coasting(ctx, p):
    """Longest coast per track."""
    ts = _tracks(ctx)
    runs = []
    for t in ts:
        best = cur = 0
        for m in t["num_misses"]:
            if m is not None and m > 0:
                cur += 1
                best = max(best, cur)
            else:
                cur = 0
        runs.append((best, t))
    tol = _tol(ctx)
    long = [t for b, t in runs if b >= tol]
    return [finding("info" if not long else "low", f"{len(long)} tracks coast for >= {tol} frames; "
                    f"max coast {max(b for b, _ in runs)} frames", metrics={"long": len(long)},
                    evidence={"longest_coast": describe([b for b, _ in runs])},
                    examples=[_trk_example(ctx, t) for t in long[:5]])]


@study("tt.ghost_tracks", "Tracks never matched to GT", C, requires=REQ + ("gt",), params={"min_len": 3},
       how="Tracks with at least min_len frames and no TP frame: persistent FPs (ghosts) carried by memory.",
       next="Check their hypotheses (background, temporal_carryover) and sensor support.", refs=("FM-T03", "FM-Q06"))
def ghost_tracks(ctx, p):
    """Unmatched persistent tracks."""
    ts = _tracks(ctx)
    g = [t for t in ts if t["num_matched"] == 0 and len(t["frames"]) >= p["min_len"]]
    share = ratio(len(g), len(ts)) or 0
    return [finding(sev_from(share, 0.2, 0.08, 0.02), f"{len(g)} tracks of >= {p['min_len']} frames never match GT "
                    f"({100 * share:.0f}% of all tracks)", metrics={"ghosts": len(g), "share": rnd(share)},
                    evidence={"lengths": describe([len(t["frames"]) for t in g])},
                    examples=[_trk_example(ctx, t) for t in sorted(g, key=lambda t: -len(t["frames"]))[:6]],
                    score=share)]


@study("tt.carryover_after_gt_end", "Tracks that outlive their object", C, requires=REQ + ("gt",), params={"frames": 2},
       how="Tracks whose majority GT track ends (leaves the labels) at least `frames` frames before the pred track "
           "ends: the memory keeps a ghost after the object vanished (FM-T03).",
       next="A maximum coast age or existence probability (I-11) shortens these.", refs=("FM-T03", "FM-T12"))
def carryover_after_end(ctx, p):
    """Ghost continuation after GT end."""
    ts = _tracks(ctx)
    gtt = ctx.gt_tracks()
    bad = []
    for t in ts:
        if t["gt_track_id"] is None:
            continue
        rows = gtt.get((t["seq"], t["gt_track_id"]))
        if not rows:
            continue
        gt_end = rows[-1]["pos"]
        tr_end = ctx.pos[(t["seq"], t["end"])]
        if tr_end - gt_end >= p["frames"]:
            bad.append((tr_end - gt_end, t))
    bad.sort(key=lambda x: -x[0])
    return [finding(sev_from(len(bad), 8, 3, 1), f"{len(bad)} tracks continue >= {p['frames']} frames after their GT "
                    f"track ended", metrics={"n": len(bad)}, examples=[_trk_example(ctx, t) for _, t in bad[:6]],
                    score=len(bad))]


@study("tt.duplicate_ids_same_gt", "Two track IDs on one object", C, requires=REQ + ("gt",),
       how="Frames where a GT box has two or more kept detections with different active track ids within the match "
           "distance: a persistent second ID (FM-T05 learned+memory copy, FM-T06 two memory tokens).",
       next="du.slot_pairs tells which slot kinds are involved.", refs=("FM-T05", "FM-T06", "OPP-17"))
def dup_ids(ctx, p):
    """Several track ids around one GT."""
    by_frame = {}
    for r in ctx.above():
        if r["track_id"] >= 0:
            by_frame.setdefault((r["seq"], r["index"]), []).append(r)
    events = []
    for g in ctx.real_gt():
        rows = by_frame.get((g["seq"], g["index"]), [])
        ids = {r["track_id"] for r in rows if r["cls"] == g["cls"] and math.hypot(r["x"] - g["x"], r["y"] - g["y"]) < ctx.p.dist_thr}
        if len(ids) >= 2:
            events.append((g, ids))
    return [finding(sev_from(len(events), 20, 5, 1), f"{len(events)} GT-frames have >= 2 track IDs on the same object",
                    metrics={"events": len(events)},
                    examples=[ctx.gt_example(g, "tracking", f"{g['seq']}#{g['index']} GT {g['id']}: ids {sorted(i)}")
                              for g, i in events[:6]], score=len(events) / 20)]


@study("tt.short_tracks", "Very short tracks", C, requires=REQ, params={"max_len": 2},
       how="Tracks that live at most max_len frames. Many short tracks are duplicates or FPs being born and killed.",
       next="Filter Tracking by num_matched; check birth threshold (F-102).", refs=("F-102", "FM-T05"))
def short_tracks(ctx, p):
    """Short-lived tracks."""
    ts = _tracks(ctx)
    last = {s: ctx.run.seq_frames[s][-1] for s in ctx.run.seq_frames}
    sh = [t for t in ts if len(t["frames"]) <= p["max_len"] and t["end"] != last[t["seq"]]]
    share = len(sh) / len(ts)
    return [finding(sev_from(share, 0.4, 0.2, 0.1), f"{len(sh)} tracks ({100 * share:.0f}%) live <= {p['max_len']} "
                    f"frames", metrics={"short": len(sh), "share": rnd(share)},
                    examples=[_trk_example(ctx, t) for t in sh[:5]], score=share)]


@study("tt.rebirth_gap", "Gap between a track's end and the re-birth on the same object", C, requires=REQ + ("gt",),
       how="For GT tracks with several pred IDs: frames between the end of one ID and the birth of the next. "
           "Gaps while the object stays visible are reacquisition delays (FM-T14).",
       next="Offline association (OPP-05) bridges these gaps.", refs=("FM-T14", "OPP-05"))
def rebirth_gap(ctx, p):
    """Re-acquisition gaps."""
    ts = _tracks(ctx)
    by = {}
    for t in ts:
        if t["gt_track_id"] is not None:
            by.setdefault((t["seq"], t["gt_track_id"]), []).append(t)
    gaps = []
    for k, lst in by.items():
        lst.sort(key=lambda t: t["birth"])
        for a, b in zip(lst, lst[1:]):
            gaps.append((ctx.pos[(a["seq"], b["birth"])] - ctx.pos[(a["seq"], a["end"])], a, b))
    if not gaps:
        return [finding("info", "No GT track was re-born under a new ID")]
    d = describe([g for g, _, _ in gaps])
    return [finding(sev_from(len(gaps), 10, 3, 1), f"{len(gaps)} re-births; gap median {d['median']} frames, max "
                    f"{d['max']}", metrics={"rebirths": len(gaps), "gap": d},
                    examples=[_trk_example(ctx, b, f"{b['seq']} track {a['track_id']} -> {b['track_id']} "
                                                   f"(gap {g} frames, {a['end_reason']})") for g, a, b in gaps[:6]],
                    score=len(gaps) / 10)]


@study("tt.frame_rate", "Frame spacing and sampling rate (F-99)", C, requires=("multi_frame",),
       how="Distribution of the time between consecutive frames. Every temporal constant of the GT model is sized "
           "to ≈ 0.467 s (2.14 Hz, F-99); 1v5r runs at 15 Hz (F-101). Irregular gaps break the frame-counted track "
           "rules (F-102, F-103).",
       next="If spacing differs from training, temporal numbers (CV propagation, death after 5 frames) change "
            "meaning; see DD-06.", refs=("F-99", "F-101", "F-102", "F-103", "DD-06"))
def frame_rate(ctx, p):
    """dt statistics."""
    dts = [r["dt"] for r in ctx.frame_rows() if r["dt"] is not None]
    if not dts:
        raise Skip("no timestamps")
    d = describe(dts, 4)
    md = d["median"] or 0
    irregular = [r for r in ctx.frame_rows() if r["dt"] is not None and md and abs(r["dt"] - md) > 0.5 * md]
    nonpos = [r for r in ctx.frame_rows() if r["dt"] is not None and r["dt"] <= 0]
    sev = "high" if nonpos else sev_from(len(irregular) / len(dts), 0.1, 0.02, 0.001)
    return [finding(sev, f"Median frame spacing {md:.3f} s" + (f" ({1 / md:.2f} Hz)" if md > 0 else "") + (f"; {len(irregular)} irregular gaps"
                                                                                  if irregular else "")
                    + (f"; {len(nonpos)} non-increasing timestamps" if nonpos else ""),
                    metrics={"median_dt": rnd(md), "hz": rnd(1 / md) if md else None, "irregular": len(irregular),
                             "non_increasing": len(nonpos)}, evidence={"dt": d},
                    examples=[ctx.frame_example(r["seq"], r["index"]) for r in (nonpos or irregular)[:5]])]


@study("tt.track_age_vs_score", "Score over track age", C, requires=REQ, params={"horizon": 10},
       how="Mean score of tracked kept detections by track age. Training sequences are 10 frames long with no "
           "BPTT (F-28); ages beyond the horizon are out of distribution (FM-T12).",
       next="Compare metrics for ages <= 9 vs > 9 (bd.*.by_track_age).", refs=("FM-T12", "F-28", "DC-Q-11"))
def age_score(ctx, p):
    """Score by age."""
    births = ctx.track_birth_pos()
    by = {}
    for r in ctx.above():
        if r["track_id"] < 0:
            continue
        b = births.get((r["seq"], r["track_id"]))
        if b is None:
            continue
        age = r["pos"] - b
        by.setdefault(min(age, 30), []).append(r["score"])
    if not by:
        raise Skip("no tracked detections")
    curve = {a: rnd(mean(v)) for a, v in sorted(by.items())}
    h = p["horizon"]
    inside = [s for a, v in by.items() if a < h for s in v]
    beyond = [s for a, v in by.items() if a >= h for s in v]
    drop = (mean(inside) - mean(beyond)) if inside and beyond else None
    return [finding(sev_from(drop or 0, 0.15, 0.07, 0.03) if drop and drop > 0 else "info",
                    f"Mean score age < {h}: {mean(inside) if inside else float('nan'):.3f}; age >= {h}: "
                    f"{mean(beyond) if beyond else float('nan'):.3f}", "correlation",
                    metrics={"drop": rnd(drop)}, evidence={"by_age": curve})]


@study("tt.memory_turnover", "Memory turnover per frame", C, requires=REQ,
       how="Share of the memory selection (memory_selected_slots) that comes from learned/radar slots (new entries) "
           "vs from memory slots (continuations). High turnover in dense scenes goes with evictions.",
       next="Compare with tt.end_reasons by density.", refs=("F-32", "DC-Q-05"))
def memory_turnover(ctx, p):
    """New vs carried memory entries."""
    vals = []
    for s, i in ctx.frames:
        sel = ctx.run.frame(s, i).get("memory_selected_slots")
        if not sel:
            continue
        new = sum(1 for n in sel if not ctx.run.slots.is_memory(n))
        vals.append(new / len(sel))
    if not vals:
        raise Skip("no memory selection")
    return [finding("info", f"Median {100 * (describe(vals)['median'] or 0):.0f}% of the memory is refilled from "
                            f"non-memory slots each frame", evidence={"new_share": describe(vals)})]


@study("tt.birth_slot_types", "Which slots give birth to tracks", C, requires=REQ,
       how="Slot kind of each track's first slot. Births from memory slots mean an ID started on a memory token "
           "that carried no ID before (e.g. after an ID was dropped, or at frame 0, FM-T04).",
       next="Check frame-0 births (tt.frame0_births).", refs=("FM-T04", "F-29"))
def birth_slots(ctx, p):
    """Birth slot kinds."""
    ts = _tracks(ctx)
    cnt = {}
    for t in ts:
        cnt[t["birth_slot_type"]] = cnt.get(t["birth_slot_type"], 0) + 1
    return [finding("info", "Births by slot kind: " + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items())),
                    evidence={"births": cnt})]


@study("tt.frame0_births", "Birth burst at sequence start", C, requires=REQ,
       how="Track births at frame 0 compared with the average per frame afterwards. A burst is expected (all "
           "objects are new) but FPs among them are FM-T04 artefacts.", next="qs.frame0_memory_near_ego.",
       refs=("FM-T04",))
def frame0_births(ctx, p):
    """Births per frame position."""
    ts = _tracks(ctx)
    first = {s: ctx.run.seq_frames[s][0] for s in ctx.run.seq_frames}
    b0 = sum(1 for t in ts if t["birth"] == first[t["seq"]])
    later = len(ts) - b0
    nl = max(1, ctx.run.num_frames() - len(first))
    return [finding("info", f"{b0} births at frame 0 vs {later / nl:.2f} per later frame",
                    metrics={"frame0": b0, "per_later_frame": rnd(later / nl)})]


@study("tt.evictions_vs_density", "Evictions vs scene density", C, requires=REQ + ("multi_frame",),
       how="Correlation between the number of kept detections in a frame and the evictions that end there. "
           "Positive correlation supports the capacity explanation of F-32.",
       next="Sweep the memory size on dense frames (OPP-04).", refs=("F-32", "SC-09"))
def evictions_density(ctx, p):
    """Evictions per frame vs crowding."""
    ts = _tracks(ctx)
    ev = {}
    for t in ts:
        if t["end_reason"] == "evicted":
            ev[(t["seq"], t["end"])] = ev.get((t["seq"], t["end"]), 0) + 1
    rows = ctx.frame_rows()
    xs = [r["n_above"] for r in rows]
    ys = [ev.get((r["seq"], r["index"]), 0) for r in rows]
    if not any(ys):
        return [finding("info", "No evictions in this run")]
    rho = pearson(xs, ys)
    return [finding("low" if rho and rho > 0.3 else "info", f"Pearson(crowding, evictions) = "
                    f"{rho if rho is None else round(rho, 2)} over {len(rows)} frames", "correlation",
                    metrics={"pearson": rnd(rho), "evictions": sum(ys)})]


@study("tt.ended_while_visible", "Tracks ended while their object stays visible", C, requires=REQ + ("gt",),
       params={"frames": 2},
       how="Tracks that ended (explicit or evicted) while their GT track continues for at least `frames` more frames. "
           "These are the FN periods behind FM-T14 (reacquisition suppressed) and FM-T02 (death after 5 frames).",
       next="Split by end reason; OPP-04 / OPP-05.", refs=("FM-T14", "FM-T02", "FM-T01"))
def ended_visible(ctx, p):
    """Track ends inside a GT track's lifetime."""
    ts = _tracks(ctx)
    gtt = ctx.gt_tracks()
    out = {"explicit": [], "evicted": []}
    for t in ts:
        if t["end_reason"] not in out or t["gt_track_id"] is None:
            continue
        rows = gtt.get((t["seq"], t["gt_track_id"]))
        if rows and rows[-1]["pos"] - ctx.pos[(t["seq"], t["end"])] >= p["frames"]:
            out[t["end_reason"]].append(t)
    n = len(out["explicit"]) + len(out["evicted"])
    return [finding(sev_from(n, 10, 3, 1), f"{n} tracks ended while their object stayed labelled "
                    f"({len(out['evicted'])} evicted, {len(out['explicit'])} explicit)",
                    metrics={"evicted": len(out["evicted"]), "explicit": len(out["explicit"])},
                    examples=[_trk_example(ctx, t) for t in (out["evicted"] + out["explicit"])[:6]], score=n / 10)]


@study("tt.state_reset", "Memory state at sequence start (FM-T19)", C, requires=REQ + ("tensors",),
       how="Active track ids in memory slots at the first frame of each sequence. After a proper state reset no "
           "memory slot carries a track id at frame 0 (before this frame's update) — a large number hints that "
           "state leaked across recordings (FM-T19). Note: ids born in frame 0 itself also appear (after update).",
       next="Check is_new_sequence handling.", refs=("FM-T19",))
def state_reset(ctx, p):
    """Active memory tracks at frame 0."""
    mem = ctx.run.profile.get("memory_group")
    rows = [r for r in ctx.slot_frames() if r["pos"] == 0]
    if not rows or not mem:
        raise Skip("no slot tensors at frame 0")
    vals = [r["groups"].get(mem["id"], {}).get("active_tracks", 0) for r in rows]
    return [finding("info", f"Active memory tracks at frame 0: {vals}", metrics={"per_sequence": vals})]


@study("tt.ego_turn_yaw_error", "Yaw error of memory slots during ego turns (FM-T10)", C,
       requires=REQ + ("gt", "ego_pose", "multi_frame"), params={"turn_deg_s": 5.0},
       how="Mean heading error of TPs from memory vs learned slots, in frames where |ego yaw rate| exceeds turn_deg_s. "
           "Memory content is not rotated by ego motion (DC-Q-07), so memory yaw lags during turns.",
       next="Rotate memory content by the ego yaw (DC-Q-07).", refs=("FM-T10", "DC-Q-07", "SC-01"))
def ego_turn(ctx, p):
    """Yaw error in turns by slot kind."""
    res = {}
    for r in ctx.above():
        if r["status"] != TP or "dyaw" not in r:
            continue
        fr = ctx.frame_row(r["seq"], r["index"])
        yr = fr.get("ego_yaw_rate") if fr else None
        if yr is None:
            continue
        key = ("turn" if abs(yr) >= p["turn_deg_s"] else "straight", r["kind"])
        res.setdefault(key, []).append(r["dyaw"])
    table = {f"{a}/{b}": {"mean_yaw_err": rnd(mean(v)), "n": len(v)} for (a, b), v in res.items()}
    if not table:
        raise Skip("no matched detections with ego yaw rate")
    tm, tl = res.get(("turn", "memory")), res.get(("turn", "learned"))
    if tm and tl and len(tm) >= 5 and len(tl) >= 5 and mean(tm) > 1.5 * mean(tl):
        return [finding("medium", f"During ego turns memory slots have {mean(tm):.1f}° yaw error vs learned "
                                  f"{mean(tl):.1f}°", "correlation", evidence={"table": table})]
    return [finding("info", "No memory-vs-learned yaw gap during ego turns", evidence={"table": table})]
