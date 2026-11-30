"""Flight recorder (W22, schema 1.4): events, windows, per-trigger stats and the live tail of a run being written.

docs/architecture/RECORDER_PATCHES_DESIGN.md section 1. Inputs (all optional; a run without them degrades to
"no recorder data" and still supports the tail):
  manifest.source.recorder   {enabled, pre, post, background, max_mb, triggers: [{id, params}], dropped_frames,
                              windows: [{seq_id, start, end, events: [event_id]}]}
  events.jsonl (run root)    one JSON object per line {event_id, trigger, seq_id, index, slot?, track_id?, value,
                              threshold, summary}; a partially written last line (no newline yet) is ignored
  frame JSON recorder        {level: "full" | "background", events: [event_id]} (not read here: the level of a frame
                              follows from frames.jsonl or the windows, so no frame file has to be opened)
  frames.jsonl, progress.json  live following (written by the capture with --recorder / --live-progress):
                              one line per written frame {n, seq_id, index, level, t} (n = 0-based write counter) and
                              {state: running | finished | failed, frames_written, events, last, updated}
Windows come from the manifest when they cover every event; otherwise (a run still being written, or a manifest
without windows) they are derived from the events with the recorder's pre / post and merged like the capture does.
"""
from __future__ import annotations

import json
import math
import os
import threading

from ..resources.registry import MappingCache

KNOWN_TRIGGERS = ["unsupported_birth", "score_spike", "sensor_disagreement", "kept_by_boost_fp", "ego_yaw_spike",
                  "track_flicker", "fp_burst", "custom"]
TRIGGER_INFO = {
    "unsupported_birth": "a track is born with < N sensor points in its box and score >= thr",
    "score_spike": "a slot's score rises by >= delta within one frame without a matching GT (or without GT)",
    "sensor_disagreement": "one sensor carries >= share of the sampled evidence while the others see < N points",
    "kept_by_boost_fp": "a slot kept in memory only by the active-track boost, unmatched / below thr for >= k frames",
    "ego_yaw_spike": "|ego yaw rate| >= thr deg/s",
    "track_flicker": "the same track id is born / killed (or toggles visibility) >= n times within w frames",
    "fp_burst": "FP count (GT) or new-track count (no GT) in a frame >= thr",
    "custom": "a Python predicate given by import path",
}
DEFAULT_PRE_POST = 15
_lock = threading.Lock()
_cache: dict = {}
_reg = MappingCache("recorder.jsonl", _cache, max_items=64, lock=_lock)


def _jsonl(path: str) -> dict:
    """Parse a JSON-lines file, ignoring a trailing line without newline (still being written); cached by stat."""
    try:
        st = os.stat(path)
    except OSError:
        return {"rows": [], "problems": [], "partial_tail": False, "present": False, "size": 0, "mtime": None}
    key = (path, st.st_size, st.st_mtime_ns)
    with _lock:
        hit = _cache.get(path)
        if hit is not None and hit[0] == key:
            return hit[1]
    with open(path, "rb") as f:
        raw = f.read(st.st_size)
    partial = bool(raw) and not raw.endswith(b"\n")
    lines = raw.split(b"\n")
    if partial:
        lines = lines[:-1]
    rows, problems = [], []
    for ln, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue
        try:
            o = json.loads(line.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as ex:
            problems.append(f"line {ln}: invalid JSON ({ex})")
            continue
        if isinstance(o, dict):
            rows.append(o)
        else:
            problems.append(f"line {ln}: expected an object")
    val = {"rows": rows, "problems": problems[:50], "partial_tail": partial, "present": True, "size": st.st_size,
           "mtime": st.st_mtime}
    with _lock:
        _cache[path] = (key, val)
    _reg.added(path)
    return val


def live_frames(run) -> dict:
    """frames.jsonl rows with a valid (seq_id, index), in write order."""
    j = _jsonl(os.path.join(run.path, "frames.jsonl"))
    rows = [r for r in j["rows"] if isinstance(r.get("seq_id"), str) and isinstance(r.get("index"), int)
            and not isinstance(r.get("index"), bool)]
    return {**j, "rows": rows}


def progress(run) -> dict | None:
    try:
        with open(os.path.join(run.path, "progress.json"), encoding="utf-8") as f:
            p = json.load(f)
        return p if isinstance(p, dict) else None
    except (OSError, ValueError):
        return None


def recorder_block(run) -> dict | None:
    rec = (run.manifest.get("source") or {}).get("recorder")
    return rec if isinstance(rec, dict) else None


def events_path(run) -> str:
    return os.path.join(run.path, "events.jsonl")


def load_events(run) -> dict:
    """{events: [...], problems: [...], partial_tail: bool, present, size, mtime}; cached by the file's stat.
    A trailing line without newline is still being written and is ignored; invalid lines are reported."""
    j = _jsonl(events_path(run))
    key = ("events", events_path(run), j["size"], j["mtime"])
    with _lock:
        hit = _cache.get(key)
        if hit is not None:
            return hit
    events, problems = [], list(j["problems"])
    seen = set()
    for k, e in enumerate(j["rows"]):
        if not isinstance(e.get("trigger"), str) or not isinstance(e.get("seq_id"), str) \
                or not isinstance(e.get("index"), int) or isinstance(e.get("index"), bool):
            problems.append(f"event {k + 1}: expected trigger, seq_id and an integer index")
            continue
        e = dict(e)
        eid = e.get("event_id")
        if not isinstance(eid, str) or not eid:
            eid = f"row{k + 1}"
            e["event_id"] = eid
        if eid in seen:
            problems.append(f"event {k + 1}: duplicate event_id {eid!r}")
            continue
        seen.add(eid)
        e["_n"] = len(events)     # position in the file (the tail cursor)
        events.append(e)
    val = {"events": events, "problems": problems[:50], "partial_tail": j["partial_tail"], "size": j["size"],
           "mtime": j["mtime"], "present": j["present"]}
    with _lock:
        _cache[key] = val
    _reg.added(key)
    return val


def public_event(e: dict) -> dict:
    return {k: v for k, v in e.items() if not k.startswith("_")}


def frame_order(run) -> list[tuple[str, int]]:
    """All frames of the run in a stable order: sequences as in the manifest, indexes ascending."""
    out = []
    seen = set()
    for s in run.manifest.get("sequences") or []:
        sid = s.get("id")
        if sid in run.seq_frames and sid not in seen:
            seen.add(sid)
            out.extend((sid, i) for i in run.seq_frames[sid])
    for sid in sorted(set(run.seq_frames) - seen):
        out.extend((sid, i) for i in run.seq_frames[sid])
    return out


def _pre_post(rec: dict | None) -> tuple[int, int]:
    def num(v):
        return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 else DEFAULT_PRE_POST
    if not rec:
        return DEFAULT_PRE_POST, DEFAULT_PRE_POST
    return num(rec.get("pre")), num(rec.get("post"))


def derive_windows(events: list[dict], pre: int, post: int, seq_last: dict[str, int] | None = None) -> list[dict]:
    """Merge [index - pre, index + post] per sequence (overlapping or touching spans merge), as the capture does."""
    by_seq: dict[str, list] = {}
    for e in events:
        by_seq.setdefault(e["seq_id"], []).append(e)
    out = []
    for sid in sorted(by_seq):
        spans = []
        last = (seq_last or {}).get(sid)
        for e in sorted(by_seq[sid], key=lambda e: (e["index"], e.get("_n", 0))):
            a = max(0, e["index"] - pre)
            b = e["index"] + post
            if last is not None:
                b = min(b, max(last, e["index"]))
            if spans and a <= spans[-1][1] + 1:
                spans[-1][1] = max(spans[-1][1], b)
                spans[-1][2].append(e["event_id"])
            else:
                spans.append([a, b, [e["event_id"]]])
        for a, b, ids in spans:
            out.append({"seq_id": sid, "start": a, "end": b, "events": ids})
    for k, w in enumerate(out):
        w["window_id"] = f"w{k + 1:04d}"
    return out


def windows(run, ev: dict | None = None) -> dict:
    """{windows, source: manifest | derived | none, pre, post}; each window gets frame counts and trigger counts."""
    ev = ev or load_events(run)
    rec = recorder_block(run)
    events = ev["events"]
    pre, post = _pre_post(rec)
    mw = rec.get("windows") if rec else None
    source = "none"
    wins: list[dict] = []
    if isinstance(mw, list) and mw and all(isinstance(w, dict) and isinstance(w.get("seq_id"), str)
                                           and isinstance(w.get("start"), int) and isinstance(w.get("end"), int)
                                           for w in mw):
        covered = {eid for w in mw for eid in (w.get("events") or [])}
        if all(e["event_id"] in covered for e in events):
            source = "manifest"
            wins = [dict(w, events=list(w.get("events") or [])) for w in mw]
            for k, w in enumerate(wins):
                w.setdefault("window_id", f"w{k + 1:04d}")
    if source == "none" and events:
        source = "derived"
        last = {sid: fr[-1] for sid, fr in run.seq_frames.items() if fr}
        wins = derive_windows(events, pre, post, last)
    by_id = {e["event_id"]: e for e in events}
    for w in wins:
        idxs = run.seq_frames.get(w["seq_id"], [])
        w["frames_written"] = sum(1 for i in idxs if w["start"] <= i <= w["end"])
        w["frames_span"] = w["end"] - w["start"] + 1
        tc: dict[str, int] = {}
        for eid in w["events"]:
            e = by_id.get(eid)
            if e is not None:
                tc[e["trigger"]] = tc.get(e["trigger"], 0) + 1
        w["triggers"] = tc
        first = next((by_id[eid] for eid in w["events"] if eid in by_id), None)
        w["first_event"] = public_event(first) if first else None
    return {"windows": wins, "source": source, "pre": pre, "post": post}


def frame_levels(run, wins: list[dict]) -> dict[str, list]:
    """Per sequence: [[index, "full" | "background"]] for the written frames: the level from frames.jsonl when
    the capture wrote it, else full = inside a window."""
    lf = {(r["seq_id"], r["index"]): r.get("level") for r in live_frames(run)["rows"]}
    spans: dict[str, list] = {}
    for w in wins:
        spans.setdefault(w["seq_id"], []).append((w["start"], w["end"]))
    out = {}
    for sid, idxs in run.seq_frames.items():
        sp = sorted(spans.get(sid, []))
        out[sid] = [[i, lf.get((sid, i)) or ("full" if any(a <= i <= b for a, b in sp) else "background")]
                    for i in idxs]
    return out


def _quantiles(vals: list[float]) -> dict:
    v = sorted(x for x in vals if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x))
    if not v:
        return {"min": None, "median": None, "max": None}
    return {"min": v[0], "median": v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2,
            "max": v[-1]}


def stats(run) -> dict:
    ev = load_events(run)
    rec = recorder_block(run)
    W = windows(run, ev)
    events = ev["events"]
    params = {}
    for t in (rec or {}).get("triggers") or []:
        if isinstance(t, dict) and isinstance(t.get("id"), str):
            params[t["id"]] = t.get("params") or {}
    trig_ids = list(KNOWN_TRIGGERS) + sorted({e["trigger"] for e in events} - set(KNOWN_TRIGGERS))
    win_of = {}
    for w in W["windows"]:
        for eid in w["events"]:
            win_of[eid] = w["window_id"]
    total_frames = run.num_frames()
    rows = []
    for tid in trig_ids:
        es = [e for e in events if e["trigger"] == tid]
        if not es and tid not in params:
            continue
        thr = [e.get("threshold") for e in es]
        rows.append({"trigger": tid, "description": TRIGGER_INFO.get(tid, ""), "configured": tid in params,
                     "params": params.get(tid), "count": len(es),
                     "frames": len({(e["seq_id"], e["index"]) for e in es}),
                     "sequences": sorted({e["seq_id"] for e in es}),
                     "windows": len({win_of[e["event_id"]] for e in es if e["event_id"] in win_of}),
                     "value": _quantiles([e.get("value") for e in es]),
                     "threshold": next((x for x in thr if x is not None), None),
                     "per_1000_frames": round(1000.0 * len(es) / total_frames, 2) if total_frames else None,
                     "slots": sum(1 for e in es if e.get("slot") is not None),
                     "planted": sum(1 for e in es if e.get("synthetic_planted")),
                     "first": public_event(es[0]) if es else None, "last": public_event(es[-1]) if es else None})
    lv = frame_levels(run, W["windows"])
    full = sum(1 for v in lv.values() for _, lvl in v if lvl == "full")
    return {"run": run.key, "available": bool(rec) or ev["present"], "enabled": bool(rec and rec.get("enabled", True)),
            "num_events": len(events), "num_windows": len(W["windows"]), "window_source": W["source"],
            "frames": {"written": total_frames, "full": full, "background": total_frames - full,
                       "dropped": (rec or {}).get("dropped_frames"), "simulated": (rec or {}).get("frames_simulated")},
            "coverage_full": round(full / total_frames, 4) if total_frames else None,
            "triggers": rows, "pre": W["pre"], "post": W["post"], "background": (rec or {}).get("background"),
            "problems": ev["problems"]}


def filter_events(events: list[dict], triggers: list[str] | None = None, seq: str | None = None,
                  index_from: int | None = None, index_to: int | None = None) -> list[dict]:
    out = []
    for e in events:
        if triggers and e["trigger"] not in triggers:
            continue
        if seq and e["seq_id"] != seq:
            continue
        if index_from is not None and e["index"] < index_from:
            continue
        if index_to is not None and e["index"] > index_to:
            continue
        out.append(e)
    return out


def info(run) -> dict:
    rec = recorder_block(run)
    ev = load_events(run)
    return {"run": run.key, "available": bool(rec) or ev["present"], "enabled": bool(rec and rec.get("enabled", True)),
            "progress": progress(run), "frames_jsonl": live_frames(run)["present"],
            "recorder": {k: v for k, v in (rec or {}).items() if k != "windows"} if rec else None,
            "events_file": ev["present"], "num_events": len(ev["events"]), "partial_tail": ev["partial_tail"],
            "trigger_info": TRIGGER_INFO, "known_triggers": KNOWN_TRIGGERS}


def tail(run, since: int = 0, events_since: int = 0, max_items: int = 5000) -> dict:
    """New frames and new events since the client's cursors (``since`` = frames already seen, ``events_since`` =
    events already seen).

    Frame cursor: the frames.jsonl write counter when the capture writes it (live mode), else the position in
    frame_order. Frame files written after the last manifest flush are picked up (Run.refresh_frames) so every route
    can read them. A cursor larger than the current count (the run was rewritten) restarts with ``reset: true``."""
    added = run.refresh_frames()
    lf = live_frames(run)
    if lf["present"]:
        known = {(s, i) for s, fr in run.seq_frames.items() for i in fr}
        order = [(r["seq_id"], r["index"]) for r in lf["rows"] if (r["seq_id"], r["index"]) in known]
        levels_live = {(r["seq_id"], r["index"]): r.get("level") for r in lf["rows"]}
        source = "frames.jsonl"
    else:
        order = frame_order(run)
        levels_live = {}
        source = "frame_order"
    reset = since > len(order)
    if reset:
        since = 0
    ev = load_events(run)
    events = ev["events"]
    ereset = events_since > len(events)
    if ereset:
        events_since = 0
    new_frames = order[since:since + max_items]
    W = windows(run, ev)
    spans: dict[str, list] = {}
    for w in W["windows"]:
        spans.setdefault(w["seq_id"], []).append((w["start"], w["end"]))
    has_rec = bool(recorder_block(run)) or ev["present"]

    def level(sid, i):
        if levels_live.get((sid, i)):
            return levels_live[(sid, i)]
        if not has_rec:
            return None
        return "full" if any(a <= i <= b for a, b in spans.get(sid, ())) else "background"

    new_events = [public_event(e) for e in events[events_since:events_since + max_items]]
    prog = progress(run)
    return {"run": run.key, "frame_count": len(order), "since": since, "reset": reset or ereset,
            "cursor_source": source, "progress": prog, "state": (prog or {}).get("state"),
            "frames": [{"seq_id": s, "index": i, "level": level(s, i)} for s, i in new_frames],
            "frames_truncated": len(order) - since > max_items,
            "event_count": len(events), "events_since": events_since, "events": new_events,
            "partial_tail": ev["partial_tail"], "added_from_disk": len(added),
            "manifest_mtime": run.mtime, "events_mtime": ev["mtime"],
            "windows": W["windows"], "window_source": W["source"],
            "sequences": [{"id": sid, "frames": len(fr), "last": fr[-1] if fr else None} for sid, fr in run.seq_frames.items()]}
