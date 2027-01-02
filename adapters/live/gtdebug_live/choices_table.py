"""The table of ``choices.py``: what every variant finds, at the same number of false boxes, and what that says.

Found = a box of the right class within 2 m of the label (the matching of the workbench). A change also shifts the scores, so
a fixed score limit would compare two things at once: every variant gets the limit at which it has as many false boxes per
frame as the unchanged run. The range of a difference comes from drawing recordings again, in pairs.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "backend"))
from gtdebug_backend.matching import FP, IGNORED, TP, match_frame

LOW = 0.05             # boxes below are not looked at
DIST_M = 2.0
USUAL_LIMIT = 0.3      # when the run states none, or one so low that nearly every box counts
STANDING_MPS = 0.5
TURNING_DPS = 5.0
FAR_M = 50.0
FEW = 20               # recordings; below, no conclusion
SAME = 0.5             # points; a smaller loss counts as "the same"
STANDS_OUT = 2.0       # points; a situation is named when it loses this much more than all labels together
GROUPS = ("all", "standing", "driving", "turning", "far")
WORDS = {"standing": "while standing", "driving": "while driving straight", "turning": "while turning", "far": f"beyond {FAR_M:.0f} m"}


def frames_of(manifest: dict) -> dict[str, list[int]]:
    return {s["id"]: sorted(int(f["index"]) for f in s.get("frames") or []) for s in manifest.get("sequences") or []}


def saved_frames(run: Path) -> dict[str, list[int]]:
    """Frames with saved head inputs (``head_inputs/<sequence>/<index>.pt``)."""
    root = run / "head_inputs"
    return {d.name: sorted(int(f.stem) for f in d.glob("*.pt") if f.stem.isdigit()) for d in sorted(root.iterdir()) if d.is_dir()}


def selection_tag(frames: dict[str, list[int]]) -> str:
    return hashlib.sha256(json.dumps(frames, sort_keys=True).encode()).hexdigest()[:6]


def memory_slots(manifest: dict) -> int:
    model = manifest.get("model") or {}
    for g in model.get("slot_groups") or []:
        if "memory" in (g.get("kind"), g.get("id")):
            return int(g.get("count") or 0)
    return int(model.get("memory_size") or 0)


def situation(frame: dict) -> str | None:
    """standing | driving | turning, from the own motion of the recording (not from what the head was given)."""
    ego = frame.get("ego_motion") or {}
    speed, rate = ego.get("speed"), ego.get("yaw_rate")
    if speed is None or rate is None:
        return None
    if speed < STANDING_MPS:
        return "standing"
    return "turning" if abs(math.degrees(rate)) >= TURNING_DPS else "driving"


def look(run: Path, seq: str, index: int) -> dict:
    fr = json.loads((run / "frames" / seq / f"{index:06d}.json").read_text(encoding="utf-8"))
    gts, dets = fr.get("gt") or [], fr.get("detections") or []
    # one pass at the low limit is enough: boxes are taken best first, so a better box never depends on a worse one
    m = match_frame(gts, dets, DIST_M, LOW)
    where = situation(fr)
    labels = []
    for g, status, d in zip(gts, m.gt_status, m.gt_det, strict=True):
        if status == IGNORED:
            continue
        far = math.hypot(g["center"][0], g["center"][1]) >= FAR_M
        labels.append((dets[d]["score"] if status == TP else -1.0, where, far, g["cls"]))
    skip = [g for g in gts if g.get("ignore")]
    return {"labels": labels, "false": [d["score"] for d, s in zip(dets, m.det_status, strict=True) if s == FP and not _on_any(d, skip)],
            "running": sum(1 for d in dets if int(d.get("track_id", -1)) >= 0)}


def _on_any(det: dict, ignored: list[dict]) -> bool:
    """A box on a label that does not count is neither found nor false."""
    for g in ignored:
        size = g.get("size") or [0.0, 0.0]
        if math.dist(det["center"][:2], g["center"][:2]) < max(DIST_M, math.hypot(size[0], size[1]) / 2):
            return True
    return False


def limit_for(false_scores: list[float], count: int) -> float:
    """Score limit that leaves ``count`` false boxes (LOW when there are not that many)."""
    ranked = sorted(false_scores, reverse=True)
    return LOW if len(ranked) <= count else math.nextafter(ranked[count], math.inf)


def _groups(where: str | None, far: bool) -> list[str]:
    return ["all", *([where] if where else []), *(["far"] if far else [])]


def found_by(looks: dict[str, list[dict]], limit: float, groups_of: Callable[[int, tuple], Iterable[str]],
             names: Iterable[str] = ()) -> dict[str, dict[str, list[int]]]:
    """{group: {recording: [found, labels]}}. ``groups_of(place, label)``: the groups of one label of ``look``; ``place`` is the
    number of its frame in the recording, from 0. ``names``: groups that are listed also when they stay empty."""
    out: dict[str, dict[str, list[int]]] = {g: {} for g in names}
    for seq, frames in looks.items():
        for place, fr in enumerate(frames):
            for label in fr["labels"]:
                for g in groups_of(place, label):
                    c = out.setdefault(g, {}).setdefault(seq, [0, 0])
                    c[0] += label[0] >= limit
                    c[1] += 1
    return out


def found(looks: dict[str, list[dict]], limit: float) -> dict[str, dict[str, list[int]]]:
    """``found_by`` with the groups of this table: all, the three situations and far."""
    return found_by(looks, limit, lambda _place, label: _groups(label[1], label[2]), GROUPS)


def share(c: dict[str, list[int]], seqs: list[str] | None = None) -> float | None:
    rows = [c[s] for s in (seqs if seqs is not None else c) if s in c]
    n = sum(r[1] for r in rows)
    return 100.0 * sum(r[0] for r in rows) / n if n else None


def change(a: dict[str, list[int]], b: dict[str, list[int]], draws: int = 1000) -> dict[str, Any]:
    """Points that b finds more than a, with the 95 % range over the recordings."""
    seqs = sorted(a)
    va, vb = share(a), share(b)
    if va is None or vb is None:
        return {"diff": None, "range": None, "recordings": len(seqs)}
    rng = random.Random(0)
    got = []
    for _ in range(draws if len(seqs) >= FEW else 0):
        pick = [rng.choice(seqs) for _ in seqs]
        xa, xb = share(a, pick), share(b, pick)
        if xa is not None and xb is not None:
            got.append(xb - xa)
    got.sort()
    return {"diff": vb - va, "recordings": len(seqs),
            "range": [got[int(0.025 * len(got))], got[int(0.975 * len(got))]] if got else None}


def build(runs: Path, manifest: dict, rows: list[dict], frames: dict[str, list[int]]) -> dict:
    """``rows[0]`` is the unchanged run."""
    stated = float((manifest.get("model") or {}).get("score_threshold") or 0.0)
    limit0 = stated if stated >= 2 * LOW else USUAL_LIMIT
    n_frames = sum(map(len, frames.values()))
    base: dict | None = None
    count0 = 0
    use: dict[str, Any] = {}
    out = []
    for r in rows:
        looks = {s: [look(runs / r["run"], s, i) for i in idx] for s, idx in frames.items()}
        false = [x for fr in looks.values() for f in fr for x in f["false"]]
        if base is None:
            count0 = sum(1 for x in false if x >= limit0)
        limit = limit_for(false, count0)       # the first row too, or it would have the stricter limit
        got = found(looks, limit)
        if base is None:
            base = got
            flat = [f for fr in looks.values() for f in fr]
            use = {"slots": memory_slots(manifest), "running_mean": sum(f["running"] for f in flat) / max(1, len(flat)),
                   "running_max": max((f["running"] for f in flat), default=0),
                   "labels_max": max((len(f["labels"]) for f in flat), default=0)}
        out.append({**r, "limit": limit, "false_per_frame": sum(1 for x in false if x >= limit) / max(1, n_frames),
                    "found": {g: share(got[g]) for g in GROUPS}, "labels": {g: sum(c[1] for c in got[g].values()) for g in GROUPS},
                    "change": {g: change(base[g], got[g]) for g in GROUPS}})
    return {"schema": 1, "recordings": len(frames), "frames": n_frames, "score_limit": limit0, "use": use, "rows": out,
            "test_split": str((manifest.get("source") or {}).get("split") or "").upper().endswith("TEST"), "parity": parity(runs / rows[0]["run"])}


def parity(run: Path) -> bool | None:
    """Did the unchanged re-run reproduce the full run? None = the run does not say."""
    text = (run / "manifest.json").read_text(encoding="utf-8")
    return False if "NO parity" in text else True if "parity: the head-only re-run reproduces" in text else None


def labelled(res: dict) -> int:
    """Recordings that have labels at all; only these carry a conclusion."""
    return res["rows"][0]["change"]["all"]["recordings"]


def _cell(row: dict, g: str, first: bool) -> str:
    v, c = row["found"][g], row["change"][g]
    if v is None:
        return "–"
    return f"{v:.1f}" if first else f"{c['diff']:+.1f}"


def sentences(res: dict) -> list[str]:
    rows = {r["key"]: r for r in res["rows"]}
    few = labelled(res) < FEW
    out = []

    def sure(c: dict) -> bool:
        return c["range"] is not None and (c["range"][1] < 0 or c["range"][0] > 0)

    def say(key: str, what: str, groups: tuple[str, ...] = ("all",)) -> None:
        if key not in rows or rows[key]["change"]["all"]["diff"] is None:
            return
        c = rows[key]["change"]["all"]
        text = f"{what}: {c['diff']:+.1f} points"
        text += f" (95 % range {c['range'][0]:+.1f} to {c['range'][1]:+.1f})" if c["range"] else ""
        text += "" if few else ", a clear difference" if sure(c) else ", no clear difference"
        worst = [(rows[key]["change"][g]["diff"], g) for g in groups[1:] if sure(rows[key]["change"][g])]
        if worst and min(worst)[0] < c["diff"] - STANDS_OUT:
            text += f"; most {WORDS[min(worst)[1]]} ({min(worst)[0]:+.1f})"
        out.append(text + ".")

    say("no_tracked", "Without tracked queries", ("all", "standing", "driving", "turning", "far"))
    say("ego_off", "Without the own motion", ("all", "driving", "turning", "far"))
    u = res["use"]
    out.append(f"Running tracks per frame: {u['running_mean']:.0f} on average, {u['running_max']} at most, {u['slots']} places; "
               f"at most {u['labels_max']} labels in a frame.")
    fewer = sorted((r for r in res["rows"] if "keep" in r), key=lambda r: -r["keep"])
    if fewer and not few:
        ok = []
        for r in fewer:         # from many to few; stops at the first number that costs something
            c = r["change"]["all"]
            if c["range"] is None or c["range"][0] < -SAME:
                break
            ok.append(r["keep"])
        first = fewer[0]["change"]["all"]["range"]
        if ok:
            out.append(f"{min(ok)} tracked queries find as much as {u['slots']} (within {SAME} points): more places will hardly help.")
        elif first is not None and first[1] < 0:
            out.append(f"Already {fewer[0]['keep']} instead of {u['slots']} find less: a training with more places is worth a test.")
        else:
            out.append(f"Whether {fewer[0]['keep']} instead of {u['slots']} are enough cannot be told from these recordings; take more.")
    return out


def render(res: dict) -> str:
    head = ["Change", "Found %", "Standing", "Driving", "Turning", f"Beyond {FAR_M:.0f} m", "False per frame"]
    body = [[r["title"], *(_cell(r, g, k == 0) for g in GROUPS), f"{r['false_per_frame']:.2f}"] for k, r in enumerate(res["rows"])]
    w = [max(len(x[i]) for x in [head, *body]) for i in range(len(head))]
    line = lambda x: "| " + " | ".join(c.ljust(w[i]) if i == 0 else c.rjust(w[i]) for i, c in enumerate(x)) + " |"  # noqa: E731
    out = ["# Is the tracking worth it?", "",
           f"{res['recordings']} recordings, {res['frames']} frames. First row: share of the labels found. Other rows: points more or less, "
           "at the same number of false boxes "
           f"(as many as the first row has above the score {res['score_limit']:g}).", "", line(head), "|" + "|".join("-" * (n + 2) for n in w) + "|", *map(line, body), ""]
    out += [f"- {s}" for s in sentences(res)]
    if labelled(res) < FEW:
        out.append(f"- Fewer than {FEW} recordings with labels: this shows that it runs, not what is better.")
    if res["parity"] is False:
        out.append("- The unchanged re-run does not reproduce the full run exactly. The rows are compared with the re-run, so they stay fair.")
    if any(r["limit"] <= LOW and r["false_per_frame"] < res["rows"][0]["false_per_frame"] for r in res["rows"][1:]):
        out.append(f"- A row with fewer false boxes than the first one ran out of boxes above the score {LOW}; its loss is a little too large.")
    if res["test_split"]:
        out.append("- These are test recordings: fine for looking, but do not choose a setting with them. Use validation recordings for that.")
    out.append("- The model was trained with tracking and own motion. This shows how much it relies on them, not how good a model trained without them would be.")
    if res.get("failed"):
        out.append(f"- Not in the table, because the run failed: {', '.join(res['failed'])}.")
    return "\n".join(out) + "\n"
