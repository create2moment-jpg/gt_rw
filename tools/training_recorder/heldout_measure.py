"""What the checkpoints of one training find on the same unseen recordings, at the same number of false boxes per frame.

The matching, the score limit and the range from paired draws of recordings are those of ``choices_table`` ("Is the tracking
worth it?"); here only the groups and the sentences are added. A sentence says no more than its range supports, and none
ever names a checkpoint to take. Standard library only.
"""
from __future__ import annotations

import itertools
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "adapters" / "live"))
from gtdebug_live import choices_table as T

EARLY = 10                   # frames of a recording that count as its first ones
MIN_BOXES_PER_FRAME = 0.5    # fewer boxes above the lowest score: nothing to compare (random start)
MAX_SAID = 6                 # differences between neighbouring steps that are listed
WORDS = {"far": f"beyond {T.FAR_M:.0f} m", "frames_1_10": "in the first frames of a recording", "frames_11_on": "in the later frames of a recording"}
Looks = dict[str, list[dict]]
Got = dict[str, dict[str, list[int]]]


def looks_of(run: Path, frames: dict[str, list[int]]) -> Looks:
    return {s: [T.look(run, s, i) for i in idx] for s, idx in frames.items()}


def class_name(manifest: dict, cls: int) -> str:
    classes = (manifest.get("model") or {}).get("classes") or []
    one = classes[cls] if 0 <= cls < len(classes) else None
    name = one.get("name") if isinstance(one, dict) else one
    return str(name) if name else f"id_{cls}"


def groups_of(manifest: dict) -> Callable[[int, tuple], list[str]]:
    def of(place: int, label: tuple) -> list[str]:
        far, cls = label[2], label[3]
        return ["all", f"class:{class_name(manifest, cls)}", *(["far"] if far else []),
                "frames_1_10" if place < EARLY else "frames_11_on"]
    return of


def _boxes(looks: Looks, limit: float) -> tuple[int, list[float]]:
    """(found labels and false boxes above ``limit``, all false scores)."""
    flat = [f for frames in looks.values() for f in frames]
    false = [x for f in flat for x in f["false"]]
    return sum(lab[0] >= limit for f in flat for lab in f["labels"]) + sum(x >= limit for x in false), false


def pooled(got: Got, manifest: dict) -> Got:
    """All recordings and pieces of one split hash count as one: they are drawn together and counted once."""
    of = {s["id"]: str(s.get("split_sha") or str(s["id"]).split("_", 1)[0]) for s in manifest.get("sequences") or []}
    out: Got = {}
    for group, by_sequence in got.items():
        for sequence, counts in by_sequence.items():
            have = out.setdefault(group, {}).setdefault(of.get(sequence, sequence), [0, 0])
            have[0] += counts[0]
            have[1] += counts[1]
    return out


def measure(done: list[tuple[int, Looks]], manifest: dict, per_frame: float | None = None) -> dict[str, Any]:
    """``done``: (step, looks) in step order, all over the same frames. The reference is the first step with enough boxes;
    every other one gets the score limit at which it has as many false boxes. ``per_frame``: that number, by hand."""
    stated = float((manifest.get("model") or {}).get("score_threshold") or 0.0)
    usual = stated if stated >= 2 * T.LOW else T.USUAL_LIMIT
    n_frames = sum(len(f) for f in done[0][1].values()) if done else 0
    enough = MIN_BOXES_PER_FRAME * n_frames
    of = groups_of(manifest)
    ref, count = None, 0
    for step, looks in done:
        if _boxes(looks, T.LOW if per_frame is not None else usual)[0] >= enough:
            ref = step
            count = round(per_frame * n_frames) if per_frame is not None else sum(x >= usual for x in _boxes(looks, usual)[1])
            break
    steps: dict[int, dict[str, Any]] = {}
    for step, looks in done:
        total, false = _boxes(looks, T.LOW)
        if ref is None or total < enough:
            steps[step] = {"state": "too_few", "why": "too few boxes to compare", "limit": None, "false_per_frame": None, "got": None}
            continue
        limit = T.limit_for(false, count)
        why = ("has fewer false boxes than the reference even at the lowest score: its shares are a lower bound"
               if limit <= T.LOW and len([x for x in false if x >= limit]) < count else "")
        steps[step] = {"state": "ok", "why": why, "limit": limit, "got": pooled(T.found_by(looks, limit, of, ("all", "far", "frames_1_10", "frames_11_on")), manifest),
                       "false_per_frame": sum(x >= limit for x in false) / max(1, n_frames)}
    return {"reference_step": ref, "usual_limit": usual, "false_per_frame": count / n_frames if ref is not None and n_frames else None,
            "steps": steps}


def groups_row(ref: Got, got: Got) -> dict[str, dict[str, Any]]:
    """Per group: found, labels, share and the change against the reference, in points, with its range."""
    out = {}
    for g in sorted(ref, key=_order):
        a, b = ref[g], got.get(g, {})
        c = T.change(a, b)
        same = got is ref
        out[g] = {"found": sum(x[0] for x in b.values()), "labels": sum(x[1] for x in b.values()), "share": T.share(b),
                  "change": c["diff"], "low": None if same or not c["range"] else c["range"][0],
                  "high": None if same or not c["range"] else c["range"][1]}
    return out


def _order(group: str) -> tuple[int, str]:
    fixed = ("all", "class", "far", "frames_1_10", "frames_11_on")
    return fixed.index(group.split(":")[0]), group


def _clear(c: dict[str, Any]) -> bool:
    return c["range"] is not None and (c["range"][0] > 0 or c["range"][1] < 0)


def _differs(got: dict[int, Got], old: int, new: int, group: str = "all") -> dict[str, Any]:
    return T.change(got[old].get(group, {}), got[new].get(group, {}))


def _line(new: int, old: int, c: dict[str, Any], what: str = "") -> str:
    low, high = c["range"]
    if c["diff"] < 0:                                  # "finds less": the range is said as a loss too
        low, high = -high, -low
    return (f"{what}{', s' if what else 'S'}tep {new} finds {abs(c['diff']):.1f} points {'more' if c['diff'] > 0 else 'less'} "
            f"than step {old} (range {low:.1f} to {high:.1f}).")


def sentences(m: dict[str, Any]) -> list[str]:
    """``m``: the answer of ``measure``."""
    got = {s: v["got"] for s, v in m["steps"].items() if v["got"]}
    if m["reference_step"] is None:
        if not m["steps"]:
            return []
        return [f"No checkpoint has enough boxes above the score {m['usual_limit']:g} to compare. Set 'False boxes per frame' "
                "(for example 1), or compare the checkpoints of a longer training."]
    labelled = len(got[m["reference_step"]].get("all", {}))
    if labelled < T.FEW:
        return [f"Only {labelled} separate recordings (split hashes) with labels, fewer than {T.FEW}: no conclusion. The numbers show that it runs, not which step finds more."]
    steps = sorted(got)
    if len(steps) < 2:
        return ["Only one step could be measured: nothing to compare it with."]
    first, last = steps[0], steps[-1]
    pairs = {(a, b): _differs(got, a, b) for i, a in enumerate(steps) for b in steps[i + 1:]}
    if not any(_clear(c) for c in pairs.values()):
        out = ["No two steps differ by more than the range."]
    else:
        said = [(first, last)]
        out = [_line(last, first, pairs[first, last]) if _clear(pairs[first, last])
               else f"Between step {first} and step {last} no difference larger than the range."]
        best = max(steps[:-1], key=lambda s: T.share(got[s]["all"]) or 0.0)
        if (best, last) not in said and _clear(pairs[best, last]) and pairs[best, last]["diff"] < 0:
            out.append(_line(last, best, pairs[best, last]))
            said.append((best, last))
        near = [(a, b) for a, b in itertools.pairwise(steps) if (a, b) not in said and _clear(pairs[a, b])]
        out += [_line(b, a, pairs[a, b]) for a, b in near[:MAX_SAID]]
        for s in steps[1:-1]:
            if not any(_clear(c) for (a, _b), c in pairs.items() if a >= s):
                out.append(f"From step {s} on no difference larger than the range.")
                break
    return out + _groups_falling(got, steps)


def _groups_falling(got: dict[int, Got], steps: list[int]) -> list[str]:
    """A group in which the last step finds clearly less than an earlier one, although all labels together do not."""
    out, last = [], steps[-1]
    for g in sorted(got[last], key=_order):
        if g == "all":
            continue
        clear = [(c["diff"], s, c) for s in steps[:-1] if _clear(c := _differs(got, s, last, g)) and c["diff"] < 0]
        if clear:
            _d, s, c = min(clear)
            all_c = _differs(got, s, last)
            if not (_clear(all_c) and all_c["diff"] < 0):
                what = WORDS.get(g) or f"for {g.split(':', 1)[1]}"
                out.append(_line(last, s, c, what[0].upper() + what[1:]))
    return out[:3]
