"""The training ledger of one training (standard library only): what it saw, how it learned, what to check.

Input is the folder ``<training>/ledger/``: ``start.json`` (settings, weights, kinds of label), ``recordings.json``
(short id -> hash and kind) and ``steps.jsonl`` (one line per batch). Each frame entry of a line is
``[id, frame_idx, place, used, labels, class matched sum, class background sum, background queries, box loss, found,
distance sum m, lag_n, lag_uu, lag_ur, lag_rr, lag_du, lag_dr]``. Class sums are of the last decoder layer.

Sums are added and divided at the end, so every label weighs the same. The steps file is read line by line; a second,
short pass reads only the batches around the jumps. The last two answers are kept in memory.
"""
from __future__ import annotations

import bisect
import json
import math
import statistics
import threading
import time
import zlib
from array import array
from collections import OrderedDict
from pathlib import Path
from typing import Any, NamedTuple

from . import frames_check as F
from . import read as R
from . import slices as S
from .ledger_checks import checks, div, finite, planned_kinds, rounded

SCHEMA, VERSION = "gtdebug.train_ledger", 1
MAX_BYTES = 400 * 1024 * 1024
MAX_JSON = 50 * 1024 * 1024       # start.json, recordings.json
FRAME = 17                        # numbers of one frame entry
FEW = 20                          # recordings of a kind before two kinds are compared
WINDOW, REACH = 101, 50           # batches around one batch for the running median
JUMP_SD, FLOOR, MERGE, TOP = 6.0, 0.05, 5, 20
NOBODY = "unknown"               # the id of a frame without a recording (a filler of the batch): counted as a frame only
WORTH, SPREADS = 1.3, 4.0         # a recording is listed from this ratio on, if it also stands this far out of its kind
MIN_FRAMES = 5                    # judged frames of a recording before it can be "worth a look"
MIN_BATCHES = 100                 # a shorter run judges no recording
STRIDE = 20                       # batches between two places where "usual nearby" is worked out
LAG_LABELS, GROUPS = 500, 20      # labels (and FEW recordings) before a lag is said; groups for its uncertainty
PLACES = 10                       # places in the clip; later ones are counted with the last
NAN = float("nan")


class _Entry(NamedTuple):
    sig: tuple
    data: dict[str, Any]


_CACHE: OrderedDict[tuple[str, int], _Entry] = OrderedDict()
_LOCK = threading.Lock()


# ----------------------------------------------------------------------------------------------- small helpers
def _num(v: Any) -> float:
    return float(v) if finite(v) else NAN


def _clean(v: Any) -> Any:
    """A JSON document without NaN or infinity."""
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_clean(x) for x in v]
    return None if isinstance(v, float) and not math.isfinite(v) else v


def _json(path: Path) -> Any:
    try:
        if path.stat().st_size > MAX_JSON:
            raise R.Unreadable(f"{path.name} is larger than {MAX_JSON // 2**20} MB")
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        if isinstance(e, R.Unreadable):
            raise
        return None


def _row(line: str) -> dict[str, Any] | None:
    try:
        row = json.loads(line)
    except ValueError:
        return None
    return row if isinstance(row, dict) and isinstance(row.get("s"), int) and isinstance(row.get("f"), list) else None


def _frames(row: dict[str, Any]) -> list[list[Any]]:
    return [f for f in row["f"] if isinstance(f, list) and len(f) >= FRAME and isinstance(f[0], str)]


def _step_range(path: Path) -> tuple[int, int] | None:
    """First and last step, read from the two ends of the file (a cut-off last line is skipped)."""
    first = None
    with open(path, "rb") as fh:
        for raw in fh:
            row = _row(raw.decode("utf-8", "replace"))
            if row:
                first = row["s"]
                break
        if first is None:
            return None
        size, back = fh.seek(0, 2), 1 << 16
        while True:
            fh.seek(max(0, size - back))
            for raw in reversed(fh.read().split(b"\n")):
                row = _row(raw.decode("utf-8", "replace"))
                if row:
                    return first, max(first, row["s"])
            if back >= size:
                return first, first
            back *= 8


# ----------------------------------------------------------------------------------------------- one pass
def _sums() -> list[float]:
    return [0.0] * 7          # matched, labels, background, background queries, found, distance, frames


class _Kind:
    """Everything added up for one kind of label."""

    def __init__(self, name: str, bins: int):
        self.name = name
        self.frames = self.recordings = self.half_recordings = self.lag_recordings = 0
        self.bins = [_sums() for _ in range(bins)]
        self.half = _sums()                                   # last half of the steps
        self.place = [_sums() for _ in range(PLACES)]         # last half, by place in the clip
        self.lag = [[0.0] * 6 for _ in range(GROUPS)]         # last half, per group of recordings: labels, uu, ur, rr, du, dr
        self.usable = False                                   # at least one frame with sums that are numbers
        # every used frame with labels, in batch order: batch, recording number, objects loss per label, labels
        self.at, self.who = array("l"), array("l")
        self.obj, self.count = array("d"), array("d")


class _Rec:
    """One recording (looked up once per frame, so that the pass stays fast)."""

    def __init__(self, kind: _Kind, number: int, group: int):
        self.kind, self.number, self.group = kind, number, group
        self.frames, self.labels = 0, 0.0                     # used ones
        self.in_half = self.in_lag = False


def _add(s: list[float], matched: float, n: float, bg: float, queries: float, found: float, dist: float) -> None:
    s[0] += matched
    s[1] += n
    s[2] += bg
    s[3] += queries
    s[4] += found
    s[5] += dist
    s[6] += 1


def _values(s: list[float]) -> dict[str, float | None]:
    return {"obj": div(s[0], s[1]), "bg": div(s[2], s[3]), "found": div(s[4], s[1]), "dist": div(s[5], s[1])}


class Scan:
    """Everything one pass over ``steps.jsonl`` adds up."""

    def __init__(self, recs: dict[str, tuple[str, str]], lo: int, hi: int, bins: int):
        self.recs, self.lo, self.mid, self.bins = recs, lo, (lo + hi) / 2, bins
        self.width = max(1.0, (hi - lo + 1) / bins)
        self.frames = self.used = self.no_labels = 0
        self.labels = self.wait = self.time = 0.0
        self.bad_batches = self.bad_unknown = self.bad_out = self.zero = 0
        self.bad_epoch: dict[int, int] = {}
        # per batch, in file order
        self.line = array("l")
        self.value, self.cls, self.box, self.batch_labels = array("d"), array("d"), array("d"), array("d")
        # per bin
        self.last_step = [0] * bins
        self.bin_wait = [[0.0, 0.0] for _ in range(bins)]
        self.bin_labels = [[0.0, 0.0] for _ in range(bins)]          # labels, frames
        self.bin_frames: list[dict[str, int]] = [{} for _ in range(bins)]
        self.kinds: dict[str, _Kind] = {}
        self.rec: dict[str, _Rec] = {}
        self.extras = F.Frames()
        self.seen: set[int] = set()
        self.again: set[int] = set()

    def kind(self, rid: str) -> str:
        return self.recs.get(rid, ("unknown", ""))[0]

    def _recording(self, rid: str) -> _Rec:
        name = self.kind(rid)
        kind = self.kinds.get(name)
        if kind is None:
            kind = self.kinds[name] = _Kind(name, self.bins)
        group = zlib.crc32((self.recs.get(rid, ("", ""))[1] or rid).encode()) % GROUPS       # by hash: the same in every reading
        rec = self.rec[rid] = _Rec(kind, len(self.rec), group)
        kind.recordings += rid != NOBODY
        return rec

    def add(self, row: dict[str, Any], line: int) -> None:
        step, epoch = row["s"], row.get("e")
        i = min(self.bins - 1, max(0, int((step - self.lo) / self.width)))
        late = step >= self.mid
        self.last_step[i] = max(self.last_step[i], step)
        wait, took = _num(row.get("wait")), _num(row.get("time"))
        if wait >= 0 and took > 0:            # "time" is the batch without the waiting before it
            self.wait += wait
            self.time += wait + took
            self.bin_wait[i][0] += wait
            self.bin_wait[i][1] += wait + took
        self.bad_unknown += row.get("bad") is None
        if _num(row.get("bad")) > 0:
            self.bad_batches += 1
            e = epoch if isinstance(epoch, int) else 0
            self.bad_epoch[e] = self.bad_epoch.get(e, 0) + 1
        self.bad_out += _num(row.get("bad_out")) > 0
        self.zero += row.get("zero") == 1
        cls, box = _num(row.get("cls")), _num(row.get("box"))
        labels = 0.0
        for f in _frames(row):
            labels += self._frame(f, i, late)
        self.line.append(line)
        self.cls.append(cls)
        self.box.append(box)
        self.value.append(cls + box)
        self.batch_labels.append(labels)

    def _frame(self, f: list[Any], i: int, late: bool) -> float:
        """One frame of a batch; returns its labels if it is used. Broken numbers are written as null: they fail here
        with TypeError (or are not finite) and are left out of the sums they would spoil."""
        rid, idx, place, used, n, cm, cb, bq, _box, found, dist, lag_n, uu, ur, rr, du, dr = f[:FRAME]
        rec = self.rec.get(rid)
        if rec is None:
            rec = self._recording(rid)
        kind = rec.kind
        try:
            labels = n if 0 < n < 1e9 else 0
        except TypeError:
            labels = 0
        self.frames += 1
        self.labels += labels
        self.no_labels += labels == 0
        cell = self.bin_labels[i]
        cell[0] += labels
        cell[1] += 1
        counts = self.bin_frames[i]
        counts[kind.name] = counts.get(kind.name, 0) + 1
        kind.frames += 1
        if rid == NOBODY:
            return 0.0
        if idx.__class__ is int:
            key = (rec.number << 40) | (idx & 0xFFFFFFFFFF)
            (self.again if key in self.seen else self.seen).add(key)
        if len(f) > FRAME:                       # time, signal, class mix
            self.extras.add(len(self.line), rec.number, kind.name, idx, place, f[FRAME])
        if used != 1:
            return 0.0
        self.used += 1
        rec.frames += 1
        try:
            total = cm + cb + bq + found + dist
        except TypeError:
            return labels
        if total - total != 0:                  # NaN or infinite
            return labels
        kind.usable = True
        _add(kind.bins[i], cm, labels, cb, bq, found, dist)
        if labels:
            rec.labels += labels
            kind.at.append(len(self.line))
            kind.who.append(rec.number)
            kind.obj.append(cm / labels)
            kind.count.append(labels)
        if late:
            self._late(rec, place, (cm, labels, cb, bq, found, dist), (lag_n, uu, ur, rr, du, dr))
        return labels

    def _late(self, rec: _Rec, place: Any, sums: tuple, lag: tuple) -> None:
        """The last half of the steps: by kind, place in the clip and time lag."""
        kind = rec.kind
        _add(kind.half, *sums)
        if not rec.in_half:
            rec.in_half = True
            kind.half_recordings += 1
        if place.__class__ is int and place >= 1:
            _add(kind.place[place - 1 if place < PLACES else PLACES - 1], *sums)
        try:
            total = lag[0] + lag[1] + lag[2] + lag[3] + lag[4] + lag[5]
        except TypeError:
            return
        if total - total == 0 and lag[0] > 0:
            s = kind.lag[rec.group]
            for k in range(6):
                s[k] += lag[k]
            if not rec.in_lag:
                rec.in_lag = True
                kind.lag_recordings += 1


# ----------------------------------------------------------------------------------------------- lag
def solve_lag(uu: float, ur: float, rr: float, du: float, dr: float) -> tuple[float, float] | None:
    """(lag in s, range offset in m) from d = -lag*u + offset*r; None when the two cannot be told apart."""
    det = uu * rr - ur * ur
    if uu <= 0 or rr <= 0 or det < 1e-3 * uu * rr:
        return None
    return (rr * -du + ur * dr) / det, (ur * -du + uu * dr) / det


# ----------------------------------------------------------------------------------------------- jumps
def _median(values: Any) -> float | None:
    v = [x for x in values if x == x]
    return statistics.median(v) if v else None


def find_jumps(values: Any) -> list[tuple[int, float, float]]:
    """(position, multiple of the usual, usual) of the batches far above the median around them, the largest first."""
    pos = [i for i, v in enumerate(values) if math.isfinite(v)]
    win: list[float] = []
    hi = lo = 0
    found = []
    for k, i in enumerate(pos):
        while hi < len(pos) and hi <= k + REACH:
            bisect.insort(win, values[pos[hi]])
            hi += 1
        while lo < k - REACH:
            del win[bisect.bisect_left(win, values[pos[lo]])]
            lo += 1
        mid = len(win) // 2
        usual = win[mid] if len(win) % 2 else (win[mid - 1] + win[mid]) / 2
        above = values[i] - usual
        if usual <= 0 or above <= JUMP_SD * FLOOR * usual:
            continue
        mad = statistics.median(abs(x - usual) for x in win)
        if above > JUMP_SD * max(1.4826 * mad, FLOOR * usual):
            found.append((i, values[i] / usual, usual))
    groups: list[list[tuple[int, float, float]]] = []
    for j in found:
        if groups and j[0] - groups[-1][-1][0] <= MERGE:
            groups[-1].append(j)
        else:
            groups.append([j])
    return sorted((max(g, key=lambda j: j[1]) for g in groups), key=lambda j: j[1], reverse=True)[:TOP]


def _excess(frames: list[list[Any]], cls: float, box: float, usual: dict[str, float]) -> tuple[list[float], int, float]:
    """Share of what is above usual that each frame carries, how many frames lie above their usual level, and how much
    of the batch's rise the frames' own numbers show (0 to 1; under one half they say nothing about its cause)."""
    c = [_num(f[5]) + _num(f[6]) for f in frames]
    b = [_num(f[8]) for f in frames]
    over_c = [x - usual["frame_cls"] if x > usual["frame_cls"] else 0.0 for x in c]
    over_b = [x - usual["frame_box"] if x > usual["frame_box"] else 0.0 for x in b]
    part_c, part_b = max(0.0, cls - usual["cls"]), max(0.0, box - usual["box"])
    sc, sb = sum(over_c), sum(over_b)
    total = (part_c if sc else 0.0) + (part_b if sb else 0.0)
    shown = 0.0
    for part, over, frame_usual, batch_usual in ((part_c, sc, usual["frame_cls"], usual["cls"]), (part_b, sb, usual["frame_box"], usual["box"])):
        if part > 0 and frame_usual > 0 and batch_usual > 0:
            shown += part * min(1.0, (over / (frame_usual * len(frames))) / (part / batch_usual))
    shown = shown / (part_c + part_b) if part_c + part_b > 0 else 0.0
    shares = [((part_c * x / sc if sc else 0.0) + (part_b * y / sb if sb else 0.0)) / total if total else 0.0 for x, y in zip(over_c, over_b, strict=True)]
    high = 0
    for x, y in zip(c, b, strict=True):
        if usual["frame_cls"] > 0 and usual["frame_box"] > 0:
            rel = x / usual["frame_cls"]
            high += rel + (y / usual["frame_box"] if y == y else rel) > 2
    return shares, high, shown


def explain(scan: Scan, pos: int, rows: dict[int, dict[str, Any]], flagged: dict[int, str]) -> tuple[str, list[list[Any]], str]:
    """What a jump goes together with, the frames it names, and one sentence."""
    row = rows[pos]
    frames = _frames(row)
    if _num(row.get("bad")) > 0 or _num(row.get("bad_out")) > 0 or row.get("zero") == 1:
        return "broken values", frames, "Broken or exactly zero numbers were recorded in this batch."
    near = range(max(0, pos - REACH), min(len(scan.value), pos + REACH + 1))
    few = _median(scan.batch_labels[i] for i in near) or 0.0
    if scan.batch_labels[pos] < few / 5:
        return "few labels", frames, f"This batch has {scan.batch_labels[pos]:.0f} labels, usual are {few:.0f}."
    if pos in flagged:
        return flagged[pos], frames, f"A frame of this batch has {'a broken time step' if flagged[pos] == 'broken time step' else 'a sensor without signal'}."
    used = [f for f in frames if f[3] == 1 and finite(f[5]) and finite(f[6])]      # a frame without labels has no box loss
    others = [f for i in near if i in rows for f in _frames(rows[i]) if f[3] == 1]
    usual = {"cls": _median(scan.cls[i] for i in near), "box": _median(scan.box[i] for i in near),
             "frame_cls": _median(_num(f[5]) + _num(f[6]) for f in others), "frame_box": _median(_num(f[8]) for f in others)}
    if used and None not in usual.values():
        shares, high, shown = _excess(used, scan.cls[pos], scan.box[pos], usual)        # type: ignore[arg-type]
        top = max(range(len(used)), key=shares.__getitem__)
        if shown < 0.5:
            return "not clear", frames, "The frames' own losses do not show this rise."
        if shares[top] > 0.5:
            return "one recording", [used[top]], f"One frame carries {round(100 * shares[top])} % of what is above usual."
        if high >= 0.75 * len(used):
            return "all frames", used, f"{high} of {len(used)} frames are above their usual level."
    return "not clear", frames, "No single cause stands out."


def _jumps(path: Path, scan: Scan, flagged: dict[int, str]) -> list[dict[str, Any]]:
    found = find_jumps(scan.value)
    if not found:
        return []
    want: dict[int, int] = {}       # line number in the file -> position of the batch
    for pos, _, _ in found:
        for i in range(max(0, pos - REACH), min(len(scan.value), pos + REACH + 1)):
            want[scan.line[i]] = i
    rows: dict[int, dict[str, Any]] = {}
    with open(path, encoding="utf-8", errors="replace") as fh:
        for no, line in enumerate(fh):
            i = want.get(no)
            if i is not None:
                row = _row(line)
                if row:
                    rows[i] = row
    out = []
    for pos, size, usual in found:
        if pos not in rows:
            continue
        cause, frames, text = explain(scan, pos, rows, flagged)
        names: dict[str, Any] = {}
        for f in frames:
            names.setdefault(f[0], f[1])
        out.append({"step": rows[pos]["s"], "batch": rows[pos].get("b"), "size": rounded(size), "usual": rounded(usual), "value": rounded(scan.value[pos]),
                    "goes_with": cause, "text": text,
                    "recordings": [{"id": rid, "frame": idx, "hash": scan.recs.get(rid, ("", ""))[1], "kind": scan.kind(rid)} for rid, idx in list(names.items())[:3]],
                    "more": max(0, len(names) - 3)})
    return out


# ----------------------------------------------------------------------------------------------- the answer
def _seen(s: Scan, batches: int) -> dict[str, Any]:
    ids = sum(k.recordings for k in s.kinds.values())
    kinds = {name: {"frames": k.frames, "frame_share": div(k.frames, s.frames), "recordings": k.recordings, "recording_share": div(k.recordings, ids)}
             for name, k in sorted(s.kinds.items())}
    use = [i for i in range(s.bins) if s.bin_labels[i][1] or s.bin_wait[i][1]]
    return {"batches": batches, "frames": s.frames, "recordings": ids, "used": s.used, "left_out": s.frames - s.used, "no_labels": s.no_labels,
            "labels": int(s.labels), "distinct_frames": len(s.seen), "repeated": len(s.again), "wait_share": div(s.wait, s.time), "kinds": kinds,
            "x": [s.last_step[i] for i in use],
            "share": {k: [div(s.bin_frames[i].get(k, 0), s.bin_labels[i][1]) for i in use] for k in kinds},
            "wait": [div(*s.bin_wait[i]) for i in use], "labels_per_frame": [div(*s.bin_labels[i]) for i in use]}


def _lag(k: _Kind) -> dict[str, Any] | None:
    """The lag of one kind with its uncertainty (jackknife: every group of recordings left out once). Without enough
    moving objects only the counts; None when nothing moving was seen or lag and range offset cannot be told apart."""
    groups = [g for g in k.lag if g[0] > 0]
    total = [sum(g[i] for g in groups) for i in range(6)]
    if not total[0]:
        return None
    out: dict[str, Any] = {"lag_s": None, "se_s": None, "offset_m": None, "labels": int(total[0]), "recordings": k.lag_recordings}
    if total[0] < LAG_LABELS or k.lag_recordings < FEW:
        return out
    sol = solve_lag(*total[1:])
    if not sol:
        return None
    left = [solve_lag(*(total[i] - g[i] for i in range(1, 6))) for g in groups]
    lags = [x[0] for x in left if x]
    se = None
    if len(lags) == len(groups) > 1:
        mean = sum(lags) / len(lags)
        se = math.sqrt((len(lags) - 1) / len(lags) * sum((x - mean) ** 2 for x in lags))
    return {**out, "lag_s": rounded(sol[0]), "se_s": rounded(se), "offset_m": rounded(sol[1])}


def _learn(s: Scan) -> dict[str, Any]:
    use = [i for i in range(s.bins) if s.bin_labels[i][1]]
    kinds: dict[str, Any] = {}
    for name, k in sorted(s.kinds.items()):
        if not k.usable:
            continue
        bins = [_values(k.bins[i]) for i in use]
        place = [_values(p) for p in k.place]
        kinds[name] = {"recordings": k.half_recordings, "frames": int(k.half[6]), "labels": int(k.half[1]), "few": k.half_recordings < FEW,
                       "last": _values(k.half), "bins": {v: [b[v] for b in bins] for v in ("obj", "bg", "found", "dist")},
                       "place": {"frames": [int(p[6]) for p in k.place], **{v: [p[v] for p in place] for v in ("obj", "bg", "found", "dist")}},
                       "lag": _lag(k)}
    return {"x": [s.last_step[i] for i in use], "kinds": kinds, "compare": _compare(kinds)}


def _compare(kinds: dict[str, Any]) -> list[str]:
    """Manual against automatic labels over the last half, only with enough recordings of both."""
    m, a = kinds.get("manual"), kinds.get("auto")
    if not m or not a or m["few"] or a["few"]:
        return []
    out = []
    for name, words in (("obj", "Loss of the objects per label"), ("found", "Share of labels found"), ("bg", "Background loss per query")):
        x, y = m["last"][name], a["last"][name]
        if x is not None and y is not None:
            out.append(f"{words}, last half: {x:.3g} with manual labels, {y:.3g} with automatic labels.")
    lm, la = m["lag"], a["lag"]
    if not (lm and la) or None in (lm["lag_s"], la["lag_s"], lm["se_s"], la["se_s"]):
        return out
    if abs(lm["lag_s"] - la["lag_s"]) > max(0.05, 2 * math.hypot(lm["se_s"], la["se_s"])):
        out.append(f"Experimental: the time lag of the boxes differs by {abs(lm['lag_s'] - la['lag_s']):.2f} s between the two kinds. "
                   "One of them may be off in time; which one is not known.")
    return out


def _usual_at(k: _Kind, pos: int, batches: int) -> float | None:
    """Log of the middle objects loss per label of one kind in the batches around ``pos``. The window is the same on
    both sides, so a falling loss does not count against the earlier ones; it widens from 101 batches until more than
    ``FEW`` recordings of the kind are inside. None near the ends of the run or where the kind is too rare."""
    bound = min(pos, batches - 1 - pos)
    half = min(REACH, bound)
    while True:
        lo, hi = bisect.bisect_left(k.at, pos - half), bisect.bisect_right(k.at, pos + half)
        if len(set(k.who[lo:hi])) > FEW:
            middle = statistics.median(k.obj[lo:hi])
            return math.log(middle) if middle > 0 else None
        if half >= bound:
            return None
        half = min(bound, 2 * half + 1)


def _judge(k: _Kind, batches: int, loss: list[float], expected: list[float], frames: list[int]) -> None:
    """Add up per recording number: matched class loss, what was usual for the same labels, and the frames so judged."""
    grid: dict[int, float | None] = {}
    last, usual = -1, None
    for pos, who, obj, count in zip(k.at, k.who, k.obj, k.count, strict=True):
        if pos != last:
            last, usual = pos, None
            a = pos - pos % STRIDE
            b = min(a + STRIDE, batches - 1)
            for g in (a, b):
                if g not in grid:
                    grid[g] = _usual_at(k, g, batches)
            low = grid[a]
            high = low if pos == a else grid[b]
            if low is not None and high is not None:
                usual = math.exp(low + (high - low) * (pos - a) / max(1, b - a))
        if usual is not None:
            loss[who] += obj * count
            expected[who] += count * usual
            frames[who] += 1


def _worth(s: Scan) -> tuple[list[dict[str, Any]], str | None]:
    """The recordings far above what is usual for their kind near the same time, and why none can be named."""
    batches = len(s.line)
    if batches < MIN_BATCHES:
        return [], f"Too short to judge recordings: {batches} batches, {MIN_BATCHES} are needed."
    by_number = {rec.number: (rid, rec) for rid, rec in s.rec.items()}
    out, judged = [], False
    for kind in s.kinds.values():
        loss, expected, frames = [0.0] * len(s.rec), [0.0] * len(s.rec), [0] * len(s.rec)
        _judge(kind, batches, loss, expected, frames)
        ratios = {who: loss[who] / expected[who] for who, n in enumerate(frames) if n >= MIN_FRAMES and expected[who] > 0 and loss[who] > 0}
        if len(ratios) < FEW:
            continue
        judged = True
        logs = [math.log(r) for r in ratios.values()]
        middle = statistics.median(logs)
        limit = middle + SPREADS * 1.4826 * statistics.median(abs(x - middle) for x in logs)
        out += [(r, *by_number[who]) for who, r in ratios.items() if r >= WORTH and math.log(r) > limit]
    out.sort(key=lambda x: (-x[0], x[1]))
    why = None if judged else f"No kind of label has {FEW} recordings that could be held against others near them in time."
    return [{"id": rid, "hash": s.recs.get(rid, ("", ""))[1], "kind": rec.kind.name, "frames": rec.frames, "labels": int(rec.labels), "ratio": rounded(r)}
            for r, rid, rec in out[:TOP]], why


def _recordings(path: Path) -> dict[str, tuple[str, str]]:
    doc = _json(path)
    out = {}
    for rid, v in (doc.items() if isinstance(doc, dict) else ()):
        if isinstance(v, dict):
            kind = v.get("kind") if v.get("kind") in ("manual", "auto", "both") else "unknown"
            out[rid] = (kind, str(v.get("hash", "")))
    return out


def analyse(folder: Path, bins: int) -> dict[str, Any]:
    """seen, learn, jumps, recordings and the counts the checks need; reads ``steps.jsonl`` and ``recordings.json``."""
    path = folder / "steps.jsonl"
    if path.is_file() and path.stat().st_size > MAX_BYTES:
        raise R.Unreadable(f"{path.name} is larger than {MAX_BYTES // 2**20} MB")
    span = _step_range(path) if path.is_file() else None
    scan = Scan(_recordings(folder / "recordings.json"), *(span or (0, 0)), bins)
    if span:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for no, line in enumerate(fh):
                row = _row(line)
                if row:
                    scan.add(row, no)
    batches = len(scan.line)
    worth, why = _worth(scan)
    extras = scan.extras.finish({rec.number: (rid, scan.recs.get(rid, ("", ""))[1]) for rid, rec in scan.rec.items()})
    for w in worth:
        w["reason"] = extras["recordings"].get(w["id"], "")
    return {"seen": _seen(scan, batches), "learn": _learn(scan), "jumps": _jumps(path, scan, extras["batches"]) if batches else [], "recordings": worth,
            "recordings_why": why, "extras": extras, "slices": S.read(folder),
            "counts": {"batches": batches, "bad_unknown": scan.bad_unknown, "bad_batches": scan.bad_batches, "bad_epoch_max": max(scan.bad_epoch.values(), default=0),
                       "bad_out": scan.bad_out, "zero": scan.zero}}


def _cached(folder: Path, bins: int) -> dict[str, Any]:
    def sig(name: str) -> tuple[int, int]:
        try:
            st = (folder / name).stat()
        except OSError:
            return (0, 0)
        return (st.st_size, st.st_mtime_ns)
    key, now = (str(folder), bins), tuple(sig(n) for n in ("steps.jsonl", "recordings.json", "slices.jsonl"))
    with _LOCK:
        entry = _CACHE.get(key)
        if entry is None or entry.sig != now:
            entry = _CACHE[key] = _Entry(now, analyse(folder, bins))
        _CACHE.move_to_end(key)
        while len(_CACHE) > 2:
            _CACHE.popitem(last=False)
        return entry.data


def _status(start: dict[str, Any], folder: Path) -> str:
    """The status of ``start.json``; a "running" training that wrote nothing for long has stopped without an end."""
    status = str(start.get("status", "?"))
    if status != "running":
        return status
    news = [p.stat().st_mtime for p in (folder / "steps.jsonl", folder / "start.json") if p.is_file()]
    return "stopped without an end" if news and time.time() - max(news) >= R.STALE_S else status


def load(root: Path, run: str, bins: int = 30) -> dict[str, Any]:
    """{"ledger": {start, seen, learn, jumps, recordings}} or {"ledger": None, "why": ...} for a training without one."""
    if not R.ID.match(run):
        raise R.Unreadable("not a training name")
    if not (root / run).is_dir():
        raise FileNotFoundError(run)
    folder = root / run / "ledger"
    start = _json(folder / "start.json")
    if not isinstance(start, dict) or start.get("schema") != SCHEMA:
        return {"ledger": None, "why": "This training has no ledger: it was recorded before the ledger existed, with the ledger switched off, "
                                       "or not started here. Start a new training with the ledger on."}
    if _num(start.get("version")) > VERSION:
        return {"ledger": None, "why": "The ledger was written by a newer version of the recorder: update the workbench."}
    data = _cached(folder, bins)
    status = _status(start, folder)
    start = _clean(start)
    on = start.get("extras") or []
    extra = data["extras"]
    times, signal = extra["time"] if "time" in on else None, extra["signal"] if "signal" in on else None
    by_class = {**S.answer(data["slices"], start), "seen": extra["classes"], "ignored": extra["ignored"]} if "slices" in on else None
    return {"ledger": {"time": times, "signal": signal, "slices": by_class,
                       "start": {**start, "status": status, "checks": checks(start, data["counts"], status) + F.checks(start, times, signal)},
                       **{k: data[k] for k in ("seen", "learn", "jumps", "recordings", "recordings_why")}, "planned": planned_kinds(start.get("kinds"))}}
