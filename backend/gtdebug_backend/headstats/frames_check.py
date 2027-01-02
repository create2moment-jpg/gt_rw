"""Time and own motion, sensor signal and class mix of the frames of a training (standard library only).

Reads the optional 18th value of a frame entry: ``dt`` s since the frame before, ``em`` m travelled, ``ts`` s since the
previous frame of the same batch slot, ``ff`` first-frame flag, ``sw`` another recording in the slot, ``sig`` {sensor:
spread of its feature map, exactly 0 = switched off by the training}, ``cam`` [the same per camera, only with several]
(each camera is then judged on its own, instead of their mean), ``nc`` [labels per class], ``ign`` ignored.
A key that is missing is not judged. Medians need many frames, so the values are kept and judged at the end: time
steps against the whole run, sensors against the batches around them (the spread can grow during a training).
"""
from __future__ import annotations

import statistics
from array import array
from collections import Counter
from typing import Any

from .ledger_checks import finite

OFF_MEDIAN, MISMATCH_S, TOO_FAST_MS, SILENT = 0.2, 0.005, 70.0, 0.05
BLOCK, AROUND, ENOUGH = 50, 2, 100          # batches per block, blocks on each side, values a median needs
EXAMPLES = 20
TIME_WHAT = ("bad_step", "mismatch", "too_fast", "no_reset")
BREAKS_CLIP = ("bad_step", "mismatch", "no_reset")          # what a jump of the loss can go with
NAN = float("nan")


class Frames:
    """One row of numbers per frame in a flat array: a night has a million frames, and this runs once for each."""

    def __init__(self) -> None:
        self.sensors: tuple[str, ...] = ()                      # the columns after dt
        self.others: tuple[str, ...] = ()                       # those of them read from "sig" (after the cameras)
        self.cameras = 0                                        # columns read from "cam"
        self.rows = array("d")                                  # batch, recording number, frame, dt, one value per sensor
        self.width = 4
        self.time_frames = 0
        self.kind_of: dict[int, str] = {}                       # recording number -> kind of label
        self.faults: list[tuple[str, float, int, int, int]] = []        # what, value, batch, recording, frame
        self.labels: dict[str, list[list]] = {}                  # kind -> [labels per class] of every frame
        self.ignored = 0

    def add(self, batch: int, rec: int, kind: str, frame: Any, place: Any, extra: Any) -> None:
        if extra.__class__ is not dict:
            return
        get = extra.get
        idx = frame if frame.__class__ is int else -1
        self.kind_of[rec] = kind
        step = NAN
        if "dt" in extra:
            self.time_frames += 1
            if place.__class__ is int and place > 1:
                step = self._time(get, place, batch, rec, idx)
        sig = get("sig")
        if sig.__class__ is dict:
            cam = get("cam")
            if cam.__class__ is not list:
                cam = []
            if not self.sensors or len(cam) > self.cameras:
                self._columns(sig, len(cam))
            done = False
            if len(cam) == self.cameras:
                try:                                             # fromlist adds all of a row or nothing
                    self.rows.fromlist([batch, rec, idx, step, *cam, *map(sig.__getitem__, self.others)])
                    done = True
                except (KeyError, TypeError):
                    pass
            if not done:                                         # a sensor is missing or not a number in this frame
                values = [*cam, *[None] * (self.cameras - len(cam)), *map(sig.get, self.others)]
                self.rows.fromlist([batch, rec, idx, step, *(v if finite(v) else NAN for v in values)])
        elif step == step:
            if not self.sensors:
                self._columns({}, 0)
            self.rows.fromlist([batch, rec, idx, step, *[NAN] * len(self.sensors)])
        counts = get("nc")
        if counts.__class__ is list:
            mine = self.labels.get(kind)
            if mine is None:
                mine = self.labels[kind] = []
            mine.append(counts)
        ignored = get("ign")
        if ignored.__class__ is int:
            self.ignored += ignored

    def _columns(self, sig: dict[str, Any], cameras: int) -> None:
        """All sensors a training can have, so that one which is missing in the first frame still has its column."""
        named = [f"camera {i + 1} of {cameras}" for i in range(cameras)]
        others = [n for n in ("camera", "radar", "lidar") if not (cameras and n == "camera")]
        others += sorted(set(sig) - {"camera", "radar", "lidar"})
        old_names, old, before = self.sensors, self.width, self.rows
        self.cameras, self.others, self.sensors = cameras, tuple(others), (*named, *others)
        self.width, self.rows = 4 + len(self.sensors), array("d")
        for i in range(0, len(before), old):                    # rows so far, each value under its name
            had = dict(zip(old_names, before[i + 4:i + old], strict=True))
            self.rows.fromlist([*before[i:i + 4], *(had.get(n, NAN) for n in self.sensors)])

    def _time(self, get: Any, place: int, batch: int, rec: int, idx: int) -> float:
        """The faults that one frame shows on its own; returns its time step if it can be compared with the others."""
        dt, ts, moved = get("dt"), get("ts"), get("em")
        try:
            good = 0 < dt < 1e9
        except TypeError:
            good = False
        if not good:
            self.faults.append(("bad_step", dt if finite(dt) else NAN, batch, rec, idx))
        else:
            if ts is not None and get("sw") == 0 and finite(ts) and abs(ts - dt) > MISMATCH_S:
                self.faults.append(("mismatch", ts - dt, batch, rec, idx))
            if moved is not None and finite(moved) and moved > TOO_FAST_MS * dt:
                self.faults.append(("too_fast", moved / dt, batch, rec, idx))
        if get("sw") == 1 or get("ff") == 1:
            self.faults.append(("no_reset", place, batch, rec, idx))
        return dt if good else NAN

    def _where(self, i: int) -> tuple[int, int, int]:
        at = i * self.width
        return int(self.rows[at]), int(self.rows[at + 1]), int(self.rows[at + 2])

    def _off_median(self) -> None:
        """Steps that fit neither the recording nor the run. Only recordings with a step off the run are looked at."""
        steps, recs = self.rows[3::self.width], self.rows[1::self.width]
        usual = [v for v in steps if v == v]
        if not usual:
            return
        run = statistics.median(usual)
        low, high = run * (1 - OFF_MEDIAN), run * (1 + OFF_MEDIAN)
        odd = [i for i, v in enumerate(steps) if v < low or v > high]
        own: dict[float, list[float]] = {recs[i]: [] for i in odd}
        if not own:
            return
        for rec, v in zip(recs, steps, strict=True):
            if v == v and rec in own:
                own[rec].append(v)
        middle = {rec: statistics.median(values) for rec, values in own.items()}
        for i in odd:
            if abs(steps[i] - middle[recs[i]]) > OFF_MEDIAN * middle[recs[i]]:
                batch, rec, frame = self._where(i)
                self.faults.append(("bad_step", steps[i], batch, rec, frame))

    def finish(self, names: dict[int, tuple[str, str]]) -> dict[str, Any]:
        """{"time", "signal", "classes", "batches": {batch: cause of a jump}, "recordings": {id: why worth a look}}.
        ``names``: recording number -> (id, full hash)."""
        self._off_median()
        batches: dict[int, str] = {}
        per_rec: dict[int, dict[str, int]] = {}

        def seen(rec: int, what: str) -> None:
            counts = per_rec.setdefault(rec, {})
            counts[what] = counts.get(what, 0) + 1

        count = dict.fromkeys(TIME_WHAT, 0)
        examples: list[dict[str, Any]] = []
        for what, value, batch, rec, frame in sorted(self.faults, key=lambda f: (f[2], f[3], f[4])):
            count[what] += 1
            if what in BREAKS_CLIP:
                batches[batch] = "broken time step"
                seen(rec, "time")
            if len(examples) < EXAMPLES:
                rid, full = names.get(rec, ("", ""))
                examples.append({"id": rid, "hash": full, "frame": frame, "what": what, "value": float(f"{value:.4g}") if finite(value) else None})
        time = {"frames": self.time_frames, **count, "examples": examples}
        signal = self._signal(names, batches, seen)
        why = {}
        for rec, counts in per_rec.items():
            said = [f"{counts[k]} {words}" for k, words in (("time", "frames with a broken time step"), ("signal", "frames with a sensor without signal")) if k in counts]
            why[names.get(rec, ("", ""))[0]] = ", ".join(said)
        classes = {}
        for kind, rows in self.labels.items():
            wide = max(map(len, rows))
            rows = [r if len(r) == wide else [*r, *[0] * (wide - len(r))] for r in rows]
            classes[kind] = [int(sum(filter(finite, column))) for column in zip(*rows, strict=True)]
        return {"time": time, "signal": signal, "classes": classes, "ignored": self.ignored, "batches": batches, "recordings": why}

    def _blocks(self) -> list[list[int]]:
        """The frames of each block of batches, in the order of the batches."""
        blocks: dict[int, list[int]] = {}
        for i, batch in enumerate(self.rows[0::self.width]):
            key = int(batch) // BLOCK
            where = blocks.get(key)
            if where is None:
                where = blocks[key] = []
            where.append(i)
        return [blocks[k] for k in sorted(blocks)]

    @staticmethod
    def _low(values: array, blocks: list[list[int]]) -> list[tuple[list[int], float]]:
        """Per block: its frames and the value under which one of them is silent, from the blocks around it."""
        on = [[x for i in where if (x := values[i]) != 0 and x == x] for where in blocks]
        out = []
        for k, where in enumerate(blocks):
            reach = AROUND
            while sum(map(len, on[max(0, k - reach):k + reach + 1])) < ENOUGH and (k - reach > 0 or k + reach + 1 < len(on)):
                reach += 1
            near = [x for part in on[max(0, k - reach):k + reach + 1] for x in part]
            out.append((where, SILENT * statistics.median(near) if near else 0.0))
        return out

    def _signal(self, names: dict[int, tuple[str, str]], batches: dict[int, str], seen: Any) -> dict[str, Any]:
        rows: dict[tuple[str, str], list[int]] = {}
        examples: list[dict[str, Any]] = []
        recs = self.rows[1::self.width]
        frames = Counter(recs)
        blocks = self._blocks()
        for column, sensor in sorted(enumerate(self.sensors, 4), key=lambda c: c[1]):
            values = self.rows[column::self.width]
            on = [x for x in values if x != 0 and x == x]
            low = self._low(values, blocks)
            missing = Counter(rec for rec, x in zip(recs, values, strict=True) if x != x) if len(on) + values.count(0) < len(values) else Counter()
            if len(values) == missing.total():
                continue
            for rec, n in frames.items():
                if n > missing[rec]:
                    rows.setdefault((self.kind_of[int(rec)], sensor), [0, 0, 0])[0] += n - missing[rec]
            for i in [i for where, limit in low for i in where if values[i] == 0 or values[i] < limit]:
                batch, rec, frame = self._where(i)
                row = rows[self.kind_of[rec], sensor]
                if values[i] == 0:                               # switched off on purpose
                    row[1] += 1
                    continue
                row[2] += 1
                batches.setdefault(batch, "sensor without signal")
                seen(rec, "signal")
                if len(examples) < EXAMPLES:
                    rid, full = names.get(rec, ("", ""))
                    examples.append({"id": rid, "hash": full, "frame": frame, "sensor": sensor, "value": float(f"{values[i]:.3g}")})
        return {"rows": [{"kind": k, "sensor": s, "frames": n, "off": off, "silent": silent} for (k, s), (n, off, silent) in sorted(rows.items())],
                "examples": examples}


def checks(start: dict[str, Any], time: dict[str, Any] | None, signal: dict[str, Any] | None) -> list[dict[str, str]]:
    """The lines of the start check for the two parts; one line says which of them were not recorded."""
    out = []
    missing = [words for words, part in (("time steps and own motion", time), ("sensor signal", signal)) if part is None]
    if missing:
        why = "older training" if "extras" not in start else "switched off or failed"
        out.append({"level": "info", "text": f"Not recorded ({why}): {' and '.join(missing)}.", "fix": ""})
    if time and time["frames"]:
        counts = [f"{time[k]} {words}" for k, words in (("bad_step", "with a missing, negative or unusual time step"), ("mismatch", "whose time step does not match the timestamps"),
                                                        ("too_fast", "with a speed over 70 m/s"), ("no_reset", "with another recording and no fresh start"))
                  if time[k]]
        out.append({"level": "look", "text": f"Of {time['frames']} frames: {', '.join(counts)}.", "fix": "Look at the examples below and check these recordings."}
                   if counts else {"level": "fine", "text": f"No broken time step in {time['frames']} frames.", "fix": ""})
    if signal and signal["rows"]:
        silent: dict[str, int] = {}
        for r in signal["rows"]:
            silent[r["sensor"]] = silent.get(r["sensor"], 0) + r["silent"]
        said = [f"{s} in {n} frames" for s, n in silent.items() if n]
        out.append({"level": "look", "text": f"Almost no signal (under 5 % of usual): {', '.join(said)}.", "fix": "Check the sensor data of these frames (section 2)."}
                   if said else {"level": "fine", "text": "No frame with a sensor signal far below the usual.", "fix": ""})
    return out
