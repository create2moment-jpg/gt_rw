"""Adaptive controller of the guard: knobs stepped down under pressure and restored when it clears. Stdlib only.

A :class:`Knob` has ordered ``steps``; ``steps[0]`` is the *unadjusted* state (a cap of None, a scale of 1.0, "not
paused"), so restoring a knob to position 0 returns exactly to the user's configured values (the consumers apply caps
as ``min(configured, cap)``; the controller never raises anything above the configuration).

Stability (no oscillation): one step per ``rate_limit_s`` across all knobs; escalation needs the pressure level, a
restore needs level ``ok`` AND the pressure ratio (RSS / high-water) below ``restore_ratio`` continuously for
``restore_dwell_s``; a knob is never restored earlier than ``min_dwell_s`` after its last change. Restores are LIFO
(the last remedy goes first). Pinned knobs ("don't auto-adjust X") are restored and left alone.
"""
from __future__ import annotations

import collections
import time
from collections.abc import Callable
from typing import Any

LEVELS = ("ok", "soft", "high", "shed")
RANK = {lv: i for i, lv in enumerate(LEVELS)}
MODES = ("advise", "auto", "auto_aggressive")


class Knob:
    def __init__(self, id: str, label: str, steps: list[Any], apply: Callable[[Any], None], *,
                 min_level: str = "soft", describe: Callable[[Any], str] | None = None,
                 revert_condition: str = "") -> None:
        if len(steps) < 2:
            raise ValueError("a knob needs at least the unadjusted state and one step")
        self.id, self.label, self.steps, self._apply = id, label, list(steps), apply
        self.min_level = min_level
        self.describe = describe or (lambda v: "configured" if v is None else str(v))
        self.revert_condition = revert_condition
        self.pos = 0
        self.changed_at: float | None = None
        self.pinned = False

    @property
    def value(self) -> Any:
        return self.steps[self.pos]

    def set_pos(self, pos: int) -> tuple[Any, Any]:
        old = self.value
        self.pos = max(0, min(len(self.steps) - 1, pos))
        self._apply(self.value)
        return old, self.value

    def public(self) -> dict:
        return {"id": self.id, "label": self.label, "position": self.pos, "steps": len(self.steps) - 1,
                "value": self.describe(self.value), "adjusted": self.pos > 0, "pinned": self.pinned,
                "min_level": self.min_level}


class Controller:
    def __init__(self, knobs: list[Knob], *, mode: str = "auto", rate_limit_s: float = 3.0,
                 min_dwell_s: float = 10.0, restore_dwell_s: float = 10.0, restore_ratio: float = 0.7,
                 events: collections.deque | None = None, clock: Callable[[], float] = time.monotonic) -> None:
        self.knobs = knobs
        self.by_id = {k.id: k for k in knobs}
        self.mode = mode if mode in MODES else "auto"
        self.rate_limit_s, self.min_dwell_s = float(rate_limit_s), float(min_dwell_s)
        self.restore_dwell_s, self.restore_ratio = float(restore_dwell_s), float(restore_ratio)
        self.events = events if events is not None else collections.deque(maxlen=200)
        self.clock = clock
        self.last_change: float | None = None
        self.calm_since: float | None = None
        self.stack: list[str] = []          # escalation order, for LIFO restores

    def _event(self, k: Knob, old: Any, new: Any, why: str, action: str) -> dict:
        ev = {"kind": "adjustment", "action": action, "what": k.id, "label": k.label, "from": k.describe(old),
              "to": k.describe(new), "why": why, "when": time.time(), "t": self.clock(),
              "revert_condition": k.revert_condition or
              f"level ok and RAM below {self.restore_ratio:.0%} of high-water for {self.restore_dwell_s:g} s"}
        self.events.append(ev)
        return ev

    def _allowed(self, k: Knob, level: str) -> bool:
        eff = RANK[level] + (1 if self.mode == "auto_aggressive" else 0)
        return not k.pinned and RANK[k.min_level] <= eff and k.pos < len(k.steps) - 1

    def step(self, level: str, ratio: float, why: str, predicted: str | None = None) -> dict | None:
        """One control decision; returns the adjustment event or None."""
        if self.mode == "advise":
            return None
        now = self.clock()
        pressure = level if predicted is None or RANK[predicted] <= RANK[level] else predicted
        if RANK[pressure] >= RANK["soft"]:
            self.calm_since = None
            if self.last_change is not None and now - self.last_change < self.rate_limit_s:
                return None
            for k in self.knobs:
                if self._allowed(k, pressure):
                    old, new = k.set_pos(k.pos + 1)
                    k.changed_at = now
                    self.last_change = now
                    if k.id in self.stack:
                        self.stack.remove(k.id)
                    self.stack.append(k.id)
                    return self._event(k, old, new, why, "escalate")
            return None
        if level != "ok" or ratio >= self.restore_ratio:
            self.calm_since = None
            return None
        if self.calm_since is None:
            self.calm_since = now
            return None
        if now - self.calm_since < self.restore_dwell_s:
            return None
        if self.last_change is not None and now - self.last_change < self.rate_limit_s:
            return None
        for kid in reversed(self.stack):
            k = self.by_id[kid]
            if k.pos == 0:
                continue
            if k.changed_at is not None and now - k.changed_at < self.min_dwell_s:
                return None
            old, new = k.set_pos(k.pos - 1)
            k.changed_at = now
            self.last_change = now
            if k.pos == 0:
                self.stack.remove(kid)
            return self._event(k, old, new, f"pressure cleared (RAM {ratio:.0%} of high-water)", "restore")
        return None

    def pin(self, kid: str, pinned: bool) -> dict:
        k = self.by_id[kid]
        k.pinned = bool(pinned)
        if pinned and k.pos:
            old, new = k.set_pos(0)
            if kid in self.stack:
                self.stack.remove(kid)
            self._event(k, old, new, "pinned by the user (not auto-adjusted)", "restore")
        return k.public()

    def restore_all(self, why: str = "reset") -> list[dict]:
        out = []
        for k in self.knobs:
            if k.pos:
                old, new = k.set_pos(0)
                out.append(self._event(k, old, new, why, "restore"))
        self.stack.clear()
        return out

    def status(self) -> dict:
        return {"mode": self.mode, "knobs": [k.public() for k in self.knobs], "rate_limit_s": self.rate_limit_s,
                "min_dwell_s": self.min_dwell_s, "restore_dwell_s": self.restore_dwell_s,
                "restore_ratio": self.restore_ratio}
