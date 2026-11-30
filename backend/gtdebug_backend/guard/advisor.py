"""Advisor of the guard: trend predictors and self-resolving advisories with hysteresis. Stdlib only."""
from __future__ import annotations

import collections
import time
from collections.abc import Callable
from typing import Any

SEVERITIES = ("info", "warn", "critical")


class Trend:
    """Least-squares slope of (t, value) samples within ``window_s``."""

    def __init__(self, window_s: float = 30.0) -> None:
        self.window_s = float(window_s)
        self.pts: collections.deque[tuple[float, float]] = collections.deque()

    def add(self, t: float, v: float | None) -> None:
        if v is None:
            return
        self.pts.append((t, float(v)))
        while self.pts and t - self.pts[0][0] > self.window_s:
            self.pts.popleft()

    def last(self) -> float | None:
        return self.pts[-1][1] if self.pts else None

    def slope(self) -> float | None:
        n = len(self.pts)
        if n < 3 or self.pts[-1][0] - self.pts[0][0] < 1e-6:
            return None
        mt = sum(p[0] for p in self.pts) / n
        mv = sum(p[1] for p in self.pts) / n
        den = sum((p[0] - mt) ** 2 for p in self.pts)
        return None if den <= 0 else sum((p[0] - mt) * (p[1] - mv) for p in self.pts) / den

    def eta(self, threshold: float) -> float | None:
        """Seconds until ``threshold`` is crossed at the current slope (None = not approaching; 0 = already)."""
        v, s = self.last(), self.slope()
        if v is None:
            return None
        if (s or 0) >= 0 and v >= threshold:
            return 0.0
        if s is None or s <= 0 or v >= threshold:
            return None
        return (threshold - v) / s


def p95(xs: list[float]) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, int(0.95 * (len(s) - 1) + 0.5))]


class Advisories:
    """Raise immediately, resolve only after the condition was false for ``clear_after_s`` (no flapping)."""

    def __init__(self, clear_after_s: float = 6.0, clock: Callable[[], float] = time.monotonic) -> None:
        self.clear_after_s = float(clear_after_s)
        self.clock = clock
        self.active: dict[str, dict] = {}
        self.resolved: collections.deque[dict] = collections.deque(maxlen=50)
        self.raised_count = 0

    def update(self, found: dict[str, dict]) -> None:
        now = self.clock()
        for aid, adv in found.items():
            cur = self.active.get(aid)
            if cur is None:
                self.raised_count += 1
                self.active[aid] = {**adv, "id": aid, "kind": "advisory", "since": time.time(), "_since_t": now,
                                    "_last_true": now}
            else:
                cur.update({**adv, "_last_true": now})
        for aid in [a for a in self.active if a not in found]:
            cur = self.active[aid]
            if now - cur["_last_true"] >= self.clear_after_s:
                cur["resolved_at"] = time.time()
                self.resolved.append(self.public(cur))
                del self.active[aid]

    @staticmethod
    def public(a: dict) -> dict:
        return {k: v for k, v in a.items() if not k.startswith("_")}

    def list(self) -> list[dict]:
        order = {s: i for i, s in enumerate(reversed(SEVERITIES))}
        return sorted((self.public(a) for a in self.active.values()),
                      key=lambda a: (order.get(a.get("severity", "info"), 9), a["id"]))


def advisory(severity: str, title: str, detail: str, actions: list[dict] | None = None,
             predicted_in_s: float | None = None, **extra: Any) -> dict:
    out = {"severity": severity, "title": title, "detail": detail, "actions": actions or [],
           "predicted_at": None if predicted_in_s is None else time.time() + predicted_in_s,
           "predicted_in_s": None if predicted_in_s is None else round(predicted_in_s, 1)}
    out.update(extra)
    return out
