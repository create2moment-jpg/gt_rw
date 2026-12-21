"""Request timing ring buffer (W26): the HTTP server records method, route template, status and duration of every
request; diagnostics reads p50 / p95 overall and per route over the last N requests. Constant memory, lock-light.

Route templates fold ids into placeholders so routes aggregate: /api/runs/{run}/frames/{seq}/{n},
/api/x/player/runs/{run}/frames/{seq}/{n}/points, /artifacts/{run}/*, /static/*.
"""
from __future__ import annotations

import collections
import threading
import time
from typing import Any

DEFAULT_WINDOW = 500
# Settings registry (W25): the advanced group lives here (server-side consumers: server.py, diagnostics).
SETTINGS: list[dict] = [
    {"key": "advanced.debug_logging", "locked": True, "type": "bool", "default": False, "label": "Debug request logging",
     "description": "Log every HTTP request on the backend console (same as --verbose).",
     "owner": "backend/gtdebug_backend/server.py"},
    {"key": "advanced.diagnostics_window", "locked": True, "type": "int", "default": DEFAULT_WINDOW, "min": 50, "max": 20000,
     "unit": "requests", "label": "Diagnostics timing window",
     "description": "Route latency p50 / p95 in the Diagnostics tab are computed over the last N requests.",
     "owner": "backend/gtdebug_backend/diagnostics/timing.py"},
]
_AFTER = {"runs": "{run}", "compare": "{run}", "sessions": "{id}", "frames": "{seq}", "queries": "{seq}",
          "tracks": "{seq}", "datasets": "{dv}", "cohorts": "{id}", "results": "{run}", "applicable": "{run}",
          "export": "{run}"}


def route_template(path: str) -> str:
    segs = [s for s in path.split("?")[0].split("/") if s]
    if not segs:
        return "/"
    if segs[0] in ("static", "tests", "plugins"):
        return f"/{segs[0]}/*"
    if segs[0] == "artifacts":
        return "/artifacts/{run}/*"
    out: list[str] = []
    for i, s in enumerate(segs):
        prev = segs[i - 1] if i else ""
        if s.isdigit():
            out.append("{n}")
        elif prev in _AFTER:
            out.append(_AFTER[prev])
        elif i >= 2 and segs[i - 2] == "compare":
            out.append("{run}")
        else:
            out.append(s)
    return "/" + "/".join(out)


def percentile(sorted_vals: list[float], p: float) -> float | None:
    if not sorted_vals:
        return None
    k = (len(sorted_vals) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


class RequestTimings:
    def __init__(self, window: int = DEFAULT_WINDOW):
        self._lock = threading.Lock()
        self._buf: collections.deque = collections.deque(maxlen=max(10, int(window)))
        self.total = 0
        self.started = time.time()

    @property
    def window(self) -> int:
        return int(self._buf.maxlen or 0)

    def resize(self, window: int) -> None:
        with self._lock:
            self._buf = collections.deque(self._buf, maxlen=max(10, int(window)))

    def record(self, method: str, path: str, status: int, ms: float, stages: dict[str, float] | None = None) -> None:
        """``stages``: {stage name: exclusive ms} of the request (W31 Server-Timing), aggregated per route."""
        rec = (time.time(), method, route_template(path), int(status or 0), float(ms), stages or None)
        with self._lock:
            self._buf.append(rec)
            self.total += 1

    def snapshot(self, top: int = 8) -> dict[str, Any]:
        with self._lock:
            rows = list(self._buf)
        api = [r for r in rows if r[2].startswith("/api/")]
        ms = sorted(r[4] for r in api)
        by: dict[str, list] = collections.defaultdict(list)
        for r in api:
            by[f"{r[1]} {r[2]}"].append(r)
        routes: list[dict[str, Any]] = []
        for name, rs in by.items():
            v = sorted(r[4] for r in rs)
            st: dict[str, float] = {}
            for r in rs:
                for k, d in (r[5] or {}).items():
                    st[k] = st.get(k, 0.0) + d
            routes.append({"route": name, "count": len(rs), "p50_ms": round(percentile(v, 0.5) or 0, 1),
                           "p95_ms": round(percentile(v, 0.95) or 0, 1), "max_ms": round(v[-1], 1),
                           "errors": sum(1 for r in rs if r[3] >= 500),
                           "stages_mean_ms": {k: round(d / len(rs), 1) for k, d in sorted(st.items(), key=lambda x: -x[1])}})
        routes.sort(key=lambda r: -float(r["p95_ms"]))
        span = (rows[-1][0] - rows[0][0]) if len(rows) > 1 else 0.0
        return {"window": self.window, "requests": len(rows), "api_requests": len(api), "total_since_start": self.total,
                "p50_ms": None if not ms else round(percentile(ms, 0.5) or 0, 1),
                "p95_ms": None if not ms else round(percentile(ms, 0.95) or 0, 1),
                "max_ms": None if not ms else round(ms[-1], 1),
                "errors_5xx": sum(1 for r in api if r[3] >= 500), "errors_4xx": sum(1 for r in api if 400 <= r[3] < 500),
                "span_s": round(span, 1), "slowest_routes": routes[:top], "routes": len(routes)}
