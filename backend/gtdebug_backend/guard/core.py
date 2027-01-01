"""The guard: memory levels, adaptive controller, advisor and hang watchdog in one cheap thread (every 1-2 s).

Levels (process RSS against limits derived from the hardware policy, plus system available memory):
  ok     below the soft limit
  soft   RSS above baseline + RAM budget, or available < 2 x min_available  -> evict LRU caches (controller step 1)
  high   RSS above the high-water mark (high_water_fraction x hard ceiling) or available < min_available
         -> evict aggressively, pause prefetch / warm-up / background work, lower point density, queue admissions
  shed   RSS above the hard ceiling (min(cgroup limit, total RAM) - OS / browser reserve) or available < 1/2 x
         min_available -> clear all caches, cancel heavy jobs (auto modes), reject new heavy requests with HTTP 503
Going up is immediate; going down needs the metric below the lower level's threshold for ``down_dwell_s``.

Everything external is injected (``sampler``, ``clock``, ``registry``, hooks), so tests drive ``tick()`` with fake
clocks and loads; ``start()`` runs the same ``tick()`` in a daemon thread.
"""
from __future__ import annotations

import collections
import contextlib
import ctypes
import faulthandler
import io
import os
import sys
import threading
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .. import workspace
from . import deadline as DL
from .admission import Admission
from .advisor import Advisories, Trend, advisory, p95
from .control import LEVELS, RANK, Controller, Knob

MB = 1024 ** 2
GB = 1024 ** 3
WS = workspace.root()

DEFAULTS: dict[str, Any] = {
    "enabled": True, "mode": "auto", "interval_s": 1.5, "os_reserve_gb": 2.0, "os_reserve_fraction": 0.10,
    "high_water_fraction": 0.85, "soft_slack_fraction": 1.0, "min_available_mb": 768, "retry_after_s": 5,
    "admission_queue_timeout_s": 10, "down_dwell_s": 5.0,
    "classes": {"interactive": {"deadline_s": 30, "slots": 16, "est_mb": 64},
                "frame_points": {"deadline_s": 60, "slots": 4, "est_mb": 256},
                "aggregate": {"deadline_s": 300, "slots": 2, "est_mb": 1024},
                "studies": {"deadline_s": 600, "slots": 1, "est_mb": 1024},
                "evidence": {"deadline_s": 900, "slots": 1, "est_mb": 1024},
                "explain": {"deadline_s": 120, "slots": 2, "est_mb": 512},
                "trainprobe": {"deadline_s": 300, "slots": 2, "est_mb": 512},
                "export": {"deadline_s": 900, "slots": 1, "est_mb": 512}},
    "advisor": {"window_s": 30, "predict_horizon_s": 60, "deadline_warn_fractions": [0.5, 0.8],
                "latency_baseline_n": 200, "latency_warn_ratio": 2.0, "saturation_warn_s": 10,
                "health_tick_warn_s": 3.0, "disk_free_warn_gb": 5, "clear_after_s": 6},
    "control": {"rate_limit_s": 3.0, "min_dwell_s": 10.0, "restore_dwell_s": 10.0, "restore_ratio": 0.7,
                "points_steps": [150000, 50000], "cache_scale_steps": [0.75, 0.5, 0.25]},
    "hang": {"grace_s": 15, "async_cancel": True, "disable_after": 3, "log": "logs/guard_hangs.log"},
}
FEATURES = ("prefetch", "warm", "background")


def load_config(path: str | os.PathLike | None = None) -> dict:
    """[guard] of config/hardware.toml over DEFAULTS; env GTWB_GUARD_MODE overrides the mode."""
    import tomllib

    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    p = Path(path) if path else Path(os.environ.get("GTWB_HARDWARE_CONFIG") or workspace.data_path("config", "hardware.toml"))
    try:
        with open(p, "rb") as f:
            g = tomllib.load(f).get("guard") or {}
        for k, v in g.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k] = {**cfg[k], **v}
            else:
                cfg[k] = v
    except (OSError, ValueError):
        pass
    if os.environ.get("GTWB_GUARD_MODE"):
        cfg["mode"] = os.environ["GTWB_GUARD_MODE"]
    return cfg


def default_sampler() -> dict:
    """Process RSS + system memory (fresh, cgroup-aware), GPU memory (nvidia-smi, cached), disk free of the cache."""
    from ..hardware import detect as D
    from ..resources.registry import process_rss_bytes

    pr = D.Probe()
    ram = D.detect_ram(pr)
    out: dict[str, Any] = {"rss": process_rss_bytes(), "available": ram.get("available_bytes"),
                           "total": ram.get("total_bytes"), "cgroup_limit": ram.get("cgroup_limit_bytes")}
    with contextlib.suppress(Exception):
        from .. import hardware as H
        gs = H.gpu_status()
        if gs.get("gpus"):
            g = max(gs["gpus"], key=lambda x: x.get("memory_total_mb") or 0)
            out["vram_used_mb"], out["vram_total_mb"] = g.get("memory_used_mb"), g.get("memory_total_mb")
    with contextlib.suppress(Exception):
        du = pr.disk_usage(D.default_cache_root(os.environ, sys.platform))
        if du:
            out["disk_free"] = du[1]
    return out


FROZEN_S = 60.0


def expect_life(seconds: float = FROZEN_S) -> None:
    """Unless this is called again within ``seconds``, what every thread is doing is written to the terminal. The timer runs outside the interpreter, so it
    also works when one thread keeps all others (this watchdog and every request) from running: then nothing else could say why nobody gets an answer."""
    with contextlib.suppress(Exception):     # no real stderr (tests, a service without one)
        faulthandler.dump_traceback_later(seconds, file=sys.stderr)


class Guard:
    def __init__(self, cfg: dict | None = None, *, sampler: Callable[[], dict] | None = None,
                 clock: Callable[[], float] = time.monotonic, registry: Any = None, budget_bytes: Callable[[], int]
                 | None = None, hooks: dict[str, Callable[..., Any]] | None = None,
                 log_path: str | os.PathLike | None = None) -> None:
        self.cfg = cfg or load_config()
        self.clock = clock
        self.sampler = sampler or default_sampler
        self.registry = registry
        self._budget = budget_bytes
        self.hooks = hooks or {}
        self.lock = threading.RLock()
        self.level = "ok"
        self.raw_level = "ok"
        self._down_since: float | None = None
        self.baseline_rss: int | None = None
        self.sample: dict = {}
        self.thresholds: dict = {}
        self.events: collections.deque = collections.deque(maxlen=200)
        self.counts = {"ticks": 0, "level_changes": 0, "sheds": 0, "evictions": 0, "evicted_bytes": 0,
                       "cancelled_jobs": 0, "hangs": 0, "tick_errors": 0}
        self.paused: dict[str, set[str]] = {f: set() for f in FEATURES}   # feature -> {"manual", "auto", "hang"}
        self.hang_counts: collections.Counter = collections.Counter()
        self.hangs: collections.deque = collections.deque(maxlen=20)
        self.caps: dict[str, Any] = {"prefetch_ahead": None, "warm_depth": None, "points": None,
                                     "replay_batch": None, "cache_scale": 1.0}
        self.manual_caps: dict[str, Any] = {}
        a = self.cfg["advisor"]
        self.trend_rss = Trend(a["window_s"])
        self.trend_avail = Trend(a["window_s"])
        self.trend_vram = Trend(a["window_s"])
        self.trend_disk = Trend(max(60.0, float(a["window_s"])))
        self.trend_queue = Trend(a["window_s"])
        self.lat_base: collections.deque = collections.deque(maxlen=int(a["latency_baseline_n"]))
        self.lat_recent: collections.deque = collections.deque(maxlen=50)
        self.advisories = Advisories(a["clear_after_s"], clock)
        self.admission = Admission(self.cfg["classes"], headroom=self.headroom, shed=lambda: self.level == "shed",
                                   queue_timeout_s=self.cfg["admission_queue_timeout_s"],
                                   retry_after_s=self.cfg["retry_after_s"], clock=clock)
        self.pool: Any = None
        self.last_tick: float | None = None
        self.tick_lag_s = 0.0
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.log_path = Path(log_path) if log_path else WS / str(self.cfg["hang"]["log"])
        c = self.cfg["control"]
        self.controller = Controller(self._knobs(), mode=str(self.cfg.get("mode", "auto")),
                                     rate_limit_s=c["rate_limit_s"], min_dwell_s=c["min_dwell_s"],
                                     restore_dwell_s=c["restore_dwell_s"], restore_ratio=c["restore_ratio"],
                                     events=self.events, clock=clock)
        self._shed_done = False
        self._aggr_cleared = False

    # ------------------------------------------------------------------ knobs (ladder order)
    def _set_cap(self, name: str, value: Any) -> None:
        self.caps[name] = value
        self._push_caps()

    def _push_caps(self) -> None:
        """Apply the effective caps (controller cap combined with a manual cap: the lower wins) to the consumers."""
        def eff(name: str) -> Any:
            vals = [v for v in (self.caps.get(name), self.manual_caps.get(name)) if v is not None]
            return min(vals) if vals else None
        if self.registry is not None and hasattr(self.registry, "pressure_scale"):
            self.registry.pressure_scale = float(self.caps.get("cache_scale") or 1.0)
        hook = self.hooks.get("prefetch")
        if hook:
            hook(ahead_cap=eff("prefetch_ahead"), paused=bool(self.paused["prefetch"]))
        hook = self.hooks.get("warm")
        if hook:
            hook(depth_cap=eff("warm_depth"), paused=bool(self.paused["warm"]))
        hook = self.hooks.get("replay_batch")
        if hook:
            with contextlib.suppress(Exception):
                hook(eff("replay_batch"))

    def _pause(self, feature: str, why: str, on: bool) -> None:
        (self.paused[feature].add if on else self.paused[feature].discard)(why)
        self._push_caps()

    def _knobs(self) -> list[Knob]:
        c = self.cfg["control"]

        def fmt_mb(v: Any) -> str:
            return "configured" if v is None else f"{v:g}"

        def cache_scale(v: Any) -> None:
            self._set_cap("cache_scale", v)
            if self.registry is not None and v < 1.0:
                f = int(self.registry.enforce() or 0)
                self.counts["evictions"] += 1
                self.counts["evicted_bytes"] += f

        pts = [None, *[int(x) for x in c["points_steps"]]]
        return [
            Knob("ram.cache_budget", "RAM cache budget", [1.0, *[float(x) for x in c["cache_scale_steps"]]],
                 cache_scale, min_level="soft", describe=lambda v: f"{v:.0%} of the budget"),
            Knob("prefetch.depth", "Server read-ahead depth", [None, 2, 1, 0],
                 lambda v: self._set_cap("prefetch_ahead", v), min_level="soft",
                 describe=lambda v: "configured" if v is None else ("paused" if v == 0 else f"<= {v} frames")),
            Knob("warm.depth", "Sensor-player warm-up depth", [None, 1, 0], lambda v: self._set_cap("warm_depth", v),
                 min_level="soft", describe=lambda v: "configured" if v is None else ("paused" if v == 0 else
                                                                                       f"+-{v} frame")),
            Knob("background.paused", "Background studies / materialisation", [False, True],
                 lambda v: self._pause("background", "auto", bool(v)), min_level="high",
                 describe=lambda v: "paused" if v else "running"),
            Knob("points.max", "Served lidar points per frame", pts, lambda v: self._set_cap("points", v),
                 min_level="high", describe=lambda v: "configured" if v is None else f"<= {v // 1000}k points"),
            Knob("gpu.replay_batch", "Model-server replay batch", [None, 4, 1],
                 lambda v: self._set_cap("replay_batch", v), min_level="high", describe=fmt_mb),
            Knob("admission.slots", "Concurrent heavy requests", [1.0, 0.5],
                 lambda v: setattr(self.admission, "slot_scale", float(v)), min_level="high",
                 describe=lambda v: "configured" if v == 1.0 else f"{v:.0%} of the slots"),
        ]

    # ------------------------------------------------------------------ limits / levels
    def budget_bytes(self) -> int:
        if self._budget is not None:
            return int(self._budget())
        if self.registry is not None:
            return int(getattr(self.registry, "budget_bytes", 4096 * MB))
        return 4096 * MB

    def compute_thresholds(self, s: dict) -> dict:
        total = s.get("total")
        lim = s.get("cgroup_limit")
        cap = min(x for x in (total, lim) if x) if (total or lim) else None
        out: dict[str, Any] = {"min_available": int(float(self.cfg["min_available_mb"]) * MB)}
        if cap:
            reserve = max(float(self.cfg["os_reserve_gb"]) * GB, float(self.cfg["os_reserve_fraction"]) * cap)
            hard = int(max(256 * MB, cap - reserve))
            high = int(hard * float(self.cfg["high_water_fraction"]))
            base = self.baseline_rss or 0
            soft = int(min(high * 0.95, base + self.budget_bytes() * float(self.cfg["soft_slack_fraction"])))
            out.update(hard=hard, high=high, soft=soft, ceiling_source="cgroup" if lim and lim == cap else "total RAM")
        return out

    def level_for(self, s: dict, th: dict, scale: float = 1.0) -> str:
        rss, avail = s.get("rss"), s.get("available")
        ma = th["min_available"]
        if (rss is not None and th.get("hard") and rss >= th["hard"] * scale) or \
                (avail is not None and avail < ma * 0.5 / scale):
            return "shed"
        if (rss is not None and th.get("high") and rss >= th["high"] * scale) or (avail is not None and avail < ma / scale):
            return "high"
        if (rss is not None and th.get("soft") and rss >= th["soft"] * scale) or \
                (avail is not None and avail < 2 * ma / scale):
            return "soft"
        return "ok"

    def _update_level(self, s: dict, th: dict) -> str:
        now = self.clock()
        raw = self.level_for(s, th)
        self.raw_level = raw
        if RANK[raw] > RANK[self.level]:
            self._set_level(raw, s)
            self._down_since = None
        elif RANK[raw] < RANK[self.level]:
            # go down one level only when clearly below (10 % margin) for down_dwell_s
            calm = RANK[self.level_for(s, th, scale=0.9)] < RANK[self.level]
            if not calm:
                self._down_since = None
            elif self._down_since is None:
                self._down_since = now
            elif now - self._down_since >= float(self.cfg["down_dwell_s"]):
                self._set_level(LEVELS[RANK[self.level] - 1], s)
                self._down_since = None
        else:
            self._down_since = None
        return self.level

    def _set_level(self, lv: str, s: dict) -> None:
        old, self.level = self.level, lv
        self.counts["level_changes"] += 1
        self.events.append({"kind": "level", "from": old, "to": lv, "when": time.time(), "t": self.clock(),
                            "rss_mb": None if s.get("rss") is None else round(s["rss"] / MB),
                            "available_mb": None if s.get("available") is None else round(s["available"] / MB)})
        if lv != "shed":
            self._shed_done = False
        if RANK[lv] < RANK["high"]:
            self._aggr_cleared = False

    def headroom(self) -> int | None:
        """Bytes heavy requests may still allocate now (high-water - RSS, and available - min_available)."""
        s, th = self.sample, self.thresholds
        vals = []
        if s.get("rss") is not None and th.get("high"):
            vals.append(th["high"] - s["rss"])
        if s.get("available") is not None:
            vals.append(s["available"] - th.get("min_available", 0))
        return max(0, int(min(vals))) if vals else None

    def ratio(self) -> float:
        s, th = self.sample, self.thresholds
        if s.get("rss") is None or not th.get("high"):
            return 0.0
        return s["rss"] / th["high"]

    # ------------------------------------------------------------------ features / caps for consumers
    def feature_allowed(self, feature: str) -> bool:
        return not self.paused.get(feature)

    def points_cap(self, requested: int | None) -> tuple[int | None, bool]:
        """(max points to serve, decimated by the guard?) for a points route; requested 0/None = all."""
        caps = [v for v in (self.caps.get("points"), self.manual_caps.get("points")) if v is not None]
        if not caps:
            return requested, False
        cap = int(min(caps))
        if not requested or requested > cap:
            return cap, True
        return requested, False

    def record_latency(self, cls: str, seconds: float) -> None:
        if cls != "interactive":
            return
        # baseline: calm-time samples only (level ok, not an outlier against the baseline median once it has 20)
        base = sorted(self.lat_base)
        if self.level == "ok" and (len(base) < 20 or seconds <= 3 * base[len(base) // 2]):
            self.lat_base.append(seconds)
        self.lat_recent.append(seconds)

    # ------------------------------------------------------------------ destructive (shed / aggressive)
    def _destructive(self, why: str, cancel: bool) -> dict:
        res: dict[str, Any] = {"freed_bytes": 0, "cancelled": []}
        if self.registry is not None:
            with contextlib.suppress(Exception):
                res["freed_bytes"] = int(self.registry.clear("ram").get("freed_bytes", 0))
        hook = self.hooks.get("prefetch_clear")
        if hook:
            with contextlib.suppress(Exception):
                hook()
        if cancel:
            for t in DL.active():
                if t.cls != "interactive" and t.cancelled is None:
                    t.cancel(f"memory guard: {why}")
                    res["cancelled"].append(t.id)
                    self.counts["cancelled_jobs"] += 1
        self.events.append({"kind": "destructive", "what": "clear RAM caches" + (" + cancel heavy jobs" if cancel
                                                                                 else ""),
                            "why": why, "when": time.time(), "t": self.clock(),
                            "freed_mb": round(res["freed_bytes"] / MB, 1), "cancelled": res["cancelled"]})
        return res

    # ------------------------------------------------------------------ hangs
    def _stacks(self, ident: int | None = None) -> str:
        frames = sys._current_frames()
        out = []
        for tid, fr in frames.items():
            if ident is not None and tid != ident:
                continue
            name = next((t.name for t in threading.enumerate() if t.ident == tid), str(tid))
            out.append(f"Thread {name} ({tid}):\n" + "".join(traceback.format_stack(fr)))
        return "\n".join(out)

    def _dump_all(self, header: str) -> str | None:
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {header}\n")
                f.flush()
                faulthandler.dump_traceback(file=f, all_threads=True)
            return str(self.log_path)
        except (OSError, ValueError, io.UnsupportedOperation):
            return None

    def _check_hangs(self) -> None:
        grace = float(self.cfg["hang"]["grace_s"])
        for t in DL.active():
            if t.deadline_s is None:
                continue
            over = t.elapsed() - float(t.deadline_s)
            if over > 0 and t.cancelled is None:
                t.cancel(f"deadline {t.deadline_s:g} s exceeded")
            if over > grace and not t.hang_reported:
                t.hang_reported = True
                self.counts["hangs"] += 1
                feat = t.feature or t.cls
                self.hang_counts[feat] += 1
                stack = self._stacks(t.thread_ident)
                log = self._dump_all(f"hang: {t.cls} {t.label} {t.elapsed():.1f} s (deadline {t.deadline_s} s)")
                rec = {"token": t.public(), "stack": stack[-8000:], "log": log, "when": time.time()}
                self.hangs.append(rec)
                self.events.append({"kind": "hang", "what": f"{t.cls} {t.label}", "when": time.time(), "t": self.clock(),
                                    "elapsed_s": round(t.elapsed(), 1), "log": log})
                # re-check right before raising: the request may have finished meanwhile
                if self.cfg["hang"].get("async_cancel") and t.kind == "request" and DL.find(t.id) is t:
                    _async_raise(t.thread_ident)
                if t.feature in FEATURES and self.hang_counts[feat] >= int(self.cfg["hang"]["disable_after"]):
                    self._pause(t.feature, "hang", True)
                    self.events.append({"kind": "disabled", "what": t.feature, "when": time.time(), "t": self.clock(),
                                        "why": f"{self.hang_counts[feat]} hangs; POST /api/guard/actions/reset"})

    def reset(self) -> dict:
        self.hang_counts.clear()
        for f in FEATURES:
            self.paused[f].discard("hang")
            self.paused[f].discard("manual")
        self.manual_caps.clear()
        ev = self.controller.restore_all("reset by the user")
        self._push_caps()
        return {"restored": ev, "paused": {f: sorted(v) for f, v in self.paused.items()}}

    # ------------------------------------------------------------------ the tick
    def tick(self) -> dict:
        now = self.clock()
        with self.lock:
            if self.last_tick is not None:
                self.tick_lag_s = max(0.0, (now - self.last_tick) - float(self.cfg["interval_s"]))
            self.last_tick = now
            self.counts["ticks"] += 1
            s: dict[str, Any]
            try:
                s = dict(self.sampler() or {})
            except Exception as e:
                self.counts["tick_errors"] += 1
                s = {"error": f"{type(e).__name__}: {e}"}
            if self.baseline_rss is None and s.get("rss"):
                self.baseline_rss = int(s["rss"])
            self.sample = s
            th = self.thresholds = self.compute_thresholds(s)
            self.trend_rss.add(now, s.get("rss"))
            self.trend_avail.add(now, s.get("available"))
            self.trend_vram.add(now, s.get("vram_used_mb"))
            self.trend_disk.add(now, s.get("disk_free"))
            self.trend_queue.add(now, self.admission.status()["queue_depth"])
            lv = self._update_level(s, th)
            predicted, eta = self._predict(th)
            mode = self.controller.mode
            if lv == "shed" and not self._shed_done:
                self._shed_done = True
                self.counts["sheds"] += 1
                self._destructive("hard ceiling reached (shed)", cancel=mode != "advise")
            elif lv == "high" and mode == "auto_aggressive" and not self._aggr_cleared:
                self._aggr_cleared = True
                self._destructive("high-water (auto_aggressive)", cancel=False)
            why = self._why(lv, s, th, predicted, eta)
            self.controller.step(lv, self.ratio(), why, predicted)
            self._check_hangs()
            self.advisories.update(self._advise(s, th, predicted, eta))
            return {"level": lv, "predicted": predicted, "eta_s": eta}

    def _predict(self, th: dict) -> tuple[str | None, float | None]:
        horizon = float(self.cfg["advisor"]["predict_horizon_s"])
        best: tuple[str | None, float | None] = (None, None)
        for lv in ("shed", "high", "soft"):
            thr = th.get({"shed": "hard"}.get(lv, lv))
            if not thr:
                continue
            eta = self.trend_rss.eta(thr)
            # the nearest-in-time level wins, but only near-term (<= 1/3 horizon) predictions drive control
            if eta is not None and 0 < eta <= horizon and RANK[lv] > RANK[self.level] and                     (best[1] is None or eta < best[1]):
                best = (lv, eta)
        lv, eta = best
        if lv is not None and eta is not None and eta > horizon / 3:
            return None, eta
        return best

    def _why(self, lv: str, s: dict, th: dict, predicted: str | None, eta: float | None) -> str:
        rss, high = s.get("rss"), th.get("high")
        slope = self.trend_rss.slope()
        parts = [f"level {lv}"]
        if rss is not None and high:
            parts.append(f"RSS {rss / GB:.1f}/{high / GB:.1f} GB high-water")
        if slope:
            parts.append(f"{slope / MB:+.0f} MB/s")
        if predicted and eta is not None:
            parts.append(f"{predicted} in ~{eta:.0f} s")
        return ", ".join(parts)

    # ------------------------------------------------------------------ advisor
    def _advise(self, s: dict, th: dict, predicted: str | None, eta: float | None) -> dict[str, dict]:
        from . import actions as A

        a = self.cfg["advisor"]
        horizon = float(a["predict_horizon_s"])
        found: dict[str, dict] = {}
        rss, avail, slope = s.get("rss"), s.get("available"), self.trend_rss.slope()
        mem_actions = [A.ref("clear_caches", {"scope": "ram"}), A.ref("pause", {"feature": "prefetch"}),
                       A.ref("pause", {"feature": "warm"}), A.ref("pause", {"feature": "background"}),
                       A.ref("set_points_cap", {"value": 150000}), A.ref("reduce_prefetch_depth", {"value": 1})]
        if self.level != "ok":
            sev = {"soft": "info", "high": "warn", "shed": "critical"}[self.level]
            found["ram.level"] = advisory(
                sev, f"Memory pressure: {self.level}",
                f"RAM {_gb(rss)}/{_gb(th.get('high'))} GB high-water, {_gb(th.get('hard'))} GB hard ceiling, "
                f"{_gb(avail)} GB available" + (f", {slope / MB:+.0f} MB/s" if slope else ""),
                mem_actions, level=self.level)
        for lv, key in (("high", "high"), ("shed", "hard")):
            thr = th.get(key)
            e = self.trend_rss.eta(thr) if thr else None
            if e is not None and 0 < e <= horizon and RANK[lv] > RANK[self.level]:
                found[f"ram.trend.{lv}"] = advisory(
                    "critical" if lv == "shed" or e < 10 else "warn", f"RAM rising: {lv} predicted",
                    f"RAM {_gb(rss)}/{_gb(thr)} GB, {(slope or 0) / MB:+.0f} MB/s -> "
                    f"{'high-water' if lv == 'high' else 'hard ceiling'} in ~{e:.0f} s", mem_actions,
                    predicted_in_s=e)
                break
        vu, vt = s.get("vram_used_mb"), s.get("vram_total_mb")
        if vu is not None and vt:
            vs = self.trend_vram.slope()
            ve = self.trend_vram.eta(vt * 0.95)
            if vu / vt >= 0.9 or (ve is not None and 0 < ve <= horizon):
                found["vram.pressure"] = advisory(
                    "warn" if vu / vt < 0.97 else "critical", "GPU memory nearly full",
                    f"VRAM {vu / 1024:.1f}/{vt / 1024:.1f} GB" + (f", {vs:+.0f} MB/s" if vs else "") +
                    (f" -> 95 % in ~{ve:.0f} s" if ve else ""),
                    [A.ref("release_live_vram", {}), A.ref("reduce_replay_batch", {"value": 1})],
                    predicted_in_s=ve)
        adm = self.admission.status()
        qs = self.trend_queue.slope()
        if (adm["queue_depth"] > 0 and (qs or 0) > 0) or adm["last_wait_s"] > 2.0:
            found["admission.queue"] = advisory(
                "warn", "Heavy requests are queueing",
                f"{adm['queue_depth']} waiting, last wait {adm['last_wait_s']:.1f} s, {adm['rejected_memory']} "
                f"rejected for memory, {adm['rejected_busy']} busy", [A.ref("pause", {"feature": "background"}),
                                                                         A.ref("clear_caches", {"scope": "ram"})])
        base, cur = p95(list(self.lat_base)), p95(list(self.lat_recent)[-20:])
        if base and cur and len(self.lat_base) >= 20 and cur > base * float(a["latency_warn_ratio"]) and cur > 0.2:
            found["latency.interactive"] = advisory(
                "warn", "Interactive requests slowed down",
                f"p95 {cur * 1000:.0f} ms vs baseline {base * 1000:.0f} ms ({cur / base:.1f}x)",
                [A.ref("pause", {"feature": "prefetch"}), A.ref("pause", {"feature": "background"})])
        fr = sorted(float(x) for x in a["deadline_warn_fractions"])
        for t in DL.active():
            f = t.fraction()
            if f is None or f < fr[0] or (t.cls == "interactive" and f < fr[-1]):
                continue
            found[f"job.deadline.{t.id}"] = advisory(
                "warn" if f >= fr[-1] else "info", f"Long job: {t.cls}",
                f"{t.label or t.cls} at {f:.0%} of its {t.deadline_s:g} s deadline ({t.elapsed():.0f} s)",
                [A.ref("cancel_job", {"id": t.id}, destructive=True)], job=t.public())
        sat = self.admission.saturated_for(self.clock())
        if self.pool is not None:
            ps = self.pool.status().get("saturated_s")
            if ps:
                sat["worker_pool"] = ps
        for c, d in sat.items():
            if d >= float(a["saturation_warn_s"]):
                found[f"saturation.{c}"] = advisory(
                    "warn", f"All {c} slots busy", f"saturated for {d:.0f} s",
                    [A.ref("pause", {"feature": "background"})])
        df = s.get("disk_free")
        if df is not None:
            de = None
            ds = self.trend_disk.slope()
            if ds is not None and ds < 0:
                de = df / -ds
            if df < float(a["disk_free_warn_gb"]) * GB or (de is not None and de <= horizon * 10):
                found["disk.free"] = advisory(
                    "critical" if df < GB else "warn", "Cache disk running full",
                    f"{df / GB:.1f} GB free at the cache root" + (f", {ds / MB:+.0f} MB/s -> full in ~{de:.0f} s"
                                                                  if de and ds else ""),
                    [A.ref("disk_gc", {"dry_run": True})], predicted_in_s=de)
        if self.tick_lag_s >= float(a["health_tick_warn_s"]):
            found["health.lag"] = advisory(
                "warn", "Server responsiveness degraded",
                f"the guard thread ran {self.tick_lag_s:.1f} s late (GIL / CPU starvation)",
                [A.ref("pause", {"feature": "background"}), A.ref("pause", {"feature": "prefetch"})])
        for h in list(self.hangs)[-3:]:
            tok = h["token"]
            found[f"hang.{tok['id']}"] = advisory(
                "critical", f"Hang detected: {tok['class']}",
                f"{tok['label'] or tok['class']} ran {tok['elapsed_s']} s (deadline {tok['deadline_s']} s); "
                f"stacks in {h['log']}", [A.ref("reset", {})], stack=h["stack"][-2000:])
        disabled = [f for f in FEATURES if "hang" in self.paused[f]]
        if disabled:
            found["features.disabled"] = advisory("warn", "Background features stopped after hangs",
                                                  ", ".join(disabled), [A.ref("reset", {})])
        return found

    # ------------------------------------------------------------------ status / thread
    def summary(self) -> dict:
        top = self.advisories.list()[:1]
        return {"level": self.level, "mode": self.controller.mode,
                "top_advisory": ({k: top[0][k] for k in ("id", "severity", "title", "detail")} if top else None),
                "advisories": len(self.advisories.active)}

    def status(self) -> dict:
        s = self.sample
        th = self.thresholds
        return {"level": self.level, "raw_level": self.raw_level, "mode": self.controller.mode,
                "rss_mb": None if s.get("rss") is None else round(s["rss"] / MB),
                "available_mb": None if s.get("available") is None else round(s["available"] / MB),
                "thresholds_mb": {k: round(v / MB) for k, v in th.items() if isinstance(v, int)},
                "headroom_mb": None if self.headroom() is None else round((self.headroom() or 0) / MB),
                "counts": dict(self.counts), "admission": self.admission.status(),
                "pool": self.pool.status() if self.pool is not None else None,
                "paused": {f: sorted(v) for f, v in self.paused.items()}, "caps": dict(self.caps),
                "manual_caps": dict(self.manual_caps), "controller": self.controller.status(),
                "active_jobs": [t.public() for t in DL.active()], "hangs": list(self.hangs)[-5:],
                "tick_lag_s": round(self.tick_lag_s, 2), "running": self.running()}

    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running() or not self.cfg.get("enabled", True):
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="gtwb-guard", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        iv = float(self.cfg["interval_s"])
        armed = 0.0
        while not self._stop.wait(iv):
            if time.monotonic() - armed > FROZEN_S / 6:
                armed = time.monotonic()
                expect_life()
            try:
                self.tick()
            except Exception:   # the watchdog never dies
                self.counts["tick_errors"] += 1
        faulthandler.cancel_dump_traceback_later()


def _gb(b: float | None) -> str:
    return "?" if b is None else f"{b / GB:.1f}"


def _async_raise(ident: int) -> bool:
    """Raise AsyncDeadline in thread ``ident`` (takes effect at its next Python bytecode, not inside C waits)."""
    if ident == threading.get_ident():
        return False
    try:
        n = ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(ident), ctypes.py_object(DL.AsyncDeadline))
        if n > 1:
            ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(ident), None)
            return False
        return n == 1
    except (AttributeError, ValueError, OSError):
        return False
