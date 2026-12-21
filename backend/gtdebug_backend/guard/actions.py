"""Guard actions: safe remedies an advisory offers (POST /api/guard/actions/{id}) and the user can run any time.

Destructive actions (``clear_caches``, ``cancel_job``) are never run automatically by the advisor; the controller
uses its own non-destructive knobs, and only the ``shed`` level (or ``auto_aggressive`` at high) clears / cancels.
Every action accepts ``dry_run`` and returns what it did (or would do).
"""
from __future__ import annotations

import json
import tomllib
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .. import workspace
from . import deadline as DL

MB = 1024 ** 2
WS = workspace.root()

ACTIONS: dict[str, dict] = {
    "clear_caches": {"label": "Clear RAM caches (regenerable)", "destructive": True},
    "pause": {"label": "Pause a background feature", "destructive": False},
    "resume": {"label": "Resume a background feature", "destructive": False},
    "cancel_job": {"label": "Cancel a running job", "destructive": True},
    "set_points_cap": {"label": "Lower the served lidar points per frame", "destructive": False},
    "reduce_prefetch_depth": {"label": "Reduce the server read-ahead depth", "destructive": False},
    "reduce_replay_batch": {"label": "Reduce the model-server replay batch", "destructive": False},
    "release_live_vram": {"label": "Release idle model-server session VRAM", "destructive": False},
    "disk_gc": {"label": "Garbage-collect the disk cache", "destructive": False},
    "pin": {"label": "Do not auto-adjust a knob", "destructive": False},
    "set_mode": {"label": "Guard mode (advise | auto | auto_aggressive)", "destructive": False},
    "reset": {"label": "Reset the guard (restore every knob, re-enable stopped features)", "destructive": False},
}
LABELS = {("pause", "prefetch"): "Pause server read-ahead", ("pause", "warm"): "Pause sensor-player warm-up",
          ("pause", "background"): "Pause background studies / materialisation"}


def ref(aid: str, payload: dict, destructive: bool | None = None) -> dict:
    meta = ACTIONS[aid]
    label = LABELS.get((aid, str(payload.get("feature"))), meta["label"])
    if aid == "set_points_cap" and payload.get("value"):
        label = f"Serve at most {int(payload['value']) // 1000}k lidar points per frame"
    if aid == "reduce_prefetch_depth" and payload.get("value") is not None:
        label = f"Read ahead at most {payload['value']} frame(s)"
    return {"id": aid, "label": label, "destructive": meta["destructive"] if destructive is None else destructive,
            "endpoint": f"POST /api/guard/actions/{aid}", "payload": dict(payload)}


def estimate(guard: Any, act: dict) -> str | None:
    """Effect estimate shown next to an action (dry-run sizes)."""
    p = act.get("payload") or {}
    try:
        if act["id"] == "clear_caches" and guard.registry is not None:
            r = guard.registry.clear(p.get("scope", "ram"), dry_run=True)
            return f"frees ~{r['freed_bytes'] / MB:.0f} MB"
        if act["id"] == "set_points_cap":
            return f"frame payloads capped at {int(p['value']) // 1000}k points (decimated, header says so)"
        if act["id"] == "pause":
            return "no new background work until resumed"
        if act["id"] == "cancel_job":
            t = DL.find(p.get("id", -1))
            return None if t is None else f"stops {t.cls} after {t.elapsed():.0f} s (partial result discarded)"
    except Exception:
        return None
    return None


# ---------------------------------------------------------------------------------------------------- model server


def live_url(ws: Path = WS) -> str | None:
    try:
        with open(workspace.data_path("config", "live.toml", root=ws), "rb") as f:
            url = (tomllib.load(f).get("live") or {}).get("model_server_url")
    except (OSError, tomllib.TOMLDecodeError):
        return None
    host = urlsplit(str(url or "")).hostname or ""
    return str(url).rstrip("/") if host in ("127.0.0.1", "localhost", "::1") else None


def live_post(body: dict, url: str | None = None, timeout: float = 2.0) -> dict:
    """POST <model server>/v1/guard (loopback only, proxy-less, no redirects)."""
    base = url or live_url()
    if not base:
        return {"ok": False, "reason": "no loopback model server configured (config/live.toml [live])"}
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(base + "/v1/guard", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with opener.open(req, timeout=timeout) as r:
            return {"ok": True, "response": json.loads(r.read().decode("utf-8") or "{}")}
    except Exception as e:   # the model server may simply not run
        return {"ok": False, "reason": f"{type(e).__name__}: {e}"}


# ---------------------------------------------------------------------------------------------------- run


def run(guard: Any, aid: str, payload: dict | None, app: Any = None,
        live: Callable[[dict], dict] | None = None) -> dict:
    from ..api.errors import BadRequest, NotFound

    p = dict(payload or {})
    dry = bool(p.pop("dry_run", False))
    live = live or live_post
    if aid not in ACTIONS:
        raise NotFound(f"no guard action {aid!r} (available: {sorted(ACTIONS)})")
    out: dict[str, Any] = {"action": aid, "dry_run": dry}

    def feature() -> str:
        f = p.get("feature")
        if f not in ("prefetch", "warm", "background"):
            raise BadRequest("feature must be prefetch | warm | background")
        return str(f)

    def opt_int(name: str, lo: int, hi: int) -> int | None:
        v = p.get(name)
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
            raise BadRequest(f"{name} must be a number in [{lo}, {hi}] or null")
        return int(v)

    if aid == "clear_caches":
        if guard.registry is None:
            raise BadRequest("no RAM registry")
        try:
            out["result"] = guard.registry.clear(str(p.get("scope", "ram")), dry_run=dry)
        except ValueError as e:
            raise BadRequest(str(e)) from None
    elif aid in ("pause", "resume"):
        f = feature()
        if not dry:
            guard._pause(f, "manual", aid == "pause")
            if aid == "resume":
                guard._pause(f, "hang", False)
        out["paused"] = {k: sorted(v) for k, v in guard.paused.items()}
    elif aid == "cancel_job":
        t = DL.find(opt_int("id", 0, 1 << 62) or -1)
        if t is None:
            raise NotFound(f"no running job {p.get('id')!r}")
        if not dry:
            t.cancel("cancelled by the user")
            guard.counts["cancelled_jobs"] += 1
        out["job"] = t.public()
    elif aid in ("set_points_cap", "reduce_prefetch_depth", "reduce_replay_batch"):
        name, lo, hi = {"set_points_cap": ("points", 1000, 10_000_000), "reduce_prefetch_depth": ("prefetch_ahead", 0, 64),
                        "reduce_replay_batch": ("replay_batch", 1, 256)}[aid]
        v = opt_int("value", lo, hi)
        if not dry:
            if v is None:
                guard.manual_caps.pop(name, None)
            else:
                guard.manual_caps[name] = v
            guard._push_caps()
            if aid == "reduce_replay_batch":
                out["model_server"] = live({"replay_batch_cap": v})
        out["manual_caps"] = dict(guard.manual_caps)
    elif aid == "release_live_vram":
        out["model_server"] = {"dry_run": True} if dry else live({"release_vram": True})
    elif aid == "disk_gc":
        if app is None:
            raise BadRequest("disk_gc needs the running server")
        from ..resources import api as RA
        out["result"] = RA.manager(app).gc(dry_run=dry)
    elif aid == "pin":
        kid = p.get("knob")
        if kid not in guard.controller.by_id:
            raise BadRequest(f"knob must be one of {sorted(guard.controller.by_id)}")
        out["knob"] = guard.controller.by_id[kid].public() if dry else guard.controller.pin(kid, bool(p.get("pinned", True)))
    elif aid == "set_mode":
        m = p.get("mode")
        if m not in ("advise", "auto", "auto_aggressive"):
            raise BadRequest("mode must be advise | auto | auto_aggressive")
        if not dry:
            guard.controller.mode = m
            if m == "advise":
                guard.controller.restore_all("mode advise: automatic adjustments reverted")
        out["mode"] = guard.controller.mode
    elif aid == "reset":
        out["result"] = {"dry_run": True} if dry else guard.reset()
    guard.events.append({"kind": "action", "what": aid, "payload": p, "dry_run": dry, "t": guard.clock()})
    return out
