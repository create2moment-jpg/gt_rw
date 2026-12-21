"""Hardware profile and automatic CPU / GPU balancing (W29). Guide: features/hardware_profiles.md.

Public API (stdlib only; this package never imports the rest of gtdebug_backend at import time, so the model server
loads it by file path, adapters/live/gtdebug_live/hwprofile.py):

    from gtdebug_backend import hardware
    hardware.profile(refresh=False) -> dict        detected resources (cached ``detect.ttl_s``)
    hardware.tier() -> (name, reason)
    hardware.recommendations() -> {key: {"value", "reason", "unit"?}}   the Settings "hardware" (auto) layer
    hardware.effective(key, explicit=None, default=None)   explicit value if set, else the recommendation
    hardware.hardware_report(refresh=False) -> dict        GET /api/hardware: profile + tier + recommendations
    hardware.gpu_status() -> dict                  per-GPU memory for the Resources tab (registry status "gpu")
    hardware.synth_defaults() -> dict              {workers, scale, sequences, frames, reason} for tools/synth
    hardware.enabled() -> bool                     config/hardware.toml [apply] enabled and env GTWB_HARDWARE != 0
    hardware.disk_class(path) -> str               nvme / ssd / hdd / network / unknown (cached per mount)

CLI: ``python -m gtdebug_backend.hardware [--json] [--refresh] [--tier NAME]``.
"""
from __future__ import annotations

import os
import threading
import time
from typing import Any

from . import detect as D
from . import policy as P

_lock = threading.Lock()
_policy: tuple[float, dict] | None = None
POLICY_TTL_S = 30.0


def get_policy(refresh: bool = False) -> dict:
    global _policy
    with _lock:
        now = time.monotonic()
        if _policy is None or refresh or now - _policy[0] > POLICY_TTL_S:
            _policy = (now, P.load_policy())
        return _policy[1]


def use_policy_file(path: str | os.PathLike | None) -> None:
    """The caller names the policy file of its workspace (``policy.set_default_file``) and the cached policy is dropped."""
    global _policy
    P.set_default_file(path)
    with _lock:
        _policy = None


def enabled() -> bool:
    if os.environ.get("GTWB_HARDWARE", "1").lower() in ("0", "false", "no", "off"):
        return False
    return bool(get_policy()["apply"].get("enabled", True))


def _extra_paths() -> dict[str, str]:
    ws = P.WS
    out = {"runs dir": str(ws / "artifacts" / "runs")}
    return out


def profile(refresh: bool = False) -> dict:
    pol = get_policy()
    return D.cached(float(pol["detect"].get("ttl_s", 10)), refresh=refresh,
                    timeout=float(pol["detect"].get("nvidia_smi_timeout_s", 5)), extra_paths=_extra_paths())


def tier() -> tuple[str, str]:
    return P.select_tier(profile(), get_policy())


def _report(refresh: bool = False) -> dict:
    prof = profile(refresh)
    return {"profile": prof, **P.recommend(prof, get_policy())}


def recommendations(refresh: bool = False) -> dict[str, dict]:
    """{setting key: {"value", "reason"}}; empty when the hardware layer is disabled."""
    if not enabled():
        return {}
    return _report(refresh)["recommendations"]


def effective(key: str, explicit: Any = None, default: Any = None) -> Any:
    """Effective value: ``explicit`` if the user / config set one, else the hardware recommendation, else default."""
    if explicit is not None:
        return explicit
    try:
        r = recommendations().get(key)
    except Exception:   # detection must never break a consumer
        r = None
    return r["value"] if r else default


def hardware_report(refresh: bool = False) -> dict:
    rep = _report(refresh)
    rep["enabled"] = enabled()
    rep["schema"] = "gtwb.hardware.report/1"
    return rep


def gpu_status() -> dict:
    """GPU memory for the Resources tab (nvidia-smi, cached like the profile)."""
    try:
        prof = profile()
    except Exception as e:
        return {"available": False, "reason": f"{type(e).__name__}: {e}"}
    gpus = [{k: g.get(k) for k in ("index", "name", "memory_total_mb", "memory_used_mb", "memory_free_mb",
                                   "utilization_pct", "compute_cap")} for g in prof.get("gpus") or []]
    return {"available": bool(gpus), "gpus": gpus, "source": prof.get("gpu_source"),
            "reason": None if gpus else prof.get("gpu_error"), "detected_at": prof.get("detected_at")}


_disk_lock = threading.Lock()
_disk_classes: dict[str, str] = {}


def disk_class(path: str) -> str:
    """Speed class (nvme / ssd / hdd / network / unknown) of the disk holding ``path`` (W31 stage timing, the
    X-Disk-Class header). Probed once per mount point (Linux ``/proc/mounts``) / drive; never raises."""
    try:
        probe = D.Probe()
        ap = os.path.abspath(path)
        key = os.path.splitdrive(ap)[0].upper() or _mount_of(probe, ap)
        hit = _disk_classes.get(key)
        if hit is not None:
            return hit
        wsl = probe.platform.startswith("linux") and ("microsoft" in (probe.read("/proc/version") or "").lower()
                                                     or bool(os.environ.get("WSL_DISTRO_NAME")))
        cls = str(D._disk_class(probe, ap, wsl).get("speed_class") or "unknown")
    except Exception:
        return "unknown"
    with _disk_lock:
        if len(_disk_classes) < 256:
            _disk_classes[key] = cls
    return cls


def _mount_of(probe: D.Probe, ap: str) -> str:
    best = "/"
    for line in (probe.read("/proc/mounts") or "").splitlines():
        f = line.split()
        if len(f) >= 2 and (ap == f[1] or ap.startswith(f[1].rstrip("/") + "/")) and len(f[1]) > len(best):
            best = f[1]
    return best


def recommend_for(prof: dict, pol: dict | None = None) -> dict:
    """The full policy result for a given profile (tests, the model server's plan)."""
    return P.recommend(prof, pol or get_policy())


def clamp_precision(config_precision: str, compute_cap: float | None) -> tuple[str, str]:
    return P.clamp_precision(config_precision, compute_cap)


def synth_defaults() -> dict:
    """Read-only defaults for tools/synth (another builder wires them): parallelism and the default scale."""
    try:
        recs = recommendations()
        scale = recs.get("synth.default_scale", {}).get("value", "dev")
        workers = recs.get("synth.workers", {}).get("value", 1)
        reason = recs.get("synth.default_scale", {}).get("reason", "")
    except Exception as e:
        scale, workers, reason = "dev", 1, f"hardware detection failed: {e}"
    sz = (get_policy().get("synth") or {}).get("scales", {}).get(scale, {})
    return {"scale": scale, "workers": int(workers), "sequences": sz.get("sequences"), "frames": sz.get("frames"),
            "reason": reason}


__all__ = ["clamp_precision", "disk_class", "effective", "enabled", "get_policy", "gpu_status", "hardware_report", "profile",
           "recommend_for", "recommendations", "synth_defaults", "tier"]
